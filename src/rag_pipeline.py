from __future__ import annotations

import os
import traceback
import gc
import uuid
from typing import Any, Iterator

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.tools import DuckDuckGoSearchRun

from src.config import settings

load_dotenv()

__all__ = ["build_vector_store", "ask_chain_stream", "generate_summary"]

PHI3_MODEL = "phi3"

# The prompt template is defined dynamically in the function using from_messages

def _format_context(docs: list[Document]) -> str:
    context_parts: list[str] = []
    for doc in docs:
        timestamp = doc.metadata.get("timestamp", "unknown")
        text = doc.page_content.strip()
        if text:
            context_parts.append(f"[{timestamp}] {text}")
    return "\n".join(context_parts)

def _format_chat_history(chat_history: list[dict] | None) -> str:
    if not chat_history:
        return "No previous conversation."
    recent_history = chat_history[-4:]
    formatted = []
    for msg in recent_history:
        role = "User" if msg["role"] == "user" else "Assistant"
        formatted.append(f"{role}: {msg['content']}")
    return "\n".join(formatted)

def _ollama_base_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", settings.ollama_base_url)

def _ollama_chat_model() -> str:
    return settings.ollama_model

def build_vector_store(docs: list[Document], collection_name: str = None) -> Chroma:
    """Build an in-memory or persistent Chroma vector store from documents."""
    gc.collect()

    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Missing dependency for local embeddings. Install: "
            "`pip install langchain-community sentence-transformers`"
        ) from exc

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    split_docs = splitter.split_documents(docs)
    
    if not collection_name:
        collection_name = f"knowledge_base_{uuid.uuid4().hex}"
    
    return Chroma.from_documents(
        documents=split_docs,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=settings.chroma_dir
    )

def load_vector_store(collection_name: str) -> Chroma:
    """Load an existing persistent Chroma vector store."""
    from langchain_community.embeddings import HuggingFaceEmbeddings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=settings.chroma_dir
    )

def list_collections() -> list[str]:
    """List all available persistent collections in the ChromaDB."""
    import chromadb
    try:
        client = chromadb.PersistentClient(path=settings.chroma_dir)
        collections = client.list_collections()
        # In newer chromadb versions, collections is a list of objects or names
        if collections and hasattr(collections[0], 'name'):
            return [c.name for c in collections]
        return collections
    except Exception:
        return []

def get_hybrid_retriever(vectorstore: Chroma):
    from langchain_community.retrievers import BM25Retriever
    from langchain_core.retrievers import BaseRetriever
    from langchain_core.documents import Document
    from pydantic import Field

    class CustomHybridRetriever(BaseRetriever):
        vector_retriever: BaseRetriever
        bm25_retriever: BaseRetriever

        def _get_relevant_documents(self, query: str, *, run_manager=None) -> list[Document]:
            docs_vec = self.vector_retriever.invoke(query)
            docs_bm25 = self.bm25_retriever.invoke(query)
            combined = docs_vec + docs_bm25
            seen = set()
            unique = []
            for d in combined:
                if d.page_content not in seen:
                    seen.add(d.page_content)
                    unique.append(d)
            return unique

    data = vectorstore.get()
    docs = []
    # Safeguard if vector store is empty
    if not data or not data.get("documents"):
        return vectorstore.as_retriever(search_kwargs={"k": 5})

    for doc_text, metadata in zip(data['documents'], data['metadatas']):
        docs.append(Document(page_content=doc_text, metadata=metadata))
    
    bm25_retriever = BM25Retriever.from_documents(docs)
    bm25_retriever.k = 15
    
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 15})
    
    return CustomHybridRetriever(
        vector_retriever=vector_retriever,
        bm25_retriever=bm25_retriever
    )

def rerank_documents(query: str, docs: list) -> list:
    """Re-rank documents using a lightweight cross-encoder."""
    if not docs:
        return []
    try:
        from sentence_transformers import CrossEncoder
        # Load a small, fast cross-encoder model
        cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        pairs = [[query, doc.page_content] for doc in docs]
        scores = cross_encoder.predict(pairs)
        
        # Sort by score descending
        scored_docs = list(zip(scores, docs))
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        return [doc for score, doc in scored_docs[:8]]
    except Exception as e:
        print(f"Reranking failed, using original order: {e}")
        return docs[:8]

def generate_summary(vectorstore: Chroma) -> str:
    retriever = get_hybrid_retriever(vectorstore)
    
    llm = ChatOllama(
        model=_ollama_chat_model(),
        base_url=settings.ollama_base_url,
        temperature=0.3,
        num_gpu=0,
        timeout=300
    )

    query = "What are the main topics and key takeaways from this video?"
    initial_docs = retriever.invoke(query)
    final_docs = rerank_documents(query, initial_docs)
    context = _format_context(final_docs)

    system_prompt = (
        "You are an expert AI assistant. Read the following context and provide a highly concise, "
        "comprehensive summary of the main topics discussed. Use bullet points.\n\n"
        "Context:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Please summarize the core topics of these documents.")
    ])

    chain = prompt | llm | StrOutputParser()

    try:
        return chain.invoke({"context": context})
    except Exception as exc:
        return f"Could not generate an automatic summary: {exc}"

def _route_query(question: str) -> str:
    """Use LLM to decide whether to query the web, the internal documents, or both."""
    llm = ChatOllama(
        model=_ollama_chat_model(),
        base_url=settings.ollama_base_url,
        temperature=0.0,
        num_predict=10,
        num_gpu=0,
        timeout=30
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a smart router. Determine if the user's question requires 'web' (for recent news, real-time facts, general knowledge), 'documents' (for internal data, videos, or uploaded files), or 'both'. Reply with exactly one word: 'web', 'documents', or 'both'."),
        ("human", "{question}")
    ])
    try:
        ans = (prompt | llm | StrOutputParser()).invoke({"question": question}).lower()
        if "web" in ans and "documents" not in ans: return "web"
        if "both" in ans: return "both"
        return "documents"
    except Exception:
        return "documents"

def ask_chain_stream(
    question: str, 
    vectorstore: Chroma, 
    chat_history: list[dict] = None
) -> dict[str, Any]:
    """Execute RAG pipeline and return a stream generator along with timestamps."""
    
    # 1. Route the query smartly
    route = _route_query(question)
    
    context_str = "None"
    final_docs = []
    
    # 2. ALWAYS Retrieve Internal Documents
    hybrid_retriever = get_hybrid_retriever(vectorstore)
    initial_docs = hybrid_retriever.invoke(question)
    final_docs = rerank_documents(question, initial_docs)
    context_str = _format_context(final_docs)
    
    # 3. Retrieve Web Search (if needed)
    web_context = "None"
    if route in ["web", "both"]:
        try:
            search = DuckDuckGoSearchRun()
            web_context = search.run(question)
        except Exception as e:
            web_context = f"Web search failed: {e}"

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a STRICT, precise, and exhaustive assistant. Your ONLY source of knowledge is the provided Context. If the answer is NOT explicitly in the context, you MUST say exactly and only: 'I cannot find the answer to this in the provided documents.' DO NOT use your internal knowledge. DO NOT hallucinate. IMPORTANT: When asked for a list or types (e.g., 'what types of...'), you MUST list ALL items mentioned in the context and explain them fully. Do not stop halfway."),
        ("human", "Chat History:\n{chat_history}\n\nContext from Knowledge Base:\n{context}\n\nContext from Web Search (if any):\n{web_context}\n\nQuestion: {question}")
    ])
    
    llm = ChatOllama(
        model=_ollama_chat_model(),
        base_url=_ollama_base_url(),
        timeout=300,
        temperature=0.1,
        num_ctx=4096,
        num_predict=1024,
        repeat_penalty=1.2,
        num_gpu=0,
    )
    answer_chain = prompt | llm | StrOutputParser()

    # Create the generator for Streamlit
    stream_generator = answer_chain.stream(
        {
            "context": context_str, 
            "question": question,
            "chat_history": _format_chat_history(chat_history),
            "web_context": web_context
        }
    )

    # Format Clickable Timestamps
    timestamps = []
    seen = set()
    for doc in final_docs:
        ts = doc.metadata.get("timestamp")
        vid = doc.metadata.get("video_id")
        start = doc.metadata.get("start_seconds")
        
        if ts and ts != "unknown" and ts not in seen:
            seen.add(ts)
            if vid and start is not None:
                url = f"https://youtube.com/watch?v={vid}&t={int(start)}s"
                timestamps.append(f"[{ts}]({url})")
            else:
                timestamps.append(f"[{ts}]")
    
    timestamps = sorted(timestamps)

    return {
        "stream": stream_generator,
        "timestamps": timestamps,
        "source_documents": final_docs,
    }