from __future__ import annotations
__doc__ = """
Streamlit UI for an Ollama-powered YouTube Knowledge Agent.
Features: Clickable Timestamps, Auto-Summarization, Multi-Video Support, Memory, Hybrid RAG, Chat Export, Streaming, Web Search, Voice Input.
"""

import time
import io
import streamlit as st
import fitz
from langchain_core.documents import Document

from src.rag_pipeline import ask_chain_stream, build_vector_store, generate_summary, list_collections, load_vector_store
from src.youtube_utils import parse_multiple_youtube_urls


st.set_page_config(page_title="Intelligent Youtube & Document Analysis", page_icon="🧠", layout="wide")

# --- Custom CSS Injection ---
st.markdown("""
<style>
    /* Hide Streamlit default UI elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Clean up the header while keeping the sidebar toggle functional */
    [data-testid="stHeader"] {
        background: transparent;
    }
    .stDeployButton {display:none;}

    /* Import modern font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif !important;
    }

    /* Hero Section Styling */
    .hero-container {
        padding-top: 1rem;
        padding-bottom: 2rem;
    }
    .main-title {
        font-weight: 800;
        font-size: 3.5rem;
        background: linear-gradient(90deg, #8A2387, #E94057, #F27121);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
        line-height: 1.2;
    }
    .subtitle {
        color: #A0AEC0;
        font-size: 1.15rem;
        font-weight: 400;
        margin-top: 5px;
    }

    /* Button Styling */
    .stButton>button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
    }
    .stButton>button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.3) !important;
        border-color: rgba(255, 255, 255, 0.4) !important;
    }
    
    /* Text Area & Input Styling */
    .stTextArea textarea, .stTextInput input {
        border-radius: 8px !important;
    }
</style>
""", unsafe_allow_html=True)

# --- Hero Section ---
st.markdown("""
<div class="hero-container">
    <h1 class="main-title">Autonomous Knowledge-Agent 
     <br>For Intelligent Youtube & Document Analysis</h1>
    <p class="subtitle">Your Autonomous Knowledge Agent. Ask deep questions across multiple YouTube videos, PDFs, and the Live Web.</p>
</div>
""", unsafe_allow_html=True)


# --- Session State Initialization ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "data_loaded" not in st.session_state:
    st.session_state.data_loaded = False
if "video_summary" not in st.session_state:
    st.session_state.video_summary = ""
if "metrics" not in st.session_state:
    st.session_state.metrics = ""

# --- Sidebar ---
with st.sidebar:
    st.markdown("## 📚 Knowledge Base")

    collections = []
    try:
        collections = list_collections()
    except Exception:
        pass

    selected_collection = st.selectbox(
        "Select Knowledge Base", 
        options=["-- Create New --"] + collections,
        index=0
    )

    youtube_urls_input = ""
    uploaded_pdfs = []
    new_collection_name = ""

    if selected_collection == "-- Create New --":
        new_collection_name = st.text_input("New Knowledge Base Name", placeholder="e.g. Chaos Engineering")
        youtube_urls_input = st.text_area(
            "YouTube URLs (one per line)",
            placeholder="https://www.youtube.com/watch?v=...\nhttps://youtu.be/..."
        )
        uploaded_pdfs = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
        process_clicked = st.button("🚀 Process & Create", use_container_width=True)
    else:
        process_clicked = st.button("📥 Load Knowledge Base", use_container_width=True)

    if st.session_state.metrics:
        st.success(st.session_state.metrics)

    st.markdown("---")
    
    if st.button("🧹 Clear Chat Memory", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    with st.expander("💾 Export Chat", expanded=False):
        if st.session_state.messages:
            chat_text = "# Nova AI - Chat Session\n\n"
            for msg in st.session_state.messages:
                role = "User" if msg["role"] == "user" else "Nova AI"
                chat_text += f"### {role}:\n{msg['content']}\n\n"
                
            st.download_button(
                label="📥 Download as Markdown",
                data=chat_text,
                file_name="nova_chat_history.md",
                mime="text/markdown",
                use_container_width=True
            )
        else:
            st.info("No chat history to export yet.")


# --- Processing Logic ---
def extract_pdf_documents(uploaded_files) -> list[Document]:
    pdf_docs = []
    for uploaded_file in uploaded_files:
        try:
            doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
            for i in range(len(doc)):
                page = doc[i]
                text = page.get_text()
                if text.strip():
                    pdf_docs.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": uploaded_file.name,
                                "page": i + 1,
                                "timestamp": f"Page {i + 1}"
                            }
                        )
                    )
        except Exception as e:
            st.error(f"Error reading {uploaded_file.name}: {e}")
    return pdf_docs


if process_clicked:
    if selected_collection != "-- Create New --":
        with st.spinner("Loading Knowledge Base..."):
            try:
                st.session_state.vector_store = load_vector_store(selected_collection)
                st.session_state.data_loaded = True
                st.session_state.metrics = f"Loaded existing collection: {selected_collection}"
                st.rerun()
            except Exception as e:
                st.error(f"Failed to load collection: {e}")
    else:
        if not youtube_urls_input.strip() and not uploaded_pdfs and not new_collection_name.strip():
            st.warning("Please provide a name and at least one URL or PDF.")
        elif not new_collection_name.strip():
            st.warning("Please provide a name for the new Knowledge Base.")
        else:
            with st.spinner("Processing Documents & Videos..."):
                start_time = time.time()
                docs = []

                if youtube_urls_input.strip():
                    urls = [u.strip() for u in youtube_urls_input.split("\n") if u.strip()]
                    docs.extend(parse_multiple_youtube_urls(urls))

                if uploaded_pdfs:
                    docs.extend(extract_pdf_documents(uploaded_pdfs))

                if not docs:
                    st.error("No content could be extracted.")
                else:
                    try:
                        st.session_state.vector_store = build_vector_store(docs, collection_name=new_collection_name)
                        st.session_state.video_summary = generate_summary(st.session_state.vector_store)

                        elapsed = time.time() - start_time
                        st.session_state.data_loaded = True
                        st.session_state.metrics = f"✅ Created '{new_collection_name}' with {len(docs)} chunks in {elapsed:.1f}s"
                        st.rerun()
                    except Exception as exc:
                        st.session_state.data_loaded = False
                        st.session_state.vector_store = None
                        st.error(f"Failed to build vector store: {exc}")


# --- Display Auto-Summary ---
if st.session_state.data_loaded and st.session_state.video_summary:
    with st.expander("✨ Agent Context Summary", expanded=True):
        st.markdown(st.session_state.video_summary)


# --- Display Chat History ---
for msg in st.session_state.messages:
    # Use custom avatars based on role
    avatar = "👤" if msg["role"] == "user" else "🧠"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])


# --- Chat Interface ---
question = st.chat_input("Ask Nova AI anything about the provided context...")

# Process Question
if question:
    if not st.session_state.data_loaded or st.session_state.vector_store is None:
        st.warning("Please process data sources from the sidebar first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user", avatar="👤"):
            st.markdown(question)

        with st.chat_message("assistant", avatar="🧠"):
            try:
                result = ask_chain_stream(
                    question=question, 
                    vectorstore=st.session_state.vector_store,
                    chat_history=st.session_state.messages
                )
                
                stream_generator = result.get("stream")
                timestamps = result.get("timestamps", [])

                full_answer = st.write_stream(stream_generator)

                if not full_answer:
                    full_answer = "I couldn't find a relevant answer in the context."
                    st.markdown(full_answer)
                
                # Check if the model failed to find the answer to prevent fake timestamps
                full_answer_lower = full_answer.lower()
                failed_phrases = ["cannot find", "not explicitly", "لا أستطيع", "لا يوجد", "لم أجد", "i cannot answer", "not mentioned"]
                failed = any(phrase in full_answer_lower for phrase in failed_phrases)

                if timestamps and not failed:
                    source_links = "\n\n---\n**📚 References:** " + ", ".join(timestamps[:15])
                    st.markdown(source_links)
                    full_answer += source_links
                    
                st.session_state.messages.append({"role": "assistant", "content": full_answer})
            except Exception as exc:
                error_msg = f"Error while answering: {exc}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})