import os
from src.config import settings
from src.rag_pipeline import load_vector_store, get_hybrid_retriever, rerank_documents

vectorstore = load_vector_store('probes')
retriever = get_hybrid_retriever(vectorstore)
query = 'what types of probes'
initial = retriever.invoke(query)
final = rerank_documents(query, initial)
for i, d in enumerate(final):
    ts = d.metadata.get("timestamp")
    print(f'--- CHUNK {i+1} [{ts}] ---')
    print(d.page_content)
    print()
