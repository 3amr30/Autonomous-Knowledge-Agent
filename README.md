# Autonomous-Knowledge-Agent (Intelligent YouTube Knowledge Agent)

A modular Streamlit app that applies a goal-based agent pattern with RAG:

1. Extract transcript from YouTube.
2. Chunk transcript text.
3. Store chunks in ChromaDB with embeddings.
4. Retrieve relevant chunks and answer user questions.

## Project Structure

```text
.
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── chroma_db/                # created automatically at runtime
└── src/
    ├── __init__.py
    ├── config.py
    ├── youtube_utils.py
    └── rag_pipeline.py
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Update `.env` values based on provider:
- `LLM_PROVIDER=openai` with `OPENAI_API_KEY=...`
- or `LLM_PROVIDER=ollama` with local Ollama running.

## Run

```bash
streamlit run app.py
```

## PEAS in This Project

- **Performance measure:** Accurate, grounded answers from transcript.
- **Environment:** YouTube video transcript content + user queries.
- **Actuators:** Streamlit chat responses.
- **Sensors:** YouTube transcript extraction API and user text input.
