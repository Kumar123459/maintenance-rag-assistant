# Maintenance RAG Assistant

A Streamlit app for asking questions about the maintenance documents in `documents/`.
It uses ChromaDB for local vector storage and Groq for answer generation.

## Run locally

1. Create and activate a Python virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and set `GROQ_API_KEY`.
4. Run `streamlit run main.py`.
5. In the app, select **Build Knowledge Base** before asking a question.

The local Chroma database is written to `vector_db/` and is not committed.
