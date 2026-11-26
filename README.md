# DocuMind — Multi-Document RAG & Knowledge Assistant

End-to-end Retrieval-Augmented Generation (RAG) assistant using FastAPI, ChromaDB, SQLite query caching, and Gemini Embeddings.

## Run Locally
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your_key"
uvicorn rag_app:app --reload
```
