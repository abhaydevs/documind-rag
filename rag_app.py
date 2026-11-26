import os
import sqlite3
from datetime import datetime
import chromadb
from pypdf import PdfReader
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from google import genai

app = FastAPI(title="DocuMind RAG", description="Multi-Document RAG & Knowledge Assistant", version="1.0.0")
ai = genai.Client(api_key=os.environ.get("GEMINI_API_KEY", ""))

chroma_client = chromadb.PersistentClient(path="./chroma_store")
collection = chroma_client.get_or_create_collection(name="documents")

db = sqlite3.connect("documind_meta.db", check_same_thread=False)
db.execute("CREATE TABLE IF NOT EXISTS documents (id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT UNIQUE, chunk_count INTEGER, uploaded_at TEXT)")
db.execute("CREATE TABLE IF NOT EXISTS query_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, query TEXT, answer TEXT, sources TEXT, created_at TEXT)")
db.commit()


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    step = max(1, size - overlap)
    return [text[i:i + size].strip() for i in range(0, len(text), step) if text[i:i + size].strip()]


@app.get("/")
def health_check():
    return {"status": "ok", "service": "DocuMind RAG"}


@app.post("/ingest")
async def ingest_pdf(file: UploadFile = File(...)):
    reader = PdfReader(file.file)
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    chunks = chunk_text(full_text)
    for idx, chunk in enumerate(chunks):
        emb = ai.models.embed_content(model="text-embedding-004", contents=chunk).embeddings[0].values
        collection.upsert(ids=[f"{file.filename}_{idx}"], embeddings=[emb], documents=[chunk], metadatas=[{"source": file.filename, "chunk": idx}])
    db.execute("INSERT OR REPLACE INTO documents (filename, chunk_count, uploaded_at) VALUES (?, ?, ?)", (file.filename, len(chunks), datetime.utcnow().isoformat()))
    db.commit()
    return {"filename": file.filename, "chunks_indexed": len(chunks)}


class Question(BaseModel):
    query: str
    top_k: int = 3


@app.post("/ask")
def ask_docs(q: Question):
    cached = db.execute("SELECT answer, sources FROM query_logs WHERE query = ?", (q.query.strip(),)).fetchone()
    if cached:
        return {"answer": cached[0], "sources": cached[1].split(","), "cached": True}

    q_emb = ai.models.embed_content(model="text-embedding-004", contents=q.query).embeddings[0].values
    results = collection.query(query_embeddings=[q_emb], n_results=q.top_k)
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    if not docs:
        return {"answer": "No documents indexed yet. Upload a PDF via /ingest first.", "sources": [], "cached": False}

    context = "\n---\n".join(docs)
    sources = sorted(list({m["source"] for m in metas}))
    prompt = f"Answer strictly using ONLY the context below. If not present, say 'Not found in uploaded documents.'\n\nContext:\n{context}\n\nQuestion: {q.query}"
    answer_text = ai.models.generate_content(model="gemini-2.5-flash", contents=prompt).text

    db.execute("INSERT INTO query_logs (query, answer, sources, created_at) VALUES (?, ?, ?, ?)", (q.query.strip(), answer_text, ",".join(sources), datetime.utcnow().isoformat()))
    db.commit()
    return {"answer": answer_text, "sources": sources, "cached": False}
