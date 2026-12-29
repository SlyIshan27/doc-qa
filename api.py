import json
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, CrossEncoder

from ingest import chunk

CANDIDATES = 20  # a middle ground between speed and recall
K = 3
DUPLICATE_THRESHOLD = 0.92  # chunks more similar than this count as the same content
MAX_PAGES = 150  # per uploaded PDF

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "https://d155zm4wh8c78t.cloudfront.net",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

embedder = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

records = json.load(open("chunks.json", encoding="utf-8"))
texts = [r["text"] for r in records]
vectors = embedder.encode(texts, normalize_embeddings=True)


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    global records, texts, vectors
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file")

    reader = PdfReader(file.file)
    new_records = []
    for page_num, page in enumerate(reader.pages[:MAX_PAGES], start=1):
        for piece in chunk(page.extract_text() or ""):
            new_records.append({"source": file.filename, "page": page_num, "text": piece})
    if not new_records:
        raise HTTPException(status_code=400, detail="No readable text found in this PDF")

    new_vectors = embedder.encode([r["text"] for r in new_records], normalize_embeddings=True)
    records = records + new_records
    texts = [r["text"] for r in records]
    vectors = np.vstack([vectors, new_vectors])
    with open("chunks.json", "w", encoding="utf-8") as f:
        json.dump(records, f)

    return {
        "filename": file.filename,
        "chunks_added": len(new_records),
        "total_chunks": len(records),
    }


@app.get("/search")
def search(q: str):
    qv = embedder.encode([q], normalize_embeddings=True)[0]
    candidates = list(np.argsort(vectors @ qv)[::-1][:CANDIDATES])
    scores = reranker.predict([(q, texts[i]) for i in candidates])
    ranked = [candidates[j] for j in np.argsort(scores)[::-1]]

    best = []
    for i in ranked:
        if any(float(vectors[i] @ vectors[j]) > DUPLICATE_THRESHOLD for j in best):
            continue
        best.append(i)
        if len(best) == K:
            break

    return {
        "question": q,
        "results": [
            {"source": records[i]["source"], "page": records[i]["page"], "text": texts[i]}
            for i in best
        ],
    }