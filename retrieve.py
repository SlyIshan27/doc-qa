import numpy as np
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("all-MiniLM-L6-v2")


def chunk(text, size=150, overlap=30, min_words=40):
    words = text.split()
    step = size - overlap
    pieces = []
    for i in range(0, len(words), step):
        piece = words[i:i + size]
        if len(piece) >= min_words:
            pieces.append(" ".join(piece))
    return pieces


text = open("handbook.txt", encoding="utf-8").read()
chunks = chunk(text)
vectors = embedder.encode(chunks, normalize_embeddings=True)
print(f"Loaded {len(chunks)} chunks")

while True:
    q = input("\nAsk a question (or type quit): ")
    if q.strip().lower() == "quit":
        break
    qv = embedder.encode([q], normalize_embeddings=True)[0]
    scores = vectors @ qv
    for i in np.argsort(scores)[::-1][:3]:
        print(f"\n--- score {scores[i]:.2f} ---")
        print(chunks[i][:400])