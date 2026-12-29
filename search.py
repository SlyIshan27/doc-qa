import json
import numpy as np
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("all-MiniLM-L6-v2")

records = json.load(open("chunks.json", encoding="utf-8"))
vectors = embedder.encode([r["text"] for r in records], normalize_embeddings=True)
print(f"Loaded {len(records)} chunks")

K = 5
while True:
    q = input("\nAsk a question (or type quit): ")
    if q.strip().lower() == "quit":
        break
    qv = embedder.encode([q], normalize_embeddings=True)[0]
    scores = vectors @ qv
    for rank, i in enumerate(np.argsort(scores)[::-1][:K], start=1):
        r = records[i]
        print(f"\n[{rank}] {r['source']}, page {r['page']} (score {scores[i]:.2f})")
        print(r["text"][:300])