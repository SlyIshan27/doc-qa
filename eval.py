import json
import numpy as np
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("all-MiniLM-L6-v2")
K = 10

records = json.load(open("chunks.json", encoding="utf-8"))
texts = [r["text"] for r in records]
vectors = embedder.encode(texts, normalize_embeddings=True)

# (question, a phrase that must appear in a correct chunk)
TESTS = [
    ("What is S3?", "object storage service"),
    ("What is a bucket?", "container for objects"),
    ("How long can a bucket name be?", "63 (maximum)"),
    ("Which characters are allowed in a bucket name?", "lowercase letters, numbers, periods"),
    ("Does a bucket name have to be unique?", "unique within a partition"),
    ("How do I stop paying after the tutorial?", "prevent further charges"),
]

hits = 0
for question, phrase in TESTS:
    qv = embedder.encode([question], normalize_embeddings=True)[0]
    top = list(np.argsort(vectors @ qv)[::-1][:K])
    matches = [i for i in top if phrase.lower() in texts[i].lower()]
    if matches:
        hits += 1
        rank = top.index(matches[0]) + 1
        print(f"PASS  {question}  (rank {rank}, page {records[matches[0]]['page']})")
    else:
        print(f"FAIL  {question}")
        anywhere = [i for i, t in enumerate(texts) if phrase.lower() in t.lower()]
        print(f"    phrase appears in chunks: {anywhere or 'NONE (split or missing)'}")

print(f"\nHit rate @ top-{K}: {hits}/{len(TESTS)}")