import json
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

embedder = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

CANDIDATES = 30  # fetched by fast vector search
K = 3            # kept after reranking

records = json.load(open("chunks.json", encoding="utf-8"))
texts = [r["text"] for r in records]
vectors = embedder.encode(texts, normalize_embeddings=True)

# (question, list of phrases; any one of them counts as a correct answer)
TESTS = [
    ("What is S3?", ["object storage service"]),
    ("What is a bucket?", ["container for objects"]),
    ("How long can a bucket name be?", ["63 (maximum)", "63 characters"]),
    ("Which characters are allowed in a bucket name?", ["lowercase letters, numbers, periods"]),
    ("Does a bucket name have to be unique?", ["unique within a partition"]),
    ("How do I stop paying after the tutorial?", ["prevent further charges"]),
    ("What is a partition in AWS?", ["grouping of Regions"]),
    ("Can a bucket name contain two periods in a row?", ["two adjacent periods"]),
    ("Does a bucket name have to start with a letter or number?", ["begin and end with a letter or number"]),
    ("What should I do with a bucket I no longer use, to save money?", ["empty the bucket", "emptying the bucket"]),
    ("How is an object identified within a bucket?", ["version ID"]),
    ("Who is allowed to attach a policy to a bucket?", ["bucket owner can associate"]),
    ("What format are bucket policies written in?", ["JSON-based"]),
    ("Is there a size limit on bucket policies?", ["20 KB"]),
    ("Why should I avoid periods in a bucket name?", ["buckets with periods in their names"]),
    ("Can static website hosting be used over a secure connection?", ["only over HTTP"]),
    ("Should I enable ACLs on my bucket?", ["keep ACLs disabled"]),
    ("Who owns objects that other accounts upload when Bucket owner preferred is set?", ["owns and has full control over new objects"]),
    ("What error does S3 return for a request sent to the wrong Region in newer Regions?", ["HTTP 400 Bad Request"]),
    ("How does S3 redirect a request that first lands in US East?", ["307 Temporary Redirect"]),
    ("What do I need to do before I can store anything in S3?", ["must create a bucket"]),
    ("Which AWS managed key can I pick for S3 encryption?", ["aws/s3"]),
    ("What happens to the files inside a bucket when I delete it?", ["permanently deleted"]),
    ("What does a path-style S3 URL look like?", ["s3.region-code.amazonaws.com/bucket-name/key-name"]),
]


def is_correct(indices, phrases):
    return any(p.lower() in texts[i].lower() for i in indices for p in phrases)


plain_hits = 0
rerank_hits = 0
for question, phrases in TESTS:
    qv = embedder.encode([question], normalize_embeddings=True)[0]
    candidates = list(np.argsort(vectors @ qv)[::-1][:CANDIDATES])
    plain_top = candidates[:K]

    scores = reranker.predict([(question, texts[i]) for i in candidates])
    reranked_top = [candidates[j] for j in np.argsort(scores)[::-1][:K]]

    plain = is_correct(plain_top, phrases)
    reranked = is_correct(reranked_top, phrases)
    plain_hits += plain
    rerank_hits += reranked
    pages = [records[i]["page"] for i in reranked_top]
    print(f"plain: {'PASS' if plain else 'FAIL'}   reranked: {'PASS' if reranked else 'FAIL'}   {question}   pages: {pages}")

print(f"\nTop-{K} without reranking: {plain_hits}/{len(TESTS)}")
print(f"Top-{K} with reranking:    {rerank_hits}/{len(TESTS)}")