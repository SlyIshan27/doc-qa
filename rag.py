import numpy as np
from sentence_transformers import SentenceTransformer
import anthropic

embedder = SentenceTransformer("all-MiniLM-L6-v2")
client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from your environment


def chunk(text, size=300, overlap=60):
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step)]


docs = {"handbook.txt": open("handbook.txt", encoding="utf-8").read()}
chunks, sources = [], []
for name, text in docs.items():
    for c in chunk(text):
        chunks.append(c)
        sources.append(name)

vectors = embedder.encode(chunks, normalize_embeddings=True)


def retrieve(question, k=4):
    q = embedder.encode([question], normalize_embeddings=True)[0]
    scores = vectors @ q
    top = np.argsort(scores)[::-1][:k]
    return [(chunks[i], sources[i], float(scores[i])) for i in top]


def answer(question):
    hits = retrieve(question)
    context = "\n\n".join(
        f"[{n + 1}] ({src}) {txt}" for n, (txt, src, _) in enumerate(hits)
    )
    msg = client.messages.create(
        model="claude-sonnet-5-5",
        max_tokens=500,
        temperature=0,
        system=(
            "Answer using only the numbered context. Cite sources like [1]. "
            "If the answer is not in the context, say you don't know."
        ),
        messages=[{
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}",
        }],
    )
    return msg.content[0].text


while True:
    q = input("\nAsk a question (or type quit): ")
    if q.strip().lower() == "quit":
        break
    print(answer(q))