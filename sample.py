import json
import random

records = json.load(open("chunks.json", encoding="utf-8"))
pool = [r for r in records if 40 <= r["page"] <= 150]

random.seed(7)
for r in random.sample(pool, 8):
    print(f"--- page {r['page']} ---")
    print(r["text"][:600])
    print()