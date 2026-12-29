import json
import sys
import unicodedata
from pypdf import PdfReader


def clean(text):
    """Normalize ligatures and strip symbols that render as boxes."""
    text = unicodedata.normalize("NFKC", text)
    return "".join(
        ch
        for ch in text
        if ch in "\n\t " or (unicodedata.category(ch)[0] != "C" and ch != "\ufffd")
    )


def chunk(text, size=150, overlap=30, min_words=40):
    words = clean(text).split()
    step = size - overlap
    pieces = []
    for i in range(0, len(words), step):
        piece = words[i:i + size]
        if len(piece) >= min_words:
            pieces.append(" ".join(piece))
    return pieces


def ingest(pdf_path, max_pages):
    reader = PdfReader(pdf_path)
    total = min(len(reader.pages), max_pages)
    records = []
    for page_num in range(1, total + 1):
        text = reader.pages[page_num - 1].extract_text() or ""
        for piece in chunk(text):
            records.append({"source": pdf_path, "page": page_num, "text": piece})
        if page_num % 25 == 0:
            print(f"{page_num}/{total} pages done")
    return records


if __name__ == "__main__":
    pdf_path = sys.argv[1]
    max_pages = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    records = ingest(pdf_path, max_pages)
    with open("chunks.json", "w", encoding="utf-8") as f:
        json.dump(records, f)
    print(f"Saved {len(records)} chunks from {pdf_path}")