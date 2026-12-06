"""Run once after adding documents:  python ingest.py"""
import json, os, re
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from app import config

CHUNK_WORDS, OVERLAP = 110, 30


def read_pages(path):
    if path.lower().endswith(".pdf"):
        for i, page in enumerate(PdfReader(path).pages, start=1):
            yield i, (page.extract_text() or "")
    else:  # .txt
        yield 1, open(path, encoding="utf-8").read()


def chunk(text):
    words = re.sub(r"\s+", " ", text).split()
    step = CHUNK_WORDS - OVERLAP
    for i in range(0, max(len(words), 1), step):
        piece = words[i:i + CHUNK_WORDS]
        if len(piece) >= 15:
            yield " ".join(piece)


def main():
    chunks = []
    for name in sorted(os.listdir(config.DOCS_DIR)):
        if not name.lower().endswith((".pdf", ".txt")):
            continue
        for page, text in read_pages(os.path.join(config.DOCS_DIR, name)):
            for c in chunk(text):
                chunks.append({"id": len(chunks), "doc": name, "page": page, "text": c})

    if not chunks:
        raise SystemExit("No text found. Scanned PDFs need OCR first.")

    model = SentenceTransformer(config.EMBED_MODEL)
    emb = model.encode([f"passage: {c['text']}" for c in chunks],
                       normalize_embeddings=True, show_progress_bar=True)

    os.makedirs(config.INDEX_DIR, exist_ok=True)
    np.save(f"{config.INDEX_DIR}/emb.npy", emb)
    json.dump(chunks, open(f"{config.INDEX_DIR}/chunks.json", "w", encoding="utf-8"),
              ensure_ascii=False)
    print(f"Indexed {len(chunks)} chunks")


if __name__ == "__main__":
    main()