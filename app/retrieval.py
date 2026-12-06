import json, re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from . import config

_model = SentenceTransformer(config.EMBED_MODEL)
_chunks = json.load(open(f"{config.INDEX_DIR}/chunks.json", encoding="utf-8"))
_emb = np.load(f"{config.INDEX_DIR}/emb.npy")


def _tok(s):
    return re.findall(r"\w+", s.lower())


_bm25 = BM25Okapi([_tok(c["text"]) for c in _chunks])


def search(query, k=config.TOP_K):
    """Hybrid search: dense similarity + BM25 (helps with dates, form names, codes)."""
    q = _model.encode([f"query: {query}"], normalize_embeddings=True)[0]
    dense = _emb @ q
    bm = np.array(_bm25.get_scores(_tok(query)))
    bm = bm / bm.max() if bm.max() > 0 else bm
    fused = dense + 0.3 * bm
    out = []
    for i in np.argsort(-fused)[:k]:
        c = dict(_chunks[i])
        c["dense"] = float(dense[i])
        c["fused"] = float(fused[i])
        out.append(c)
    return out