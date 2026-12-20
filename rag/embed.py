"""Turn text into dense vectors.

We use BAAI/bge-small-en-v1.5: 384 dimensions, runs locally, free.
Two details matter:
  * Documents and queries must use the SAME model, or the vectors live in different spaces.
  * bge models expect a short instruction in front of search queries (not documents).
Vectors are normalized to length 1, so cosine similarity equals the dot product.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache

import numpy as np

DIM = 384


@lru_cache(maxsize=2)
def _model(name: str):
    from sentence_transformers import SentenceTransformer  # imported lazily: it loads PyTorch
    return SentenceTransformer(name)


def _hash_vector(text: str) -> np.ndarray:
    """Fake embedding for tests and CI: deterministic, meaningless. Never use for real results."""
    seed = int(hashlib.md5(text.encode()).hexdigest()[:8], 16)
    v = np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)
    return v / np.linalg.norm(v)


class Embedder:
    def __init__(self, cfg: dict):
        e = cfg["embedding"]
        self.backend, self.model_name, self.query_prefix = e["backend"], e["model"], e["query_prefix"]

    def embed_documents(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if self.backend == "hash":
            return np.stack([_hash_vector(t) for t in texts])
        return _model(self.model_name).encode(
            texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=len(texts) > 200
        ).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        if self.backend == "hash":
            return _hash_vector(text)
        return _model(self.model_name).encode(self.query_prefix + text, normalize_embeddings=True).astype(np.float32)
    