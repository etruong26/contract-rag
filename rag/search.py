"""Search the chunks five ways, optionally rerank, and return Hits.

  keyword      Postgres full-text ranking (BM25-like, but no IDF and no k1/b)
  semantic     cosine distance between embeddings, via the HNSW index
  hybrid       both of the above fused with RRF, inside one SQL function
  bm25         our from-scratch BM25 (rag/bm25.py), run in Python
  hybrid_bm25  true BM25 + semantic, fused with RRF in Python (rrf() below)

All five can be narrowed to one contract with contract_id=...
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from rag.bm25 import BM25
from rag.config import chunk_tag
from rag.db import connect
from rag.embed import DIM, Embedder
from rag.tracing import record_documents, span


@dataclass
class Hit:
    chunk_id: int
    contract_id: str
    section: str | None
    content: str
    char_start: int
    char_end: int
    score: float
    keyword_rank: int | None = None
    semantic_rank: int | None = None


def rrf(ranked_lists: list[list[int]], weights: list[float], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion: each item earns weight / (k + rank) from every list it is in.

    Course example with k = 0 and equal weights: an item ranked 2nd in one list and 10th in
    the other scores 1/2 + 1/10 = 0.6.
    """
    scores: dict[int, float] = {}
    for items, w in zip(ranked_lists, weights):
        for rank, item in enumerate(items, start=1):
            scores[item] = scores.get(item, 0.0) + w / (k + rank)
    return scores


class Searcher:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.r = cfg["retrieval"]
        self.tag = chunk_tag(cfg)
        self.embedder = Embedder(cfg)
        self.conn = connect()
        # ef_search: how widely HNSW explores. Higher = better recall, slower.
        self.conn.execute(f"set hnsw.ef_search = {int(self.r['hnsw_ef_search'])}")
        # When a WHERE filter (e.g. one contract) removes most HNSW candidates, keep searching
        # until enough rows pass the filter. Needs pgvector 0.8+.
        try:
            self.conn.execute("set hnsw.iterative_scan = relaxed_order")
        except Exception:
            pass
        self._reranker = None

    # ---------- SQL-based modes: keyword, semantic, hybrid ----------
    def _sql(self, query: str, kw_w: float, sem_w: float, n: int, contract_id: str | None) -> list[Hit]:
        # Keyword-only searches skip the embedding model; the vector is ignored when sem_w = 0.
        qvec = self.embedder.embed_query(query) if sem_w > 0 else np.zeros(DIM, dtype=np.float32)
        rows = self.conn.execute(
            "select * from hybrid_search(%s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (query, qvec, n, max(n, self.r["candidate_count"]), kw_w, sem_w,
             self.r["rrf_k"], self.tag, contract_id),
        ).fetchall()
        return [Hit(r[0], r[1], r[2], r[3], r[4], r[5], r[8], r[6], r[7]) for r in rows]

    # ---------- Python-based modes: bm25, hybrid_bm25 ----------
    def _bm25_index(self):
        return _bm25_for_tag(self.tag, self.r["bm25_k1"], self.r["bm25_b"])

    def _bm25(self, query: str, n: int, contract_id: str | None) -> list[Hit]:
        index, rows = self._bm25_index()
        allowed = {i for i, row in enumerate(rows) if row[1] == contract_id} if contract_id else None
        return [_row_to_hit(rows[i], s, keyword_rank=rank)
                for rank, (i, s) in enumerate(index.search(query, n, allowed), start=1)]

    def _hybrid_bm25(self, query: str, n: int, contract_id: str | None) -> list[Hit]:
        cand = self.r["candidate_count"]
        kw = self._bm25(query, cand, contract_id)
        sem = self._sql(query, 0.0, 1.0, cand, contract_id)
        fused = rrf([[h.chunk_id for h in kw], [h.chunk_id for h in sem]],
                    [self.r["keyword_weight"], self.r["semantic_weight"]], self.r["rrf_k"])
        by_id = {h.chunk_id: h for h in kw + sem}
        kw_rank = {h.chunk_id: i for i, h in enumerate(kw, 1)}
        sem_rank = {h.chunk_id: i for i, h in enumerate(sem, 1)}
        out = []
        for cid, score in sorted(fused.items(), key=lambda x: -x[1])[:n]:
            h = by_id[cid]
            out.append(Hit(h.chunk_id, h.contract_id, h.section, h.content, h.char_start, h.char_end,
                           score, kw_rank.get(cid), sem_rank.get(cid)))
        return out

    # ---------- Reranking ----------
    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        """Score each (query, chunk) pair together with a cross-encoder, keep the best top_k."""
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(self.cfg["rerank"]["model"], max_length=512)
        with span("rerank", kind="RERANKER", input_value=query, candidates=len(hits)) as s:
            scores = self._reranker.predict([(query, h.content) for h in hits])
            for h, sc in zip(hits, scores):
                h.score = float(sc)
            ranked = sorted(hits, key=lambda h: -h.score)[:top_k]
            record_documents(s, ranked)
        return ranked

    # ---------- The one function everything else calls ----------
    def search(self, query: str, top_k: int | None = None, contract_id: str | None = None,
               mode: str | None = None) -> list[Hit]:
        mode = mode or self.r["mode"]
        top_k = top_k or self.r["top_k"]
        rerank = self.cfg["rerank"]["enabled"]
        n = self.cfg["rerank"]["candidates"] if rerank else top_k
        with span("search", kind="RETRIEVER", input_value=query, mode=mode, chunk_tag=self.tag,
                  contract_id=contract_id or "") as s:
            if mode == "keyword":
                hits = self._sql(query, 1.0, 0.0, n, contract_id)
            elif mode == "semantic":
                hits = self._sql(query, 0.0, 1.0, n, contract_id)
            elif mode == "hybrid":
                hits = self._sql(query, self.r["keyword_weight"], self.r["semantic_weight"], n, contract_id)
            elif mode == "bm25":
                hits = self._bm25(query, n, contract_id)
            elif mode == "hybrid_bm25":
                hits = self._hybrid_bm25(query, n, contract_id)
            else:
                raise ValueError(f"unknown mode {mode}")
            record_documents(s, hits)
        if rerank and hits:
            hits = self.rerank(query, hits, top_k)
        return hits[:top_k]


def _row_to_hit(row, score, keyword_rank=None) -> Hit:
    return Hit(row[0], row[1], row[2], row[3], row[4], row[5], score, keyword_rank, None)


@lru_cache(maxsize=4)
def _bm25_for_tag(tag: str, k1: float, b: float):
    """Build the in-memory BM25 index once per chunk set (takes a few seconds)."""
    with connect() as conn:
        rows = conn.execute(
            "select id, contract_id, section, content, char_start, char_end from chunks "
            "where config_tag = %s order by id", (tag,)).fetchall()
    return BM25([r[3] for r in rows], k1=k1, b=b), rows
