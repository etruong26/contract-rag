"""BM25 keyword search, written from scratch so every part of the formula is visible.

For each query term t and document D:

    score += IDF(t) * f(t,D) * (k1 + 1) / ( f(t,D) + k1 * (1 - b + b * |D| / avgdl) )

  f(t,D)  how often t appears in D            (term frequency)
  IDF(t)  how rare t is across all documents   (rare words count more)
  k1      term-frequency saturation: the 20th "pizza" adds far less than the 2nd
  b       length normalization: 0 = ignore length, 1 = fully penalize long documents
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

STOPWORDS = set("a an and are as at be by for from has have in is it its of on or that the this to was were will with shall".split())


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(d) for d in docs]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avgdl = sum(self.doc_len) / max(len(docs), 1)
        # Inverted index: term -> {doc_index: count}. Start from a word, find its documents.
        self.index: dict[str, dict[int, int]] = defaultdict(dict)
        for i, toks in enumerate(self.doc_tokens):
            for term, count in Counter(toks).items():
                self.index[term][i] = count
        n = len(docs)
        # The "+1 inside the log" version of IDF (used by Lucene) never goes negative.
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.index.items()}

    def scores(self, query: str) -> dict[int, float]:
        out: dict[int, float] = defaultdict(float)
        for term in tokenize(query):
            postings = self.index.get(term)
            if not postings:
                continue
            idf = self.idf[term]
            for i, tf in postings.items():
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                out[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return out

    def search(self, query: str, top_k: int = 10, allowed: set[int] | None = None) -> list[tuple[int, float]]:
        ranked = sorted(self.scores(query).items(), key=lambda x: -x[1])
        if allowed is not None:
            ranked = [r for r in ranked if r[0] in allowed]
        return ranked[:top_k]