"""Retrieval over the SRD passages.

- sparse: BM25 (src/bm25.py, written from scratch)
- dense: bge-small-en-v1.5 embeddings, cosine similarity
- hybrid: Reciprocal Rank Fusion of the two lists (written from scratch)
- level 3 only: cross-encoder reranking of the fused candidates
"""
import json

import numpy as np

from . import config
from .bm25 import BM25

_RETRIEVER = None


def load_chunks():
    with open(config.CHUNKS, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def rrf(rankings, k=config.RRF_K):
    """Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (k + rank(d)), rank from 1."""
    fused = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return [d for d, _ in sorted(fused.items(), key=lambda x: -x[1])]


class Retriever:
    def __init__(self):
        from sentence_transformers import SentenceTransformer

        self.chunks = load_chunks()
        self.texts = [f"{c['section']}\n{c['text']}" for c in self.chunks]
        self.bm25 = BM25(self.texts)
        self.embedder = SentenceTransformer(config.EMBED_MODEL)
        cache = config.INDEX_DIR / "embeddings.npy"
        if cache.exists() and np.load(cache).shape[0] == len(self.chunks):
            self.emb = np.load(cache)
        else:
            self.emb = self.embedder.encode(self.texts, batch_size=64, normalize_embeddings=True,
                                            show_progress_bar=True)
            config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
            np.save(cache, self.emb)
        self._reranker = None

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(config.RERANK_MODEL)
        return self._reranker

    # -- the individual rankers --------------------------------------------
    def sparse(self, query, n):
        return [i for i, _ in self.bm25.search(query, n)]

    def dense(self, query, n):
        # bge recommends this instruction prefix for short retrieval queries
        q = self.embedder.encode(["Represent this sentence for searching relevant passages: " + query],
                                 normalize_embeddings=True)[0]
        sims = self.emb @ q
        return list(np.argsort(-sims)[:n])

    # -- what the levels call ---------------------------------------------
    def search(self, query, k=config.TOP_K, mode="hybrid", rerank=False):
        n = config.CANDIDATES
        if mode == "bm25":
            ids = self.sparse(query, n)
        elif mode == "dense":
            ids = self.dense(query, n)
        else:
            ids = rrf([self.sparse(query, n), self.dense(query, n)])[:n]
        ids = [int(i) for i in ids]
        if rerank:
            scores = self.reranker.predict([(query, self.texts[i]) for i in ids])
            ids = [ids[j] for j in np.argsort(-np.asarray(scores))]
        return [self.chunks[i] for i in ids[:k]]


def get_retriever():
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = Retriever()
    return _RETRIEVER
