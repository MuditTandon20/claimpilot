"""Hybrid retrieval: BM25 (lexical) + dense vectors (semantic), fused with RRF.

WHY hybrid (see docs/04-DECISIONS ADR-003):
* Dense embeddings understand paraphrase ("back MRI" ~ "lumbar spine MRI") but are
  weak on exact identifiers — a CPT code "72148" is just noise to most embedders.
* BM25 nails exact tokens (codes, clause ids, drug names) but misses synonyms.
* Healthcare/insurance text is FULL of identifiers, so you need both.

Reciprocal Rank Fusion (Cormack et al., 2009):  score(d) = Σ_r 1 / (k + rank_r(d))
Uses only ranks, so we never have to normalise BM25 scores (unbounded) against
cosine similarities ([-1, 1]) — that normalisation is a classic source of bugs.

The embedder here is a deterministic *feature-hashing* embedder so the project
runs offline, free and reproducibly in CI. Swap in a real model (e.g. a
sentence-transformer or a hosted embedding API) behind the same `Embedder`
protocol — the rest of the pipeline doesn't change.
"""

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from importlib import resources
from typing import Protocol

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_STOP = {"the", "a", "an", "of", "and", "or", "to", "is", "are", "for", "in", "on", "with", "at", "be", "by", "as"}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass
class Chunk:
    id: str             # clause id, e.g. "G-4"
    doc: str            # source document, e.g. "gold_plan"
    title: str
    text: str
    tokens: list[str] = field(default_factory=list)


def chunk_markdown(doc_name: str, markdown: str) -> list[Chunk]:
    """Structure-aware chunking: one chunk per '## ' section.

    Policy documents have natural, citable units (clauses). Splitting on them beats
    fixed-size windows: a chunk never mixes two clauses, and the citation is exact.
    """
    chunks = []
    for block in re.split(r"^## ", markdown, flags=re.MULTILINE)[1:]:
        heading, _, body = block.partition("\n")
        clause_id = heading.split()[0]
        text = f"{heading}\n{body.strip()}"
        chunks.append(Chunk(clause_id, doc_name, heading.strip(), text, tokenize(text)))
    return chunks


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Unigrams + bigrams hashed into a fixed-size, L2-normalised vector."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
        return h % self.dim, (1.0 if (h >> 63) & 1 else -1.0)  # signed hashing reduces collision bias

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            toks = tokenize(text)
            for feat in toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]:
                j, sign = self._bucket(feat)
                out[i, j] += sign
            norm = np.linalg.norm(out[i])
            if norm:
                out[i] /= norm
        return out


class BM25:
    """Okapi BM25 (k1=1.5, b=0.75) — still the strongest zero-shot lexical baseline."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.avgdl = sum(map(len, docs)) / max(len(docs), 1)
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in docs]

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, d in zip(self.tf, self.docs, strict=True):
            s = 0.0
            for t in query:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avgdl))
            out.append(s)
        return out


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return fused


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None
    dense_rank: int | None


class HybridIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None):
        self.chunks = chunks
        self.embedder = embedder or HashingEmbedder()
        self.bm25 = BM25([c.tokens for c in chunks])
        self.vectors = self.embedder.embed([c.text for c in chunks])

    @classmethod
    def from_package_data(cls) -> "HybridIndex":
        chunks: list[Chunk] = []
        pkg = resources.files("claimpilot") / "data" / "policies"
        for f in sorted(pkg.iterdir(), key=lambda p: p.name):
            if f.name.endswith(".md"):
                chunks += chunk_markdown(f.name.removesuffix(".md"), f.read_text(encoding="utf-8"))
        return cls(chunks)

    def search(self, query: str, k: int = 3, docs: set[str] | None = None, candidates: int = 10) -> list[Hit]:
        """Metadata filter FIRST (only this member's plan + SIU docs), then rank.

        Filtering by plan is a correctness guardrail: citing a GOLD clause for a
        SILVER member is a compliance bug, not a relevance nuance.
        """
        allowed = [i for i, c in enumerate(self.chunks) if docs is None or c.doc in docs]
        if not allowed:
            return []
        q_tokens = tokenize(query)
        bm = self.bm25.scores(q_tokens)
        bm_rank = sorted((i for i in allowed if bm[i] > 0), key=lambda i: -bm[i])[:candidates]
        qv = self.embedder.embed([query])[0]
        dense = self.vectors @ qv  # cosine (vectors are L2-normalised)
        dense_rank = sorted(allowed, key=lambda i: -dense[i])[:candidates]
        fused = rrf([bm_rank, dense_rank])
        top = sorted(fused, key=lambda i: -fused[i])[:k]
        return [
            Hit(self.chunks[i], fused[i],
                bm_rank.index(i) if i in bm_rank else None,
                dense_rank.index(i) if i in dense_rank else None)
            for i in top
        ]
