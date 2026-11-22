"""Dependency-free stand-in encoder for tests and offline smoke runs (NOT for results).

Hashed bag of stemmed-ish words projected to 256 dims and L2-normalised. It lets the FAISS
code path run without downloading BGE-large. Never report numbers produced with it.
"""
from __future__ import annotations

import re
import zlib

import numpy as np

_W = re.compile(r"[a-z]{3,}")


class HashEncoder:
    dim = 256

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype="float32")
        for w in _W.findall(text.lower()):
            h = zlib.crc32(w[:6].encode())
            v[h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        n = np.linalg.norm(v)
        if n == 0:
            v[0] = 1.0
            return v
        return v / n

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]).astype("float32")

    encode_queries = encode_passages
