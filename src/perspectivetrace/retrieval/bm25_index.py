"""BM25 per partition (and one pooled index), built with bm25s (Aaditya)."""
from __future__ import annotations

import json
import os

import bm25s
import numpy as np
import Stemmer

from perspectivetrace.schemas import Passage

_stemmer = Stemmer.Stemmer("english")


def _tok(texts: list[str]):
    return bm25s.tokenize(texts, stopwords="en", stemmer=_stemmer, show_progress=False)


class BM25Index:
    def __init__(self, k1: float = 0.9, b: float = 0.4):
        self.k1, self.b = k1, b
        self.model: bm25s.BM25 | None = None
        self.ids: list[str] = []

    def build(self, passages: list[Passage]) -> "BM25Index":
        self.ids = [p.passage_id for p in passages]
        self.model = bm25s.BM25(k1=self.k1, b=self.b)
        self.model.index(_tok([p.text for p in passages]), show_progress=False)
        return self

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        assert self.model is not None
        k = min(k, len(self.ids))
        docs, scores = self.model.retrieve(_tok([query]), k=k, show_progress=False)
        return [(self.ids[int(i)], float(s)) for i, s in zip(docs[0], scores[0]) if np.isfinite(s)]

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        assert self.model is not None
        self.model.save(path)
        with open(os.path.join(path, "ids.json"), "w") as f:
            json.dump({"ids": self.ids, "k1": self.k1, "b": self.b}, f)

    @classmethod
    def load(cls, path: str) -> "BM25Index":
        with open(os.path.join(path, "ids.json")) as f:
            meta = json.load(f)
        idx = cls(meta["k1"], meta["b"])
        idx.ids = meta["ids"]
        idx.model = bm25s.BM25.load(path)
        return idx
