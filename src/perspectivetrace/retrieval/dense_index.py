"""Dense retrieval (Aaditya): BGE-large embeddings + one exact FAISS inner-product index per partition.

Embeddings are computed once (overnight job) and saved as .npy; indexes are rebuilt from them
in seconds. Vectors are L2-normalised, so inner product == cosine similarity.
"""
from __future__ import annotations

import json
import os
from typing import Protocol

import faiss
import numpy as np


class Encoder(Protocol):
    def encode_passages(self, texts: list[str]) -> np.ndarray: ...
    def encode_queries(self, texts: list[str]) -> np.ndarray: ...


class BGEEncoder:
    """BAAI/bge-large-en-v1.5 via sentence-transformers. Queries get the documented instruction."""

    def __init__(self, model_name: str, query_instruction: str, batch_size: int = 32, device: str | None = None,
                 revision: str | None = None):
        from sentence_transformers import SentenceTransformer  # imported lazily: heavy

        # revision pins the exact Hugging Face commit recorded by the hardware pilot (config.pilot_measured)
        self.model = SentenceTransformer(model_name, device=device, revision=revision)
        self.revision = revision
        self.instruction = query_instruction
        self.batch_size = batch_size
        self.model_name = model_name

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 show_progress_bar=True, convert_to_numpy=True).astype("float32")

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self.model.encode([self.instruction + t for t in texts], batch_size=self.batch_size,
                                 normalize_embeddings=True, convert_to_numpy=True).astype("float32")


class DenseIndex:
    def __init__(self) -> None:
        self.index: faiss.Index | None = None
        self.ids: list[str] = []

    def build(self, ids: list[str], vectors: np.ndarray) -> "DenseIndex":
        vectors = np.ascontiguousarray(vectors, dtype="float32")
        if len(ids) != vectors.shape[0]:
            raise ValueError("ids and vectors differ in length")
        norms = np.linalg.norm(vectors, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-3):
            raise ValueError("vectors must be L2-normalised for cosine search")
        self.ids = list(ids)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        return self

    def search(self, qvec: np.ndarray, k: int) -> list[tuple[str, float]]:
        assert self.index is not None
        k = min(k, len(self.ids))
        scores, idx = self.index.search(np.ascontiguousarray(qvec.reshape(1, -1), dtype="float32"), k)
        return [(self.ids[int(i)], float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        faiss.write_index(self.index, os.path.join(path, "faiss.index"))
        with open(os.path.join(path, "ids.json"), "w") as f:
            json.dump(self.ids, f)

    @classmethod
    def load(cls, path: str) -> "DenseIndex":
        d = cls()
        d.index = faiss.read_index(os.path.join(path, "faiss.index"))
        with open(os.path.join(path, "ids.json")) as f:
            d.ids = json.load(f)
        return d
