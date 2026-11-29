"""Baselines B1 (single-pool standard RAG) and B2 (AutoJourn-style neutral merge)."""

from perspectivetrace.baselines.neutral_merge import run_b2_neutral_merge
from perspectivetrace.baselines.single_pool_rag import run_b1_single_pool

__all__ = ["run_b1_single_pool", "run_b2_neutral_merge"]
