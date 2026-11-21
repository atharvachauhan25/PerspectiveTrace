# PerspectiveTrace

Retrieval and provenance-grounded reporting of reactions and perspectives from polarized news corpora (**CS F469 Information Retrieval**).

## Quickstart

```bash
uv venv --python 3.11
uv pip install -e .
ollama pull qwen2.5:7b

# Verify schemas, logger, and config
uv run pytest -v
uv run python -m perspectivetrace.cli check-config

# Run hardware + model pilot (BGE-large, DeBERTa-v3-large NLI, FLAN-T5-base, Groq/Ollama generators)
uv run python scripts/hardware_pilot.py
```

Set `GROQ_API_KEY` (required for the Groq profiles) and optionally `GEMINI_API_KEY` (to enable `gen-gemini` for cross-vendor comparison or LLM-as-judge) in your shell environment. Never commit secrets.

## Team Ownership & Frozen Shared Contracts

All shared Pydantic contracts live in `src/perspectivetrace/schemas.py`. Every cross-module handoff uses JSON-serializable instances of these models:

- **Aaditya Singh** — Corpus adapters, immutable stance partitions, BM25 + `BAAI/bge-large-en-v1.5` FAISS indices, pooled baseline index (`Document`, `Passage`, `RetrievalHit`, `RetrievalBundle`).
- **Atharva Chauhan** — Suffix-array exact-span tracer (`pydivsufsort`), paraphrase cosine + `google/flan-t5-base` cross-attention alignment, `cross-encoder/nli-deberta-v3-large` SCS + lexical SCS, metrics & counterfactual perturbation suite (`ProvenanceTrace`, `SCSDetail`, `AuditReport`).
- **Nikunj Goyal** — LangGraph ReAct orchestration (`Decomposer`, `Synthesis`, `Auditor`, bounded repair loop), reporting schema & Listing 1 legacy export, `RunLogger`, `LLMClient`, Streamlit demo, manuscript assembly (`PerspectiveReport`, `RunRecord`).

## Credits & Academic Attributions

- **OLMoTrace** (Liu et al., 2025, arXiv:2504.07096): Adapted generalized suffix-array exact n-gram span matching to retrieved evidence subsets at inference time.
- **TraceAlign** (Das, Jain, & Chadha, 2025, arXiv:2508.02063): Adapted the Belief Conflict Index (BCI) and TraceShield refusal role into our retrieval-time, NLI-based Stance Conflict Score (SCS) and bounded Auditor rejection/diagnostic loop.
- **FACTOID** (Rawte et al., TrustNLP 2025, arXiv:2403.19113): Motivates entity/number/date/negation verification alongside plain textual entailment.
- **HILT** (Rawte et al., EMNLP 2023, arXiv:2310.04988): Hallucination error taxonomy used to categorize rejected claims.
- **Wallat et al.** (ICTIR 2025, arXiv:2412.18004): Counterfactual citation faithfulness perturbation protocol (removal and swap/plant).
