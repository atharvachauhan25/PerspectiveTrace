"""Calibrate the paraphrase thresholds with the REAL models on the human-labelled MultiOpEd pairs.

Backends: BGE-large (cosine), cross-encoder/nli-deberta-v3-large (NLI), google/flan-t5-base
(cross-attention coverage), as named in config.yaml. The run stops if any of them falls back to its
mock: the provenance modules silently switch to mocks when a model fails to load.

Tuning and reporting on the same pairs is optimistic, so the 50 pairs are split by source sentence
(10 sources -> 6 tune / 4 check; all 5 claims of a source stay together). Thresholds are chosen on
the tune part; precision/recall/F1 are reported on the check part, and for the current config values.

Run on a GPU:  uv run --no-sync python scripts/run_real_calibration.py
Writes artifacts/tables/paraphrase_calibration_real.json and prints the config.yaml lines to change.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np

from perspectivetrace.config import load_config
from perspectivetrace.provenance.calibration import _metrics, score_pairs, sweep_thresholds
from perspectivetrace.provenance.cross_attention import CrossAttentionAligner
from perspectivetrace.provenance.nli import DeBERTaNLIScorer


class BGESimilarity:
    """Symmetric sentence similarity with the same BGE-large revision used for retrieval."""

    def __init__(self, model_name: str, revision: str | None):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, revision=revision)
        self.model_name, self.revision = model_name, revision

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)

    @staticmethod
    def compute_similarity(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))


def main() -> int:
    cfg = load_config("config.yaml")
    path = Path("artifacts/manifests/calibration_multioped.json")
    if not path.exists():
        raise SystemExit("No human labels yet: run scripts/score_calibration_annotations.py first.")
    pairs = json.loads(path.read_text(encoding="utf-8"))

    prov, stance = cfg["provenance"], cfg["stance"]
    revision = cfg.get("pilot_measured", {}).get("models", {}).get("bge_large", {}).get("revision")
    t0 = time.perf_counter()
    encoder = BGESimilarity(cfg["retrieval"]["dense_model"], revision)
    nli = DeBERTaNLIScorer(model_name=stance["nli_model"])
    aligner = CrossAttentionAligner(model_name=prov["flan_t5_model"], layers=tuple(prov["flan_t5_layers"]))
    if nli.use_mock or aligner.use_mock:
        raise SystemExit("A real model failed to load and the code fell back to a MOCK; fix that before calibrating.")
    scored = score_pairs(pairs, encoder, nli, aligner)
    secs = round(time.perf_counter() - t0, 1)

    sources = sorted({p["source"] for p in pairs})
    random.Random(2026).shuffle(sources)
    tune_src = set(sources[:6])
    tune = [s for s, p in zip(scored, pairs) if p["source"] in tune_src]
    check = [s for s, p in zip(scored, pairs) if p["source"] not in tune_src]

    best = sweep_thresholds(tune, top_k=5)
    chosen = best[0]
    cos_t, nli_t, cov_t = chosen["cosine_cutoff"], chosen["nli_cutoff"], chosen["coverage_cutoff"]
    current = (prov["paraphrase_cosine_threshold"], prov["paraphrase_nli_threshold"], prov.get("flan_t5_coverage_threshold") or 0.40)

    def fmt(m: dict) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}

    out = {
        "data": str(path), "pairs": len(pairs), "tune_pairs": len(tune), "check_pairs": len(check),
        "backends": {"encoder": f"{encoder.model_name}@{revision}", "nli": nli.model_name, "aligner": aligner.model_name,
                     "aligner_layers": list(prov["flan_t5_layers"]), "any_mock": False},
        "scoring_seconds": secs,
        "chosen_on_tune": {"cosine_cutoff": cos_t, "nli_cutoff": nli_t, "coverage_cutoff": cov_t},
        "top5_on_tune": best,
        "chosen_on_check": fmt(_metrics(check, cos_t, nli_t, cov_t)),
        "current_config_on_all": {"thresholds": list(current), **fmt(_metrics(scored, *current))},
        "records": [{"pair_id": p["pair_id"], "category": p["category"], "gold": s["ground_truth"],
                     "part": "tune" if p["source"] in tune_src else "check",
                     "cosine_sim": round(s["cosine_sim"], 4), "nli_entailment_prob": round(s["nli_entailment_prob"], 4),
                     "attention_coverage": round(s["attention_coverage"], 4), "factoid_flags": s["factoid_flags"]}
                    for s, p in zip(scored, pairs)],
    }
    Path("artifacts/tables").mkdir(parents=True, exist_ok=True)
    Path("artifacts/tables/paraphrase_calibration_real.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("backends", "chosen_on_tune", "chosen_on_check", "current_config_on_all")}, indent=2))
    print("\nIf the team accepts them, set in config.yaml (provenance section):")
    print(f"  paraphrase_cosine_threshold: {cos_t}\n  paraphrase_nli_threshold: {nli_t}\n  flan_t5_coverage_threshold: {cov_t}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
