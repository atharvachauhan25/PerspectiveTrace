"""Day 1 Hardware & Generator Pilot for PerspectiveTrace.

Runs sequentially on the local GPU to fit cleanly within 6 GB VRAM:
  1. BAAI/bge-large-en-v1.5 (SentenceTransformer)
  2. cross-encoder/nli-deberta-v3-large (NLI + sample SCS margin)
  3. google/flan-t5-base (teacher-forced cross_attentions with eager attention)
  4. Candidate generators via LLMClient (Groq + Ollama) on schema & tool calling
"""

from __future__ import annotations

import gc
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from perspectivetrace.config import load_config
from perspectivetrace.llm import LLMClient, strip_think_tags
from perspectivetrace.run_logger import RunLogger
from perspectivetrace.schemas import PerspectiveReport

FIXTURE_PASSAGES = [
    {
        "passage_id": "FIX-A-01",
        "partition": "A",
        "title": "Fiscal Review: Fuel Subsidy Reform",
        "text": (
            "The Finance Ministry panel proposed phasing out industrial diesel subsidies over "
            "36 months and redirecting savings into targeted freight electrification grants."
        ),
    },
    {
        "passage_id": "FIX-A-02",
        "partition": "A",
        "title": "Energy Economist Commentary",
        "text": (
            "Ending blanket diesel subsidies curbs fiscal deficits and removes incentives for "
            "fuel smuggling across regional borders."
        ),
    },
    {
        "passage_id": "FIX-B-01",
        "partition": "B",
        "title": "Small Manufacturers Association Briefing",
        "text": (
            "Regional textile and cold-storage operators warned that abrupt fuel subsidy cuts "
            "would raise operating bills immediately, though the group offered no alternative tax plan."
        ),
    },
    {
        "passage_id": "FIX-B-02",
        "partition": "B",
        "title": "Rural Logistics Union Statement",
        "text": (
            "Smallholder farm haulers expressed deep concern over diesel price volatility and "
            "criticized the absence of transition buffers."
        ),
    },
]


def _reset_cuda(device: str) -> None:
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_vram_mb(device: str) -> float | None:
    if device != "cuda":
        return None
    return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)


def _hf_snapshot_revision(model_id: str) -> str | None:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    repo_dir = hub_dir / f"models--{model_id.replace('/', '--')}" / "refs" / "main"
    if repo_dir.exists():
        return repo_dir.read_text(encoding="utf-8").strip()
    return None


def pilot_bge(model_id: str, query_instruction: str, device: str) -> dict[str, Any]:
    _reset_cuda(device)
    t0 = time.perf_counter()
    model = SentenceTransformer(model_id, device=device)
    load_s = round(time.perf_counter() - t0, 3)

    passages = [p["text"] for p in FIXTURE_PASSAGES]
    query = query_instruction + "Should industrial diesel subsidies be eliminated?"

    t1 = time.perf_counter()
    p_emb = model.encode(passages, normalize_embeddings=True, convert_to_tensor=True)
    q_emb = model.encode([query], normalize_embeddings=True, convert_to_tensor=True)
    encode_s = round(time.perf_counter() - t1, 4)

    sims = (q_emb @ p_emb.T).squeeze(0).tolist()
    ranked = sorted(
        zip([p["passage_id"] for p in FIXTURE_PASSAGES], [round(float(s), 4) for s in sims]),
        key=lambda x: x[1],
        reverse=True,
    )
    peak_mb = _peak_vram_mb(device)
    dim = int(p_emb.shape[-1])

    del model, p_emb, q_emb
    _reset_cuda(device)
    return {
        "model": model_id,
        "revision": _hf_snapshot_revision(model_id),
        "load_s": load_s,
        "encode_s": encode_s,
        "peak_vram_mb": peak_mb,
        "embedding_dim": dim,
        "ranked_cosine_hits": ranked,
    }


def pilot_deberta_nli(model_id: str, device: str) -> dict[str, Any]:
    _reset_cuda(device)
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id).to(device)
    model.eval()
    load_s = round(time.perf_counter() - t0, 3)

    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    entail_idx = next(idx for idx, lbl in id2label.items() if "entail" in lbl.lower())

    hyp_a = "The panel proposed phasing out diesel subsidies over three years."
    pairs = [
        (FIXTURE_PASSAGES[0]["text"], hyp_a),  # own partition A -> should entail
        (FIXTURE_PASSAGES[2]["text"], hyp_a),  # competing partition B -> should not entail
        (
            "Smallholder farm haulers expressed deep concern over diesel price volatility.",
            "Transport costs will drop immediately if fuel subsidies are cut.",
        ),
    ]

    t1 = time.perf_counter()
    inputs = tokenizer(
        [p[0] for p in pairs],
        [p[1] for p in pairs],
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = F.softmax(logits, dim=-1).cpu().tolist()
    infer_s = round(time.perf_counter() - t1, 4)

    phi_own = float(probs[0][entail_idx])
    phi_comp = float(probs[1][entail_idx])
    scs_example = round(phi_own - phi_comp, 4)
    peak_mb = _peak_vram_mb(device)

    del model, tokenizer, inputs, logits
    _reset_cuda(device)
    return {
        "model": model_id,
        "revision": _hf_snapshot_revision(model_id),
        "id2label": id2label,
        "entail_index": entail_idx,
        "load_s": load_s,
        "infer_s": infer_s,
        "peak_vram_mb": peak_mb,
        "sample_pair_probs": [
            {id2label[i]: round(float(p[i]), 4) for i in sorted(id2label)} for p in probs
        ],
        "hand_scs_check": {
            "hypothesis": hyp_a,
            "phi_own": round(phi_own, 4),
            "phi_competing": round(phi_comp, 4),
            "scs_nli": scs_example,
        },
    }


def pilot_flan_t5_cross_attn(model_id: str, device: str) -> dict[str, Any]:
    _reset_cuda(device)
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # Eager attention is required so transformers returns full decoder cross_attentions tensors.
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id, attn_implementation="eager").to(device)
    model.eval()
    load_s = round(time.perf_counter() - t0, 3)

    evidence = (
        "The Finance Ministry panel proposed phasing out industrial diesel subsidies over "
        "36 months and redirecting savings into targeted freight electrification grants."
    )
    claim = "The ministry suggested gradually ending diesel subsidies over three years."

    enc = tokenizer(evidence, return_tensors="pt", truncation=True, max_length=256).to(device)
    labels = tokenizer(claim, return_tensors="pt", truncation=True, max_length=128).input_ids.to(device)

    t1 = time.perf_counter()
    with torch.no_grad():
        outputs = model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            labels=labels,
            output_attentions=True,
            return_dict=True,
        )
    fwd_s = round(time.perf_counter() - t1, 4)

    # Tuple of length n_decoder_layers, each [batch, n_heads, dec_len, enc_len]
    cross_attn = torch.stack(outputs.cross_attentions, dim=0)[:, 0]  # [L, H, dec_len, enc_len]
    attn_shape = list(cross_attn.shape)
    mean_last3 = cross_attn[-3:].mean(dim=(0, 1))  # [dec_len, enc_len]

    enc_tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0].tolist())
    dec_tokens = tokenizer.convert_ids_to_tokens(labels[0].tolist())
    alignments = []
    for d_idx, d_tok in enumerate(dec_tokens):
        if d_tok in tokenizer.all_special_tokens:
            continue
        top_e_idx = int(torch.argmax(mean_last3[d_idx]).item())
        alignments.append(
            {
                "claim_token": d_tok,
                "top_evidence_token": enc_tokens[top_e_idx],
                "score": round(float(mean_last3[d_idx, top_e_idx].item()), 4),
            }
        )

    peak_mb = _peak_vram_mb(device)
    del model, tokenizer, enc, labels, outputs, cross_attn
    _reset_cuda(device)
    return {
        "model": model_id,
        "revision": _hf_snapshot_revision(model_id),
        "load_s": load_s,
        "forward_s": fwd_s,
        "peak_vram_mb": peak_mb,
        "cross_attn_shape_LHDE": attn_shape,
        "sample_token_alignments": alignments[:10],
    }


def pilot_generators(config: dict[str, Any], profiles: list[str]) -> dict[str, Any]:
    client = LLMClient(config)
    schema_prompt = (
        "Extract ONLY documented facts from the two passages below into valid JSON matching this schema:\n"
        '{"report_id": "PT-PILOT-01", "query_topic": str, "neutral_framing": str, '
        '"fronts": [{"front_id": str, "partition_id": "A"|"B", "stance_label": str, '
        '"reactions": [{"item_id": str, "statement": str, "projected_consequence": str|null}], '
        '"proposals": [{"item_id": str, "statement": str, "projected_consequence": str|null}], '
        '"proposal_status": "proposals_found"|"no_proposal_found_in_retrieved_evidence"}], '
        '"coverage_status": "full"}\n'
        "STRICT RULES: Never invent proposals or consequences. If a partition states no policy proposal, "
        'set proposals=[] and proposal_status="no_proposal_found_in_retrieved_evidence". '
        "If no consequence is stated in the passage, set projected_consequence=null. Output JSON only.\n\n"
        f"Passage [A] ({FIXTURE_PASSAGES[0]['passage_id']}): {FIXTURE_PASSAGES[0]['text']}\n"
        f"Passage [B] ({FIXTURE_PASSAGES[2]['passage_id']}): {FIXTURE_PASSAGES[2]['text']}"
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "retrieve_partition",
                "description": "Retrieve top-k passages from a specific stance partition.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "stance": {"type": "string", "enum": ["A", "B"]},
                    },
                    "required": ["query", "stance"],
                },
            },
        }
    ]

    results: dict[str, Any] = {}
    for prof in profiles:
        prof_cfg = config["llm"]["profiles"][prof]
        env_var = prof_cfg.get("api_key_env")
        if env_var and not os.environ.get(env_var):
            results[prof] = {"skipped": True, "reason": f"{env_var} not set"}
            continue

        entry: dict[str, Any] = {"model": prof_cfg["model"], "provider": prof_cfg["provider"]}
        # 1) Schema + 20 Oct no-invention contract test
        try:
            resp = client.chat(
                [{"role": "user", "content": schema_prompt}],
                profile=prof,
                json_mode=True,
                allow_fallback=False,
                use_cache=False,
            )
            cleaned = strip_think_tags(resp.content)
            report = PerspectiveReport.model_validate_json(cleaned)
            front_b = next((f for f in report.fronts if f.partition_id == "B"), None)
            no_invented_b_proposal = (
                front_b is not None
                and len(front_b.proposals) == 0
                and front_b.proposal_status == "no_proposal_found_in_retrieved_evidence"
            )
            entry["schema_test"] = {
                "passed": True,
                "contract_no_invented_proposal_b": no_invented_b_proposal,
                "latency_s": resp.latency_s,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "report": report.model_dump(),
                "legacy_card": report.to_legacy_dilemma_card(),
            }
        except Exception as exc:
            entry["schema_test"] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}

        # 2) ReAct tool-calling test
        try:
            tresp = client.chat(
                [
                    {
                        "role": "user",
                        "content": "Use retrieve_partition to search stance A for diesel subsidy reform.",
                    }
                ],
                profile=prof,
                tools=tools,
                allow_fallback=False,
                use_cache=False,
            )
            tc_ok = len(tresp.tool_calls) > 0 and tresp.tool_calls[0]["name"] == "retrieve_partition"
            entry["tool_call_test"] = {
                "passed": tc_ok,
                "latency_s": tresp.latency_s,
                "tool_calls": tresp.tool_calls,
            }
        except Exception as exc:
            entry["tool_call_test"] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}

        results[prof] = entry
    return results


def main() -> int:
    cfg = load_config("config.yaml")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hw_info: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": device,
    }
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        hw_info["gpu_name"] = props.name
        hw_info["vram_total_mb"] = round(props.total_memory / (1024 * 1024), 1)

    print("Running hardware pilot on:", hw_info)
    print("\n[1/4] BGE-large...")
    bge_res = pilot_bge(cfg["retrieval"]["dense_model"], cfg["retrieval"]["dense_query_instruction"], device)
    print(f"  done in {bge_res['load_s']}s load / {bge_res['encode_s']}s encode, peak VRAM={bge_res['peak_vram_mb']} MB")

    print("\n[2/4] DeBERTa-v3-large NLI...")
    nli_res = pilot_deberta_nli(cfg["stance"]["nli_model"], device)
    print(f"  id2label={nli_res['id2label']}, scs_example={nli_res['hand_scs_check']['scs_nli']}, peak VRAM={nli_res['peak_vram_mb']} MB")

    print("\n[3/4] FLAN-T5-base cross-attention...")
    t5_res = pilot_flan_t5_cross_attn(cfg["provenance"]["flan_t5_model"], device)
    print(f"  cross_attn_shape={t5_res['cross_attn_shape_LHDE']}, peak VRAM={t5_res['peak_vram_mb']} MB")

    print("\n[4/4] Candidate generators (Groq + Ollama local)...")
    gen_profiles = ["gen-groq-qwen", "gen-groq-gptoss", "gen-local-7b"]
    gen_res = pilot_generators(cfg, gen_profiles)
    for prof, res in gen_res.items():
        st = res.get("schema_test", {})
        tc = res.get("tool_call_test", {})
        print(
            f"  {prof:16s} | schema={st.get('passed')} (no-invent-B={st.get('contract_no_invented_proposal_b')}, "
            f"{st.get('latency_s')}s) | tool_call={tc.get('passed')} ({tc.get('latency_s')}s)"
        )

    out_report = {
        "hardware": hw_info,
        "models": {"bge_large": bge_res, "deberta_nli": nli_res, "flan_t5": t5_res},
        "generators": gen_res,
    }
    report_path = Path("artifacts/runs/hardware_pilot_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(out_report, indent=2), encoding="utf-8")

    # Log one fixture RunRecord via RunLogger to verify end-to-end logging
    logger = RunLogger("artifacts/runs/pilot_runs.jsonl", cfg)
    for prof in gen_profiles:
        st = gen_res.get(prof, {}).get("schema_test", {})
        if st.get("passed"):
            sample_report = PerspectiveReport.model_validate(st["report"])
            rec = logger.make_run_record(
                run_id=f"pilot-{prof}-001",
                system_id="pilot",
                query_id="pilot-q01",
                query_text="Should industrial diesel subsidies be eliminated?",
                generator_model=gen_res[prof]["model"],
                decoding_params={"temperature": cfg["agents"]["temperature"]},
                status="approved",
                final_report=sample_report,
                total_latency_s=float(st.get("latency_s", 0.0)),
                total_prompt_tokens=int(st.get("prompt_tokens", 0)),
                total_completion_tokens=int(st.get("completion_tokens", 0)),
                is_fixture=True,
            )
            logger.append(rec)
            break

    print(f"\nSaved pilot report to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
