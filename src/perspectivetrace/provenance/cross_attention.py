"""FLAN-T5 Teacher-Forced Cross-Attention Token Alignment Engine.

Adapts token-level cross-attention analysis from the proposal:
1. Feeds the evidence sentence to FLAN-T5-base's encoder.
2. Teacher-forces the candidate claim through the decoder with `output_attentions=True`.
3. Extracts decoder-to-encoder cross-attentions across the last 3 decoder layers.
4. Computes alignment coverage for candidate paraphrase spans.
"""

from __future__ import annotations
import re
import warnings
from typing import Optional, List, Tuple, Dict, Any
import numpy as np


# Alignment threshold scaling factor: A claim token is considered grounded/aligned
# to the evidence if its maximum cross-attention weight exceeds 1.5x the uniform distribution baseline.
ALIGNMENT_BOOST_FACTOR: float = 1.5


class CrossAttentionAligner:
    """Extracts token-level decoder-to-encoder cross-attention from FLAN-T5."""

    def __init__(
        self,
        model_name: str = "google/flan-t5-base",
        layers: Tuple[int, ...] = (-3, -2, -1),
        device: Optional[str] = None,
        use_mock: bool = False
    ):
        self.model_name = model_name
        self.layers = layers
        self.device = device
        self.use_mock = use_mock
        self.model = None
        self.tokenizer = None

        if not self.use_mock:
            self._load_model()

    def _load_model(self) -> None:
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

            if self.device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            # "eager" attention is required: the default "sdpa" kernels in recent transformers versions
            # do not return attention weights, so cross_attentions would come back empty.
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name, attn_implementation="eager")
            self.model.to(self.device)
            self.model.eval()
        except Exception as exc:
            warnings.warn(
                f"Failed to load {self.model_name} ({type(exc).__name__}: {exc}). "
                "Falling back to the MOCK lexical aligner - coverage is NOT cross-attention.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.use_mock = True

    def extract_cross_attentions(
        self,
        evidence_text: str,
        claim_text: str
    ) -> Dict[str, Any]:
        """Extracts token-to-token cross-attention matrix between claim (decoder) and evidence (encoder)."""
        if self.use_mock or self.model is None or self.tokenizer is None:
            claim_toks = claim_text.split()
            ev_toks = evidence_text.split()
            matrix = np.zeros((len(claim_toks), len(ev_toks)), dtype=np.float32)
            for i, c_t in enumerate(claim_toks):
                c_clean = re.sub(r"[^\w]", "", c_t.lower())
                for j, e_t in enumerate(ev_toks):
                    e_clean = re.sub(r"[^\w]", "", e_t.lower())
                    if c_clean and e_clean and (
                        c_clean == e_clean
                        or (len(c_clean) >= 4 and len(e_clean) >= 4 and (c_clean[:4] == e_clean[:4]))
                    ):
                        matrix[i, j] = 1.0
                    else:
                        matrix[i, j] = 0.05
            row_sums = matrix.sum(axis=-1, keepdims=True) + 1e-6
            matrix = matrix / row_sums
            return {
                "attention_matrix": matrix,
                "claim_tokens": claim_toks,
                "evidence_tokens": ev_toks,
                "mean_max_attention": float(np.mean(np.max(matrix, axis=-1))) if len(matrix) else 0.0,
                "is_mock": True
            }

        import torch
        enc_inputs = self.tokenizer(evidence_text, return_tensors="pt", truncation=True).to(self.device)
        dec_inputs = self.tokenizer(claim_text, return_tensors="pt", truncation=True).to(self.device)

        with torch.no_grad():
            outputs = self.model(
                input_ids=enc_inputs.input_ids,
                attention_mask=enc_inputs.attention_mask,
                # labels= makes HF build the right-shifted decoder inputs (start token + claim[:-1]),
                # so attention row i is the query that *produces* claim token i. Passing the claim ids
                # directly as decoder_input_ids would misalign every row by one position.
                labels=dec_inputs.input_ids,
                output_attentions=True
            )

        cross_atts = outputs.cross_attentions
        if not cross_atts or any(a is None for a in cross_atts):
            raise RuntimeError(
                f"{self.model_name} returned no cross-attention weights; load it with attn_implementation='eager'."
            )
        selected_layers = [cross_atts[idx] for idx in self.layers if -len(cross_atts) <= idx < len(cross_atts)]
        if not selected_layers:
            selected_layers = cross_atts[-3:]

        stacked = torch.stack(selected_layers)
        mean_matrix = stacked.mean(dim=(0, 1, 2)).cpu().numpy()

        claim_tokens = self.tokenizer.convert_ids_to_tokens(dec_inputs.input_ids[0])
        evidence_tokens = self.tokenizer.convert_ids_to_tokens(enc_inputs.input_ids[0])
        mean_max_att = float(np.mean(np.max(mean_matrix, axis=-1))) if mean_matrix.size > 0 else 0.0

        return {
            "attention_matrix": mean_matrix,
            "claim_tokens": claim_tokens,
            "evidence_tokens": evidence_tokens,
            "mean_max_attention": mean_max_att,
            "is_mock": False
        }

    def compute_alignment_coverage(self, evidence_text: str, claim_text: str) -> float:
        """Computes alignment coverage: fraction of claim tokens with strong evidence attention."""
        att_res = self.extract_cross_attentions(evidence_text, claim_text)
        mat = att_res["attention_matrix"]
        if mat.size == 0 or len(mat) == 0:
            return 0.0
        
        max_per_token = np.max(mat, axis=-1)
        uniform_thresh = 1.0 / max(1, mat.shape[1])
        aligned = np.sum(max_per_token > (uniform_thresh * ALIGNMENT_BOOST_FACTOR))
        return float(aligned / len(max_per_token))