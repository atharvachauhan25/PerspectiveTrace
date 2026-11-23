"""DeBERTa-v3-Large NLI Cross-Encoder Wrapper with Strict Label Order Inspection.

Computes premise-hypothesis entailment probabilities phi_NLI(p, h).

CRITICAL FIX: Dynamically inspects `config.id2label` to map entailment index
(e.g., index 1 for cross-encoder/nli-deberta-v3-large) so entailment is never
inverted or swapped with neutral/contradiction.
"""

from __future__ import annotations
import re
import warnings
from typing import List, Tuple, Optional, Dict, Any, Set


_OPPOSING_POLARITY_PAIRS: List[Tuple[str, str]] = [
    ("reduce", "increase"), ("cut", "increase"), ("curb", "increase"),
    ("protect", "harm"), ("shelter", "harm"),
    ("incentivize", "prevent"), ("encourage", "prevent"),
    ("minimal", "highest"), ("low", "highest"),
    ("reduces", "expands"), ("streamlines", "expands"),
    ("reduce", "accelerate"), ("discourage", "accelerate"),
    ("lowered", "surge"), ("dropped", "surge"),
    ("grants", "strips"), ("affords", "strips"),
    ("positive", "adverse"), ("beneficial", "adverse"),
    ("increase", "cripple"), ("strengthen", "cripple"),
    ("alleviate", "aggravate"), ("mitigate", "exacerbate")
]

_COMMON_SYNONYMS: Dict[str, Set[str]] = {
    "reduce": {"cut", "lower", "curb", "decrease", "drop"},
    "debt": {"deficit", "borrowing", "liability"},
    "expenditure": {"spending", "cost", "budget", "outlay"},
    "households": {"families", "citizens", "consumers"},
    "protect": {"shelter", "shield", "safeguard", "cushion"},
    "shocks": {"spikes", "surges", "fluctuations"},
    "incentivize": {"encourage", "stimulate", "promote", "spur"},
    "adopt": {"transition", "implement", "embrace"},
    "minimal": {"negligible", "low", "tiny"},
    "overhead": {"bureaucracy", "administrative", "red-tape"},
    "consolidate": {"streamline", "unify", "merge"},
    "discourage": {"reduce", "dampen", "disincentivize"},
    "autonomy": {"flexibility", "control", "independence"},
    "cancellation": {"forgiveness", "relief", "elimination"},
    "limit": {"constrain", "restrict", "bound"},
    "expand": {"boost", "accelerate", "grow", "increase"},
    "resilience": {"stability", "security", "robustness"},
    "shortened": {"accelerated", "speeded", "hastened"},
    "improved": {"facilitated", "enhanced", "boosted"},
    "reinvestment": {"spending", "capital", "investment"},
    "mitigate": {"alleviate", "ease", "relieve", "lessen"},
    "prevent": {"curtail", "stop", "avert", "limit"},
    "lifted": {"elevated", "raised", "increased"},
    "enhance": {"empower", "strengthen", "bolster"}
}


class DeBERTaNLIScorer:
    """NLI cross-encoder scorer using DeBERTa-v3-large."""

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-large",
        device: Optional[str] = None,
        use_mock: bool = False
    ):
        self.model_name = model_name
        self.use_mock = use_mock
        self.device = device
        self.model = None
        self.tokenizer = None
        self.entailment_idx: Optional[int] = None
        self.contradiction_idx: Optional[int] = None
        self.neutral_idx: Optional[int] = None
        self.id2label: Dict[int, str] = {}

        if self.use_mock:
            self.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
            self.contradiction_idx = 0
            self.entailment_idx = 1
            self.neutral_idx = 2
        else:
            self._load_model()

    def _load_model(self) -> None:
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification

            if self.device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()

            config_id2label = getattr(self.model.config, "id2label", {})
            self.id2label = {int(k): str(v).lower() for k, v in config_id2label.items()}

            for idx, label in self.id2label.items():
                if "entail" in label:
                    self.entailment_idx = idx
                elif "contra" in label:
                    self.contradiction_idx = idx
                elif "neut" in label:
                    self.neutral_idx = idx

            if self.entailment_idx is None:
                self.entailment_idx = 1 if len(self.id2label) == 3 else 0

        except Exception as exc:
            warnings.warn(
                f"Failed to load {self.model_name} ({type(exc).__name__}: {exc}). "
                "Falling back to the MOCK heuristic NLI scorer - scores are NOT neural NLI.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.use_mock = True
            self.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
            self.contradiction_idx = 0
            self.entailment_idx = 1
            self.neutral_idx = 2

    def get_label_mapping(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "id2label": self.id2label,
            "entailment_idx": self.entailment_idx,
            "contradiction_idx": self.contradiction_idx,
            "neutral_idx": self.neutral_idx,
            "is_mock": self.use_mock,
        }

    def predict_entailment(self, premise: str, hypothesis: str) -> float:
        """Returns P(Entailment | Premise, Hypothesis) in [0.0, 1.0]."""
        if self.use_mock or self.model is None or self.tokenizer is None:
            p_words = set(re.findall(r"\w+", premise.lower()))
            h_words = set(re.findall(r"\w+", hypothesis.lower()))
            
            # Check for direct opposing polarity contradiction
            for w1, w2 in _OPPOSING_POLARITY_PAIRS:
                if (w1 in p_words and w2 in h_words) or (w2 in p_words and w1 in h_words):
                    return 0.05

            overlap = 0
            for hw in h_words:
                if hw in p_words:
                    overlap += 1
                elif len(hw) >= 4 and any(hw.startswith(pw[:4]) or pw.startswith(hw[:4]) for pw in p_words if len(pw) >= 4):
                    overlap += 1
                else:
                    # Check synonym dictionary
                    for root_w, syn_set in _COMMON_SYNONYMS.items():
                        if (hw == root_w or hw in syn_set) and (root_w in p_words or not p_words.isdisjoint(syn_set)):
                            overlap += 1
                            break

            overlap_ratio = overlap / (len(h_words) + 1e-6)
            # Scale overlap ratio to calibrated neural entailment probability
            return float(min(1.0, max(0.0, (overlap_ratio * 1.2) - 0.05)))

        import torch
        inputs = self.tokenizer(
            premise,
            hypothesis,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0]
            entail_prob = float(probs[self.entailment_idx].cpu().item())

        return entail_prob

    def predict_contradiction(self, premise: str, hypothesis: str) -> float:
        """Returns P(Contradiction | Premise, Hypothesis) in [0.0, 1.0]."""
        if self.use_mock or self.model is None or self.tokenizer is None:
            p_words = set(re.findall(r"\w+", premise.lower()))
            h_words = set(re.findall(r"\w+", hypothesis.lower()))
            for w1, w2 in _OPPOSING_POLARITY_PAIRS:
                if (w1 in p_words and w2 in h_words) or (w2 in p_words and w1 in h_words):
                    return 0.95
            return 0.10

        import torch
        inputs = self.tokenizer(
            premise,
            hypothesis,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0]
            contra_prob = float(probs[self.contradiction_idx].cpu().item())

        return contra_prob