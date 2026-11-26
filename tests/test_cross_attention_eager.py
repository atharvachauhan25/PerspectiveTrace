"""FLAN-T5 must be loaded with eager attention, or real cross-attention extraction returns nothing.

Uses stand-in torch/transformers modules, so it runs without downloading any model.
"""
import sys
import types

import pytest

from perspectivetrace.provenance import cross_attention as ca


def _fake_modules(monkeypatch, record):
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.stack = lambda xs: xs
    torch.no_grad = lambda: __import__("contextlib").nullcontext()

    class FakeModel:
        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, **kw):
            return types.SimpleNamespace(cross_attentions=())   # what "sdpa" effectively gives back

    class AutoModelForSeq2SeqLM:
        @staticmethod
        def from_pretrained(name, **kw):
            record.update(kw)
            return FakeModel()

    class Tok:
        def __call__(self, text, **kw):
            return types.SimpleNamespace(input_ids=[[1]], attention_mask=[[1]], to=lambda d: self._ret())

        def _ret(self):
            return types.SimpleNamespace(input_ids=[[1]], attention_mask=[[1]])

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(name, **kw):
            return Tok()

    transformers = types.ModuleType("transformers")
    transformers.AutoModelForSeq2SeqLM = AutoModelForSeq2SeqLM
    transformers.AutoTokenizer = AutoTokenizer
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)


def test_flan_t5_loaded_with_eager_attention(monkeypatch):
    record = {}
    _fake_modules(monkeypatch, record)
    aligner = ca.CrossAttentionAligner(model_name="google/flan-t5-base")
    assert not aligner.use_mock
    assert record.get("attn_implementation") == "eager"


def test_empty_cross_attentions_raise_a_clear_error(monkeypatch):
    _fake_modules(monkeypatch, {})
    aligner = ca.CrossAttentionAligner(model_name="google/flan-t5-base")
    with pytest.raises(RuntimeError, match="eager"):
        aligner.extract_cross_attentions("evidence text", "claim text")
