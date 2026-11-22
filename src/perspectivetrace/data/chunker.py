"""Offset-preserving chunker producing frozen-schema `Passage` records (Aaditya).

Every passage is an exact slice: passage.text == document.text[char_start:char_end].
Passages follow sentence boundaries where possible, hold about `max_words` words
(config retrieval.passage_tokens, counted in whitespace words until the generator's
tokenizer is frozen) and overlap by about `overlap_words` words. Never normalise text here:
the provenance tracer and the UI rely on the offsets.
"""
from __future__ import annotations

import re

from perspectivetrace.schemas import Document, Passage

_SENT_END = re.compile(r"(?<=[.!?])[\"'”’)]*\s+")
_WORD = re.compile(r"\S+")


def n_words(text: str) -> int:
    return len(_WORD.findall(text))


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Half-open character spans of sentences, covering all non-space text."""
    spans, start = [], 0
    for m in _SENT_END.finditer(text):
        end = m.start() + len(m.group(0).rstrip())
        if text[start:end].strip():
            spans.append((start, end))
        start = m.end()
    if text[start:].strip():
        spans.append((start, len(text.rstrip())))
    out = []
    for s, e in spans:
        while s < e and text[s].isspace():
            s += 1
        out.append((s, e))
    return out


def _split_long_sentence(text: str, s: int, e: int, max_words: int) -> list[tuple[int, int]]:
    words = [(m.start() + s, m.end() + s) for m in _WORD.finditer(text[s:e])]
    return [(words[i][0], words[min(i + max_words, len(words)) - 1][1]) for i in range(0, len(words), max_words)]


def chunk_document(doc: Document, partition_id: str, max_words: int = 250, overlap_words: int = 50) -> list[Passage]:
    sents: list[tuple[int, int]] = []
    for s, e in sentence_spans(doc.text):
        if n_words(doc.text[s:e]) > max_words:
            sents.extend(_split_long_sentence(doc.text, s, e, max_words))
        else:
            sents.append((s, e))
    lens = [n_words(doc.text[s:e]) for s, e in sents]

    passages: list[Passage] = []
    i = 0
    while i < len(sents):
        j, words = i, 0
        while j < len(sents) and (words + lens[j] <= max_words or j == i):
            words += lens[j]
            j += 1
        start, end = sents[i][0], sents[j - 1][1]
        passages.append(
            Passage(
                passage_id=f"{doc.doc_id}-p{len(passages):03d}",
                doc_id=doc.doc_id,
                partition_id=partition_id,
                topic_id=doc.topic_id,
                title=doc.title,
                text=doc.text[start:end],
                char_start=start,
                char_end=end,
                source=doc.dataset,
                outlet=doc.outlet,
                published_date=doc.published_date,
            )
        )
        if j >= len(sents):
            break
        back, k = 0, j
        while k - 1 > i and back + lens[k - 1] <= overlap_words:
            k -= 1
            back += lens[k]
        i = k
    return passages


def chunk_corpus(docs: list[Document], max_words: int = 250, overlap_words: int = 50) -> list[Passage]:
    """Partition id = the document's issue_stance (MultiOpEd) or ideology label (NeuS)."""
    out: list[Passage] = []
    for d in docs:
        part = d.issue_stance or d.ideology_label
        if not part:
            raise ValueError(f"{d.doc_id} has no partition label")
        out.extend(chunk_document(d, part, max_words, overlap_words))
    return out
