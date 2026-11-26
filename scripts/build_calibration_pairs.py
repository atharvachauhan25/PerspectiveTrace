"""Build the 50-pair paraphrase calibration set from real MultiOpEd sentences (matrix rows 8 and 29).

Sources are exact sentences from DEV-split editorials of 10 questions that are NOT among the 40 frozen
evaluation questions and share no story with them. Each source gets 5 claims:
  lexical_paraphrase, syntactic_paraphrase   -> intended SUPPORTED
  contradiction, factual_change              -> intended NOT supported
  other_side (a real sentence from the opposing editorial) or unsupported_addition -> NOT supported
Claims were drafted with an LLM. The intended labels are NOT ground truth: two people label every pair
blind (scripts/score_calibration_annotations.py turns their labels into ground truth).

Run:  python scripts/build_calibration_pairs.py     (needs data/processed from `cli ingest`)
Writes:
  artifacts/manifests/calibration_multioped_pairs.json   all pairs, provenance and intended labels
  artifacts/annotation/calibration_annotator_1.csv       blind sheet, order A
  artifacts/annotation/calibration_annotator_2.csv       blind sheet, order B
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

# doc_id -> (source sentence, [lexical, syntactic, contradiction, factual_change], (kind, text or (doc_id, sentence)))
SPEC = {
    "MOE-0668-A": (
        "El Paso since then has consistently topped rankings for cities of 500,000 residents or more with low crime rates, based on FBI-collected statistics.",
        ["Since then, El Paso has repeatedly come out on top in low-crime rankings for cities of at least 500,000 people, according to FBI statistics.",
         "FBI statistics show that, among cities of 500,000 residents or more, El Paso has consistently ranked at the top for low crime rates since then.",
         "Since then, El Paso has consistently ranked among the cities of 500,000 or more residents with the highest crime rates, based on FBI statistics.",
         "El Paso since then has consistently topped rankings for cities of 50,000 residents or more with low crime rates, based on FBI-collected statistics."],
        ("other_side", ("MOE-0668-B", "The majority of illicit narcotics enter the United States via our land ports of entry, according to the Drug Enforcement Administration's 2016 National Drug Threat Assessment Summary."))),
    "MOE-0618-A": (
        "Through the visa lottery, we award 50,000 green cards each year based on country of origin.",
        ["The visa lottery hands out 50,000 green cards annually on the basis of applicants' country of origin.",
         "Each year, 50,000 green cards are given out through the visa lottery according to the applicant's country of origin.",
         "The visa lottery awards green cards each year without regard to the applicant's country of origin.",
         "Through the visa lottery, we award 15,000 green cards each year based on country of origin."],
        ("other_side", ("MOE-0618-B", "Over time, Canada began shifting toward an approach that specifically caters to particular industries’ needs, Jacoby added."))),
    "MOE-0294-B": (
        "The scores of historians who have studied the Holocaust since 1945 would either have to be part of a massive conspiracy or have been completely duped.",
        ["The many historians who have researched the Holocaust since 1945 would all have to be either in on an enormous conspiracy or entirely fooled.",
         "Either a massive conspiracy or complete deception would have to explain the work of the many historians studying the Holocaust since 1945.",
         "Holocaust denial requires no assumption that the historians who studied the Holocaust since 1945 were part of a conspiracy or were duped.",
         "The scores of historians who have studied the Holocaust since 1965 would either have to be part of a massive conspiracy or have been completely duped."],
        ("other_side", ("MOE-0294-A", "This policy strikes me as perfectly reasonable, even if Zuckerberg tripped over his words a bit when he articulated it."))),
    "MOE-0373-A": (
        "The students most likely to major in the humanities or social sciences—33.8 percent of them—were those who were the first generation in their family ever to have earned college degrees.",
        ["First-generation college students were the most likely to major in the humanities or social sciences, at 33.8 percent.",
         "At 33.8 percent, the group most inclined to choose humanities or social-science majors was students who were the first in their families to earn a college degree.",
         "First-generation college students were the least likely to major in the humanities or social sciences.",
         "First-generation college students were the most likely to major in the humanities or social sciences, at 38.3 percent."],
        ("other_side", ("MOE-0373-B", "One of the most perplexing and frustrating explanations is that Sally is over-educated."))),
    "MOE-0009-B": (
        "More than 7,000 people have died in New York State alone, but its governor, Andrew Cuomo, expressed cautious optimism on Friday that the state’s infection rate was slowing.",
        ["New York State alone has seen over 7,000 deaths, yet Governor Andrew Cuomo said on Friday he was cautiously optimistic that infections there were slowing.",
         "Although more than 7,000 people have died in New York State, Governor Andrew Cuomo voiced cautious optimism on Friday about a slowing infection rate.",
         "More than 7,000 people have died in New York State alone, and Governor Andrew Cuomo warned on Friday that the state's infection rate was accelerating.",
         "More than 7,000 people have died in New Jersey alone, but its governor expressed cautious optimism on Friday that the state's infection rate was slowing."],
        ("other_side", ("MOE-0009-A", "But as we've said since the beginning, this shutdown costs lives, too, and here's the toll."))),
    "MOE-0108-B": (
        "ISIS is down but not out, our Syrian allies remain vulnerable, and Russia and Iran retain their own ambitions for regional domination.",
        ["ISIS has been weakened but not defeated, US partners in Syria are still exposed, and Russia and Iran still seek to dominate the region.",
         "Russia and Iran still have ambitions to dominate the region, America's Syrian allies are still vulnerable, and ISIS, though down, is not out.",
         "ISIS has been completely defeated, and our Syrian allies are no longer vulnerable.",
         "ISIS is down but not out, our Iraqi allies remain vulnerable, and Russia and Turkey retain their own ambitions for regional domination."],
        ("other_side", ("MOE-0108-A", "Trump campaigned for the White House on an unambiguous pledge to crush ISIS."))),
    "MOE-0155-A": (
        "As of July, the kingdom accounted for just 8.6% of total US imports.",
        ["By July, the kingdom made up only 8.6% of all US imports.",
         "Just 8.6% of total US imports came from the kingdom as of July.",
         "As of July, the kingdom accounted for the majority of total US imports.",
         "As of July, the kingdom accounted for just 18.6% of total US imports."],
        ("other_side", ("MOE-0155-B", "They present catastrophic scenarios that would hit the US economy much harder than Saudi Arabia’s economic climate."))),
    "MOE-0357-B": (
        "But the court’s rejection of statewide challenges in the Wisconsin case will make gerrymandering litigation more complex.",
        ["However, by rejecting statewide challenges in the Wisconsin case, the court will make lawsuits over gerrymandering more complicated.",
         "Gerrymandering litigation will become more complex because the court rejected statewide challenges in the Wisconsin case.",
         "The court's rejection of statewide challenges in the Wisconsin case will make gerrymandering litigation simpler.",
         "But the court's rejection of statewide challenges in the North Carolina case will make gerrymandering litigation more complex."],
        ("unsupported_addition", "The court's rejection of statewide challenges in the Wisconsin case will end partisan gerrymandering lawsuits within five years.")),
    "MOE-1105-B": (
        "As many as 76% of the Spanish public may oppose it receiving public funding.",
        ["Up to 76% of people in Spain may be against it getting public money.",
         "Public funding for it may be opposed by as many as 76% of the Spanish public.",
         "As many as 76% of the Spanish public may support it receiving public funding.",
         "As many as 67% of the Spanish public may oppose it receiving public funding."],
        ("other_side", ("MOE-1105-A", "No-one can argue that matador Ivan Fandino wasn’t aware of the risks."))),
    "MOE-0615-B": (
        "US President Donald Trump's paid parental leave plan would penalise poorer parents and larger families by forcing anyone using the plan to delay their retirement benefits.",
        ["Trump's paid parental leave proposal would hurt poorer parents and bigger families, since anyone who uses it must postpone their retirement benefits.",
         "By requiring users to delay their retirement benefits, President Trump's paid parental leave plan would penalise larger families and poorer parents.",
         "US President Donald Trump's paid parental leave plan would benefit poorer parents and larger families without affecting their retirement benefits.",
         "US President Donald Trump's paid parental leave plan would penalise poorer parents and larger families by forcing anyone using the plan to delay their unemployment benefits."],
        ("other_side", ("MOE-0615-A", "She estimates that new parents could finance 12 weeks of leave in return for a six-week delay in taking Social Security checks."))),
}
CATEGORIES = [("lexical_paraphrase", True), ("syntactic_paraphrase", True), ("contradiction", False), ("factual_change", False)]


def locate(doc_id: str, sentence: str, docs: dict, passages: dict) -> dict:
    text = docs[doc_id]["text"]
    s = text.find(sentence)
    if s < 0 or text.find(sentence, s + 1) >= 0:
        raise SystemExit(f"{doc_id}: sentence not found exactly once: {sentence[:70]!r}")
    e = s + len(sentence)
    for p in passages[doc_id]:
        if p["char_start"] <= s and e <= p["char_end"]:
            return {"doc_id": doc_id, "passage_id": p["passage_id"], "char_offset": [s - p["char_start"], e - p["char_start"]]}
    raise SystemExit(f"{doc_id}: sentence crosses a passage boundary: {sentence[:70]!r}")


def main() -> int:
    proc = Path("data/processed")
    docs = {d["doc_id"]: d for d in map(json.loads, open(proc / "documents.jsonl", encoding="utf-8"))}
    passages: dict[str, list[dict]] = {}
    for p in map(json.loads, open(proc / "passages.jsonl", encoding="utf-8")):
        passages.setdefault(p["doc_id"], []).append(p)
    split = json.loads(Path("artifacts/manifests/official_split_multioped.json").read_text(encoding="utf-8"))
    frozen = json.loads(Path("artifacts/manifests/queries.json").read_text(encoding="utf-8"))
    frozen_ids = {q["topic_id"] for q in frozen["dev_queries"] + frozen["held_out_queries"]}

    pairs = []
    for doc_id, (source, claims, (kind, last)) in SPEC.items():
        topic = doc_id[:8]
        if topic not in split["dev"] or topic in frozen_ids:
            raise SystemExit(f"{topic} must be a dev-split question outside the 40 frozen questions")
        src = locate(doc_id, source, docs, passages)
        rows = [(cat, ok, claim, "drafted") for (cat, ok), claim in zip(CATEGORIES, claims)]
        if kind == "other_side":
            other_doc, other_sentence = last
            if other_doc[:8] != topic or other_doc == doc_id:
                raise SystemExit(f"{other_doc} must be the opposing editorial of {doc_id}")
            rows.append(("other_side", False, other_sentence, "corpus:" + locate(other_doc, other_sentence, docs, passages)["passage_id"]))
        else:
            rows.append((kind, False, last, "drafted"))
        for cat, ok, claim, origin in rows:
            pairs.append({"pair_id": f"CAL-{len(pairs) + 1:02d}", "category": cat, "source": source,
                          "source_provenance": src, "claim": claim, "claim_origin": origin,
                          "intended_label": ok})
    assert len(pairs) == 50

    man = Path("artifacts/manifests")
    (man / "calibration_multioped_pairs.json").write_text(json.dumps(pairs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ann = Path("artifacts/annotation")
    ann.mkdir(parents=True, exist_ok=True)
    for n, seed in ((1, 101), (2, 202)):
        order = pairs[:]
        random.Random(seed).shuffle(order)
        with open(ann / f"calibration_annotator_{n}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["pair_id", "source", "claim", "supported (yes/no)", "note"])
            for p in order:
                w.writerow([p["pair_id"], p["source"], p["claim"], "", ""])
    print(f"wrote {len(pairs)} pairs: {sum(p['intended_label'] for p in pairs)} intended supported, "
          f"{sum(not p['intended_label'] for p in pairs)} intended not supported")
    print("blind sheets: artifacts/annotation/calibration_annotator_1.csv, _2.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
