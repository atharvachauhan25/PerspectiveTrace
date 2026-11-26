"""Turn two blind annotation sheets into the calibration ground truth (matrix row 29).

1. Two people fill artifacts/annotation/calibration_annotator_{1,2}.csv (column "supported (yes/no)").
2. Run this script: it reports raw agreement and Cohen's kappa BEFORE adjudication, and writes
   artifacts/annotation/calibration_disagreements.csv.
3. A third person (or both together) fills the "final (yes/no)" column of that file; run again.
4. Optional guideline review: artifacts/annotation/calibration_guideline_review.csv may correct pairs on
   which BOTH annotators agreed but contradicted a written rule of CALIBRATION_GUIDE.md. Each row needs the
   rule, a reason and who approved it; the script refuses rows for pairs the annotators disagreed on
   (those go through adjudication) and reports every correction. Kappa is always computed before it.
5. When every pair has a label, it writes artifacts/manifests/calibration_multioped.json in the format
   run_paraphrase_calibration() expects (pair_id, category, source, claim, ground_truth_paraphrase),
   plus artifacts/tables/calibration_agreement.json for the paper.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ANN = Path("artifacts/annotation")
YES, NO = {"yes", "y", "1", "true", "supported"}, {"no", "n", "0", "false", "not supported"}


def read_sheet(path: Path) -> dict[str, bool]:
    labels: dict[str, bool] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            v = (row.get("supported (yes/no)") or "").strip().lower()
            if v in YES:
                labels[row["pair_id"]] = True
            elif v in NO:
                labels[row["pair_id"]] = False
            elif v:
                raise SystemExit(f"{path.name}: {row['pair_id']} has label {v!r}; use yes or no")
    return labels


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def main() -> int:
    pairs = json.loads(Path("artifacts/manifests/calibration_multioped_pairs.json").read_text(encoding="utf-8"))
    ids = [p["pair_id"] for p in pairs]
    l1, l2 = read_sheet(ANN / "calibration_annotator_1.csv"), read_sheet(ANN / "calibration_annotator_2.csv")
    missing = [i for i in ids if i not in l1 or i not in l2]
    if missing:
        print(f"{len(missing)} pairs still unlabelled by one or both annotators, e.g. {missing[:5]}")
        return 1
    a, b = [l1[i] for i in ids], [l2[i] for i in ids]
    agree = sum(x == y for x, y in zip(a, b))
    kappa = cohen_kappa(a, b)
    print(f"raw agreement {agree}/{len(ids)} = {agree / len(ids):.3f}; Cohen's kappa = {kappa:.3f}")

    dis_path = ANN / "calibration_disagreements.csv"
    adjudicated: dict[str, bool] = {}
    if dis_path.exists():
        with open(dis_path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                v = (row.get("final (yes/no)") or "").strip().lower()
                if v in YES | NO:
                    adjudicated[row["pair_id"]] = v in YES
    by_id = {p["pair_id"]: p for p in pairs}
    disagreements = [i for i in ids if l1[i] != l2[i]]
    with open(dis_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["pair_id", "source", "claim", "annotator_1", "annotator_2", "final (yes/no)"])
        for i in disagreements:
            final = {True: "yes", False: "no"}.get(adjudicated.get(i), "")
            w.writerow([i, by_id[i]["source"], by_id[i]["claim"], "yes" if l1[i] else "no", "yes" if l2[i] else "no", final])
    pending = [i for i in disagreements if i not in adjudicated]
    if pending:
        print(f"{len(pending)} disagreements to adjudicate in {dis_path} (fill 'final (yes/no)'), then rerun")
        return 1

    gold = {i: (l1[i] if l1[i] == l2[i] else adjudicated[i]) for i in ids}
    source = {i: ("agreed" if l1[i] == l2[i] else "adjudicated") for i in ids}
    corrections = []
    review_path = ANN / "calibration_guideline_review.csv"
    if review_path.exists():
        with open(review_path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                i = row["pair_id"]
                if i not in by_id:
                    raise SystemExit(f"guideline review: unknown pair {i}")
                if l1[i] != l2[i]:
                    raise SystemExit(f"guideline review: {i} was a disagreement; adjudicate it instead")
                said = row["both_annotators_said"].strip().lower() in YES
                to = row["corrected_to"].strip().lower() in YES
                if said != l1[i]:
                    raise SystemExit(f"guideline review: {i} says annotators chose {row['both_annotators_said']!r}, but they did not")
                if not (row.get("guideline_rule") or "").strip() or not (row.get("approved_by") or "").strip():
                    raise SystemExit(f"guideline review: {i} needs a guideline_rule and approved_by")
                gold[i], source[i] = to, "guideline_correction"
                corrections.append({"pair_id": i, "from": said, "to": to, "rule": row["guideline_rule"],
                                    "reason": row.get("reason", ""), "approved_by": row["approved_by"]})
    final_pairs = [{"pair_id": p["pair_id"], "category": p["category"], "source": p["source"], "claim": p["claim"],
                    "ground_truth_paraphrase": gold[p["pair_id"]], "label_source": source[p["pair_id"]],
                    "source_provenance": p["source_provenance"],
                    "claim_origin": p["claim_origin"]} for p in pairs]
    Path("artifacts/manifests/calibration_multioped.json").write_text(
        json.dumps(final_pairs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    vs_intended = sum(gold[p["pair_id"]] == p["intended_label"] for p in pairs)
    stats = {"pairs": len(ids), "raw_agreement": round(agree / len(ids), 4), "cohen_kappa": round(kappa, 4),
             "disagreements_adjudicated": len(disagreements), "guideline_corrections": corrections,
             "gold_supported": sum(gold.values()),
             "gold_matches_intended_label": vs_intended,
             "changed_from_intended": [p["pair_id"] for p in pairs if gold[p["pair_id"]] != p["intended_label"]]}
    Path("artifacts/tables").mkdir(parents=True, exist_ok=True)
    Path("artifacts/tables/calibration_agreement.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print("wrote artifacts/manifests/calibration_multioped.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
