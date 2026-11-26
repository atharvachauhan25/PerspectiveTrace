# Calibration annotators

| Sheet | Annotator | Role | Labelled |
| --- | --- | --- | --- |
| `calibration_annotator_1.csv` | Nikunj Goyal | team member | by 27 Nov 2026 |
| `calibration_annotator_2.csv` | Sheil | (fill in: classmate / role) | by 27 Nov 2026 |

Both annotators labelled independently, without the intended labels, using `CALIBRATION_GUIDE.md`.
Both happened to use the sheet-2 row order; rows are matched by `pair_id`, so this does not affect scoring.

Agreement before adjudication: 43/50 (0.86), Cohen's kappa 0.720 (`scripts/score_calibration_annotations.py`).
Disagreements (7) are adjudicated in `calibration_disagreements.csv` by: (fill in names).

Guideline review (after agreement was computed): on 3 pairs both annotators said "yes" although the claim
changes a number or date, which the guide's written rules label "no". These were corrected to "no" in
`calibration_guideline_review.csv` (CAL-04, CAL-14, CAL-19), approved by Aaditya Singh on 27 Nov 2026.
Report this in the paper: "3 agreed labels were corrected for consistency with the written guideline."
The reported kappa (0.720) is computed on the original labels, before adjudication and correction.
