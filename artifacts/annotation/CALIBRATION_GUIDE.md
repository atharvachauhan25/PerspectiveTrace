# Calibration labelling guide (about 30 minutes per person)

Two people label all 50 pairs **independently**: one fills `calibration_annotator_1.csv`, the other
`calibration_annotator_2.csv`. Don't discuss pairs until both sheets are done, and don't open
`artifacts/manifests/calibration_multioped_pairs.json` (it holds the intended labels).

For each row, answer one question in the `supported (yes/no)` column:

> **Is everything the CLAIM states supported by the SOURCE sentence alone?**

- **yes:** the claim says the same thing in other words. Changes of wording, word order or voice are fine.
- **no:** the claim contradicts the source; changes a number, name, place, date or direction; adds a fact or
  prediction the source doesn't state; or is about something else.
- Judge only against the source sentence, not what you know about the topic.
- "It" or "the kingdom" in both texts is fine; don't penalise unresolved pronouns that the source also has.
- Unsure? Pick the closer answer and write why in `note`. Notes help the adjudication.

When both sheets are done:

```powershell
uv run --no-sync python scripts/score_calibration_annotations.py
```

It prints agreement and Cohen's kappa, and lists disagreements in `calibration_disagreements.csv`.
Decide those together (or ask the third teammate), fill `final (yes/no)`, and run it again.
Report kappa in the paper; aim for at least 0.7.
