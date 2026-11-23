# Reference reports: review checklist

These 5 reports are design aids for Nikunj's prompts and Atharva's audit checks, on **dev questions only**.
They are never evaluation data, and they never touch the 30 held-out questions.

Every statement is an exact quote from the editorial. `scripts/build_reference_reports.py` locates each quote
in the corpus and writes its real passage id and offsets; `tests/test_frozen_queries_and_references.py` fails
if any quote stops matching. Model scores (cosine, NLI, attention, SCS) are deliberately empty.

The quotes, stance labels, speakers and neutral framings were drafted with an LLM from the full editorials.
A report counts as reviewed only when two people have read it against both editorials and ticked every box:

- [ ] Each quote fairly represents what that editorial argues (no quote taken out of context).
- [ ] Each quote sits on the correct side (A = argues yes to the question, B = argues no).
- [ ] Proposals are things the editorial (or someone it quotes) actually proposes; "no proposal" where none exists.
- [ ] Speaker and outlet are right (check the MultiOpEd `paragraph` field).
- [ ] The neutral framing states the issue without taking a side or adding facts the editorials don't support.

| Report | Question | Reviewer 1 | Reviewer 2 | Changes made |
| --- | --- | --- | --- | --- |
| dev_01 | MOE-0355 should plastic straws be banned? | | | |
| dev_02 | MOE-0272 do "sin taxes" on unhealthy foods work? | | | |
| dev_03 | MOE-0247 is privatizing the us postal service a solid solution? | | | |
| dev_04 | MOE-0730 how will the net neutrality repeal affect us? | | | |
| dev_05 | MOE-0999 is going to college worth it? | | | |

Note for reviewers: in MOE-0355 both editorials end up supporting straws-on-request rather than a full ban. That
overlap is real and the report keeps it; it is a useful test of whether the system invents disagreement.

To change a report: edit the quote in `scripts/build_reference_reports.py`, rerun it, rerun `pytest`.
