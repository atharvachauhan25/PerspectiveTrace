"""Build the 5 hand-reviewed reference reports from real MultiOpEd editorials (Gate G1).

Each statement is an exact quote from the editorial. The script finds it in the corpus,
picks the passage that contains it, and writes a VERBATIM trace with the real passage id and
passage-relative character offsets. It stops if any quote is not found verbatim.

Model-computed scores (cosine, NLI, attention, SCS) are left empty: these reports are
human-written design aids for prompts and checks, not system output. Never fill them by hand.

Statements and labels were drafted with an LLM from the full editorials; two team members must
read each report against its two editorials before it counts as reviewed (see REVIEW.md).

Run:  python scripts/build_reference_reports.py   (needs data/processed from `cli ingest`)
"""
from __future__ import annotations

import json
from pathlib import Path

from perspectivetrace.schemas import DocumentedItem, Front, PerspectiveReport, ProvenanceTrace

# topic -> neutral framing, and per stance: (stance label, speaker, outlet, reactions, proposals)
# Each reaction/proposal is (exact quote, speaker override or None).
SPEC = {
    "MOE-0355": {
        "slug": "plastic_straws",
        "framing": "Cities and states are weighing restrictions on single-use plastic straws, balancing "
                   "plastic waste against the needs of people who rely on straws to drink.",
        "A": ("Straws are a significant plastic-waste problem", "Los Angeles Times Editorial Board", "Los Angeles Times",
              ["So yes, little straws are a big problem.",
               "Plastic straws are commonly found during beach clean-ups, which is a good indicator of their presence in the ocean.",
               "Government-mandated bans and restrictions on consumer products ought to be a last resort, but they could and should be deployed when other conservation efforts have failed."],
              ["A straws-on-request policy, which would be easy for restaurants to adopt, could make an immediate difference."]),
        "B": ("Bans harm disabled people who rely on plastic straws", "Robyn Powell", "HuffPost",
              ["I have used plastic straws my entire life because I cannot pick up a cup.",
               "For example, metal and bamboo straws can be dangerous for people with Parkinson’s disease because they are too strong.",
               "Banning plastic straws entirely is not the answer."],
              ["That said, we should not and cannot give up on trying to reduce our plastic use, and I fully support cutting down on plastic straws by making them available only upon request.",
               "It’s critical that straw manufacturers engage with the disability community to explore new, environmentally friendly straws that meet the needs of those who need them the most: people with disabilities."]),
    },
    "MOE-0272": {
        "slug": "sin_taxes",
        "framing": "Governments use or consider taxes on sugary drinks, alcohol, tobacco and unhealthy foods, "
                   "and disagree about whether these taxes improve health without harming the poor.",
        "A": ("Sin taxes reduce harmful consumption, including among the poor", "Sarah Boseley (reporting a Lancet analysis)", "The Guardian",
              ["The experts analysed the effects of taxes on sugary drinks, tobacco and alcohol in countries that have introduced them and found that the criticism that they are regressive – penalising the poorest – is unfounded.",
               "In Mexico, the introduction of a sugary drinks tax resulted in an average of 4.2 litres less of soft drinks purchased per person, with a 17% decrease in purchases among lower income groups and almost no change in higher income groups."],
              [("there is much more governments should be doing – in both high and low income countries – to consider the careful introduction of taxes on other unhealthy products like soft drinks and snacks", "Dr Rachel Nugent, RTI International")]),
        "B": ("Sin taxes often fail and cause unintended harm", "Michael Shindler", "RealClearHealth",
              ["However, the technical merits of taxes like these are lacking and, worse, they’re often liable for inadvertent harm.",
               "According to the ABS, while there was a commendable reduction in the consumption of alcopops in the three years following the tax’s introduction, consumption of much stronger pure spirits increased by about 20 percent.",
               "Only a disappointing seven percent of Danes reportedly reduced their consumption of affected goods."],
              ["Burke is right; lawmakers should refrain from experimenting with historically unreliable legislative mechanisms like sin taxes lest they join the ranks of all those who’ve learned the hard way that good policy requires more than good intentions."]),
    },
    "MOE-0247": {
        "slug": "postal_privatization",
        "framing": "The administration has proposed privatizing the US Postal Service, which has reported years of "
                   "losses; the debate is over the causes of those losses and who would bear the costs of privatization.",
        "A": ("Privatization would fix an inefficient government monopoly", "Brittany Hunter", "Foundation for Economic Education",
              ["For the last 11 years in a row, the post office has experienced financial losses.",
               "As the USPS is a government protected monopoly, it does not have to respond to market demand.",
               "As it stands today, much of the financial mess the USPS has found itself in is because of the exorbitant benefits programs that come with collective bargaining."],
              ["If we are truly seeking prosperity, rather than financial insolvency, then the country would be wise to let the market take a shot at cleaning up government waste."]),
        "B": ("Losses come from bad policy; privatization would hurt rural and low-income users", "Katrina vanden Heuvel", "The Washington Post",
              ["Nearly all the agency’s losses over the past decade are attributable to a 2006 law requiring it to pre-fund retiree health benefits for 75 years, an onerous mandate that doesn’t apply to any other agency.",
               "Rather than solving the problem, privatization would create a host of new ones.",
               "Indeed, under a U.S. privatization scheme, it is rural communities that would suffer the most."],
              ["Beyond eliminating the burdensome pre-funding requirement, one promising idea that is gaining momentum among progressive leaders is postal banking.",
               "Allowing the Postal Service to offer new products, such as gift-wrapping and notarization, would also increase revenue."]),
    },
    "MOE-0730": {
        "slug": "net_neutrality",
        "framing": "The FCC moved to repeal its 2015 net neutrality rules, which classified broadband under Title II "
                   "and required internet providers to treat traffic equally.",
        "A": ("FCC internet regulation harms speech and competition", "Brent Skorup", "National Review",
              ["Don’t believe the arguments pushed by ‘net neutrality’ activists: The government does more harm than good by interfering in the World Wide Web.",
               "Congress learned long ago that the FCC interprets silence about a new technology as an invitation to regulate.",
               "No startup or broadband provider should spend precious time and capital navigating the Title II labyrinth."],
              ["Hopefully, the FCC will ignore the noise and restore the Internet, free of federal regulation and special interests."]),
        "B": ("Repeal lets a few providers pick winners and raise prices", "Andrew Leonard", "Rolling Stone",
              [("There are going to be fast lanes and slow lanes", "Gigi Sohn"),
               "Allowing those with the wherewithal to pay for faster access to the Internet gives big, incumbent companies a huge advantage over smaller startups.",
               "According to the FCC, almost 50 million US homes (out of 118 million total) have access to only one, (or none at all), high speed broadband provider."],
              ["Congress has the power to pass legislation restoring net neutrality."]),
    },
    "MOE-0999": {
        "slug": "college_worth_it",
        "framing": "College costs have risen, and students, parents and taxpayers are asking whether a degree still pays off.",
        "A": ("College raises lifetime earnings despite rising costs", "Fred Dews (summarizing Brookings research)", "Brookings Institution",
              [("In short, the cost of college is growing, but the benefits of college—and, by extension, the cost of not going to college—are growing even faster.", "The Hamilton Project"),
               ("each additional year of school means, on average, an extra 10% return in annual income", "Richard Reeves and Kerry Searle Grannis"),
               ("The total wage premium over a lifetime for a bachelor’s degree is $570,000, they found.", "Isabel Sawhill and Stephanie Owen")],
              [("These include: reforming federal lending and financial aid programs, such as the Pell Grant; expanding the use of “net-price calculators” to provide prospective students with a better estimate of the real cost of attending college; and a new system for federal lending that allows repayment schedules to rise and fall with a borrower’s income.", "The Hamilton Project")]),
        "B": ("Many graduates gain little in skills or job readiness", "Walter E. Williams", "The Daily Signal",
              ["New York University professor Richard Arum, co-author of “Academically Adrift: Limited Learning on College Campuses,” says his study shows that more than a third of students showed no improvement in critical thinking skills after four years at a university.",
               "One estimate is that 1 in 3 college graduates have a job historically performed by those with a high school diploma or the equivalent.",
               "The bottom line is that college is not for everyone."],
              ["There is absolutely no shame in a youngster’s graduating from high school and learning a trade."]),
    },
}


def locate(quote: str, doc: dict, passages: list[dict]) -> ProvenanceTrace:
    start = doc["text"].find(quote)
    if start < 0:
        raise SystemExit(f"quote not found verbatim in {doc['doc_id']}: {quote[:70]!r}")
    if doc["text"].find(quote, start + 1) >= 0:
        raise SystemExit(f"quote occurs twice in {doc['doc_id']}, make it longer: {quote[:70]!r}")
    end = start + len(quote)
    for p in passages:
        if p["char_start"] <= start and end <= p["char_end"]:
            rel = (start - p["char_start"], end - p["char_start"])
            assert p["text"][rel[0]:rel[1]] == quote
            return ProvenanceTrace(claim_span=quote, provenance_type="VERBATIM", source_id=p["passage_id"],
                                   source_title=doc["title"], char_offset=rel, claim_char_offset=(0, len(quote)),
                                   ngram_len=len(quote.split()))
    raise SystemExit(f"quote crosses a passage boundary in {doc['doc_id']}: {quote[:70]!r}")


def items(kind: str, entries: list, stance: str, doc: dict, passages: list[dict], speaker: str, outlet: str):
    out = []
    for i, e in enumerate(entries, 1):
        quote, who = (e, None) if isinstance(e, str) else e
        out.append(DocumentedItem(item_id=f"{stance}-{kind}-{i}", statement=quote, speaker=who or speaker,
                                  outlet=outlet, provenance_trace=[locate(quote, doc, passages)]))
    return out


def main() -> int:
    proc = Path("data/processed")
    docs = {d["doc_id"]: d for d in map(json.loads, open(proc / "documents.jsonl", encoding="utf-8"))}
    by_doc: dict[str, list[dict]] = {}
    for p in map(json.loads, open(proc / "passages.jsonl", encoding="utf-8")):
        by_doc.setdefault(p["doc_id"], []).append(p)
    out_dir = Path("artifacts/reference_reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.json"):
        old.unlink()
    for n, (tid, spec) in enumerate(SPEC.items(), 1):
        fronts = []
        for stance in ("A", "B"):
            label, speaker, outlet, reactions, proposals = spec[stance]
            doc = docs[f"{tid}-{stance}"]
            ps = by_doc[doc["doc_id"]]
            props = items("proposal", proposals, stance, doc, ps, speaker, outlet)
            fronts.append(Front(front_id=f"front-{stance}", partition_id=stance, stance_label=label,
                                reactions=items("reaction", reactions, stance, doc, ps, speaker, outlet),
                                proposals=props,
                                proposal_status="proposals_found" if props else "no_proposal_found_in_retrieved_evidence"))
        report = PerspectiveReport(report_id=f"REF-{tid}", query_topic=docs[f"{tid}-A"]["title"],
                                   neutral_framing=spec["framing"], fronts=fronts)
        path = out_dir / f"dev_{n:02d}_{tid}_{spec['slug']}.json"
        path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path}  ({sum(len(f.reactions) + len(f.proposals) for f in fronts)} quoted items)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
