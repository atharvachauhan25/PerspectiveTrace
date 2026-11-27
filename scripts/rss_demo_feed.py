"""RSS demo feed (Aaditya; plan row 36). DEMO ONLY: never part of any evaluation table.

Pulls current headlines from RSS/Atom feeds, labels each item by its outlet's AllSides lean
(L / C / R) using a domain map derived from the NeuS data itself (no hand-typed ratings), and
writes a small corpus that the normal commands can index:

    uv run --no-sync python -m perspectivetrace.cli ingest-neus          # once: needed for the domain map
    uv run --no-sync python scripts/rss_demo_feed.py                      # feeds from config demo.rss_feeds
    uv run --no-sync python scripts/rss_demo_feed.py --feed https://example.com/rss.xml
    uv run --no-sync python -m perspectivetrace.cli embed --dataset rss_demo
    uv run --no-sync python -m perspectivetrace.cli build-indexes --dataset rss_demo
    uv run --no-sync python -m perspectivetrace.cli retrieve --dataset rss_demo "student loan forgiveness"

Items from outlets that are not in the map are skipped (and counted), so every demo passage has a
documented label. Feed items are only headline + summary, so each item is one short passage.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from perspectivetrace.config import load_config
from perspectivetrace.data.chunker import chunk_corpus
from perspectivetrace.schemas import Document

TAG = re.compile(r"<[^>]+>")
ATOM = "{http://www.w3.org/2005/Atom}"


def domain(url: str) -> str:
    host = urlparse(url or "").netloc.lower().split(":")[0]
    return host[4:] if host.startswith("www.") else host


def build_domain_map(neus_docs: Path, min_articles: int = 10, min_share: float = 0.9) -> dict[str, dict]:
    """domain -> {label, n, share}: only domains whose NeuS articles agree on one lean."""
    counts: dict[str, Counter] = defaultdict(Counter)
    with open(neus_docs, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("url") and d.get("ideology_label"):
                counts[domain(d["url"])][d["ideology_label"]] += 1
    out = {}
    for dom, c in sorted(counts.items()):
        label, n = c.most_common(1)[0]
        total = sum(c.values())
        if total >= min_articles and n / total >= min_share:
            out[dom] = {"label": label, "n": total, "share": round(n / total, 3)}
    return out


def lookup(dmap: dict[str, dict], dom: str) -> dict | None:
    """Exact domain, then parent domains (edition.cnn.com -> cnn.com)."""
    parts = dom.split(".")
    for i in range(len(parts) - 1):
        hit = dmap.get(".".join(parts[i:]))
        if hit:
            return hit
    return None


def clean(text: str) -> str:
    return " ".join(html.unescape(TAG.sub(" ", text or "")).split())


def _text(parent: ET.Element, tag: str) -> str:
    """All text inside the child element, including text of nested tags (<title>a <b>b</b></title>)."""
    el = parent.find(tag)
    return "".join(el.itertext()) if el is not None else ""


def parse_feed(xml_bytes: bytes) -> list[dict]:
    root = ET.fromstring(xml_bytes)
    items = []
    for it in root.iter("item"):                                   # RSS 2.0
        items.append({"title": clean(_text(it, "title")), "link": _text(it, "link").strip(),
                      "summary": clean(_text(it, "description")), "date": _text(it, "pubDate").strip()})
    for it in root.iter(f"{ATOM}entry"):                           # Atom
        link = it.find(f"{ATOM}link")
        items.append({"title": clean(_text(it, f"{ATOM}title")),
                      "link": (link.get("href") if link is not None else "") or "",
                      "summary": clean(_text(it, f"{ATOM}summary") or _text(it, f"{ATOM}content")),
                      "date": _text(it, f"{ATOM}updated").strip()})
    return items


def fetch(url: str, timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "PerspectiveTrace-demo/0.1 (course project)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - URLs come from config / CLI
        return r.read(5_000_000)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--feed", action="append", default=None, help="feed URL (repeatable); default config demo.rss_feeds")
    ap.add_argument("--max-per-feed", type=int, default=40)
    args = ap.parse_args()
    cfg = load_config(args.config)
    feeds = args.feed or cfg.get("demo", {}).get("rss_feeds") or []
    if not feeds:
        raise SystemExit("no feeds: pass --feed URL or set demo.rss_feeds in config.yaml")

    proc = Path(cfg["corpus"]["processed_dir"])
    neus_docs = proc / "neus" / "documents.jsonl"
    if not neus_docs.exists():
        raise SystemExit(f"{neus_docs} missing: run `python -m perspectivetrace.cli ingest-neus` first")
    dmap = build_domain_map(neus_docs)
    man = Path(cfg["corpus"]["manifests_dir"])
    man.mkdir(parents=True, exist_ok=True)
    (man / "outlet_lean_from_neus.json").write_text(json.dumps(
        {"rule": "domain kept if >= 10 NeuS articles and >= 90% share one AllSides lean", "domains": dmap},
        indent=2), encoding="utf-8")

    docs, report, seen = [], {"feeds": {}, "skipped_unknown_outlet": Counter()}, set()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    for url in feeds:
        try:
            items = parse_feed(fetch(url))[: args.max_per_feed]
        except Exception as e:  # one bad feed must not stop the demo
            report["feeds"][url] = f"failed: {type(e).__name__}: {e}"
            print(f"! {url}: {e}")
            continue
        kept = 0
        for it in items:
            dom = domain(it["link"]) or domain(url)
            lab = lookup(dmap, dom)
            text = ". ".join(x for x in (it["title"], it["summary"]) if x)
            if not lab:
                report["skipped_unknown_outlet"][dom] += 1
                continue
            h = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if not text or h in seen:
                continue
            seen.add(h)
            docs.append(Document(
                doc_id=f"RSS-{stamp}-{len(docs):04d}-{lab['label']}", dataset="rss_demo", topic_id=f"RSS-{stamp}",
                title=it["title"] or dom, text=text, url=it["link"] or None, published_date=it["date"] or None,
                outlet=dom, content_hash=h, ideology_label=lab["label"], outlet_bias_label=lab["label"],
                label_provenance="AllSides outlet lean via NeuS domain map (outlet_lean_from_neus.json); demo only"))
            kept += 1
        report["feeds"][url] = f"{kept} of {len(items)} items kept"
        print(f"{url}: {kept}/{len(items)} kept")
    if not docs:
        raise SystemExit("no items kept; check the feed URLs and that their outlets are in the domain map")

    passages = chunk_corpus(docs, cfg["retrieval"]["passage_tokens"], cfg["retrieval"]["passage_overlap"])
    out = proc / "rss_demo"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "documents.jsonl", "w", encoding="utf-8") as f:
        f.writelines(d.model_dump_json() + "\n" for d in docs)
    with open(out / "passages.jsonl", "w", encoding="utf-8") as f:
        f.writelines(p.model_dump_json() + "\n" for p in passages)
    parts = Counter(d.ideology_label for d in docs)
    report["skipped_unknown_outlet"] = dict(report["skipped_unknown_outlet"])
    report.update(documents=len(docs), partitions=dict(sorted(parts.items())), fetched_utc=stamp,
                  note="demo only: live headlines, never evaluated, never mixed with MultiOpEd or NeuS")
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"documents": len(docs), "partitions": report["partitions"]}, indent=2))
    if len(parts) < 2:
        print("warning: fewer than two leans present; add feeds from other outlets before indexing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
