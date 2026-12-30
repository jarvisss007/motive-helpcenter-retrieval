"""Build the data file of the public demo page from the scored holdout: links and counts, never article text.
Run from the repo root: python -I app/build_demo.py
"""
import csv
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import config as C

from app.engine import metrics

DEPTH = 10


def title_from_url(url):
    """Read an article's title from the slug of its link, so no title is copied from the article itself."""
    slug = url.rstrip("/").rsplit("/", 1)[-1]
    return re.sub(r"^\d+-", "", slug).replace("-", " ")


def describe(ranking, spans, gold, urls, chunks, tokens_per_word, depth):
    """Summarise one method's ranking: which passage holds the answer, and what each depth of context would cost."""
    ranked = [chunks[chunk_id] for chunk_id in ranking]
    holds = [any(metrics.hits(chunk, span) for span in spans) for chunk in ranked]
    passages, words, total = [], [], 0
    for chunk, answer in list(zip(ranked, holds))[:depth]:
        total += chunk["words"]
        words.append(total)
        url = urls[chunk["doc_id"]]
        passages.append({"title": title_from_url(url), "url": url, "words": chunk["words"], "holds_answer": answer, "same_article": chunk["doc_id"] == gold})
    return {
        "answer_rank": holds.index(True) + 1 if True in holds else None,
        "passages": passages,
        "words": words,
        "tokens": [round(w * tokens_per_word) for w in words],
    }


def build(root, chunks, tokens_per_word, depth):
    """Join the holdout questions, the stored rankings and the article links into one structure for the page."""
    root = Path(root)
    with open(root / "data" / "manifest.csv", newline="") as handle:
        urls = {row["doc_id"]: row["url"] for row in csv.DictReader(handle)}
    questions = {q["qid"]: q for q in map(json.loads, (root / "data" / "questions" / "holdout.public.jsonl").read_text().splitlines())}
    entries, methods = [], []
    for ranking in map(json.loads, (root / "results" / "holdout" / "rankings.jsonl").read_text().splitlines()):
        question = questions[ranking["qid"]]
        gold = question["doc_id"]
        methods = [name for name in ranking if name != "qid"]
        entries.append(
            {
                "qid": question["qid"],
                "type": question["type"],
                "question": question["question"],
                "answer_title": title_from_url(urls[gold]),
                "answer_url": urls[gold],
                "methods": {name: describe(ranking[name], question["spans"], gold, urls, chunks, tokens_per_word, depth) for name in methods},
            }
        )
    return {"methods": methods, "depth": depth, "tokens_per_word": tokens_per_word, "questions": entries}


def main():
    """Write docs/data.json and copy the shared stylesheet next to it."""
    rows = map(json.loads, (C.CORPUS / "chunks.jsonl").read_text().splitlines())
    chunks = {c["chunk_id"]: {"doc_id": c["doc_id"], "start": c["start"], "end": c["end"], "words": len(c["index_text"].split())} for c in rows}
    data = build(ROOT, chunks, C.TOKENS_PER_WORD, DEPTH)
    out = ROOT / "docs"
    out.mkdir(exist_ok=True)
    (out / "data.json").write_text(json.dumps(data, separators=(",", ":")))
    shutil.copyfile(ROOT / "app" / "static" / "app.css", out / "app.css")
    print(f"wrote {len(data['questions'])} questions to {out / 'data.json'}")


if __name__ == "__main__":
    main()
