"""Check a batch of written questions against the rules in PREREGISTRATION.md.
Usage: python -I scripts/check_questions.py data/questions/batch_1.jsonl
Exit code 0 only if every row passes. A row is either a question or a skip.
"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

TOK = re.compile(r"[a-z0-9]+")


def ngrams(text, n=4):
    t = TOK.findall(text.lower())
    return {" ".join(t[i:i + n]) for i in range(len(t) - n + 1)}


def check(path):
    docs = {json.loads(l)["doc_id"]: json.loads(l) for l in (C.CORPUS / "docs.jsonl").read_text().splitlines()}
    m = re.search(r"batch_(\d+)", Path(path).name)
    batch = {json.loads(l)["doc_id"]: json.loads(l) for l in (C.CORPUS / f"batch_{m.group(1)}.jsonl").read_text().splitlines()}
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    problems, seen = [], set()
    for i, r in enumerate(rows, 1):
        tag = f"row {i} {r.get('doc_id')}"
        if r.get("doc_id") not in batch:
            problems.append(f"{tag}: doc_id is not in this batch"); continue
        if r["doc_id"] in seen:
            problems.append(f"{tag}: second row for the same article")
        seen.add(r["doc_id"])
        if r.get("skip_reason"):
            continue
        q, quote = (r.get("question") or "").strip(), r.get("quote") or ""
        if not q.endswith("?") or not 8 <= len(q.split()) <= 32:
            problems.append(f"{tag}: question must be one sentence of 8 to 32 words ending in '?'")
        if not 60 <= len(quote) <= 400 or "\n" in quote:
            problems.append(f"{tag}: quote must be one line of 60 to 400 characters (is {len(quote)})")
        shown = batch[r["doc_id"]]["text"]
        if shown.count(quote) != 1:
            problems.append(f"{tag}: quote occurs {shown.count(quote)} times in the article text you were given (must be exactly 1, copied character for character)")
        elif sum(d["text"].count(quote) for d in docs.values()) != 1:
            problems.append(f"{tag}: quote also appears in another article; pick a sentence that only this article has")
        copied = ngrams(q) & (ngrams(quote) | ngrams(batch[r["doc_id"]]["title"]))
        if copied:
            problems.append(f"{tag}: question copies a run of 4+ words from the quote or the title: {sorted(copied)[:2]}")
    missing = set(batch) - seen
    if missing:
        problems.append(f"{len(missing)} articles have no row (write a question or a skip for each): {sorted(missing)[:5]}")
    return rows, problems


if __name__ == "__main__":
    rows, problems = check(sys.argv[1])
    for p in problems:
        print("PROBLEM", p)
    print(f"{len(rows)} rows, {sum(bool(r.get('skip_reason')) for r in rows)} skips, {len(problems)} problems")
    sys.exit(1 if problems else 0)
