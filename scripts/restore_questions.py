"""Rebuild the question files with their evidence text from a fresh download of the articles, and verify them.
Run after fetch_corpus.py and build_corpus.py. Fails loudly if an article has changed since the study,
or if the rebuilt holdout does not match the hash committed before scoring.
"""
import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

docs = {d["doc_id"]: d["text"] for d in map(json.loads, (C.CORPUS / "docs.jsonl").read_text().splitlines())}
changed = []
for name in ("all", "dev", "holdout"):
    out = []
    for line in (C.QUESTIONS / f"{name}.public.jsonl").read_text().splitlines():
        q = json.loads(line)
        spans = []
        for s in q["spans"]:
            quote = docs.get(s["doc_id"], "")[s["start"]:s["end"]]
            if hashlib.sha256(quote.encode()).hexdigest() != s["quote_sha256"]:
                changed.append((name, q["qid"], s["doc_id"]))
            spans.append({"doc_id": s["doc_id"], "quote": quote})
        out.append({**q, "spans": spans})
    (C.QUESTIONS / f"{name}.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in out))
if changed:
    sys.exit(f"{len(changed)} evidence lines no longer match; the articles have changed since the study: {changed[:5]}")
want = (C.QUESTIONS / "holdout.sha256").read_text().split()[0]
got = hashlib.sha256((C.QUESTIONS / "holdout.jsonl").read_bytes()).hexdigest()
print("holdout matches the hash committed before scoring" if want == got else f"HOLDOUT HASH MISMATCH {got[:12]} != {want[:12]}")
sys.exit(0 if want == got else 1)
