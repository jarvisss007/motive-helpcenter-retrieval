"""Merge the written batches, drop skips and rows that fail the checks, split 50/50 by category and freeze the holdout.
Run once, before any retriever is scored.
"""
import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from check_questions import check
sys.path.insert(0, str(Path.home() / "retrieval-eval-lab"))
from rel import evalset

if (C.QUESTIONS / "holdout.sha256").exists():
    sys.exit("already frozen; refusing to overwrite")
kept, skipped, failed = [], [], []
for b in range(1, C.BATCHES + 1):
    path = C.QUESTIONS / f"batch_{b}.jsonl"
    stratum = {json.loads(l)["doc_id"]: json.loads(l)["stratum"] for l in (C.CORPUS / f"batch_{b}.jsonl").read_text().splitlines()}
    rows, problems = check(path)
    bad = {p.split()[2].rstrip(":") for p in problems if p.startswith("row ")}
    for r in rows:
        if r.get("skip_reason"):
            skipped.append({"doc_id": r["doc_id"], "reason": r["skip_reason"]})
        elif r["doc_id"] in bad:
            failed.append({"doc_id": r["doc_id"], "problems": [p for p in problems if r["doc_id"] in p]})
        else:
            kept.append({"doc_id": r["doc_id"], "question": r["question"].strip(), "type": stratum[r["doc_id"]],
                         "spans": [{"doc_id": r["doc_id"], "quote": r["quote"]}]})
kept.sort(key=lambda q: q["doc_id"])
for i, q in enumerate(kept, 1):
    q["qid"] = f"q{i:03d}"
evalset.write_jsonl(C.QUESTIONS / "all.jsonl", kept)
(C.QUESTIONS / "dropped.json").write_text(json.dumps({"skipped": skipped, "failed_checks": failed}, indent=1))
dev, hold = evalset.split(kept, seed=C.SEED)
evalset.write_jsonl(C.QUESTIONS / "dev.jsonl", dev)
evalset.write_jsonl(C.QUESTIONS / "holdout.jsonl", hold)
digest = evalset.sha256_file(C.QUESTIONS / "holdout.jsonl")
(C.QUESTIONS / "holdout.sha256").write_text(f"{digest}  holdout.jsonl\n")
print(f"kept {len(kept)} | skipped {len(skipped)} | failed checks {len(failed)}")
print("dev", len(dev), dict(Counter(q["type"] for q in dev)))
print("holdout", len(hold), dict(Counter(q["type"] for q in hold)))
print("holdout sha256", digest)
