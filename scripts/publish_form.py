"""Write the public form of the question files: the evidence text is replaced by its position in the article and a hash.
The article text is Motive's, so the published files carry none of it. restore_questions.py reverses this.
"""
import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

docs = {d["doc_id"]: d["text"] for d in map(json.loads, (C.CORPUS / "docs.jsonl").read_text().splitlines())}
for name in ("all", "dev", "holdout"):
    rows = []
    for line in (C.QUESTIONS / f"{name}.jsonl").read_text().splitlines():
        q = json.loads(line)
        spans = []
        for s in q["spans"]:
            start = docs[s["doc_id"]].index(s["quote"])
            spans.append({"doc_id": s["doc_id"], "start": start, "end": start + len(s["quote"]),
                          "quote_sha256": hashlib.sha256(s["quote"].encode()).hexdigest()})
        rows.append({**q, "spans": spans})
    (C.QUESTIONS / f"{name}.public.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    print(name, len(rows))
