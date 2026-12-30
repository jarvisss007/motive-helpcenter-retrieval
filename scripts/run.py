"""Score the four retrievers on one split. Usage: python -I scripts/run.py dev|holdout
The holdout is scored once: the script refuses to run if results/holdout already exists.
Retrievers and metrics are imported unchanged from retrieval-eval-lab.
"""
import csv, json, subprocess, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
REL = Path.home() / "retrieval-eval-lab"
sys.path.insert(0, str(REL))
from rel import evalset, metrics, retrievers

REL_COMMIT = "34093ea"
DEPTH = 20
PAIRS = [("H1", "hybrid", "bm25"), ("H2", "hybrid", "dense"), ("H3", "hybrid_rerank", "hybrid")]


def main(split):
    out = C.RESULTS / split
    if split == "holdout":
        evalset.verify_holdout(C.QUESTIONS)
        if out.exists():
            sys.exit("holdout was already scored; it is scored once")
    head = subprocess.run(["git", "-C", str(REL), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REL), "status", "--porcelain", "rel"], capture_output=True, text=True).stdout.strip()
    if head != REL_COMMIT or dirty:
        sys.exit(f"retrieval-eval-lab is at {head} (changed files: {bool(dirty)}); the pre-registration names {REL_COMMIT}")
    docs = {d["doc_id"]: d for d in map(json.loads, (C.CORPUS / "docs.jsonl").read_text().splitlines())}
    chunks = [json.loads(l) for l in (C.CORPUS / "chunks.jsonl").read_text().splitlines()]
    qs = evalset.resolve(evalset.load_jsonl(C.QUESTIONS / f"{split}.jsonl"), docs)
    for q in qs:
        assert all(s["occurrences"] == 1 for s in q["resolved"]), q["qid"]
    texts = [c["index_text"] for c in chunks]
    cwords = np.array([len(t.split()) for t in texts])
    t0 = time.time()
    R = retrievers.build_all(texts, C.INDEX)
    build_s = time.time() - t0
    per_q, rankings, lat = [], [], defaultdict(list)
    for q in qs:
        row = {"qid": q["qid"], "type": q["type"], "doc_id": q["doc_id"], "lexical_overlap": round(evalset.lexical_overlap(q), 4)}
        rk = {"qid": q["qid"]}
        for name, r in R.items():
            t = time.perf_counter()
            idx = [int(i) for i in r.search(q["question"], DEPTH)]
            lat[name].append((time.perf_counter() - t) * 1000)
            s = metrics.score_question([chunks[i] for i in idx], q["resolved"], ks=C.KS + (DEPTH,))
            row[f"{name}|ndcg@10"] = s["ndcg@10"]; row[f"{name}|mrr"] = s["mrr"]; row[f"{name}|rank"] = s["ranks"][0] or ""
            for k in C.KS:
                row[f"{name}|hit@{k}"] = s[f"recall@{k}"]; row[f"{name}|words@{k}"] = int(cwords[idx[:k]].sum())
            rk[name] = [chunks[i]["chunk_id"] for i in idx]
        per_q.append(row); rankings.append(rk)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "per_question.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_q[0])); w.writeheader(); w.writerows(per_q)
    (out / "rankings.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rankings))
    col = lambda c: np.array([float(r[c]) for r in per_q])
    summary = {"split": split, "n": len(qs), "by_type": dict(Counter(q["type"] for q in qs)), "chunks": len(chunks), "index_build_s": round(build_s, 1),
               "rel_commit": head, "retrievers": {}, "tests": {}, "cost": {}}
    for name in R:
        m, lo, hi = metrics.bootstrap_ci(col(f"{name}|ndcg@10"))
        summary["retrievers"][name] = {"ndcg@10": [m, lo, hi], "mrr": float(col(f"{name}|mrr").mean()),
                                       "p50_ms": float(np.median(lat[name])), "p95_ms": float(np.quantile(lat[name], 0.95))}
        summary["cost"][name] = {str(k): {"hit_rate": float(col(f"{name}|hit@{k}").mean()), "hit_ci": list(metrics.bootstrap_ci(col(f"{name}|hit@{k}"))[1:]),
                                          "words": float(col(f"{name}|words@{k}").mean())} for k in C.KS}
        summary["retrievers"][name]["by_type"] = {t: float(np.mean([float(r[f"{name}|ndcg@10"]) for r in per_q if r["type"] == t])) for t in sorted(summary["by_type"])}
    pv = {}
    for h, a, b in PAIRS:
        d = col(f"{a}|ndcg@10") - col(f"{b}|ndcg@10")
        m, lo, hi = metrics.bootstrap_ci(d)
        pv[h] = metrics.paired_p(d)
        summary["tests"][h] = {"a": a, "b": b, "diff": m, "ci": [lo, hi], "p": pv[h]}
    for h, ok in metrics.holm(pv).items():
        summary["tests"][h]["holm"] = bool(ok)
        summary["tests"][h]["supported"] = bool(ok and summary["tests"][h]["ci"][0] > 0)
    summary["lexical_overlap"] = {t: float(np.mean([r["lexical_overlap"] for r in per_q if r["type"] == t])) for t in sorted(summary["by_type"])}
    summary["lexical_overlap"]["all"] = float(np.mean([r["lexical_overlap"] for r in per_q]))
    # read-through material: every question the best-ranked method missed in its top 10
    by_chunk = {c["chunk_id"]: c for c in chunks}
    misses = []
    for q, rk, row in zip(qs, rankings, per_q):
        for name in R:
            if not row[f"{name}|rank"] or int(row[f"{name}|rank"]) > 10:
                top = by_chunk[rk[name][0]]
                same = top["doc_id"] == q["doc_id"]
                misses.append({"qid": q["qid"], "retriever": name, "type": q["type"], "gold_rank_in_top20": row[f"{name}|rank"],
                               "top1": "right article, wrong passage" if same else ("same section" if docs[top["doc_id"]]["section"] == docs[q["doc_id"]]["section"] else "other section"),
                               "gold_title": docs[q["doc_id"]]["title"], "top1_title": docs[top["doc_id"]]["title"], "question": q["question"]})
    with open(out / "misses.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(misses[0]) if misses else ["qid"]); w.writeheader(); w.writerows(misses)
    summary["misses_top10"] = {name: dict(Counter(m["top1"] for m in misses if m["retriever"] == name)) for name in R}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("split", "n", "tests")}, indent=1))
    for name in R:
        s = summary["retrievers"][name]
        print(f"{name:14s} ndcg@10 {s['ndcg@10'][0]:.3f} [{s['ndcg@10'][1]:.3f}, {s['ndcg@10'][2]:.3f}]  p50 {s['p50_ms']:.0f} ms  " +
              "  ".join(f"hit@{k} {summary['cost'][name][str(k)]['hit_rate']:.3f} ({summary['cost'][name][str(k)]['words']:.0f}w)" for k in C.KS))


if __name__ == "__main__":
    main(sys.argv[1])
