"""Independent recheck of the scoring. Shares no code with run.py or retrieval-eval-lab's metrics.
It reads the saved rankings, finds each question's evidence in the article text itself, and recomputes
hit@k, nDCG@10, MRR and words of context; then tests the three hypotheses a second way (sign-flip permutation).
Usage: python -I scripts/recheck.py dev|holdout
"""
import csv, json, math, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
split = sys.argv[1]
docs = {}
for line in (ROOT / "data/corpus/docs.jsonl").read_text().splitlines():
    d = json.loads(line); docs[d["doc_id"]] = d["text"]
chunk = {}
for line in (ROOT / "data/corpus/chunks.jsonl").read_text().splitlines():
    c = json.loads(line); chunk[c["chunk_id"]] = (c["doc_id"], c["start"], c["end"], len(c["index_text"].split()))
qs = {}
for line in (ROOT / f"data/questions/{split}.jsonl").read_text().splitlines():
    q = json.loads(line); qs[q["qid"]] = q
saved = {r["qid"]: r for r in csv.DictReader(open(ROOT / f"results/{split}/per_question.csv"))}
names = ["bm25", "dense", "hybrid", "hybrid_rerank"]
mine, checks, bad = {n: [] for n in names}, 0, []
order = []
for line in (ROOT / f"results/{split}/rankings.jsonl").read_text().splitlines():
    rk = json.loads(line); q = qs[rk["qid"]]; order.append(rk["qid"])
    doc, quote = q["spans"][0]["doc_id"], q["spans"][0]["quote"]
    a = docs[doc].index(quote); b = a + len(quote)
    need = max(1, min(0.5 * len(quote), 200))
    for n in names:
        rank = None
        for i, cid in enumerate(rk[n], 1):
            d, s, e, _ = chunk[cid]
            if d == doc and min(e, b) - max(s, a) >= need:
                rank = i; break
        row = {"rank": rank, "ndcg": 1 / math.log2(rank + 1) if rank and rank <= 10 else 0.0, "mrr": 1 / rank if rank else 0.0}
        for k in (1, 3, 5, 10):
            row[f"hit{k}"] = 1.0 if rank and rank <= k else 0.0
            row[f"w{k}"] = sum(chunk[c][3] for c in rk[n][:k])
        mine[n].append(row)
        s = saved[rk["qid"]]
        pairs = [(row["ndcg"], float(s[f"{n}|ndcg@10"])), (row["mrr"], float(s[f"{n}|mrr"]))] + \
                [(row[f"hit{k}"], float(s[f"{n}|hit@{k}"])) for k in (1, 3, 5, 10)] + [(row[f"w{k}"], float(s[f"{n}|words@{k}"])) for k in (1, 3, 5, 10)]
        for x, y in pairs:
            checks += 1
            if abs(x - y) > 1e-9: bad.append((rk["qid"], n, x, y))
summ = json.loads((ROOT / f"results/{split}/summary.json").read_text())
mean = lambda v: sum(v) / len(v)
for n in names:
    for mine_v, theirs in [(mean([r["ndcg"] for r in mine[n]]), summ["retrievers"][n]["ndcg@10"][0])] + \
                          [(mean([r[f"hit{k}"] for r in mine[n]]), summ["cost"][n][str(k)]["hit_rate"]) for k in (1, 3, 5, 10)] + \
                          [(mean([r[f"w{k}"] for r in mine[n]]), summ["cost"][n][str(k)]["words"]) for k in (1, 3, 5, 10)]:
        checks += 1
        if abs(mine_v - theirs) > 1e-9: bad.append(("summary", n, mine_v, theirs))
print(f"{split}: {len(order)} questions, {checks} values recomputed, {len(bad)} mismatches")
for b in bad[:10]: print("  MISMATCH", b)
rng = random.Random(7)
print("second test of each hypothesis (sign-flip permutation, 20,000 draws):")
ps = {}
for h, a, b in [("H1", "hybrid", "bm25"), ("H2", "hybrid", "dense"), ("H3", "hybrid_rerank", "hybrid")]:
    d = [x["ndcg"] - y["ndcg"] for x, y in zip(mine[a], mine[b])]
    obs = abs(mean(d)); ge = sum(abs(mean([v if rng.random() < .5 else -v for v in d])) >= obs for _ in range(20000))
    ps[h] = (ge + 1) / 20001
    print(f"  {h} {a} - {b}: diff {mean(d):+.4f} (run.py {summ['tests'][h]['diff']:+.4f}), permutation p {ps[h]:.4f} (bootstrap p {summ['tests'][h]['p']:.4f}), non-zero pairs {sum(v != 0 for v in d)}")
srt = sorted(ps, key=ps.get); ok = True
for i, h in enumerate(srt):
    ok = ok and ps[h] <= 0.05 / (3 - i)
    print(f"  Holm {h}: p {ps[h]:.4f} vs threshold {0.05 / (3 - i):.4f} -> {'passes' if ok else 'fails'} (run.py: {'passes' if summ['tests'][h]['holm'] else 'fails'})")
sys.exit(1 if bad else 0)
