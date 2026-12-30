"""Parse the downloaded articles, drop stubs and double-published articles, cut chunks, and sample the
articles that question writers will see. Deterministic: same input, same output.
"""
import hashlib, json, random, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))      # so `python -I` still finds config.py
from collections import Counter, defaultdict
from bs4 import BeautifulSoup
import config as C

WORD_RE = re.compile(r"\S+")
TOK_RE = re.compile(r"[a-z0-9]+")


def parse(body):
    soup = BeautifulSoup(body or "", "lxml")
    for t in soup(["script", "style"]):
        t.decompose()
    lines = [re.sub(r"\s+", " ", l).strip() for l in soup.get_text("\n").split("\n")]
    return "\n".join(l for l in lines if l)


def norm_title(t):
    return " ".join(TOK_RE.findall(t.lower()))


def main():
    arts = json.loads((C.RAW / "articles.json").read_text())
    secs = {s["id"]: s for s in json.loads((C.RAW / "sections.json").read_text())}
    cats = {c["id"]: c["name"].strip() for c in json.loads((C.RAW / "categories.json").read_text())}
    docs, excluded = [], []
    for a in sorted(arts, key=lambda a: a["id"]):
        text = parse(a.get("body"))
        sec = secs.get(a["section_id"], {})
        cat = cats.get(sec.get("category_id"), "Unknown")
        d = {"doc_id": f"hc-{a['id']}", "title": a["title"].strip(), "category": cat, "section": (sec.get("name") or "").strip(),
             "url": a["html_url"], "updated_at": a["updated_at"][:10], "words": len(WORD_RE.findall(text)), "text": text}
        if d["words"] < C.MIN_WORDS:
            excluded.append((d["doc_id"], "stub", d["title"]))
        else:
            docs.append(d)
    # double-published articles: identical text, or same title with near-identical words
    seen_hash, by_title, keep, same_title_diff = {}, defaultdict(list), [], set()
    for d in docs:
        h = hashlib.sha256(d["text"].encode()).hexdigest()
        toks = set(TOK_RE.findall(d["text"].lower()))
        if h in seen_hash:
            excluded.append((d["doc_id"], f"identical text to {seen_hash[h]}", d["title"]))
            continue
        dup = next((o for o, ot in by_title[norm_title(d["title"])] if len(toks & ot) / max(1, len(toks | ot)) >= C.DUP_JACCARD), None)
        if dup:
            excluded.append((d["doc_id"], f"same title, near-identical to {dup}", d["title"]))
            continue
        seen_hash[h] = d["doc_id"]
        by_title[norm_title(d["title"])].append((d["doc_id"], toks))
        keep.append(d)
    for t, group in by_title.items():
        if len(group) > 1:
            same_title_diff.update(g[0] for g in group)
    # chunks
    chunks = []
    for d in keep:
        spans = [(m.start(), m.end()) for m in WORD_RE.finditer(d["text"])]
        header = f"Motive Help Center | {d['category']} > {d['section']} | {d['title']}\n"
        i, n = 0, 0
        while i < len(spans):
            w = spans[i:i + C.CHUNK_WORDS]
            chunks.append({"chunk_id": f"{d['doc_id']}#{n}", "doc_id": d["doc_id"], "start": w[0][0], "end": w[-1][1],
                           "words": len(w), "index_text": header + d["text"][w[0][0]:w[-1][1]]})
            n += 1
            if i + C.CHUNK_WORDS >= len(spans):
                break
            i += C.CHUNK_WORDS - C.OVERLAP_WORDS
    C.CORPUS.mkdir(parents=True, exist_ok=True)
    (C.CORPUS / "docs.jsonl").write_text("".join(json.dumps(d) + "\n" for d in keep))
    (C.CORPUS / "chunks.jsonl").write_text("".join(json.dumps(c) + "\n" for c in chunks))
    # committed: which articles are in the corpus (ids and URLs only, no text) and which were left out
    C.QUESTIONS.mkdir(parents=True, exist_ok=True)
    (C.ROOT / "data" / "manifest.csv").write_text("doc_id,category,words,updated_at,text_sha256_16,url\n" + "".join(
        f"{d['doc_id']},{d['category']},{d['words']},{d['updated_at']},{hashlib.sha256(d['text'].encode()).hexdigest()[:16]},{d['url']}\n" for d in keep))
    (C.ROOT / "data" / "excluded.csv").write_text("doc_id,reason\n" + "".join(f"{i},{r}\n" for i, r, _ in excluded))
    # sample articles for the writers
    rng = random.Random(C.SEED)
    strata = defaultdict(list)
    for d in keep:
        if d["doc_id"] in same_title_diff or d["words"] < 80:
            continue
        strata[d["category"] if d["category"] in C.SAMPLE else "Other"].append(d)
    picked = []
    for s, n in C.SAMPLE.items():
        pool = sorted(strata[s], key=lambda d: d["doc_id"])
        rng.shuffle(pool)
        picked += [{**d, "stratum": s} for d in pool[:n]]
    rng.shuffle(picked)
    for b in range(C.BATCHES):
        rows = picked[b::C.BATCHES]
        out = []
        for d in rows:
            spans = [(m.start(), m.end()) for m in WORD_RE.finditer(d["text"])]
            cut = spans[min(len(spans), C.WRITER_MAX_WORDS) - 1][1]
            out.append({"doc_id": d["doc_id"], "stratum": d["stratum"], "title": d["title"], "section": d["section"],
                        "truncated": len(spans) > C.WRITER_MAX_WORDS, "text": d["text"][:cut]})
        (C.CORPUS / f"batch_{b + 1}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    print(f"articles downloaded {len(arts)} | kept {len(keep)} | excluded {len(excluded)} {dict(Counter(r.split(' to ')[0].split(',')[0] for _, r, _ in excluded))}")
    print(f"same title but different content (kept in corpus, not sampled for questions): {len(same_title_diff)}")
    print(f"chunks {len(chunks)} | words in corpus {sum(d['words'] for d in keep):,}")
    print("sampled for writers:", dict(Counter(p["stratum"] for p in picked)), "| truncated for the writer:", sum(p["words"] > C.WRITER_MAX_WORDS for p in picked))
    print("batch sizes (words):", [sum(len(json.loads(l)["text"].split()) for l in (C.CORPUS / f"batch_{b+1}.jsonl").read_text().splitlines()) for b in range(C.BATCHES)])


if __name__ == "__main__":
    main()
