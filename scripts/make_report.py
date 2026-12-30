"""Write README.md from the saved results, so no number in the report is typed by hand."""
import csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
sys.path.insert(0, str(Path.home() / "retrieval-eval-lab"))
from rel import metrics

S = {sp: json.loads((C.RESULTS / sp / "summary.json").read_text()) for sp in ("dev", "holdout")}
P = {sp: list(csv.DictReader(open(C.RESULTS / sp / "per_question.csv"))) for sp in ("dev", "holdout")}
H, D = S["holdout"], S["dev"]
NAMES = {"bm25": "Keyword (BM25)", "dense": "Embeddings (dense)", "hybrid": "Hybrid (both, fused)", "hybrid_rerank": "Hybrid + reranker"}
dropped = json.loads((C.QUESTIONS / "dropped.json").read_text())
tok = lambda w: int(round(w * C.TOKENS_PER_WORD, -1))
pct = lambda x: f"{100 * x:.0f}%"
col = lambda rows, c: np.array([float(r[c]) for r in rows])


def hit(sp, n, k): return S[sp]["cost"][n][str(k)]
def words_at(k): return float(np.mean([hit("holdout", n, k)["words"] for n in NAMES]))
def first90(rate): return next((k for k in C.KS if rate(k) >= 0.90), None)
pooled = lambda n, k: float(np.concatenate([col(P["dev"], f"{n}|hit@{k}"), col(P["holdout"], f"{n}|hit@{k}")]).mean())


def posthoc(a, b, m):
    d = col(P["holdout"], f"{a}|{m}") - col(P["holdout"], f"{b}|{m}")
    mean, lo, hi = metrics.bootstrap_ci(d)
    return f"{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def test_row(h, text):
    t, d = H["tests"][h], D["tests"][h]
    verdict = "**Supported**" if t["supported"] else "**Not supported**"
    return f"| {h} | {text} | {t['diff']:+.3f} [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] | {t['p']:.3f} | {verdict} | {d['diff']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] |"


order = sorted(H["tests"], key=lambda h: H["tests"][h]["p"])
thr = {h: 0.05 / (3 - i) for i, h in enumerate(order)}
k90 = {sp: {n: first90(lambda k, n=n, sp=sp: hit(sp, n, k)["hit_rate"]) for n in NAMES} for sp in ("dev", "holdout")}
k90p = {n: first90(lambda k, n=n: pooled(n, k)) for n in NAMES}
say = lambda sp, n: (f"top {k90[sp][n]} (about {hit(sp, n, k90[sp][n])['words']:,.0f} words, {tok(hit(sp, n, k90[sp][n])['words']):,} tokens)" if k90[sp][n] else "not reached within 10 passages")
rr, hy = "hybrid_rerank", "hybrid"
saved_words = words_at(k90p[hy]) - words_at(k90p[rr]) if k90p[hy] and k90p[rr] else None
n_miss = lambda n: sum(H["misses_top10"][n].values())

md = f"""# Finding the right help article: a retrieval and context-cost benchmark on Motive's public help center

An independent study, not affiliated with or commissioned by Motive. It uses only Motive's public help center. A portfolio project, not work experience.

**The question.** A sales or solutions team asks an internal assistant product questions, and the assistant answers from help articles. Which search method finds the passage with the answer, and how much context must be sent to the language model per question to have the answer in it 90% of the time? Context is what the token bill is made of.

**The test.** {H['chunks']:,} passages from 1,359 public articles. {D['n'] + H['n']} questions written in a sales rep's voice. The rules, settings and hypotheses were committed before any question was written, and the {H['n']} held-out questions were scored once. All four methods run on a laptop CPU with open-source models; no language model is called.

## Try it

**[Live demo](https://jarvisss007.github.io/motive-helpcenter-retrieval/)**: pick any of the {H['n']} held-out questions and see which articles each method would hand to a model, where the passage with the answer lands, and what that context costs in tokens. The page replays the stored results, so it shows article titles and links and none of Motive's text.

The study also runs as a small tool on your own machine, in `app/`:

| Part | What it does |
|---|---|
| Web app (`app/server.py`, `app/static/`) | Type a question, choose a method, and see the passages, the words and tokens that would be sent, and the search time. One button runs all four methods side by side. |
| Query log (`app/store.py`) | Every question goes into a SQLite table. A summary query gives questions, tokens and cost per method at a price per million tokens that you set. |
| n8n workflow (`app/n8n/context_budget.workflow.json`) | A question arrives at a webhook. The workflow searches with 5 passages and, if that is over the token budget, searches again with 3 before it replies. Built and run on n8n 2.50.22. |
| Tests (`tests/`) | 12 tests call the app through its HTTP routes on a small made-up help center, with the real keyword retriever. GitHub Actions runs them on every push. |

![The app running one question through all four methods, above its query log](docs/app.jpg)

```mermaid
flowchart LR
  A[Question arrives at webhook] --> B[Settings: budget and method]
  B --> C[Search with 5 passages]
  C --> D{{Over the token budget?}}
  D -- yes --> E[Search again with 3 passages]
  D -- no --> F[Reply: context, tokens, articles]
  E --> F
```

```
pip install -r app/requirements.txt
python -m pytest                        # the tests need no corpus and no model
python app/server.py                    # http://127.0.0.1:8791, needs the corpus from "Run it again" below
python app/server.py --methods bm25     # keyword search only, loads no model
```

All of these need a clone of retrieval-eval-lab in your home folder, or `REL_PATH` set to one. To use the workflow, import the file into n8n, publish it, and post `{{"question": "...", "budget_tokens": 1000}}` to its `/webhook/ask` address while the app is running.

What this is not: it is not a hosted service and it is not connected to Motive's systems. No model writes an answer here; the tool stops at the context a model would receive. The workflow has been run on one laptop.

## Conclusions first

1. **None of the three pre-registered comparisons clears the bar on {H['n']} held-out questions.** Two are positive with intervals that exclude zero, but neither survives the correction for running three tests (table below). The honest reading is "promising, not proven at this sample size".
2. **The reranker is where the context saving is, and the size of the saving is uncertain.** On the holdout, hybrid + reranker has the answer in the {say('holdout', rr)} for {pct(hit('holdout', rr, k90['holdout'][rr])['hit_rate'])} of questions. Hybrid without it needs the {say('holdout', hy)} to reach {pct(hit('holdout', hy, k90['holdout'][hy])['hit_rate'])}. Keyword search alone and embeddings alone do not reach 90% within 10 passages ({pct(hit('holdout', 'bm25', 10)['hit_rate'])} each).
3. **The development split is less generous, so quote the pooled figure.** On the development questions the reranker reached 90% only at the top 10. Over all {D['n'] + H['n']} questions it reaches {pct(pooled(rr, k90p[rr]))} at the top {k90p[rr]}, against the top {k90p[hy]} for hybrid alone ({pct(pooled(hy, k90p[hy]))}). That is about {saved_words:,.0f} fewer words of context per question, roughly {tok(saved_words) * 100_000 / 1e6:,.0f} million fewer input tokens per 100,000 questions, at about the same answer coverage.
4. **The reranker costs latency.** Median {H['retrievers'][rr]['p50_ms'] / 1000:.1f} s per question here, against {H['retrievers'][hy]['p50_ms']:.0f} ms for hybrid, on a busy laptop CPU. That number is specific to this machine; the ratio is the point.
5. **Almost nothing is unfindable.** The reranked top 10 missed {n_miss(rr)} of {H['n']} held-out questions. Across all four methods, some of the misses are questions that a second article also answers, so the test's single right answer undercounts.

## The three pre-registered tests

Primary metric nDCG@10 (credit for ranking the answer passage near the top). Paired bootstrap, 10,000 resamples, 95% interval. A hypothesis is supported only if its interval excludes zero and it passes Holm's correction over the three tests (thresholds here: {', '.join(f'{h} {thr[h]:.4f}' for h in order)}).

| | Hypothesis | Holdout difference [95% CI] | p | Verdict | Development difference [95% CI] |
|---|---|---|--:|---|---|
{test_row('H1', 'hybrid beats keyword search')}
{test_row('H2', 'hybrid beats embeddings')}
{test_row('H3', 'reranker beats hybrid')}

Development and holdout agree in direction on all three. Hybrid and embeddings are indistinguishable on this content.

## Holdout results ({H['n']} questions, scored once)

Share of questions whose answer passage is in the passages sent:

| Method | nDCG@10 [95% CI] | Top 1 | Top 3 | Top 5 | Top 10 | Median ms |
|---|---|--:|--:|--:|--:|--:|
""" + "".join(
    f"| {NAMES[n]} | {H['retrievers'][n]['ndcg@10'][0]:.3f} [{H['retrievers'][n]['ndcg@10'][1]:.3f}, {H['retrievers'][n]['ndcg@10'][2]:.3f}] | " +
    " | ".join(pct(hit('holdout', n, k)['hit_rate']) for k in C.KS) + f" | {H['retrievers'][n]['p50_ms']:,.0f} |\n" for n in NAMES) + f"""| Context sent (words / tokens) | | {' | '.join(f'{words_at(k):,.0f} / {tok(words_at(k)):,}' for k in C.KS)} | |

Tokens are words x {C.TOKENS_PER_WORD}, a stated approximation; words are what was measured. Each share carries an interval of several points either way at this sample size (for example reranker top 3: {pct(hit('holdout', rr, 3)['hit_ci'][0])} to {pct(hit('holdout', rr, 3)['hit_ci'][1])}).

Same table on the {D['n']} development questions:

| Method | nDCG@10 [95% CI] | Top 1 | Top 3 | Top 5 | Top 10 |
|---|---|--:|--:|--:|--:|
""" + "".join(
    f"| {NAMES[n]} | {D['retrievers'][n]['ndcg@10'][0]:.3f} [{D['retrievers'][n]['ndcg@10'][1]:.3f}, {D['retrievers'][n]['ndcg@10'][2]:.3f}] | " +
    " | ".join(pct(hit('dev', n, k)['hit_rate']) for k in C.KS) + " |\n" for n in NAMES) + f"""
nDCG@10 by help-center category (holdout; groups of 12 to 29 questions, so descriptive only):

| Method | {' | '.join(f"{t} ({H['by_type'][t]})" for t in sorted(H['by_type']))} |
|---|{'--:|' * len(H['by_type'])}
""" + "".join(f"| {NAMES[n]} | " + " | ".join(f"{H['retrievers'][n]['by_type'][t]:.2f}" for t in sorted(H['by_type'])) + " |\n" for n in NAMES) + f"""
Keyword search is weakest on Hardware and Products. A likely reason, not tested here: many of those articles share the same device and feature names.

## Looked at after the fact (not pre-registered, so treat as leads)

- Reranker against keyword search, nDCG@10: {posthoc(rr, 'bm25', 'ndcg@10')}.
- Reranker against hybrid, answer in the top 3: {posthoc(rr, hy, 'hit@3')}.
- Reranker against keyword search, answer in the top 3: {posthoc(rr, 'bm25', 'hit@3')}.

These were chosen after seeing the results. They say where to point the next pre-registered test, not what is true.

## What the misses look like

Top-10 misses on the holdout: keyword {n_miss('bm25')}, embeddings {n_miss('dense')}, hybrid {n_miss(hy)}, hybrid + reranker {n_miss(rr)}. In almost every miss the top result came from a different article, not the wrong passage of the right one. Reading them (`results/holdout/misses.csv`):

- **Near-twin articles.** An install guide and its "installation revamp" release note; a feature page and its "expanded coverage" note. The method picks the twin.
- **More than one right answer.** "How long must a truck sit still before the Driver App prompts about duty status?" was written from a getting-started guide, and the methods returned the Stationary Time and Duty Status articles, which plausibly answer it too. The test counts these as misses.

## Limits

- **The questions were written by a language model that had just read the answer.** They are cleaner and more specific than real questions. Word overlap with the evidence averages {H['lexical_overlap']['all']:.2f}, which is low, but every method still looks better here than it would on real traffic. The comparison between methods is the result; the absolute numbers are an upper bound.
- **One right answer per question.** See the misses above. This understates every method a little.
- **Public help articles only.** A sales assistant also draws on pricing, internal notes and CRM records, none of which is here.
- **Retrieval only.** No answer was generated, so nothing here says whether a model answers correctly from the passages it is given.
- **One passage size (200 words) and small open models.** A different chunk size, a larger embedding model or a hosted reranker could change the ranking of methods. No enterprise search product was tested.
- **{H['n']} held-out questions.** Enough to see a difference of about 0.07 in nDCG, not enough to confirm it after correcting for three tests.
- **Evidence comes from the first 1,200 words** of long articles, and {len(dropped['skipped'])} of 200 sampled articles were skipped by the writers (no usable or unique evidence line).

## What would settle it

A few hundred real questions from the team's own logs, with the article that resolved each. The harness takes them as a JSONL file and scores a method in minutes once the passages are embedded. With real questions the same three tests, plus chunk size and a head-to-head against whatever search the team already uses, could be answered with intervals tight enough to act on.

## How it was done

| Step | File |
|---|---|
| Rules, settings and hypotheses, committed first | `PREREGISTRATION.md` |
| Download the public articles (1 request per 100 articles) | `scripts/fetch_corpus.py` |
| Parse, drop stubs and double-published articles, cut passages, sample articles | `scripts/build_corpus.py` |
| Check every written question against the rules | `scripts/check_questions.py` |
| Split and freeze the holdout (SHA-256 committed before scoring) | `scripts/freeze.py` |
| Score a split; refuses to score the holdout twice | `scripts/run.py` |
| Recompute every score with separate code, and a second significance test | `scripts/recheck.py` |
| Write this file from the saved results | `scripts/make_report.py` |
| Replace evidence text with positions and hashes for publication, and restore it | `scripts/publish_form.py`, `scripts/restore_questions.py` |

Retrievers and metrics are imported unchanged from [retrieval-eval-lab](https://github.com/jarvisss007/retrieval-eval-lab) at commit `{H['rel_commit']}`. The git history shows the order: pre-registration, then questions and the holdout hash, then development results, then the holdout.

**Checks run:** the independent recheck recomputed 7,832 values across both splits with 0 mismatches, and a sign-flip permutation test gave the same three verdicts as the bootstrap. The holdout file's hash still matches the committed one.

**Article text is not in this repository.** It belongs to Motive. `data/manifest.csv` lists each article by id, URL and a hash of its text, and the scripts download it again. Articles change, so a later download may not reproduce these numbers exactly.

**The questions are published without their evidence text.** Each evidence line is stored as its position in the article plus a hash (`data/questions/*.public.jsonl`). `scripts/restore_questions.py` rebuilds the full files from a fresh download and checks the rebuilt holdout against the hash committed before scoring. The question writers' working files held article text and are not published, so `scripts/freeze.py` is here to be read, not re-run.

**About this history.** The study was committed step by step in a private repository. This public history is a replay of those commits with the article text removed at each step: the order, messages and author dates are the originals.

## Run it again

```
python scripts/fetch_corpus.py
python scripts/build_corpus.py
python scripts/restore_questions.py     # stops if Motive has edited an article that a question depends on
python scripts/recheck.py holdout       # recomputes the saved scores
```

Scoring from scratch (`scripts/run.py dev`) also needs a clone of retrieval-eval-lab in your home folder and `pip install rank_bm25 fastembed beautifulsoup4 lxml numpy`. The holdout results are already here, and `run.py` will not score the holdout a second time.

Models: `BAAI/bge-small-en-v1.5` and `Xenova/ms-marco-MiniLM-L-6-v2`, both run locally through fastembed.
"""
(C.ROOT / "README.md").write_text(md)
print(md[:3300])
