# Finding the right help article: a retrieval and context-cost benchmark on Motive's public help center

An independent study, not affiliated with or commissioned by Motive. It uses only Motive's public help center. A portfolio project, not work experience.

**The question.** A sales or solutions team asks an internal assistant product questions, and the assistant answers from help articles. Which search method finds the passage with the answer, and how much context must be sent to the language model per question to have the answer in it 90% of the time? Context is what the token bill is made of.

**The test.** 4,981 passages from 1,359 public articles. 194 questions written in a sales rep's voice. The rules, settings and hypotheses were committed before any question was written, and the 96 held-out questions were scored once. All four methods run on a laptop CPU with open-source models; no language model is called.

## Try it

**[Live demo](https://jarvisss007.github.io/motive-helpcenter-retrieval/)**: pick any of the 96 held-out questions and see which articles each method would hand to a model, where the passage with the answer lands, and what that context costs in tokens. The page replays the stored results, so it shows article titles and links and none of Motive's text.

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
  C --> D{Over the token budget?}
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

All of these need a clone of retrieval-eval-lab in your home folder, or `REL_PATH` set to one. To use the workflow, import the file into n8n, publish it, and post `{"question": "...", "budget_tokens": 1000}` to its `/webhook/ask` address while the app is running.

What this is not: it is not a hosted service and it is not connected to Motive's systems. No model writes an answer here; the tool stops at the context a model would receive. The workflow has been run on one laptop.

## Conclusions first

1. **None of the three pre-registered comparisons clears the bar on 96 held-out questions.** Two are positive with intervals that exclude zero, but neither survives the correction for running three tests (table below). The honest reading is "promising, not proven at this sample size".
2. **The reranker is where the context saving is, and the size of the saving is uncertain.** On the holdout, hybrid + reranker has the answer in the top 3 (about 573 words, 760 tokens) for 91% of questions. Hybrid without it needs the top 10 (about 1,976 words, 2,630 tokens) to reach 92%. Keyword search alone and embeddings alone do not reach 90% within 10 passages (89% each).
3. **The development split is less generous, so quote the pooled figure.** On the development questions the reranker reached 90% only at the top 10. Over all 194 questions it reaches 91% at the top 5, against the top 10 for hybrid alone (91%). That is about 989 fewer words of context per question, roughly 132 million fewer input tokens per 100,000 questions, at about the same answer coverage.
4. **The reranker costs latency.** Median 3.1 s per question here, against 89 ms for hybrid, on a busy laptop CPU. That number is specific to this machine; the ratio is the point.
5. **Almost nothing is unfindable.** The reranked top 10 missed 2 of 96 held-out questions. Across all four methods, some of the misses are questions that a second article also answers, so the test's single right answer undercounts.

## The three pre-registered tests

Primary metric nDCG@10 (credit for ranking the answer passage near the top). Paired bootstrap, 10,000 resamples, 95% interval. A hypothesis is supported only if its interval excludes zero and it passes Holm's correction over the three tests (thresholds here: H1 0.0167, H3 0.0250, H2 0.0500).

| | Hypothesis | Holdout difference [95% CI] | p | Verdict | Development difference [95% CI] |
|---|---|---|--:|---|---|
| H1 | hybrid beats keyword search | +0.068 [+0.011, +0.125] | 0.018 | **Not supported** | +0.061 [+0.007, +0.112] |
| H2 | hybrid beats embeddings | +0.009 [-0.049, +0.063] | 0.762 | **Not supported** | +0.018 [-0.030, +0.068] |
| H3 | reranker beats hybrid | +0.067 [+0.005, +0.132] | 0.039 | **Not supported** | +0.040 [-0.010, +0.091] |

Development and holdout agree in direction on all three. Hybrid and embeddings are indistinguishable on this content.

## Holdout results (96 questions, scored once)

Share of questions whose answer passage is in the passages sent:

| Method | nDCG@10 [95% CI] | Top 1 | Top 3 | Top 5 | Top 10 | Median ms |
|---|---|--:|--:|--:|--:|--:|
| Keyword (BM25) | 0.680 [0.610, 0.748] | 48% | 72% | 78% | 89% | 23 |
| Embeddings (dense) | 0.740 [0.668, 0.807] | 58% | 76% | 83% | 89% | 43 |
| Hybrid (both, fused) | 0.749 [0.678, 0.813] | 58% | 78% | 84% | 92% | 89 |
| Hybrid + reranker | 0.816 [0.765, 0.865] | 61% | 91% | 94% | 98% | 3,143 |
| Context sent (words / tokens) | | 195 / 260 | 583 / 780 | 978 / 1,300 | 1,967 / 2,620 | |

Tokens are words x 1.33, a stated approximation; words are what was measured. Each share carries an interval of several points either way at this sample size (for example reranker top 3: 84% to 96%).

Same table on the 98 development questions:

| Method | nDCG@10 [95% CI] | Top 1 | Top 3 | Top 5 | Top 10 |
|---|---|--:|--:|--:|--:|
| Keyword (BM25) | 0.648 [0.570, 0.722] | 48% | 64% | 69% | 85% |
| Embeddings (dense) | 0.690 [0.618, 0.759] | 52% | 69% | 82% | 89% |
| Hybrid (both, fused) | 0.709 [0.639, 0.774] | 52% | 74% | 82% | 90% |
| Hybrid + reranker | 0.749 [0.687, 0.807] | 55% | 79% | 88% | 95% |

nDCG@10 by help-center category (holdout; groups of 12 to 29 questions, so descriptive only):

| Method | Hardware (12) | Other (15) | Partners & Integrations (20) | Products (29) | Release Notes (20) |
|---|--:|--:|--:|--:|--:|
| Keyword (BM25) | 0.52 | 0.78 | 0.86 | 0.55 | 0.71 |
| Embeddings (dense) | 0.78 | 0.60 | 0.93 | 0.59 | 0.85 |
| Hybrid (both, fused) | 0.69 | 0.69 | 0.94 | 0.60 | 0.85 |
| Hybrid + reranker | 0.78 | 0.77 | 0.89 | 0.76 | 0.87 |

Keyword search is weakest on Hardware and Products. A likely reason, not tested here: many of those articles share the same device and feature names.

## Looked at after the fact (not pre-registered, so treat as leads)

- Reranker against keyword search, nDCG@10: +0.135 [+0.063, +0.211].
- Reranker against hybrid, answer in the top 3: +0.125 [+0.042, +0.208].
- Reranker against keyword search, answer in the top 3: +0.188 [+0.094, +0.281].

These were chosen after seeing the results. They say where to point the next pre-registered test, not what is true.

## What the misses look like

Top-10 misses on the holdout: keyword 11, embeddings 11, hybrid 8, hybrid + reranker 2. In almost every miss the top result came from a different article, not the wrong passage of the right one. Reading them (`results/holdout/misses.csv`):

- **Near-twin articles.** An install guide and its "installation revamp" release note; a feature page and its "expanded coverage" note. The method picks the twin.
- **More than one right answer.** "How long must a truck sit still before the Driver App prompts about duty status?" was written from a getting-started guide, and the methods returned the Stationary Time and Duty Status articles, which plausibly answer it too. The test counts these as misses.

## Limits

- **The questions were written by a language model that had just read the answer.** They are cleaner and more specific than real questions. Word overlap with the evidence averages 0.32, which is low, but every method still looks better here than it would on real traffic. The comparison between methods is the result; the absolute numbers are an upper bound.
- **One right answer per question.** See the misses above. This understates every method a little.
- **Public help articles only.** A sales assistant also draws on pricing, internal notes and CRM records, none of which is here.
- **Retrieval only.** No answer was generated, so nothing here says whether a model answers correctly from the passages it is given.
- **One passage size (200 words) and small open models.** A different chunk size, a larger embedding model or a hosted reranker could change the ranking of methods. No enterprise search product was tested.
- **96 held-out questions.** Enough to see a difference of about 0.07 in nDCG, not enough to confirm it after correcting for three tests.
- **Evidence comes from the first 1,200 words** of long articles, and 6 of 200 sampled articles were skipped by the writers (no usable or unique evidence line).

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

Retrievers and metrics are imported unchanged from [retrieval-eval-lab](https://github.com/jarvisss007/retrieval-eval-lab) at commit `34093ea`. The git history shows the order: pre-registration, then questions and the holdout hash, then development results, then the holdout.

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
