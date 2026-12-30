# Pre-registration

Written and committed before any question was written and before any retriever was scored.
The commit that adds `data/questions/holdout.sha256` is the freeze point; `git log` shows it comes before every file in `results/`.

## Question

A sales or solutions team asks an internal assistant product questions, and the assistant answers from the company's help articles.
On Motive's public help center:

1. Which retrieval method finds the passage that holds the answer most often: keyword search (BM25), embedding search (dense), both fused (hybrid), or hybrid with a reranker?
2. How much context has to be sent to the language model per question to have the answer in it 90% of the time? Context is what the token bill is made of.

## Data

- Corpus: every English article returned by the help center's public API on 2026-12-30 UTC (`scripts/fetch_corpus.py`): 1,410 articles.
  Left out by `scripts/build_corpus.py`: 44 stubs under 40 words and 7 articles published twice (identical text, or same title with at least 80% of the same words). 1,359 articles remain, 736,036 words, 4,981 passages. `data/manifest.csv` lists them by id, URL and a hash of the text. `data/excluded.csv` lists what was left out.
- The article text is Motive's and is not stored in this repository. The scripts download it again.
- Passages: 200-word windows with 40 words of overlap, each headed by category, section and article title. One chunker only; chunking is not under test.
- Questions: 200 articles sampled with seed 20261229, stratified by help-center category (Products 60, Partners & Integrations 40, Release Notes 40, Hardware 30, all other categories 30). Not sampled: articles under 80 words, and the 88 articles that share a title with a different article, because a question about them has no single right article.
- Split: stratified by category, 50/50, seed 20261229. The holdout file's SHA-256 is stored in `data/questions/holdout.sha256`. The holdout is scored once.

## Question-writing rules

Questions are written by an LLM (Claude), one per sampled article, with no retriever output in view.

1. The question is one a sales rep or solutions engineer could plausibly ask during a customer conversation. One sentence, 8 to 32 words.
2. It is answerable from one quoted line of the article (the evidence) and has one right answer. It names the product, feature or partner so that it is not ambiguous across articles.
3. It paraphrases. It does not copy a run of 4 or more words from the evidence or from the article title (checked in code). Word overlap between questions and evidence is measured and reported.
4. The evidence is copied character for character, is one line of 60 to 400 characters, and appears exactly once in the whole corpus (checked in code).
5. The writer skips an article that has no specific, answerable fact, and says why. Skips and failed checks are dropped, not replaced. The counts are reported.
6. For an article longer than 1,200 words the writer sees only the first 1,200. Evidence therefore comes from the early part of long articles.

Known biases, stated now: the questions are written by a model that has just read the answer, so they are cleaner and closer to the article's wording than real questions. Rule 2 makes them more specific than real traffic. Both make every retriever look better than it would on real questions, and keyword search most of all. The absolute numbers are an upper bound. The comparison between methods is the result.

## Fixed settings (none tuned here; all copied from retrieval-eval-lab)

| | |
|---|---|
| BM25 | Okapi, k1 = 1.5, b = 0.75, lowercase alphanumeric tokens, small stopword list |
| Dense | BAAI/bge-small-en-v1.5 (fastembed ONNX), cosine, bge query prefix |
| Hybrid | reciprocal rank fusion, k = 60, over the BM25 and dense top-100 |
| Reranker | Xenova/ms-marco-MiniLM-L-6-v2 over the hybrid top-50 |
| Hit rule | a passage hits if it overlaps at least min(50% of the evidence, 200 characters) |
| Bootstrap | 10,000 paired resamples over questions, seed 20261124, percentile 95% interval |

Code: `rel/retrievers.py` and `rel/metrics.py` from retrieval-eval-lab at commit `34093ea`, imported unchanged.

## Hypotheses (primary metric nDCG@10 on the holdout, Holm-corrected over the three tests)

- H1: hybrid > BM25
- H2: hybrid > dense
- H3: hybrid + reranker > hybrid

A hypothesis is supported only if its paired 95% interval excludes zero and it passes Holm at 0.05.

## Cost table (descriptive, not a test)

For each retriever and for the top 1, 3, 5 and 10 passages: the share of holdout questions whose evidence is in the passages sent, and the words of context sent per question. Words are converted to tokens at 1.33 tokens per word, a stated approximation. The table answers question 2 as: the smallest context at which a retriever reaches 90%, or "not reached".

Latency per query is recorded on one laptop CPU and is indicative only.

## What will be reported whatever the result

The holdout table for all four retrievers, the three hypothesis tests, the cost table, the dev numbers next to the holdout numbers, the counts of skipped and dropped questions, word overlap by category, and a read-through of the holdout misses.
