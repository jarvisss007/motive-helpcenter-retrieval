"""Fixed settings. Everything here is frozen by PREREGISTRATION.md before any retriever is scored."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"            # not committed: Motive's article text
CORPUS = ROOT / "data" / "corpus"      # not committed: parsed text, chunks, writer batches
INDEX = ROOT / "data" / "index"        # not committed: embedding cache
QUESTIONS = ROOT / "data" / "questions"
RESULTS = ROOT / "results"

SEED = 20261229
MIN_WORDS = 40              # shorter articles are stubs (a video or one line) and are left out
DUP_JACCARD = 0.80          # same title and at least this token overlap = one article published twice
CHUNK_WORDS = 200
OVERLAP_WORDS = 40
WRITER_MAX_WORDS = 1200     # a question writer sees at most this much of an article

# Articles sampled for question writing, by help-center category
SAMPLE = {"Products": 60, "Partners & Integrations": 40, "Release Notes": 40, "Hardware": 30, "Other": 30}
BATCHES = 5

# Retrievers: identical to retrieval-eval-lab (rel/config.py), not tuned here
KS = (1, 3, 5, 10)
TOKENS_PER_WORD = 1.33      # stated conversion for the cost table; words are the measured unit
