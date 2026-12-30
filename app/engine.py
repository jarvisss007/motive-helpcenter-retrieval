"""Answers a question with ranked help-center passages and the size of the context they would send to a model."""
import json
import os
import sys
import threading
import time
from pathlib import Path

REL = Path(os.environ.get("REL_PATH", Path.home() / "retrieval-eval-lab"))
sys.path.insert(0, str(REL))
from rel import metrics, retrievers

METHODS = ("bm25", "dense", "hybrid", "hybrid_rerank")


def load_corpus(folder):
    """Read docs.jsonl and chunks.jsonl from a folder and return the articles by id and the list of chunks."""
    folder = Path(folder)
    docs = {d["doc_id"]: d for d in map(json.loads, (folder / "docs.jsonl").read_text().splitlines())}
    chunks = [json.loads(line) for line in (folder / "chunks.jsonl").read_text().splitlines()]
    return docs, chunks


class Engine:
    """The retrievers of the study, built once over one corpus and asked one question at a time."""

    def __init__(self, docs, chunks, methods, tokens_per_word, cache=None):
        """Build the requested retrievers; a name outside METHODS is refused."""
        unknown = [m for m in methods if m not in METHODS]
        if unknown:
            raise ValueError(f"unknown method: {', '.join(unknown)}")
        self.docs, self.chunks, self.tokens_per_word = docs, chunks, tokens_per_word
        texts = [c["index_text"] for c in chunks]
        self.words = [len(t.split()) for t in texts]
        self.retrievers = self._build(texts, methods, cache)
        self.lock = threading.Lock()

    @staticmethod
    def _build(texts, methods, cache):
        """Build only what the requested methods need, so a BM25-only engine loads no model."""
        built = {"bm25": retrievers.BM25(texts)}
        if set(methods) - {"bm25"}:
            built["dense"] = retrievers.Dense(texts, cache)
            built["hybrid"] = retrievers.Hybrid(built["bm25"], built["dense"])
        if "hybrid_rerank" in methods:
            built["hybrid_rerank"] = retrievers.HybridRerank(built["hybrid"], texts)
        return {m: built[m] for m in METHODS if m in methods}

    @property
    def methods(self):
        """The names of the retrievers this engine can run, in the study's order."""
        return list(self.retrievers)

    def search(self, question, method, k):
        """Return the top k passages for a question with the words, tokens and milliseconds of the search."""
        started = time.perf_counter()
        with self.lock:
            ranked = [int(i) for i in self.retrievers[method].search(question, k)]
        ms = (time.perf_counter() - started) * 1000
        passages = [self._passage(rank, i) for rank, i in enumerate(ranked, start=1)]
        words = sum(p["words"] for p in passages)
        return {
            "question": question,
            "method": method,
            "k": k,
            "passages": passages,
            "words": words,
            "tokens": round(words * self.tokens_per_word),
            "ms": round(ms, 1),
        }

    def _passage(self, rank, index):
        """Describe one chunk: where it comes from, how long it is and what it says."""
        chunk = self.chunks[index]
        doc = self.docs[chunk["doc_id"]]
        return {
            "rank": rank,
            "chunk_id": chunk["chunk_id"],
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "category": doc["category"],
            "url": doc["url"],
            "words": self.words[index],
            "text": doc["text"][int(chunk["start"]) : int(chunk["end"])],
        }
