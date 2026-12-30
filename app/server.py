"""The web app: a page, a search route that logs what it sends, and a cost summary of the log.
Run from the repo root: python -I app/server.py
"""
import argparse
import sys
from pathlib import Path

from flask import Flask, jsonify, request

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import config as C

from app.engine import METHODS, Engine, load_corpus
from app.store import QueryLog

MAX_K = 20
MAX_QUESTION = 500
MAX_LOG_ROWS = 100
SOURCES = ("web", "n8n", "api")


def parse_search(body, methods):
    """Return the checked fields of a search request, or raise ValueError naming the field that is wrong."""
    if not isinstance(body, dict):
        raise ValueError("the request body must be a JSON object with question, method and k")
    question = str(body.get("question") or "").strip()
    if not question:
        raise ValueError("question is empty")
    if len(question) > MAX_QUESTION:
        raise ValueError(f"question is longer than {MAX_QUESTION} characters")
    method, k, source = body.get("method"), body.get("k"), body.get("source", "web")
    if method not in methods:
        raise ValueError(f"method must be one of: {', '.join(methods)}")
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_K:
        raise ValueError(f"k must be a whole number from 1 to {MAX_K}")
    if source not in SOURCES:
        raise ValueError(f"source must be one of: {', '.join(SOURCES)}")
    return question, method, k, source


def parse_number(raw, name, cast, low, high):
    """Read one query-string number inside a range, or raise ValueError naming it."""
    try:
        value = cast(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be a number, got {raw!r}") from error
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


def create_app(engine, log):
    """Build the Flask app around one engine and one query log."""
    app = Flask(__name__, static_folder="static", static_url_path="/static")

    @app.errorhandler(ValueError)
    def bad_request(error):
        """Answer a refused request with 400 and the reason."""
        app.logger.info("refused %s %s: %s", request.method, request.path, error)
        return jsonify({"error": str(error)}), 400

    @app.get("/")
    def index():
        """Serve the page."""
        return app.send_static_file("index.html")

    @app.get("/api/health")
    def health():
        """Say which methods are loaded and how large the corpus is."""
        return jsonify({"methods": engine.methods, "articles": len(engine.docs), "chunks": len(engine.chunks)})

    @app.post("/api/search")
    def search():
        """Rank passages for one question, log the context that would be sent, and return both."""
        question, method, k, source = parse_search(request.get_json(silent=True), engine.methods)
        result = engine.search(question, method, k)
        result["log_id"] = log.record(result, source)
        return jsonify(result)

    @app.get("/api/summary")
    def summary():
        """Sum the log per method; price is US dollars per million input tokens and is optional."""
        raw = request.args.get("price")
        price = None if raw is None else parse_number(raw, "price", float, 0, 1000)
        return jsonify(log.summary(price))

    @app.get("/api/log")
    def recent():
        """Return the latest logged questions, newest first."""
        limit = parse_number(request.args.get("limit", "20"), "limit", int, 1, MAX_LOG_ROWS)
        return jsonify({"rows": log.recent(limit)})

    return app


def main():
    """Load the corpus, build the retrievers and serve on this machine only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument("--methods", default=",".join(METHODS), help="comma-separated; bm25 alone loads no model")
    parser.add_argument("--db", default=str(C.INDEX / "queries.sqlite"), help="SQLite file for the query log")
    args = parser.parse_args()
    docs, chunks = load_corpus(C.CORPUS)
    engine = Engine(docs, chunks, args.methods.split(","), C.TOKENS_PER_WORD, cache=C.INDEX)
    create_app(engine, QueryLog(args.db)).run(host="127.0.0.1", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
