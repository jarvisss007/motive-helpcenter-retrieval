"""The answer finder is tested through its HTTP API on a small made-up help center, with the real BM25 retriever."""
import json
from pathlib import Path

import pytest

from app import build_demo
from app.engine import Engine, load_corpus
from app.server import create_app
from app.store import QueryLog

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def client(tmp_path):
    """A test client over the fixture corpus, logging to a database in a temporary folder."""
    docs, chunks = load_corpus(FIXTURES)
    engine = Engine(docs, chunks, methods=["bm25"], tokens_per_word=1.33)
    app = create_app(engine, QueryLog(tmp_path / "log.sqlite"))
    return app.test_client()


def ask(client, question, k=3, method="bm25", **extra):
    """Post one question to the search route."""
    return client.post("/api/search", json={"question": question, "method": method, "k": k, **extra})


def test_search_ranks_the_article_that_holds_the_answer_first(client):
    body = ask(client, "How long do I wait after my account locks from wrong password attempts?").get_json()
    top = body["passages"][0]
    assert (top["doc_id"], top["title"], top["rank"]) == ("fx-1", "Reset a Locked Account", 1)
    assert top["url"].startswith("https://example.test/articles/fx-1")
    assert "thirty minutes" in top["text"]


def test_search_reports_the_words_and_tokens_it_would_send(client):
    three = ask(client, "trailer tracker battery alert", k=3).get_json()
    one = ask(client, "trailer tracker battery alert", k=1).get_json()
    assert len(three["passages"]) == 3 and len(one["passages"]) == 1
    assert three["words"] == sum(p["words"] for p in three["passages"])
    assert three["tokens"] == round(three["words"] * 1.33)
    assert one["words"] < three["words"]


@pytest.mark.parametrize(
    "payload, message",
    [
        ({"question": "   ", "method": "bm25", "k": 3}, "question"),
        ({"question": "fuel report", "method": "magic", "k": 3}, "method"),
        ({"question": "fuel report", "method": "bm25", "k": 0}, "k"),
        ({"question": "fuel report", "method": "bm25", "k": 21}, "k"),
        ({"question": "fuel report", "method": "bm25", "k": "many"}, "k"),
    ],
)
def test_search_refuses_a_bad_request_and_says_which_field(client, payload, message):
    response = client.post("/api/search", json=payload)
    assert response.status_code == 400
    assert message in response.get_json()["error"]


def test_every_search_is_logged_and_summed_per_method_and_source(client):
    first = ask(client, "export a fuel report", k=2).get_json()
    second = ask(client, "add a new driver", k=2, source="n8n").get_json()
    refused = ask(client, "", k=2)
    assert refused.status_code == 400
    summary = client.get("/api/summary?price=2.5").get_json()
    row = summary["rows"][0]
    tokens = first["tokens"] + second["tokens"]
    assert (row["method"], row["questions"], row["tokens"]) == ("bm25", 2, tokens)
    assert row["cost_usd"] == pytest.approx(tokens * 2.5 / 1_000_000)
    assert summary["sources"] == {"n8n": 1, "web": 1}
    recent = client.get("/api/log?limit=1").get_json()["rows"]
    assert [r["question"] for r in recent] == ["add a new driver"]


def test_summary_refuses_a_price_that_is_not_a_number(client):
    response = client.get("/api/summary?price=cheap")
    assert response.status_code == 400
    assert "price" in response.get_json()["error"]


def test_health_lists_the_methods_and_the_size_of_the_corpus(client):
    assert client.get("/api/health").get_json() == {"methods": ["bm25"], "articles": 6, "chunks": 6}


def test_engine_refuses_a_method_it_does_not_know():
    docs, chunks = load_corpus(FIXTURES)
    with pytest.raises(ValueError, match="telepathy"):
        Engine(docs, chunks, methods=["telepathy"], tokens_per_word=1.33)


def test_demo_data_carries_links_and_counts_but_no_article_text(tmp_path):
    root = tmp_path
    (root / "data" / "questions").mkdir(parents=True)
    (root / "results" / "holdout").mkdir(parents=True)
    (root / "data" / "manifest.csv").write_text(
        "doc_id,category,words,updated_at,text_sha256_16,url\n"
        "fx-1,Admin,30,2026-01-01,aa,https://example.test/hc/en-us/articles/1-Reset-a-Locked-Account\n"
        "fx-5,Hardware,25,2026-01-01,bb,https://example.test/hc/en-us/articles/5-Trailer-Tracker-Battery\n"
    )
    span = {"doc_id": "fx-1", "start": 50, "end": 120, "quote_sha256": "cc"}
    question = {"qid": "q001", "doc_id": "fx-1", "question": "How long is the lockout?", "type": "Admin", "spans": [span]}
    (root / "data" / "questions" / "holdout.public.jsonl").write_text(json.dumps(question) + "\n")
    ranking = {"qid": "q001", "bm25": ["fx-5#0", "fx-1#1", "fx-1#0"], "dense": ["fx-1#0", "fx-5#0", "fx-1#1"]}
    (root / "results" / "holdout" / "rankings.jsonl").write_text(json.dumps(ranking) + "\n")
    chunks = {
        "fx-1#0": {"doc_id": "fx-1", "start": 0, "end": 200, "words": 40},
        "fx-1#1": {"doc_id": "fx-1", "start": 300, "end": 500, "words": 20},
        "fx-5#0": {"doc_id": "fx-5", "start": 0, "end": 180, "words": 35},
    }
    data = build_demo.build(root, chunks, tokens_per_word=1.33, depth=3)
    entry = data["questions"][0]
    assert entry["question"] == "How long is the lockout?"
    assert entry["answer_title"] == "Reset a Locked Account"
    bm25 = entry["methods"]["bm25"]
    assert bm25["answer_rank"] == 3 and entry["methods"]["dense"]["answer_rank"] == 1
    link = "https://example.test/hc/en-us/articles/"
    assert bm25["passages"] == [
        {"title": "Trailer Tracker Battery", "url": link + "5-Trailer-Tracker-Battery", "words": 35, "holds_answer": False, "same_article": False},
        {"title": "Reset a Locked Account", "url": link + "1-Reset-a-Locked-Account", "words": 20, "holds_answer": False, "same_article": True},
        {"title": "Reset a Locked Account", "url": link + "1-Reset-a-Locked-Account", "words": 40, "holds_answer": True, "same_article": True},
    ]
    assert bm25["words"] == [35, 55, 95] and bm25["tokens"] == [47, 73, 126]
