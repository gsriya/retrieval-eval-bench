import json
import pathlib

from bench.corpus import load
from bench.evaluate import mrr, ndcg_at, recall_at, run
from bench.judge import OverlapJudge, agreement
from bench.retrievers import BM25, Hybrid, TfIdf, tokenize

DOCS = [
    {"id": "csv", "text": "Read and write tabular data in CSV format."},
    {"id": "json", "text": "Encode and decode JSON data."},
    {"id": "socket", "text": "Low level networking interface using sockets."},
]
here = pathlib.Path(__file__).parent.parent / "bench"


def test_tokenize_drops_stopwords():
    assert tokenize("Read the CSV and JSON") == ["read", "csv", "json"]


def test_metrics():
    assert recall_at(["a", "b", "c"], ["c"], 2) == 0
    assert recall_at(["a", "b", "c"], ["c"], 3) == 1
    assert mrr(["a", "b"], ["b"]) == 0.5
    assert mrr(["a"], ["z"]) == 0
    assert ndcg_at(["x"], ["x"]) == 1


def test_bm25_ranks_exact_match_first():
    assert BM25(DOCS).search("decode json", 1)[0][0] == "json"


def test_tfidf_and_hybrid_find_doc():
    t = TfIdf(DOCS)
    assert t.search("networking sockets", 1)[0][0] == "socket"
    assert Hybrid([BM25(DOCS), t]).search("csv tabular data", 1)[0][0] == "csv"


def test_bm25_gives_zero_for_unknown_words():
    assert all(s == 0 for _, s in BM25(DOCS).search("zebra", 3))


def test_run_summary_fields():
    s, rows = run(BM25(DOCS), [{"q": "json", "rel": ["json"]}])
    assert s["mrr"] == 1 and s["recall@1"] == 1 and len(rows) == 1
    assert s["p95_ms"] >= s["p50_ms"] >= 0


def test_judge_agreement_counts_calls():
    j = agreement(OverlapJudge(), [{"q": "decode json", "rel": ["json"]}],
                  {d["id"]: d["text"] for d in DOCS}, BM25(DOCS))
    assert j["calls"] == 3 and j["recall"] == 1 and j["est_cost_usd"] == 0


def test_labels_point_to_real_docs():
    ids = {d["id"] for d in load()}
    for q in json.loads((here / "queries.json").read_text()):
        assert set(q["rel"]) <= ids, q


def test_full_bench_quality_floor():
    docs = load()
    queries = json.loads((here / "queries.json").read_text())
    s, _ = run(BM25(docs), queries)
    assert s["recall@5"] >= 0.9  # regression guard: fail CI if ranking quality drops
