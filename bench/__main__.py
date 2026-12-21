import json
import pathlib

from .corpus import load
from .evaluate import run
from .judge import agreement, get_judge
from .retrievers import BM25, Hybrid, TfIdf

here = pathlib.Path(__file__).parent
docs = load()
queries = json.loads((here / "queries.json").read_text())

bm25, tfidf = BM25(docs), TfIdf(docs)
results = []
print(f"{len(docs)} docs, {len(queries)} labelled queries\n")
print(f"{'retriever':<12} {'R@1':>6} {'R@5':>6} {'MRR':>6} {'nDCG@10':>8} {'p50ms':>7} {'p95ms':>7}")
for r in [bm25, tfidf, Hybrid([bm25, tfidf])]:
    s, rows = run(r, queries)
    results.append(s)
    print(f"{s['retriever']:<12} {s['recall@1']:>6} {s['recall@5']:>6} {s['mrr']:>6} {s['ndcg@10']:>8} {s['p50_ms']:>7} {s['p95_ms']:>7}")

best = max(results, key=lambda s: s["mrr"])
misses = [r for r in run(Hybrid([bm25, tfidf]), queries)[1] if r["mrr"] < 1]
print(f"\nbest by MRR: {best['retriever']}")
print(f"hybrid queries not ranked first ({len(misses)}):")
for m in misses:
    print(f"  '{m['q']}' -> got {m['top']} want {m['rel']}")

j = agreement(get_judge(), queries, {d["id"]: d["text"] for d in docs}, bm25)
print(f"\njudge check vs labels: {j}")
pathlib.Path("results.json").write_text(json.dumps({"retrievers": results, "judge": j}, indent=2))
