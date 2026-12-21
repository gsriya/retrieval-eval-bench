import math
import statistics
import time


def recall_at(ranked, rel, k):
    return len(set(ranked[:k]) & set(rel)) / len(rel)


def mrr(ranked, rel):
    for i, d in enumerate(ranked):
        if d in rel:
            return 1 / (i + 1)
    return 0.0


def ndcg_at(ranked, rel, k=10):
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in rel)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / ideal


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def run(retriever, queries, k=10):
    rows, lat = [], []
    for q in queries:
        t = time.perf_counter()
        ranked = [d for d, _ in retriever.search(q["q"], k)]
        lat.append((time.perf_counter() - t) * 1000)
        rows.append({"q": q["q"], "rel": q["rel"], "top": ranked[:3],
                     "r1": recall_at(ranked, q["rel"], 1), "r5": recall_at(ranked, q["rel"], 5),
                     "mrr": mrr(ranked, q["rel"]), "ndcg": ndcg_at(ranked, q["rel"], k)})
    avg = lambda key: round(statistics.mean(r[key] for r in rows), 3)
    summary = {"retriever": retriever.name, "recall@1": avg("r1"), "recall@5": avg("r5"),
               "mrr": avg("mrr"), "ndcg@10": avg("ndcg"),
               "p50_ms": round(pct(lat, 50), 2), "p95_ms": round(pct(lat, 95), 2)}
    return summary, rows
