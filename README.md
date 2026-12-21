# retrieval-eval-bench

A small, honest benchmark for the retrieval step of a RAG system: compare retrievers on **quality, latency and cost**, check whether an **LLM-as-a-judge** can be trusted, and look at the failures, not just the averages.

Built because the retrieval step decides what an LLM can answer: if the right passage isn't in the top 5, no prompt fixes it.

## What it does

- **Three retrievers**: Okapi BM25 written from scratch, TF-IDF vectors with cosine similarity, and a hybrid that fuses both with reciprocal rank fusion (RRF).
- **Offline metrics**: Recall@1, Recall@5, MRR, nDCG@10, and p50/p95 latency per query.
- **Failure analysis**: prints every query where the right document was not ranked first, so you can see *why*.
- **LLM-as-a-judge check**: scores the judge's relevance calls against human labels (precision, recall) and estimates the cost of those calls. It uses Claude when `ANTHROPIC_API_KEY` is set and a free offline overlap judge otherwise, so CI never spends money.
- **Quality regression guard**: a test fails CI if Recall@5 drops below 0.9.

## Data

`bench/corpus.py` builds 63 real documents from the module docstrings of the Python standard library (CI pins Python 3.13 so the text is fixed) and `bench/queries.json` holds 40 natural-language questions that I labelled by hand with the module that answers each one. It is small on purpose: every label can be checked by eye.

## Results

```
63 docs, 40 labelled queries

retriever       R@1    R@5    MRR  nDCG@10   p50ms   p95ms
bm25          0.812  0.988  0.882    0.901    0.06    0.13
tfidf         0.762  0.988   0.85    0.877     0.9    1.32
hybrid_rrf    0.787  0.988  0.868     0.89    1.11    1.37
```

Judge check (offline judge, top-5 of BM25): precision 0.52, recall 0.80 over 200 calls.

## What I learned

1. **Hybrid was not automatically better.** RRF landed between its two inputs, because both retrievers are lexical and make the *same* mistakes. Fusion helps when the retrievers fail differently, e.g. BM25 plus a dense embedding model. That is the next experiment.
2. **Most misses are vocabulary mismatch.** "comma separated values" never matches a doc that only says "CSV"; "ini configuration files" pulls in `zipfile` and `gzip` because "files" dominates. Query expansion or a dense model fixes this class of error.
3. **A judge needs checking before you trust it.** The keyword judge finds 80% of relevant documents but half of its "relevant" calls are wrong. You would not want it grading a production system unchecked, and this harness gives you the number that tells you so.

## Run it

```bash
pip install -r requirements.txt
pytest -q          # 9 tests
python -m bench    # prints the table, misses and judge check; writes results.json
```

## Next steps

- Add a dense embedding retriever (sentence-transformers) and re-test the hybrid.
- Add a cross-encoder re-ranker on the top 20 and measure its latency cost.
- Grow the labelled set and report confidence intervals for each metric.
