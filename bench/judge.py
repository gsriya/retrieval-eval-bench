"""LLM-as-a-judge relevance scoring.

judge(query, doc_text) -> score in [0, 1]. The offline judge works with no API key so tests and CI
stay free; ClaudeJudge calls the Anthropic API when ANTHROPIC_API_KEY is set. Agreement with the
human labels tells you whether the judge can be trusted before you use it on unlabelled queries.
"""
import os

from .retrievers import tokenize

PROMPT = ("Query: {q}\n\nDocument: {d}\n\nDoes this document answer the query? "
          "Reply with one number: 2 = fully answers, 1 = partly, 0 = not relevant.")


class OverlapJudge:
    name = "overlap (offline)"
    cost_per_call = 0.0

    def __call__(self, query, doc):
        q, d = set(tokenize(query)), set(tokenize(doc))
        return len(q & d) / max(1, len(q))


class ClaudeJudge:
    name = "claude"
    # rough cost: ~400 input + 1 output tokens per call on a small model
    cost_per_call = 400 * 1e-6

    def __init__(self, model="claude-haiku-5-5"):
        import anthropic
        self.client, self.model = anthropic.Anthropic(), model

    def __call__(self, query, doc):
        msg = self.client.messages.create(model=self.model, max_tokens=2,
                                          messages=[{"role": "user", "content": PROMPT.format(q=query, d=doc[:1200])}])
        txt = msg.content[0].text.strip()
        return int(txt[0]) / 2 if txt[:1].isdigit() else 0.0


def get_judge():
    return ClaudeJudge() if os.getenv("ANTHROPIC_API_KEY") else OverlapJudge()


def agreement(judge, queries, docs_by_id, retriever, threshold=0.5):
    """Precision/recall of the judge's 'relevant' calls against labels, on each query's top 5."""
    tp = fp = fn = calls = 0
    for q in queries:
        for doc_id, _ in retriever.search(q["q"], 5):
            calls += 1
            says = judge(q["q"], docs_by_id[doc_id]) >= threshold
            truth = doc_id in q["rel"]
            tp += says and truth
            fp += says and not truth
            fn += (not says) and truth
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"judge": judge.name, "precision": round(p, 3), "recall": round(r, 3),
            "calls": calls, "est_cost_usd": round(calls * judge.cost_per_call, 4)}
