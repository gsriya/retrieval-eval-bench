import math
import re
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

STOP = set("a an the and or of to in for on with by is are be as it this that from at into its can".split())


def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class BM25:
    """Okapi BM25 written from scratch (k1=1.5, b=0.75)."""
    name = "bm25"

    def __init__(self, docs, k1=1.5, b=0.75):
        self.ids = [d["id"] for d in docs]
        self.toks = [tokenize(d["id"].replace(".", " ") + " " + d["text"]) for d in docs]
        self.k1, self.b = k1, b
        self.avg = sum(len(t) for t in self.toks) / len(self.toks)
        self.tf = [Counter(t) for t in self.toks]
        df = Counter(w for t in self.toks for w in set(t))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def search(self, query, k=10):
        q = tokenize(query)
        scores = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            for w in q:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(self.toks[i]) / self.avg))
            scores.append(s)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [(self.ids[i], scores[i]) for i in order]


class TfIdf:
    """Vector-space retriever (cosine over TF-IDF with bigrams) - stands in for a dense model offline."""
    name = "tfidf"

    def __init__(self, docs):
        self.ids = [d["id"] for d in docs]
        self.vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True)
        self.m = self.vec.fit_transform([d["id"].replace(".", " ") + " " + d["text"] for d in docs])

    def search(self, query, k=10):
        sims = linear_kernel(self.vec.transform([query]), self.m)[0]
        order = sims.argsort()[::-1][:k]
        return [(self.ids[i], float(sims[i])) for i in order]


class Hybrid:
    """Reciprocal rank fusion of several retrievers."""
    name = "hybrid_rrf"

    def __init__(self, retrievers, c=60):
        self.rs, self.c = retrievers, c

    def search(self, query, k=10):
        fused = Counter()
        for r in self.rs:
            for rank, (doc, _) in enumerate(r.search(query, k=50)):
                fused[doc] += 1 / (self.c + rank + 1)
        return fused.most_common(k)
