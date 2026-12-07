"""BM25 (Okapi), written from scratch: no search library.

score(q, d) = sum over query terms t of
    idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))
with idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))   (the always-positive variant)
"""
import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+")

# Small English stop-word list: removes words that carry no meaning for rule search.
STOP = set("""a an and are as at be but by can do does for from has have how i if in into is it
its me my of on or so than that the their them then there these they this to was what when where
which who will with would you your""".split())


def light_stem(tok):
    """Very light suffix stripping so that 'grappled', 'grappling' and 'grapples'
    all match 'grapple'. Deliberately crude: no dependency on a stemmer library."""
    for suf in ("ing", "ed", "es", "s"):
        if len(tok) > len(suf) + 3 and tok.endswith(suf):
            tok = tok[: -len(suf)]
            break
    if tok.endswith("e") and len(tok) > 4:
        tok = tok[:-1]
    return tok


def tokenize(text):
    return [light_stem(t) for t in TOKEN_RE.findall(text.lower()) if t not in STOP]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.N = len(docs)
        self.avgdl = sum(self.lens) / max(1, self.N)
        df = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        # inverted index: term -> list of doc ids, so a query only scores documents that contain a term
        self.postings = {}
        for i, tf in enumerate(self.tfs):
            for t in tf:
                self.postings.setdefault(t, []).append(i)

    def scores(self, query):
        out = {}
        for t in set(tokenize(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i in self.postings[t]:
                f = self.tfs[i][t]
                norm = f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avgdl)
                out[i] = out.get(i, 0.0) + idf * f * (self.k1 + 1) / norm
        return out

    def search(self, query, k=10):
        s = self.scores(query)
        return sorted(s.items(), key=lambda x: -x[1])[:k]
