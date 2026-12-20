# BM25 et fusion RRF, codés à la main (pas de rank_bm25 ni de LangChain).
#
# BM25 : score par mots. Un mot de la question qui revient dans le passage rapporte
# d'autant plus qu'il est rare dans le corpus (idf), avec une pénalité pour les
# passages longs. k1 = 1.5 et b = 0.75, les valeurs classiques.
#
# RRF (Cormack et al., 2009) : on fusionne des classements, pas des scores (BM25 et
# cosinus ne sont pas sur la même échelle). Chaque passage prend 1 / (60 + rang)
# dans chaque classement, on additionne.
import math
import re
from collections import Counter

STOPWORDS = set("""a an the of in on at to for from by with and or is are was were be been
being who whom what when where which how why did does do has have had it its this that
these those as into than then there their they he she his her i you we our""".split())
TOKEN_RE = re.compile(r"\w+")


def tokenize(text):
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, corpus_tokens, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.n_docs = len(corpus_tokens)
        self.avgdl = sum(len(d) for d in corpus_tokens) / self.n_docs
        df = Counter()                       # nb de passages contenant chaque mot
        for doc in corpus_tokens:
            df.update(set(doc))
        # le +1 dans le log évite les idf négatifs pour les mots très fréquents
        self.idf = {t: math.log(1 + (self.n_docs - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def score(self, query_tokens, doc_tokens):
        tf = Counter(doc_tokens)
        norm = self.k1 * (1 - self.b + self.b * len(doc_tokens) / self.avgdl)
        s = 0.0
        for t in query_tokens:
            if t in tf:
                s += self.idf.get(t, 0.0) * tf[t] * (self.k1 + 1) / (tf[t] + norm)
        return s


def ranking_from_scores(scores):
    # tri stable : en cas d'égalité on garde l'ordre d'origine
    return sorted(range(len(scores)), key=lambda i: -scores[i])


def rrf(rankings, k=60):
    fused = Counter()
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            fused[doc] += 1.0 / (k + rank)
    return sorted(fused, key=lambda d: (-fused[d], d))


def gold_rank(ranking, gold_index):
    """Rang du bon passage (1 = premier), None s'il n'y en a pas."""
    return None if gold_index is None else ranking.index(gold_index) + 1
