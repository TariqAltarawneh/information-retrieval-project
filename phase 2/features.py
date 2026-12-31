"""Turns every (query, document) pair into a row of numbers for the learned ranker."""
import re
import unicodedata

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from engine import min_max, reciprocal_rank_fusion, tokenize

# feature name -> what it means (also shown in the GUI)
FEATURES = {
    "bm25_full": "BM25 score on title + full text (Phase 1 signal)",
    "dense_full": "LSA cosine similarity with the full paper (Phase 1 signal)",
    "bm25_field": "BM25 score on title + abstract only",
    "dense_title": "LSA cosine similarity with the title only",
    "char_ngram": "similarity of letter groups (3-5 letters) with title + abstract, survives typos",
    "title_overlap": "share of the query words found in the title",
    "abstract_overlap": "share of the query words found in the abstract",
    "body_overlap": "share of the query words found anywhere in the paper",
    "bigram_match": "share of neighbouring query word pairs found in title or abstract",
    "length_ratio": "query length divided by title length",
    "doc_length": "length of the paper (log of word count)",
}
FEATURE_NAMES = list(FEATURES)

# tried and removed: they repeat bm25_full + dense_full and abstract_overlap, which gave
# confusing weights without helping the final model (see the ablation in the report)
REMOVED_FEATURES = ["rrf_score", "idf_overlap"]


def get_abstract(raw_text, size=1500):
    # NFKC turns the PDF ligature "ﬁ" back into "fi"; then join words split at a line end
    text = unicodedata.normalize("NFKC", raw_text)
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    found = re.search(r"abstract", text[:6000], re.I)
    start = found.end() if found else 0
    return text[start:start + size]


class FeatureBuilder:
    def __init__(self, engine):
        self.engine = engine
        titles = engine.df["title"].tolist()
        self.abstracts = [get_abstract(t) for t in engine.raw_text]

        self.title_words = [set(tokenize(t)) for t in titles]
        self.abstract_words = [set(tokenize(a)) for a in self.abstracts]
        self.body_words = [set(d) for d in engine.tokenized_docs]
        self.title_lengths = np.array([len(tokenize(t)) for t in titles])
        self.doc_length = min_max(np.log([len(d) for d in engine.tokenized_docs]))

        field_texts = [t + ". " + a for t, a in zip(titles, self.abstracts)]
        self.field_tokens = [" ".join(tokenize(t)) for t in field_texts]
        self.bm25_field = BM25Okapi([t.split() for t in self.field_tokens])
        self.title_vectors = engine.encode(titles)
        self.char_tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                          sublinear_tf=True, min_df=2)
        self.char_matrix = self.char_tfidf.fit_transform(field_texts)

    def build(self, query, extra=False):
        """Returns one row per document, columns in the order of FEATURE_NAMES."""
        e = self.engine
        query_text, _ = e.clean_query(query)
        all_words = tokenize(query_text)
        words = [w for w in dict.fromkeys(all_words) if w not in ENGLISH_STOP_WORDS] or all_words or [""]

        bm25, dense = e.base_scores(query_text)
        fused = reciprocal_rank_fusion([np.argsort(-bm25, kind="stable"),
                                        np.argsort(-dense, kind="stable")])
        rrf = np.array([fused[i] for i in range(len(e.df))])

        def overlap(doc_sets, weights=None):
            w = np.ones(len(words)) if weights is None else weights
            hits = np.array([[q in s for q in words] for s in doc_sets], dtype=float)
            return hits @ w / w.sum()

        # rare words get a high weight, words in nearly every abstract get a low one
        n = len(self.abstract_words)
        idf = np.array([np.log(1 + n / (1 + sum(q in s for s in self.abstract_words))) for q in words])

        pairs = [" ".join(p) for p in zip(all_words, all_words[1:])
                 if not set(p) <= ENGLISH_STOP_WORDS]
        bigram = np.array([sum(f" {p} " in f" {t} " for p in pairs) / max(1, len(pairs))
                           for t in self.field_tokens])

        # the raw query is used here on purpose: a wrong spelling correction cannot hurt it
        char = (self.char_matrix @ self.char_tfidf.transform([query + " " + query_text]).T).toarray().ravel()

        columns = {
            "bm25_full": min_max(bm25),
            "dense_full": min_max(dense),
            "rrf_score": min_max(rrf),
            "bm25_field": min_max(self.bm25_field.get_scores(all_words)),
            "dense_title": min_max(self.title_vectors @ e.encode([query_text])[0]),
            "char_ngram": min_max(char),
            "title_overlap": overlap(self.title_words),
            "abstract_overlap": overlap(self.abstract_words),
            "body_overlap": overlap(self.body_words),
            "idf_overlap": overlap(self.abstract_words, idf),
            "bigram_match": bigram,
            "length_ratio": len(all_words) / self.title_lengths,
            "doc_length": self.doc_length,
        }
        names = FEATURE_NAMES + (REMOVED_FEATURES if extra else [])
        return np.column_stack([columns[name] for name in names])
