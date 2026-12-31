"""Phase 1 search engine (same logic as backend.ipynb), moved into a file so that
the training script, the evaluation and the GUI all use exactly the same code."""
import gzip
import json
import os
import re

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from spellchecker import SpellChecker

HERE = os.path.dirname(os.path.abspath(__file__))

ABBREVIATIONS = {
    "nlp": "natural language processing",
    "mt": "machine translation",
    "qa": "question answering",
    "llm": "large language model",
    "llms": "large language models",
    "nmt": "neural machine translation",
    "rl": "reinforcement learning",
    "rag": "retrieval augmented generation",
    "asr": "automatic speech recognition",
    "ner": "named entity recognition",
}


def tokenize(text):
    # lowercase, then keep only letters and digits
    return re.findall(r"[a-z0-9]+", text.lower())


def min_max(scores):
    # scale scores to 0-1 so BM25 and cosine scores are comparable
    return (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)


def reciprocal_rank_fusion(rankings, k=60):
    fused = {}
    for ranking in rankings:
        for position, doc_id in enumerate(ranking):
            fused[doc_id] = fused.get(doc_id, 0) + 1 / (k + position + 1)
    return fused


class SearchEngine:
    def __init__(self):
        with gzip.open(os.path.join(HERE, "data", "corpus.json.gz"), "rt", encoding="utf-8") as f:
            self.df = pd.DataFrame(json.load(f))
        self.raw_text = self.df["text"].copy()      # features.py needs the original line breaks
        self.df["text"] = self.df["text"].str.replace(r"\s+", " ", regex=True)
        self.df["text_lower"] = self.df["text"].str.lower()

        # BM25 over title + full text
        self.tokenized_docs = [tokenize(t + " " + x)
                               for t, x in zip(self.df["title"], self.df["text"])]
        self.bm25 = BM25Okapi(self.tokenized_docs)
        self.vocab = set(w for doc in self.tokenized_docs for w in doc)

        # dense vectors: TF-IDF compressed to 200 dimensions (LSA)
        dense_texts = (self.df["title"] + ". " + self.df["text"]).tolist()
        self.tfidf = TfidfVectorizer(stop_words="english", max_features=50000, sublinear_tf=True)
        self.svd = TruncatedSVD(n_components=200, random_state=42)
        self.doc_embeddings = normalize(self.svd.fit_transform(self.tfidf.fit_transform(dense_texts)))
        self.spell = SpellChecker()

    def encode(self, texts):
        return normalize(self.svd.transform(self.tfidf.transform(texts)))

    def clean_query(self, query):
        # text inside "quotes" is a phrase that must appear exactly in the paper
        phrases = [p.lower() for p in re.findall(r'"([^"]+)"', query)]
        final_words = []
        for w in tokenize(query.replace('"', "")):
            if w in ABBREVIATIONS:
                final_words.append(w)
                final_words.extend(tokenize(ABBREVIATIONS[w]))
            elif w not in self.vocab:
                fixed = self.spell.correction(w)    # only fix words the corpus has never seen
                final_words.append(fixed if fixed else w)
            else:
                final_words.append(w)
        return " ".join(final_words), phrases

    def base_scores(self, query_text):
        """BM25 and dense score of every document."""
        bm25 = self.bm25.get_scores(tokenize(query_text))
        dense = self.doc_embeddings @ self.encode([query_text])[0]
        return bm25, dense

    def phase1_scores(self, query, mode="rrf", alpha=0.5):
        """Final Phase 1 score of every document (rrf is the Phase 1 default)."""
        query_text, _ = self.clean_query(query)
        bm25, dense = self.base_scores(query_text)
        if mode == "bm25":
            return bm25
        if mode == "dense":
            return dense
        if mode == "weighted":
            return alpha * min_max(dense) + (1 - alpha) * min_max(bm25)
        # kind="stable" keeps tied papers in the same order on every computer (only change to Phase 1)
        fused = reciprocal_rank_fusion([np.argsort(-bm25, kind="stable"),
                                        np.argsort(-dense, kind="stable")])
        return np.array([fused[i] for i in range(len(self.df))])

    def phrase_mask(self, phrases):
        mask = np.ones(len(self.df), dtype=bool)
        for p in phrases:
            mask &= self.df["text_lower"].str.contains(p, regex=False).values
        return mask

    def make_snippet(self, i, query_text, length=250):
        text = self.df["text"][i]
        lower = self.df["text_lower"][i]
        for w in query_text.split():
            if len(w) < 4:
                continue
            pos = lower.find(w)
            if pos != -1:
                start = max(0, pos - 50)
                return text[start:start + length]
        return text[:length]
