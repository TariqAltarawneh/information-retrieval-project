"""Evaluation metrics, written out by hand. 'ranked' is the list of grades in ranked order."""
import numpy as np


def precision_at(ranked, k=10):
    return float(np.mean(np.array(ranked[:k]) > 0))


def recall_at(ranked, k):
    return float(np.sum(np.array(ranked[:k]) > 0) / np.sum(np.array(ranked) > 0))


def average_precision(ranked):
    rel = np.array(ranked) > 0
    precision = np.cumsum(rel) / np.arange(1, len(rel) + 1)
    return float((precision * rel).sum() / rel.sum())


def ndcg_at(ranked, k=10):
    gains = 2.0 ** np.array(ranked) - 1
    discount = 1 / np.log2(np.arange(2, k + 2))
    ideal = np.sort(gains)[::-1]
    return float((gains[:k] * discount).sum() / (ideal[:k] * discount).sum())


METRICS = {
    "P@10": lambda r: precision_at(r, 10),
    "Recall@10": lambda r: recall_at(r, 10),
    "Recall@50": lambda r: recall_at(r, 50),
    "MAP": average_precision,
    "nDCG@10": lambda r: ndcg_at(r, 10),
}
