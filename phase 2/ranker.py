"""The learning-to-rank models and the leave-one-query-out training."""
import itertools

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def explain(ranker, X):
    """How much every feature pushes a paper up (+) or down (-) compared with the average
    paper for the same query. X must hold all papers of ONE query. Only works for linear
    models: there the score is exactly the sum of these numbers plus a constant."""
    parts = ranker.scaler.transform(X) * ranker.model.coef_[0]
    return parts - parts.mean(axis=0)


class PointwiseLogistic:
    """Pointwise: is this document relevant to this query, yes or no?"""
    def fit(self, X, grades, groups):
        self.scaler = StandardScaler().fit(X)
        # class_weight: only about 6% of the pairs are relevant
        # sample_weight: a fully relevant paper (grade 2) counts double
        self.model = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)
        self.model.fit(self.scaler.transform(X), grades > 0, sample_weight=np.where(grades == 2, 2.0, 1.0))
        return self

    def score(self, X):
        return self.model.decision_function(self.scaler.transform(X))

    def contributions(self, X):
        return explain(self, X)


class PointwiseBoosting:
    """Pointwise: predict the grade (0, 1, 2) with gradient-boosted trees."""
    def fit(self, X, grades, groups):
        self.model = HistGradientBoostingRegressor(max_iter=80, learning_rate=0.05, max_leaf_nodes=8,
                                                   min_samples_leaf=40, l2_regularization=1.0, random_state=42)
        self.model.fit(X, grades)
        return self

    def score(self, X):
        return self.model.predict(X)


class PairwiseLinear:
    """Pairwise (linear RankNet): learn from differences 'better paper minus worse paper'."""
    def fit(self, X, grades, groups):
        self.scaler = StandardScaler().fit(X)
        Z = self.scaler.transform(X)
        rng = np.random.default_rng(42)
        diffs = []
        for g in np.unique(groups):
            rows = np.where(groups == g)[0]
            for hi, lo in itertools.combinations([2, 1, 0], 2):
                a, b = rows[grades[rows] == hi], rows[grades[rows] == lo]
                if len(a) and len(b):
                    diffs.append(Z[rng.choice(a, 1000)] - Z[rng.choice(b, 1000)])
        D = np.vstack(diffs)
        self.model = LogisticRegression(C=0.01, fit_intercept=False, max_iter=2000)
        self.model.fit(np.vstack([D, -D]), np.r_[np.ones(len(D)), np.zeros(len(D))])
        return self

    def score(self, X):
        return self.scaler.transform(X) @ self.model.coef_[0]

    def contributions(self, X):
        return explain(self, X)


MODELS = {"logistic": PointwiseLogistic, "boosting": PointwiseBoosting, "pairwise": PairwiseLinear}


def leave_one_query_out(name, X, grades, groups):
    """Trains 20 models. Model i never sees query i, so its score on query i is an honest test."""
    models = {}
    for g in np.unique(groups):
        train = groups != g
        models[int(g)] = MODELS[name]().fit(X[train], grades[train], groups[train])
    return models
