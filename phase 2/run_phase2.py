"""Runs the whole of Phase 2: features -> training -> evaluation -> figures -> saved model -> PDF report."""
import json
import os

import joblib
import numpy as np
import pandas as pd

from engine import HERE, SearchEngine
from extras import diversify, personalize, translate_arabic
from features import FEATURE_NAMES, REMOVED_FEATURES, FeatureBuilder
from metrics import METRICS
from ranker import MODELS, leave_one_query_out

FINAL_MODEL = "pairwise"
RESULTS = os.path.join(HERE, "results")
MODEL_FILE = os.path.join(HERE, "models", "ranker.joblib")

# only used to test the Arabic track: Arabic versions of some of the evaluation queries
ARABIC_QUERIES = {
    "K1": "الترجمة الآلية للغات قليلة الموارد",
    "K2": "نصوص طبية سريرية",
    "K3": "الإجابة على الأسئلة باستخدام الرسوم البيانية المعرفية",
    "K4": "تلخيص الحوار والاجتماعات",
    "T2": "روبوت محادثة للصحة النفسية والدعم العاطفي",
}
# only used to test personalization: a query the same user could have typed just before
PREVIOUS_QUERY = {
    "A1": "translation quality estimation",
    "A2": "spoken dialogue speech",
    "A3": "opinion mining of customer reviews",
    "A4": "multilingual news summaries",
    "A5": "synthetic training data generation",
}


def load_queries():
    with open(os.path.join(HERE, "data", "queries.json"), encoding="utf-8") as f:
        return json.load(f)


def grades_for(query, ids):
    position = {a: i for i, a in enumerate(ids)}
    grades = np.zeros(len(ids), dtype=int)
    for r in query["relevant"]:
        grades[position[r["arxiv_id"]]] = r["grade"]
    return grades


def ranked_list(scores, grades):
    return grades[np.argsort(-scores, kind="stable")]


def evaluate(scores, grades):
    ranked = ranked_list(scores, grades)
    return {name: f(ranked) for name, f in METRICS.items()}


def paired_test(diff, rounds=20000):
    """Randomization test: how often would random sign flips give a gap this large?"""
    rng = np.random.default_rng(42)
    signs = rng.choice([-1, 1], size=(rounds, len(diff)))
    extreme = (np.abs((signs * diff).mean(axis=1)) >= abs(diff.mean()) - 1e-12).sum()
    return float((extreme + 1) / (rounds + 1))


def main():
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(os.path.dirname(MODEL_FILE), exist_ok=True)

    print("1/6 loading the Phase 1 engine")
    engine = SearchEngine()
    builder = FeatureBuilder(engine)
    queries = load_queries()
    n_docs = len(engine.df)
    ids = engine.df["arxiv_id"].tolist()

    print("2/6 building the features")
    X_all = np.vstack([builder.build(q["query"], extra=True) for q in queries])
    X = X_all[:, :len(FEATURE_NAMES)]
    grades = np.concatenate([grades_for(q, ids) for q in queries])
    groups = np.repeat(np.arange(len(queries)), n_docs)
    table = pd.DataFrame(X_all, columns=FEATURE_NAMES + REMOVED_FEATURES).round(5)
    table.insert(0, "grade", grades)
    table.insert(0, "arxiv_id", ids * len(queries))
    table.insert(0, "query_id", [q["id"] for q in queries for _ in range(n_docs)])
    table.to_csv(os.path.join(RESULTS, "features.csv.gz"), index=False)

    print("3/6 training with leave-one-query-out")
    systems = {name: [engine.phase1_scores(q["query"], mode) for q in queries]
               for name, mode in [("BM25 only", "bm25"), ("Dense only", "dense"),
                                  ("Phase 1 weighted", "weighted"), ("Phase 1 fusion (RRF)", "rrf")]}
    labels = {"logistic": "Logistic (pointwise)", "boosting": "Boosted trees (pointwise)",
              "pairwise": "Pairwise linear (final)"}
    # control: the same features simply averaged, to separate "better features" from "learning"
    plus = [i for i, f in enumerate(FEATURE_NAMES) if f not in ("length_ratio", "doc_length")]
    systems["Feature average (no learning)"] = [X[groups == k][:, plus].mean(axis=1) for k in range(len(queries))]
    fold_models = {}
    for name in MODELS:
        fold_models[name] = leave_one_query_out(name, X, grades, groups)
        systems[labels[name]] = [fold_models[name][k].score(X[groups == k]) for k in range(len(queries))]
    # the model used for new queries is trained on all 20
    final = MODELS[FINAL_MODEL]().fit(X, grades, groups)
    joblib.dump({"final": final, "held_out": {q["query"]: fold_models[FINAL_MODEL][k]
                                              for k, q in enumerate(queries)}}, MODEL_FILE)

    print("4/6 evaluating")
    rows = []
    for system, scores in systems.items():
        for k, q in enumerate(queries):
            rows.append({"system": system, "id": q["id"], "type": q["type"], "query": q["query"],
                         **evaluate(scores[k], grades[groups == k])})
    per_query = pd.DataFrame(rows)
    per_query.round(4).to_csv(os.path.join(RESULTS, "per_query.csv"), index=False)
    names = list(METRICS)
    overall = per_query.groupby("system", sort=False)[names].mean()
    overall.round(4).to_csv(os.path.join(RESULTS, "overall.csv"))
    two = per_query[per_query["system"].isin(["Phase 1 fusion (RRF)", labels[FINAL_MODEL]])]
    by_type = two.groupby(["type", "system"], sort=False)[names].mean()
    by_type.round(4).to_csv(os.path.join(RESULTS, "by_type.csv"))
    # the same comparison inside every arXiv sub-topic of the corpus
    sub_rows = []
    for topic in engine.df["subtopic"].unique():
        inside = (engine.df["subtopic"] == topic).values
        for system in ["Phase 1 fusion (RRF)", labels[FINAL_MODEL]]:
            for k, q in enumerate(queries):
                g = grades[groups == k][inside]
                if (g > 0).sum() >= 5:       # skip queries with almost nothing relevant in this sub-topic
                    sub_rows.append({"subtopic": topic, "system": system, "id": q["id"],
                                     **evaluate(systems[system][k][inside], g)})
    sub = pd.DataFrame(sub_rows)
    by_subtopic = sub.groupby(["subtopic", "system"], sort=False)[names].mean()
    by_subtopic["queries"] = sub.groupby(["subtopic", "system"], sort=False)["id"].count()
    by_subtopic.round(4).to_csv(os.path.join(RESULTS, "by_subtopic.csv"))

    a = per_query[per_query["system"] == "Phase 1 fusion (RRF)"].set_index("id")[names]
    b = per_query[per_query["system"] == labels[FINAL_MODEL]].set_index("id")[names]
    tests = {m: {"difference": float((b[m] - a[m]).mean()), "p_value": paired_test((b[m] - a[m]).values),
                 "helped": int((b[m] > a[m] + 1e-9).sum()), "hurt": int((b[m] < a[m] - 1e-9).sum())}
             for m in names}
    c = per_query[per_query["system"] == "Feature average (no learning)"].set_index("id")[names]
    control = {m: {"difference": float((b[m] - c[m]).mean()), "p_value": paired_test((b[m] - c[m]).values)}
               for m in names}
    strict = [np.mean([METRICS["MAP"](np.where(ranked_list(systems[s][k], grades[groups == k]) == 2, 1, 0))
                       for k in range(len(queries))]) for s in ["Phase 1 fusion (RRF)", labels[FINAL_MODEL]]]

    print("5/6 ablation and advanced track")
    def loqo_map(columns, name=FINAL_MODEL):
        models = leave_one_query_out(name, X_all[:, columns], grades, groups)
        return float(np.mean([evaluate(models[k].score(X_all[groups == k][:, columns]),
                                       grades[groups == k])["MAP"] for k in range(len(queries))]))
    every = list(range(len(FEATURE_NAMES)))
    ablation = {"all 11 features": loqo_map(every)}
    for i, name in enumerate(FEATURE_NAMES):
        ablation["without " + name] = loqo_map([c for c in every if c != i])
    with_removed = {m: loqo_map(list(range(X_all.shape[1])), m) for m in MODELS}
    in_sample = float(np.mean([evaluate(final.score(X[groups == k]), grades[groups == k])["MAP"]
                               for k in range(len(queries))]))

    vectors, extra_rows = engine.doc_embeddings, []
    learned = systems[labels[FINAL_MODEL]]
    by_id = {q["id"]: k for k, q in enumerate(queries)}
    for qid, text in ARABIC_QUERIES.items():
        k = by_id[qid]
        english = translate_arabic(text)
        s = fold_models[FINAL_MODEL][k].score(builder.build(english))
        extra_rows.append(("Arabic", qid, english, evaluate(learned[k], grades[groups == k])["MAP"],
                           evaluate(s, grades[groups == k])["MAP"]))
    for qid, text in PREVIOUS_QUERY.items():
        k = by_id[qid]
        s = personalize(learned[k], engine, [text])
        extra_rows.append(("Session", qid, text, evaluate(learned[k], grades[groups == k])["MAP"],
                           evaluate(s, grades[groups == k])["MAP"]))
    pd.DataFrame(extra_rows, columns=["track", "id", "text", "MAP_before", "MAP_after"]).round(4).to_csv(
        os.path.join(RESULTS, "advanced.csv"), index=False)

    def similarity(top):
        s = vectors[top] @ vectors[top].T
        return float(s[np.triu_indices(len(top), 1)].mean())
    mmr = {"similarity_before": [], "similarity_after": [], "ndcg_before": [], "ndcg_after": []}
    for k in range(len(queries)):
        g = grades[groups == k]
        plain, diverse = np.argsort(-learned[k], kind="stable"), diversify(learned[k], vectors)
        mmr["similarity_before"].append(similarity(plain[:10]))
        mmr["similarity_after"].append(similarity(diverse[:10]))
        mmr["ndcg_before"].append(METRICS["nDCG@10"](g[plain]))
        mmr["ndcg_after"].append(METRICS["nDCG@10"](g[diverse]))

    # where every paper moved, used for the failure analysis
    moves = []
    for k, q in enumerate(queries):
        g = grades[groups == k]
        r1 = np.argsort(np.argsort(-systems["Phase 1 fusion (RRF)"][k], kind="stable")) + 1
        r2 = np.argsort(np.argsort(-learned[k], kind="stable")) + 1
        contrib = fold_models[FINAL_MODEL][k].contributions(X[groups == k])
        for i in np.where((r1 <= 10) | (r2 <= 10))[0]:
            moves.append({"id": q["id"], "arxiv_id": ids[i], "title": engine.df["title"][i], "grade": g[i],
                          "phase1_rank": r1[i], "learned_rank": r2[i],
                          **dict(zip(FEATURE_NAMES, contrib[i].round(3)))})
    pd.DataFrame(moves).to_csv(os.path.join(RESULTS, "rank_moves.csv"), index=False)

    summary = {"n_docs": n_docs, "n_queries": len(queries), "tests": tests, "learned_vs_average": control,
               "strict_map": {"phase1": float(strict[0]), "learned": float(strict[1])},
               "ablation": ablation, "with_removed_features": with_removed, "in_sample_map": in_sample,
               "weights": dict(zip(FEATURE_NAMES, final.model.coef_[0].round(3).tolist())),
               "mmr": {m: float(np.mean(v)) for m, v in mmr.items()},
               "cleaned_queries": {q["id"]: engine.clean_query(q["query"])[0] for q in queries}}
    with open(os.path.join(RESULTS, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(overall.round(3).to_string())
    print("\nMAP difference: %+.3f (p = %.5f), better on %d queries, worse on %d" % (
        tests["MAP"]["difference"], tests["MAP"]["p_value"], tests["MAP"]["helped"], tests["MAP"]["hurt"]))

    print("6/6 writing the PDF report")
    from make_report import make_report
    make_report()
    print("done: evaluation_report.pdf, results/ and models/ are ready")


if __name__ == "__main__":
    main()
