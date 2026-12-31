"""Builds evaluation_report.pdf. Every number and rank is read from the results/ folder."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from engine import HERE

RESULTS = os.path.join(HERE, "results")
P1, LTR, AVG = "Phase 1 fusion (RRF)", "Pairwise linear (final)", "Feature average (no learning)"
METRIC_NAMES = ["P@10", "Recall@10", "Recall@50", "MAP", "nDCG@10"]
BLUE, GREY, RED = "#2a78d6", "#9a9a94", "#d03b3b"

# (query, title fragment, explanation). Ranks and feature effects are filled in from rank_moves.csv
HELPED = [
    ("T3", ["Decomposed Prompting", "Machine Translation with Large Language Models: Decoder", "Enhancing Context Through Contrast"],
     "Phase 1 turns 'promting' into 'promoting' and leaves 'langauge' alone, because that typo also exists inside the corpus. "
     "BM25 then rewards papers that contain the typo. char_ngram compares groups of letters, so 'langauge' still looks like "
     "'language', and dense_title recognises the topic from the title."),
    ("N4", ["Mitigating Knowledge Conflicts", "UniGen", "Reliable Academic Conference"],
     "The query describes retrieval-augmented generation without naming it. Its common words match the body of almost every paper, "
     "so full-text BM25 is mostly noise. The learned ranker relies on the title and abstract, where 'question answering', "
     "'knowledge' and 'language model' really describe the paper."),
    ("A1", ["Towards Explainable Evaluation Metrics", "BLEURT Has Universal", "Target-Agnostic Gender-Aware"],
     "Every translation paper reports metrics somewhere in its text, so Phase 1 cannot separate papers ABOUT metrics from papers "
     "that USE metrics. Matching on the title and abstract makes that difference visible."),
]
HURT = [
    ("N2", ["Benchmarks for Pir", "Question-Answering System for Bangla", "Leveraging Large Language Models in Code"],
     "The user wants languages other than English. The learned ranker mostly sees 'question answering' and 'language', so any paper "
     "with those words in the title goes up, including one on programming code. Papers whose title names the language or country "
     "instead go down. No feature understands 'other than English'. This is the only query where MAP drops."),
    ("T4", ["Towards Joint Modeling of Dialogue Response", "Dialogue Language Model with Large-Scale Persona", "Evaluating Task-oriented Dialogue Systems"],
     "The same feature that rescued T3 fails here. A paper on speech synthesis has 'Dialogue Response' in its title, which shares many "
     "letter groups with 'response' and with the typo 'respones', so char_ngram lifts it although it is not about evaluation. The important word, "
     "'evaluation', is only one of several and gets no extra weight."),
    ("T5", ["Long Dialog Summarization", "Controllable Text Summarization: Unraveling"],
     "Phase 1 'corrects' 'contolable' to 'consolable', so the idea of control is lost before the features are computed. "
     "The learned ranker then boosts general summarization papers with short matching titles above the survey on exactly this topic."),
    ("N1", ["Exploring Prompting Large Language Models as Explainable", "SummIt"],
     "Feature sparsity: the title says 'explainable metrics' and never 'summary', so the title features are nearly silent for a fully "
     "relevant paper. Phase 1 found it through the full text. MAP still improves for this query, but nDCG@10 drops slightly."),
]


def make_figures(per_query):
    a = per_query[per_query["system"] == P1].set_index("id")["MAP"]
    b = per_query[per_query["system"] == LTR].set_index("id")["MAP"]
    diff = (b - a).sort_values()
    labels = [f"{i}  {per_query[per_query['id'] == i]['query'].iloc[0][:44]}" for i in diff.index]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.barh(labels, diff.values, color=[BLUE if v > 0 else RED for v in diff.values], height=0.7)
    for y, v in enumerate(diff.values):
        ax.text(v + (0.004 if v > 0 else -0.004), y, f"{v:+.2f}", va="center",
                ha="left" if v > 0 else "right", fontsize=7.5)
    ax.axvline(0, color="#555", linewidth=0.8)
    ax.set_xlim(diff.min() - 0.04, diff.max() + 0.04)
    ax.set_xlabel("change in average precision, learned ranking minus Phase 1 fusion")
    ax.tick_params(labelsize=7.5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "per_query_change.png"), dpi=170)
    plt.close(fig)


def make_report():
    per_query = pd.read_csv(os.path.join(RESULTS, "per_query.csv"))
    overall = pd.read_csv(os.path.join(RESULTS, "overall.csv"), index_col=0)
    by_type = pd.read_csv(os.path.join(RESULTS, "by_type.csv"))
    by_sub = pd.read_csv(os.path.join(RESULTS, "by_subtopic.csv"))
    advanced = pd.read_csv(os.path.join(RESULTS, "advanced.csv"))
    moves = pd.read_csv(os.path.join(RESULTS, "rank_moves.csv"))
    with open(os.path.join(RESULTS, "summary.json"), encoding="utf-8") as f:
        s = json.load(f)
    with open(os.path.join(HERE, "data", "queries.json"), encoding="utf-8") as f:
        queries = json.load(f)
    make_figures(per_query)

    base = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=base["BodyText"], fontSize=10.5, leading=14.5, spaceAfter=6)
    small = ParagraphStyle("s", parent=body, fontSize=8.5, leading=11, spaceAfter=0)
    h1 = ParagraphStyle("h1", keepWithNext=1, parent=base["Heading1"], fontSize=15, spaceBefore=12, spaceAfter=6)
    h2 = ParagraphStyle("h2", keepWithNext=1, parent=base["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4)
    story = []
    say = lambda text, style=body: story.append(Paragraph(text, style))

    def table(header, rows, widths=None, bold=(), together=False):
        cells = [[Paragraph(f"<b>{h}</b>", small) for h in header]]
        for n, row in enumerate(rows):
            cells.append([Paragraph(f"<b>{c}</b>" if n in bold else str(c), small) for c in row])
        t = Table(cells, colWidths=[w * cm for w in widths] if widths else None, repeatRows=1)
        t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.black),
                               ("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.lightgrey),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
        story.extend([KeepTogether(t) if together else t, Spacer(1, 8)])

    num = lambda v: f"{v:.3f}"
    pval = lambda p: "p &lt; 0.001" if p < 0.001 else f"p = {p:.3f}"
    o, t, c = overall, s["tests"], s["learned_vs_average"]

    say("Phase 2: Evaluation Report", base["Title"])
    say("Fusion ranking vs. learned ranking on an arXiv cs.CL search engine<br/>"
        "Team: Tariq, Anas, Haneen | Course: Information Retrieval")

    say("1. Main result", h1)
    say(f"The learned ranker beats the Phase 1 fusion on all metrics. MAP goes from {num(o.loc[P1, 'MAP'])} to "
        f"<b>{num(o.loc[LTR, 'MAP'])}</b> ({pval(t['MAP']['p_value'])}) and nDCG@10 from {num(o.loc[P1, 'nDCG@10'])} to "
        f"<b>{num(o.loc[LTR, 'nDCG@10'])}</b> ({pval(t['nDCG@10']['p_value'])}). By MAP it is better on {t['MAP']['helped']} "
        f"of 20 queries and worse on {t['MAP']['hurt']}; by nDCG@10 it is worse on {t['nDCG@10']['hurt']}.")
    say(f"<b>Most of this gain comes from the new features, not from the learning.</b> As a control we averaged the features with "
        f"equal weights and no training. That already reaches a MAP of {num(o.loc[AVG, 'MAP'])} and nDCG@10 of "
        f"{num(o.loc[AVG, 'nDCG@10'])}. The trained weights add only {c['MAP']['difference']:+.3f} MAP on top "
        f"({pval(c['MAP']['p_value'])}), which is not statistically significant with 20 queries, and nDCG@10 does not improve at all.")
    table(["System"] + METRIC_NAMES, [[i] + [num(v) for v in r[METRIC_NAMES]] for i, r in o.iterrows()],
          [5.6, 2.1, 2.3, 2.3, 2.1, 2.3], bold=[list(o.index).index(LTR)])
    say("Each query has between 20 and 42 relevant papers, so Recall@10 can never be higher than 0.5. We therefore also report "
        "Recall@50. nDCG uses the grades (2 = relevant, 1 = partly relevant); the other metrics count both as relevant.")

    say("2. Setup", h1)
    say(f"<b>Corpus.</b> All results use the {s['n_docs']} papers that are in data/corpus.json: 110 each for machine translation, "
        "question answering, summarization and dialogue systems, but only 14 for sentiment analysis, because downloads failed "
        "during that part of the crawl. The Phase 1 report says 550 papers; that number does not match the stored file.")
    say("<b>Queries.</b> 20 queries: 5 keyword (K), 5 natural language (N), 5 ambiguous (A) and 5 noisy (T). Appendix A explains why "
        "each is hard, and Appendix B lists the relevant papers.")
    say("<b>Relevance judgments.</b> For each query we collected candidates from the titles of all papers plus two rankings (BM25 and "
        "TF-IDF on title and abstract, using a clean description of the topic). They were graded 2, 1 or 0 from the "
        "title and, for borderline papers, the abstract. The judgments were drafted with an AI assistant (Claude); see section 8.")
    say("<b>Phase 1 system.</b> The same code as Phase 1 with its default mode, reciprocal rank fusion (RRF) of BM25 and LSA. The only "
        "change is that ties are now sorted the same way on every computer.")
    say("<b>Honest testing.</b> We use leave-one-query-out: 20 models are trained, each on 19 queries, and each is tested only on the "
        f"query it has not seen. Testing on the training queries would give a MAP of {num(s['in_sample_map'])} instead of "
        f"{num(o.loc[LTR, 'MAP'])}, so there is little overfitting. P-values come from a paired randomization test.")

    say("3. Features", h1)
    from features import FEATURES
    w, ab = s["weights"], s["ablation"]
    full = ab["all 11 features"]
    table(["Feature", "Meaning", "Weight", "MAP change if removed"],
          [[f, d, f"{w[f]:+.2f}", f"{ab['without ' + f] - full:+.3f}"] for f, d in FEATURES.items()], [3.2, 8.2, 1.8, 3.5])
    say("The three features that matter most are char_ngram, dense_title and dense_full. The other features change MAP by less than "
        "0.002 when removed, so a smaller model would work as well. We keep them because the assignment asks for these signals "
        "and they make the explanations in the GUI easier to read.")
    r = s["with_removed_features"]
    say("bm25_field has a small negative weight although a BM25 match should be good. It carries almost the same information as "
        "char_ngram, and when two features overlap a linear model can give one too much weight and correct it with the other. "
        "We removed two more features for this reason: the RRF score itself and an IDF-weighted overlap. "
        f"Adding them back leaves the final model unchanged (MAP {num(r['pairwise'])}). "
        "They would help the other two models a little "
        f"(logistic {num(r['logistic'])}, boosted trees {num(r['boosting'])}), but not enough to win.")

    say("4. Why the pairwise model", h1)
    say("We compared three models. The two pointwise models predict the relevance of each paper separately. The pairwise model "
        "(a linear RankNet) learns from pairs, 'this paper should be above that one', which is closer to what a ranking needs. "
        "It has the highest MAP and it is linear, so its score is exactly the sum of the feature effects shown in the GUI. The settings "
        "(regularization, number of trees) were fixed beforehand and not tuned. We did pick the model by looking at these same 20 "
        "queries, so its lead over the other two is slightly optimistic.")

    say("5. Results per topic", h1)
    story.append(Image(os.path.join(RESULTS, "per_query_change.png"), width=16.5 * cm, height=10.7 * cm))
    a = per_query[per_query["system"] == P1].set_index("id")
    b = per_query[per_query["system"] == LTR].set_index("id")
    say("Phase 1 fusion &rarr; learned ranking for every query topic:".replace("&rarr;", "to"), h2)
    table(["Query"] + METRIC_NAMES,
          [[i] + [f"{a.loc[i, m]:.2f} / {b.loc[i, m]:.2f}" for m in METRIC_NAMES] for i in a.index],
          [1.8, 2.9, 2.9, 2.9, 2.9, 2.9])
    say("Average per query type:", h2)
    kinds = list(dict.fromkeys(by_type["type"]))
    get = lambda d, col, k, sys, m: d[(d[col] == k) & (d["system"] == sys)][m].iloc[0]
    table(["Type"] + METRIC_NAMES, [[k] + [f"{get(by_type, 'type', k, P1, m):.2f} / {get(by_type, 'type', k, LTR, m):.2f}"
                                           for m in METRIC_NAMES] for k in kinds], [3.3, 2.6, 2.6, 2.6, 2.6, 2.6])
    say("Average per arXiv sub-topic (ranking only the papers of that sub-topic, for queries with at least 5 relevant papers in it):", h2)
    subs = list(dict.fromkeys(by_sub["subtopic"]))
    table(["Sub-topic", "Queries"] + METRIC_NAMES,
          [[k, int(get(by_sub, "subtopic", k, P1, "queries"))] +
           [f"{get(by_sub, 'subtopic', k, P1, m):.2f} / {get(by_sub, 'subtopic', k, LTR, m):.2f}" for m in METRIC_NAMES]
           for k in subs], [3.4, 1.7, 2.3, 2.3, 2.3, 2.3, 2.3])
    say("In each cell: Phase 1 / learned. Sentiment analysis says nothing about the rankers: all 14 of its papers are relevant to its "
        "single query, so any order is perfect.")

    def cases(items):
        for qid, titles, why in items:
            q = next(x for x in queries if x["id"] == qid)
            say(f"{qid}: \"{q['query']}\"", h2)
            say(f"Phase 1 searched for \"{s['cleaned_queries'][qid]}\". AP {a.loc[qid, 'MAP']:.2f} to {b.loc[qid, 'MAP']:.2f}, "
                f"P@10 {a.loc[qid, 'P@10']:.1f} to {b.loc[qid, 'P@10']:.1f}, "
                f"nDCG@10 {a.loc[qid, 'nDCG@10']:.2f} to {b.loc[qid, 'nDCG@10']:.2f}.")
            rows = []
            for part in titles:
                hit = moves[(moves["id"] == qid) & moves["title"].str.contains(part, regex=False)]
                if len(hit) == 0:
                    continue
                m = hit.iloc[0]
                effects = m[list(FEATURES)].astype(float)
                top = effects.reindex(effects.abs().sort_values(ascending=False).index)[:3]
                rows.append([m["title"], int(m["grade"]), int(m["phase1_rank"]), int(m["learned_rank"]),
                             ", ".join(f"{f} {v:+.2f}" for f, v in top.items())])
            table(["Paper", "Grade", "Phase 1 rank", "Learned rank", "Largest feature effects"], rows, [6.2, 1.4, 1.7, 1.8, 5.6],
                  together=True)
            say(why)

    say("6. Where learning to rank helped", h1)
    cases(HELPED)
    say("7. Where learning to rank hurt", h1)
    cases(HURT)
    say("What the failures have in common", h2)
    say("The ranker trusts titles and letter patterns. It fails when the title does not mention the topic (N1, N2), when letters match but "
        "meaning does not (T4), and when the spelling step has already destroyed a word (T5). The ambiguous abbreviations SA and CLS stay "
        f"weak in both systems (AP {b.loc['A3', 'MAP']:.2f} and {b.loc['A4', 'MAP']:.2f}): none of our features knows "
        "what an abbreviation means.")

    say("8. Limitations", h1)
    for text in [
        "<b>20 queries is a small sample.</b> Differences of 0.01 to 0.02, such as learned weights against equal weights, cannot be trusted.",
        "<b>The judgments may favour the learned ranker.</b> Papers were judged from titles and abstracts, and the learned ranker uses title "
        "and abstract features while Phase 1 treats title and full text as one block. Part of the gain may come from this.",
        f"<b>The grades are subjective.</b> As a check we counted only grade 2 as relevant: MAP is then {num(s['strict_map']['phase1'])} "
        f"for Phase 1 and {num(s['strict_map']['learned'])} for the learned ranker, so the conclusion stays the same.",
        "<b>AI assistance.</b> The code, the first draft of the judgments and this report were made with Claude. See ai-logs/phase2/.",
    ]:
        say("&bull; " + text)

    say("9. Advanced track", h1)
    ar, se = advanced[advanced["track"] == "Arabic"], advanced[advanced["track"] == "Session"]
    m = s["mmr"]
    say(f"<b>Arabic queries.</b> A small dictionary translates Arabic field terms to English before searching. For five evaluation queries "
        f"written in Arabic, MAP is {num(ar['MAP_after'].mean())} against {num(ar['MAP_before'].mean())} for the original queries "
        "(one of which contains typos in English but not in Arabic). It only works for words in the dictionary, and we wrote both "
        "the dictionary and the test, so this is the best case.")
    say(f"<b>Session personalization.</b> The last three queries pull the ranking towards their topic. We simulated one helpful previous "
        f"query for each ambiguous query: MAP rises from {num(se['MAP_before'].mean())} to {num(se['MAP_after'].mean())}, most of all for "
        f"SA ({se[se['id'] == 'A3']['MAP_before'].iloc[0]:.2f} to {se[se['id'] == 'A3']['MAP_after'].iloc[0]:.2f}). The previous "
        "queries were chosen to be on topic. An unrelated previous query would probably hurt, which is why it is off by default.")
    say(f"<b>Diverse results (MMR).</b> The average similarity between the top 10 papers drops from {num(m['similarity_before'])} to "
        f"{num(m['similarity_after'])} and nDCG@10 from {num(m['ndcg_before'])} to {num(m['ndcg_after'])}: slightly more variety for "
        "a small loss in relevance.")
    say("Multi-modal retrieval was not done.")

    story.append(PageBreak())
    say("Appendix A: queries and why they are hard", h1)
    table(["ID", "Query", "What is relevant", "Why it is hard", "Relevant papers"],
          [[q["id"], q["query"], q["intent"], q["why_hard"], len(q["relevant"])] for q in queries], [1.1, 3.5, 4.2, 6.5, 1.8])
    say("Appendix B: relevant papers (arXiv ids)", h1)
    say("Titles and grades are in data/queries.json.")
    for q in queries:
        for grade, name in ((2, "relevant"), (1, "partly relevant")):
            say(f"<b>{q['id']} {name}:</b> " + ", ".join(x["arxiv_id"] for x in q["relevant"] if x["grade"] == grade), small)
        story.append(Spacer(1, 4))

    def footer(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.drawCentredString(A4[0] / 2, 1 * cm, str(doc.page))

    SimpleDocTemplate(os.path.join(HERE, "evaluation_report.pdf"), pagesize=A4, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                      leftMargin=2 * cm, rightMargin=2 * cm, title="Phase 2: Evaluation Report",
                      author="Tariq, Anas, Haneen").build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    make_report()
