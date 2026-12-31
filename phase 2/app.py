"""The GUI. Run with: python app.py  (or docker compose up)"""
import html
import os

import gradio as gr
import joblib
import numpy as np

from engine import SearchEngine
from extras import diversify, has_arabic, personalize, translate_arabic
from features import FEATURE_NAMES, FEATURES, FeatureBuilder
from run_phase2 import MODEL_FILE, grades_for, load_queries, main as run_everything

PHASE1, LEARNED = "Phase 1 fusion ranking", "Learned ranking"

if not os.path.exists(MODEL_FILE):      # first start without a trained model
    run_everything()

print("loading the search engine, about 20 seconds...")
engine = SearchEngine()
builder = FeatureBuilder(engine)
saved = joblib.load(MODEL_FILE)
queries = load_queries()
ids = engine.df["arxiv_id"].tolist()
eval_queries = {q["query"].lower(): q for q in queries}
held_out = {q.lower(): m for q, m in saved["held_out"].items()}


def ranks_of(scores):
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(scores), dtype=int)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def explanation_html(ranking, i, parts, X, bm25_rank, dense_rank):
    if ranking == PHASE1:
        b, d = bm25_rank[i], dense_rank[i]
        return (f"<p>RRF only looks at two rank positions: BM25 rank <b>{b}</b> and dense rank <b>{d}</b>.<br>"
                f"score = 1/(60+{b}) + 1/(60+{d}) = <b>{1 / (60 + b) + 1 / (60 + d):.4f}</b></p>")
    rows = ""
    biggest = np.abs(parts).max() + 1e-9
    for f in np.argsort(-np.abs(parts[i])):
        value = parts[i][f]
        name = FEATURE_NAMES[f]
        color = "#2a78d6" if value > 0 else "#d03b3b"
        width = 100 * abs(value) / biggest
        rows += (f"<tr><td title='{html.escape(FEATURES[name])}'><b>{name}</b><br>"
                 f"<small>{html.escape(FEATURES[name])}</small></td>"
                 f"<td>{X[i][f]:.2f}</td><td>{value:+.2f}</td>"
                 f"<td style='width:35%'><div style='height:10px;border-radius:3px;background:{color};"
                 f"width:{width:.0f}%'></div></td></tr>")
    return ("<p>Compared with the average paper for this query. Blue pushes the paper up, red pushes it down. "
            f"Total: <b>{parts[i].sum():+.2f}</b></p><table style='width:100%'><tr><th>feature</th>"
            f"<th>value</th><th>effect</th><th></th></tr>{rows}</table>")


def search(query, ranking, diverse, use_session, history):
    if not query or not query.strip():
        return "Please type a query."
    notes = []
    typed = query.strip()
    if has_arabic(typed):
        query = translate_arabic(typed)
        if not query:
            return "None of these Arabic words are in the small dictionary (see extras.py)."
        notes.append(f"Arabic query translated to: <b>{html.escape(query)}</b>")
    else:
        query = typed

    cleaned, phrases = engine.clean_query(query)
    notes.append(f"Searching for: <b>{html.escape(cleaned)}</b>"
                 + (f" | exact phrase: {html.escape(str(phrases))}" if phrases else ""))

    phase1 = engine.phase1_scores(query)
    X = builder.build(query)
    known = eval_queries.get(query.lower())
    # for the 20 evaluation queries we use the model that never saw that query,
    # so the GUI shows the same honest result as the report
    model = held_out.get(query.lower(), saved["final"])
    learned = model.score(X)
    if known and ranking == LEARNED:
        notes.append(f"Evaluation query {known['id']}: ranked by the model trained on the other 19 queries")

    chosen, other = (phase1, learned) if ranking == PHASE1 else (learned, phase1)
    if use_session and history:
        chosen = personalize(chosen, engine, history)
        notes.append("Personalized with: " + html.escape(", ".join(history[-3:])))
    mask = engine.phrase_mask(phrases)
    chosen = np.where(mask, chosen, chosen.min() - 1)
    other = np.where(mask, other, other.min() - 1)
    order = diversify(chosen, engine.doc_embeddings) if diverse else np.argsort(-chosen, kind="stable")
    order = [i for i in order if mask[i]][:10]
    other_rank = ranks_of(other)
    other_name = "learned" if ranking == PHASE1 else "Phase 1"

    parts = model.contributions(X)
    bm25, dense = engine.base_scores(cleaned)
    bm25_rank, dense_rank = ranks_of(bm25), ranks_of(dense)
    grades = grades_for(known, ids) if known else None
    if known:
        found = sum(grades[i] > 0 for i in order)
        notes.append(f"Relevant papers in the top 10: <b>{found}</b>")

    page = "<p>" + "<br>".join(notes) + "</p>"
    if not order:
        page += "<p>No results found.</p>"
    for rank, i in enumerate(order, start=1):
        move = other_rank[i] - rank
        arrow = f"&#9650; {move}" if move > 0 else (f"&#9660; {-move}" if move < 0 else "=")
        label = ""
        if grades is not None:
            label = " | " + {2: "&#9989; relevant", 1: "&#9745; partly relevant", 0: "&#10060; not relevant"}[grades[i]]
        page += (f"<div style='border:1px solid #8884;border-radius:8px;padding:10px;margin-bottom:10px'>"
                 f"<b>{rank}. <a href='{html.escape(engine.df['link'][i])}' target='_blank'>"
                 f"{html.escape(engine.df['title'][i])}</a></b><br>"
                 f"<small>{arrow} ({other_name} rank: {other_rank[i]}) | {engine.df['subtopic'][i]}{label}</small><br>"
                 f"{html.escape(engine.make_snippet(i, cleaned))}..."
                 f"<details><summary><b>Why is it ranked here?</b></summary>"
                 f"{explanation_html(ranking, i, parts, X, bm25_rank, dense_rank)}</details></div>")
    return page


def run_search(query, ranking, diverse, use_session, history):
    """Searches and remembers the query. Toggling the ranking does not add it twice."""
    q = (query or "").strip()
    q = translate_arabic(q) if has_arabic(q) else q
    if q and (not history or history[-1] != q):
        history = history + [q]
    past = history[:-1] if q else history      # a query must not personalize itself
    page = search(query, ranking, diverse, use_session, past)
    return page, history, "Session: " + (", ".join(history[-3:]) or "empty")


with gr.Blocks(title="arXiv cs.CL search, Phase 2") as demo:
    gr.Markdown("# arXiv cs.CL search\nSwitch the ranking to see how the learned ranker changes the results.")
    session = gr.State([])
    with gr.Row():
        box = gr.Textbox(label="Query (English or Arabic)", scale=4)
        pick = gr.Dropdown([(f"{q['id']} ({q['type']}): {q['query']}", q["query"]) for q in queries],
                           label="or pick an evaluation query", value=None, scale=3)
    ranking = gr.Radio([PHASE1, LEARNED], value=PHASE1, label="Ranking")
    with gr.Row():
        diverse = gr.Checkbox(label="Diverse results (MMR)")
        use_session = gr.Checkbox(label="Personalize with my previous queries")
        clear = gr.Button("Clear session", size="sm")
    button = gr.Button("Search", variant="primary")
    session_text = gr.Markdown("Session: empty")
    output = gr.HTML()

    inputs, outputs = [box, ranking, diverse, use_session, session], [output, session, session_text]
    button.click(run_search, inputs, outputs)
    box.submit(run_search, inputs, outputs)
    for control in (ranking, diverse, use_session):
        control.input(run_search, inputs, outputs)
    pick.input(lambda q: q, pick, box).then(run_search, inputs, outputs)
    clear.click(lambda: ([], "Session: empty"), None, [session, session_text])

if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("HOST", "127.0.0.1"), server_port=7860,
                inbrowser=os.environ.get("HOST") is None)
