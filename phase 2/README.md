# Phase 2: learned ranking for the arXiv cs.CL search engine

Team: Tariq, Anas, Haneen. Course: Information Retrieval.

Phase 1 combined BM25 and dense (LSA) search with a fixed formula. Phase 2 adds a ranking model trained on 20 judged queries, and a GUI switch between the two.

## Run it with one command

You need [Docker](https://www.docker.com/products/docker-desktop/) installed and running.

```
git clone https://github.com/TariqAltarawneh/information-retrieval-project.git
cd "information-retrieval-project/phase 2"
docker compose up --build
```

Wait for `Running on local URL`, then open **http://localhost:7860**. The first build takes several minutes, because it installs the libraries, trains the ranker and runs the whole evaluation. Stop it with Ctrl+C.

## Demo video

DEMO VIDEO LINK GOES HERE

## Result

Tested with leave-one-query-out: every query is ranked by a model that never saw it.

| System | P@10 | Recall@50 | MAP | nDCG@10 |
|---|---|---|---|---|
| Phase 1 fusion (RRF) | 0.640 | 0.619 | 0.498 | 0.631 |
| Same features, equal weights, no training | 0.735 | 0.655 | 0.576 | 0.742 |
| **Learned ranker** | **0.740** | **0.678** | **0.588** | **0.740** |

The learned ranker is clearly better than Phase 1, but most of the gain comes from the new features and not from the training. The full comparison and the failure cases are in [evaluation_report.pdf](evaluation_report.pdf).

## Files

| File | What it does |
|---|---|
| `phase2.ipynb` | runs everything step by step and shows the results |
| `engine.py` | the Phase 1 engine |
| `features.py` | the 11 ranking features |
| `ranker.py` | the three learning-to-rank models and the leave-one-query-out training |
| `metrics.py` | P@10, Recall, MAP, nDCG |
| `run_phase2.py` | features, training, evaluation, saved model and report in one go |
| `make_report.py` | writes `evaluation_report.pdf` from the results |
| `extras.py` | advanced track: Arabic queries, diverse results, session personalization |
| `app.py` | the GUI |
| `data/queries.json` | the 20 queries, why each is hard, and the graded relevant papers |
| `data/corpus.json.gz` | the 454 papers (compressed Phase 1 corpus) |
| `results/` | all result tables, and every feature value in `features.csv.gz` |
| `ai-logs/phase2/` | AI usage disclosure |

## Run it without Docker

Python 3.12:

```
pip install -r requirements.txt
python run_phase2.py
python app.py
```
