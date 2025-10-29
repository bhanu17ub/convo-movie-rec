# Conversational Movie Recommender (Grad Seminar Project)

A lightweight, research-style conversational recommender that combines **TF-IDF** and **BM25** (and can later add embeddings + LLM reranking) in a clean **Streamlit** UI.

## Quick Start (Local)

```bash
pip install -r requirements.txt
python scripts/build_indexes.py --csv data/movies.csv
streamlit run app/app.py
```

Open the URL shown in your terminal.

## Team Workflow

- **Member 1 (Data & Indexing):** expand `data/movies.csv` to 500–3000 rows; re-run the build script.
- **Member 2 (Retrieval):** extend `core/retrieve.py` with embeddings/FAISS and genre/year filters.
- **Member 3 (LLM Rerank + Explain):** add `core/rerank.py` to call an LLM to rerank candidates and generate explanations (cached).
- **Member 4 (UI & Evaluation):** add Streamlit tabs (Chat / Evaluation / A/B), sliders, and charts.

## Colab + Replit (Alternative)

- Run indexing in **Google Colab** (copy repo, install `requirements.txt`, run `scripts/build_indexes.py`).
- Upload `data/` artifacts to **Replit** and run Streamlit. Create `.replit` with:
```
run = "bash -lc 'pip install -r requirements.txt && streamlit run app/app.py --server.port $PORT --server.address 0.0.0.0'"
```

## Config

`config.yaml` controls paths and weights for hybrid scoring.

## Next Steps

- Add embeddings + FAISS
- Add LLM rerank + explanations
- Add Evaluation tab with Precision@K / nDCG
