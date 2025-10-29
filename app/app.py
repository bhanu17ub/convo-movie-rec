# app/app.py

import os
import sys
from pathlib import Path

# --- Make sure project root (with 'core', 'data', etc.) is on sys.path ---
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402
from core.data_io import load_config, load_tfidf, load_bm25, load_manifest  # noqa: E402
from core.retrieve import retrieve  # noqa: E402


# ---------------------- Streamlit UI setup ----------------------
st.set_page_config(page_title="Convo Movie Rec — Grad Project", page_icon="🎬", layout="wide")
st.title("🎬 Conversational Movie Recommender — Grad Seminar Project")
st.caption("Type a preference like: *mind-bending sci-fi like Inception but lighter*")


# ---------------------- Bootstrap cached assets ----------------------
@st.cache_resource(show_spinner=True)
def bootstrap():
    # config.yaml is at the project root (same level as app/, core/, data/)
    cfg = load_config(str(ROOT / "config.yaml"))

    # Load indexes/manifest using paths defined in config.yaml
    tfidf_vec, tfidf_mat = load_tfidf(cfg["paths"])
    bm25, _ = load_bm25(cfg["paths"]["bm25_index"])
    manifest = load_manifest(cfg["paths"]["manifest"])
    return cfg, tfidf_vec, tfidf_mat, bm25, manifest


try:
    cfg, tfidf_vec, tfidf_mat, bm25, manifest = bootstrap()
except FileNotFoundError as e:
    st.error(f"Missing file: {e}. Make sure you ran the index builder and paths in config.yaml are correct.")
    st.stop()
except Exception as e:
    st.exception(e)
    st.stop()


# ---------------------- Sidebar controls ----------------------
with st.sidebar:
    st.header("⚙️ Weights")
    w_tfidf = st.slider("TF-IDF weight", 0.0, 1.0, float(cfg["weights"]["tfidf"]), 0.05)
    w_bm25  = st.slider("BM25 weight",   0.0, 1.0, float(cfg["weights"]["bm25"]), 0.05)
    if w_tfidf + w_bm25 == 0:
        st.warning("Increase at least one weight.")


# ---------------------- Query input ----------------------
with st.form("search_form", clear_on_submit=False):
    query = st.text_input("Your request", "")
    submitted = st.form_submit_button("Search")

if submitted and query.strip() and (w_tfidf + w_bm25 > 0):
    try:
        idxs, scores = retrieve(
            query,
            tfidf_vec,
            tfidf_mat,
            bm25,
            k=5,
            w_tfidf=w_tfidf,
            w_bm25=w_bm25,
        )
    except Exception as e:
        st.exception(e)
        st.stop()

    if len(idxs) == 0:
        st.info("No results. Try different keywords or adjust weights.")
    else:
        n = min(5, len(idxs))
        cols = st.columns(n)
        for c, i, f, t, b in zip(cols, idxs[:n], scores["final"][:n], scores["tfidf"][:n], scores["bm25"][:n]):
            m = manifest[i]
            with c:
                if m.get("poster_url"):
                    st.image(m["poster_url"], use_container_width=True)
                title = m.get("title", "Untitled")
                year = m.get("year", "")
                st.markdown(f"**{title}** {f'({year})' if year else ''}")
                st.caption(m.get("genres", " ").replace("|", ", "))
                st.progress(min(max(float(f), 0.0), 1.0), text=f"Match {f:.2f} (tfidf {t:.2f} / bm25 {b:.2f})")
                overview = m.get("overview", "")
                if overview:
                    st.write(overview[:160] + ("…" if len(overview) > 160 else ""))
else:
    if not submitted:
        st.info("Enter a request above and press **Search**.")
