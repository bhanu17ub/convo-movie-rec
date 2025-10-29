#!/usr/bin/env python3
import os, json, pickle, argparse
import pandas as pd
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from rank_bm25 import BM25Okapi
import yaml

def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def clean_text(s):
    if not isinstance(s, str): return ""
    return s.replace("\n"," ").strip().lower()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    csv_path = args.csv or cfg["paths"]["csv"]
    df = pd.read_csv(csv_path)

    # ensure columns
    for col in ["title","overview","genres","year","language","poster_url","runtime"]:
        if col not in df.columns: df[col] = ""
    if "movie_id" not in df.columns:
        df["movie_id"] = np.arange(1, len(df)+1)

    # compose text
    df["__text__"] = (df["title"].fillna("") + " " + df["overview"].fillna("")).map(clean_text)

    # build TF-IDF
    if cfg["build"].get("make_tfidf", True):
        print("[build] TF-IDF...")
        vec = TfidfVectorizer(max_features=50000, ngram_range=(1,2), stop_words="english")
        X = vec.fit_transform(df["__text__"].tolist())
        os.makedirs(os.path.dirname(cfg["paths"]["tfidf_vectorizer"]), exist_ok=True)
        with open(cfg["paths"]["tfidf_vectorizer"], "wb") as f: pickle.dump(vec, f)
        sp.save_npz(cfg["paths"]["tfidf_matrix"], X)
        print("  saved:", cfg["paths"]["tfidf_vectorizer"], cfg["paths"]["tfidf_matrix"])

    # build BM25
    if cfg["build"].get("make_bm25", True):
        print("[build] BM25...")
        tokens = [t.split() for t in df["__text__"].tolist()]
        bm25 = BM25Okapi(tokens)
        with open(cfg["paths"]["bm25_index"], "wb") as f:
            pickle.dump({"tokens": tokens, "bm25": bm25}, f)
        print("  saved:", cfg["paths"]["bm25_index"])

    # manifest for UI
    manifest = df[["movie_id","title","overview","genres","year","language","poster_url","runtime"]].to_dict(orient="records")
    with open(cfg["paths"]["manifest"], "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print("  saved manifest:", cfg["paths"]["manifest"])
    print("[done]")

if __name__ == "__main__":
    main()
