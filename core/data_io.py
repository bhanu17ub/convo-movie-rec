import json, pickle
import scipy.sparse as sp
import yaml

def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def load_tfidf(paths):
    with open(paths["tfidf_vectorizer"], "rb") as f: vec = pickle.load(f)
    X = sp.load_npz(paths["tfidf_matrix"])
    return vec, X

def load_bm25(path):
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data["bm25"], data["tokens"]

def load_manifest(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
