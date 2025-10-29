import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def _normalize(arr):
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0: return arr
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn < 1e-12:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)

def tfidf_scores(query, tfidf_vectorizer, tfidf_matrix, k=None):
    qv = tfidf_vectorizer.transform([query.lower()])
    sims = cosine_similarity(qv, tfidf_matrix).ravel()
    if k is None: return sims
    idx = np.argsort(-sims)[:k]
    return idx, sims[idx]

def bm25_scores(query, bm25, k=None):
    tokens = query.lower().split()
    scores = np.array(bm25.get_scores(tokens), dtype=float)
    if k is None: return scores
    idx = np.argsort(-scores)[:k]
    return idx, scores[idx]

def retrieve(query, tfidf_vectorizer, tfidf_matrix, bm25, k=10, w_tfidf=0.6, w_bm25=0.4):
    """Return top-k indices and a dict of component scores."""
    tfidf_all = tfidf_scores(query, tfidf_vectorizer, tfidf_matrix, k=None)
    bm25_all  = bm25_scores(query, bm25, k=None)

    # normalize to [0,1] and combine
    tfidf_n = _normalize(tfidf_all)
    bm25_n  = _normalize(bm25_all)
    final = w_tfidf * tfidf_n + w_bm25 * bm25_n

    idx = np.argsort(-final)[:k]
    return idx.tolist(), {
        "final": final[idx].astype(float).tolist(),
        "tfidf": tfidf_n[idx].astype(float).tolist(),
        "bm25": bm25_n[idx].astype(float).tolist(),
    }
