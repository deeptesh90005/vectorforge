import numpy as np
from .distance import dot, euclidean, cosine

def search(vectors, ids, q, k=5, metric="cosine"):
    """Return up to k (id, score) pairs, best first."""
    if metric == "euclidean":
        scores = euclidean(vectors, q)
        order = np.argsort(scores)
    elif metric == "cosine":
        scores = cosine(vectors, q)
        order = np.argsort(-scores)
    elif metric == "dot":
        scores = dot(vectors, q)
        order = np.argsort(-scores)
    else : 
        raise ValueError("unknown metric")
    return [(ids[i], float(scores[i])) for i in order[:k]]