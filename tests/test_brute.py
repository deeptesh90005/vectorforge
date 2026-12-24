import numpy as np
from vectorforge.distance import dot, euclidean, cosine
from vectorforge.brute import search

V = np.array([[1, 0], [0, 1], [3, 4]], dtype=np.float32)
q = np.array([1, 0], dtype=np.float32)
IDS = ["a", "b", "c"]

def names(metric, k=2):
    return [i for i, _ in search(V, IDS, q, k, metric)]

def test_scores():
    assert np.allclose(dot(V, q), [1, 0, 3])
    assert np.allclose(euclidean(V, q), [0, np.sqrt(2), np.sqrt(20)])
    assert np.allclose(cosine(V, q), [1, 0, 0.6])

def test_ranking():
    assert names("euclidean") == ["a", "b"]
    assert names("cosine") == ["a", "c"]
    assert names("dot") == ["c", "a"]
    assert len(names("cosine", 10)) == 3