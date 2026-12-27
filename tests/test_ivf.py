import numpy as np
from vectorforge.ivf import IVFIndex
from vectorforge.brute import search

def test_all_clusters_matches_brute():
    X = np.random.default_rng(1).random((200, 8)).astype(np.float32)
    ids = list(range(200))
    index = IVFIndex(n_clusters=5)
    index.build(X, ids)
    got = index.search(X[0], k=5, nprobe=5)
    want = search(X, ids, X[0], k=5, metric="euclidean")
    assert [i for i, _ in got] == [i for i, _ in want]


def test_save_load(tmp_path):
    X = np.random.default_rng(2).random((100, 8)).astype(np.float32)
    index = IVFIndex(n_clusters=4)
    index.build(X, list(range(100)))
    index.save(tmp_path / "index.npz")
    loaded = IVFIndex.load(tmp_path / "index.npz")
    assert loaded.search(X[0], nprobe=2) == index.search(X[0], nprobe=2)