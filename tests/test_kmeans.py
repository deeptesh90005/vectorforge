import numpy as np
from vectorforge.kmeans import kmeans

def test_two_groups():
    X = np.array([[0, 0], [0, 1], [10, 10], [10, 11]], dtype=np.float32)
    centres, labels = kmeans(X, n_clusters=2)
    assert centres.shape == (2, 2)
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]