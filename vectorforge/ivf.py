import numpy as np
from .distance import euclidean
from .kmeans import kmeans
from .brute import search as brute_search

class IVFIndex:
    def __init__(self, n_clusters=10):
        self.n_clusters = n_clusters

    def build(self, vectors, ids):
        self.vectors, self.ids = vectors, ids
        self.centres, labels = kmeans(vectors, self.n_clusters)
        self.lists= [np.where(labels == c)[0] for c in range (self.n_clusters)]
    
    def search(self, q, k=5, nprobe=1, metric="euclidean"):
        dists = euclidean(self.centres, q)          
        nearest = np.argsort(dists)[:nprobe]    
        rows = np.concatenate([self.lists[c] for c in nearest])
        sub_ids = [self.ids[r] for r in rows]
        return brute_search(self.vectors[rows], sub_ids, q, k , metric)