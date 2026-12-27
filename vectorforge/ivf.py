import numpy as np
from .distance import euclidean
from .kmeans import kmeans
from .brute import search as brute_search

class IVFIndex:
    def __init__(self, n_clusters=10):
        self.n_clusters = n_clusters

    def build(self, vectors, ids):
        if len(ids) != len(vectors):
            raise ValueError("need one id per vector")
        if len(set(ids)) != len(ids):
            raise ValueError("ids must be unique")
        self.vectors, self.ids = vectors, ids
        self.centres, labels = kmeans(vectors, self.n_clusters)
        self.lists= [np.where(labels == c)[0] for c in range (self.n_clusters)]
    
    def search(self, q, k=5, nprobe=1, metric="euclidean"):
        dists = euclidean(self.centres, q)          
        nearest = np.argsort(dists)[:nprobe]    
        rows = np.concatenate([self.lists[c] for c in nearest])
        sub_ids = [self.ids[r] for r in rows]
        return brute_search(self.vectors[rows], sub_ids, q, k , metric)

    def save(self, path):
        lists = {f"list_{c}": rows for c, rows in enumerate(self.lists)}
        np.savez(path, vectors= self.vectors, ids=np.array(self.ids), centres=self.centres, **lists)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        index = cls(n_clusters=len(data["centres"]))
        index.vectors = data["vectors"]
        index.ids = data["ids"].tolist()
        index.centres = data["centres"]
        index.lists = [data[f"list_{c}"] for c in range(index.n_clusters)]
        return index