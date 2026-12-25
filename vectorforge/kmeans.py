import numpy as np
from .distance import euclidean

def kmeans(vectors, n_clusters, n_iters=20, seed=0):
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(vectors), n_clusters, replace=False)
    centres = vectors[pick].astype(np.float32)

    for i in range (n_iters):

        labels = np.array([np.argmin(euclidean(centres , v)) for v in vectors])

        for c in range(n_clusters):
            members = vectors[labels == c]
            if len(members) >0 :
                centres[c] = members.mean(axis=0)

    return centres , labels 
