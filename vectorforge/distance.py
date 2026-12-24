import numpy as np

def dot(vectors, q):
    """vectors: (N, D), q: (D,). Return N dot products."""
    return vectors @ q

def euclidean(vectors, q):
    """Return N distances. Smaller is closer."""
    diff = vectors - q
    return (np.sum(diff**2 , axis=1))**0.5

def cosine(vectors, q):
    """Return N similarities. Bigger is closer. Handle zero vectors."""
    top = vectors @ q 
    bottom = (np.sqrt(np.sum(vectors**2, axis=1))) * (np.sqrt(np.sum(q**2)))
    bottom = np.where(bottom == 0 , 1, bottom)
    return top/bottom