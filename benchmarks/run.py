import csv, time
import h5py
import numpy as np
import matplotlib.pyplot as plt
from vectorforge.brute import search
from vectorforge.ivf import IVFIndex

K = 10

def run_queries(fn, queries):
    start = time.perf_counter()
    results = [{i for i, _ in fn(q)} for q in queries]
    ms = (time.perf_counter() - start) * 1000 / len(queries)
    return results, ms

with h5py.File("sift-128-euclidean.hdf5", "r") as f:
    train = f["train"][:100_000].astype(np.float32)
    queries = f["test"][:100].astype(np.float32)

table = [["n", "nprobe", "recall", "ms", "speedup", "build_s", "MB"]]
for n in [1_000, 10_000, 100_000]:
    X, ids = train[:n], list(range(n))
    truth, brute_ms = run_queries(lambda q: search(X, ids, q, K, "euclidean"), queries)

    index = IVFIndex(n_clusters=int(n ** 0.5))
    start = time.perf_counter()
    index.build(X, ids)
    build_s = time.perf_counter() - start
    mb = (X.nbytes + index.centres.nbytes + sum(l.nbytes for l in index.lists)) / 1e6

    points = []
    for nprobe in [1, 2, 4, 8, 16, 32]:
        found, ms = run_queries(lambda q: index.search(q, K, nprobe), queries)
        recall = np.mean([len(t & a) / K for t, a in zip(truth, found)])
        table.append([n, nprobe, recall, ms, brute_ms / ms, build_s, mb])
        points.append((ms, recall))
        print(table[-1])
    plt.plot(*zip(*points), marker="o", label=f"n={n}")

with open("benchmarks/results.csv", "w", newline="") as f:
    csv.writer(f).writerows(table)
plt.xlabel("Query latency (ms)")
plt.ylabel("Recall@10")
plt.legend()
plt.savefig("benchmarks/recall_latency.png", dpi=150)