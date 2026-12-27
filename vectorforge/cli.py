import argparse
import numpy as np
from .ivf import IVFIndex

def main():
    parser = argparse.ArgumentParser(prog="vectorforge")
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build")
    b.add_argument("vectors")          
    b.add_argument("index")            
    b.add_argument("--clusters", type=int, default=10)

    s = sub.add_parser("search")
    s.add_argument("index")
    s.add_argument("row", type=int)   
    s.add_argument("--k", type=int, default=5)
    s.add_argument("--nprobe", type=int, default=1)

    args = parser.parse_args()

    if args.command == "build":
        X = np.load(args.vectors)
        index = IVFIndex(n_clusters=args.clusters)
        index.build(X, list(range(len(X))))
        index.save(args.index)
    else:
        index = IVFIndex.load(args.index)
        q = index.vectors[args.row]
        for i, score in index.search(q, k=args.k, nprobe=args.nprobe):
            print(i, score)

if __name__ == "__main__":
    main()