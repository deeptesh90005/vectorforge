# VectorForge

A vector search engine built from scratch in Python and NumPy, with exact (brute-force) and approximate (IVF) search.

**Demo video:** ADD-LINK-HERE

## Installation
Developed with Python 3.13 on Windows.

```
git clone https://github.com/deeptesh90005/vectorforge.git
cd vectorforge
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Command line
```
python -c "import numpy as np; np.save('data.npy', np.random.random((1000,128)).astype('float32'))"
python -m vectorforge.cli build data.npy index.npz --clusters 31
python -m vectorforge.cli search index.npz 0 --k 5 --nprobe 3
```

## Library
```python
import numpy as np
from vectorforge.ivf import IVFIndex

X = np.random.random((1000, 128)).astype("float32")
index = IVFIndex(n_clusters=31)
index.build(X, list(range(len(X))))
print(index.search(X[0], k=5, nprobe=3, metric="euclidean"))
```

## Semantic search demo
```
python app.py
```

## Tests
```
python -m pytest
```

## Benchmarks
```
curl.exe -L -o sift-128-euclidean.hdf5 http://ann-benchmarks.com/sift-128-euclidean.hdf5
python -m benchmarks.run
```

See [DESIGN.md](DESIGN.md) for the design and results.