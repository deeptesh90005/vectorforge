# VectorForge: Design

## 1. Architecture
Vectors + IDs → k-means → IVF lists → search → CLI / demo app

| File | Role |
|---|---|
| distance.py | Dot product, Euclidean, cosine |
| brute.py | Exact search (baseline) |
| kmeans.py | Clustering |
| ivf.py | Approximate index, save and load |
| cli.py | Command line |
| app.py | Semantic search demo |

During the build process, K-means is used to divide the vectors into different clusters. During    searching, instead of checking every vector, the system searches only within the closest clusters to find the results. 

## 2. Algorithms

Brute Force: It calculates the similarity score for every vector, sorts the scores and returns the top K results. Since it checks all vectors, the result is exact. We use it as a baseline for comparison.

K-means: It starts with randomly selected cluster centres. Each vector is assigned to its nearest centre, and the centres are updated based on the average of their assigned vectors. This process is repeated 20 times.

IVF: It stores the row numbers of vectors belonging to each cluster. When a query comes in, it finds the nearest cluster centres and searches only the selected clusters using nprobe.

## 3. Design decisions
- Python with NumPy: I used Python and NumPy because they make the implementation simple and readable, while meeting the project requirements.
- IVF: I selected IVF because it is easy to implement and requires very little additional memory.
- √N clusters: I used the square root of the total number of vectors to decide the number of clusters. This helps balance the number of clusters and the size of each cluster.
- Row numbers: Instead of storing duplicate copies of vectors, I store only their row numbers to save memory.
- Random seed: A fixed random seed ensures that the clustering results remain consistent across different runs.

## 4. Complexity
N = vectors, D = dimensions, C = clusters, I = k-means iterations

| Operation | Time |
|---|---|
| Brute-force search |	O(ND + Nlog N) |
| K-means build | O(I . N .C. D) |
| IVF search | O(CD + Clog C + MD + Mlog M) |

- M = Number of vectors searched in selected clusters
For IVF, M is approximately nprobe × N/C, assuming clusters have roughly equal sizes.

The sorting terms (N log N, C log C and M log M) come from sorting the similarity scores or distances.

## 5. Results and trade-offs
![Recall vs latency](benchmarks/recall_latency.png)

SIFT, 100,000 vectors, 100 queries. Brute force: about 34 ms per query.

| nprobe | Recall@10 | Latency | Speedup |
|---|---|---|---|
| 1 | 43% | 0.26 ms | 133× |
| 8 | 92% | 3.1 ms | 11× |
| 16 | 97% | 5.8 ms | 6× |
| 32 | 99.6% | 8.1 ms | 4× |

- **Trade-off:** a higher nprobe gives better recall but slower search.
- **Small datasets:** at 1,000 vectors, IVF was slower than brute force from nprobe = 8.
- **Build time:** about 0.3 s at 1K, 3 s at 10K and 60 s at 100K.
- **Memory:** about 52 MB at 100K, of which the index adds about 1 MB.

## 6. Limitations

- The complete dataset must fit into RAM, so very large datasets can become difficult to handle.
- If vectors are added or deleted, the index needs to be rebuilt.
- Some clusters may contain more vectors than others, which can make certain searches slower.
- K-means uses Python loops to process vectors, so building the index can be slow for large datasets.
- Clustering uses Euclidean distance, which may reduce recall when using cosine similarity or dot product without normalising the vectors.
- The implementation has only been tested up to 100K vectors, not 1 million vectors.
