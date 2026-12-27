from sentence_transformers import SentenceTransformer
from vectorforge.ivf import IVFIndex

model = SentenceTransformer("all-MiniLM-L6-v2")

with open("docs.txt", encoding="utf-8") as f:
    docs = [line.strip() for line in f if line.strip()]

vectors = model.encode(docs, normalize_embeddings=True)
index = IVFIndex(n_clusters=3)
index.build(vectors, list(range(len(docs))))

while True:
    query = input("\nSearch (Enter to quit): ").strip()
    if not query:
        break
    q = model.encode([query], normalize_embeddings=True)[0]
    for i, score in index.search(q, k=3, nprobe=2, metric="cosine"):
        print(f"{score:.2f}  {docs[i]}")