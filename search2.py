# We use Faiss here, because Faiss is for vector search. BM25 is for keyword search.
import faiss
from sentence_transformers import SentenceTransformer

documents = [
    "How to repair a car",
    "Fixing a broken vehicle",
    "Car wash opening hours",
    "Chocolate cake recipe",
]

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Create document vectors
document_vectors = model.encode(documents)

# Create empty search index
search_index = faiss.IndexFlatIP(document_vectors.shape[1])

# Add document vectors into the search index
search_index.add(document_vectors)

# Now we must transform our search terms into vectors
search_vector = model.encode(["car repair"])

# similarity_scores = [[0.81, 0.69]]  # how similar each one is
# document_ids      = [[0,    1]]     # which documents
similarity_scores, document_ids = search_index.search(search_vector, 2)

for document_id in document_ids[0]:
    print(documents[document_id])

"""
How to repair a car
Fixing a broken vehiclev
"""
