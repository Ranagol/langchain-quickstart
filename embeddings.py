# Exercise 1: Generate embeddings using Hugging Face's Sentence-Transformers.

from sentence_transformers import SentenceTransformer

# 1. Load a pretrained Sentence Transformer model and set the similarity type that we want to measure
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    similarity_fn_name="cosine",  # or "dot", or "euclidean"
)

# The sentences to encode
sentences = [
    "The weather is lovely today.",
    "It's so sunny outside!",
    "He drove to the stadium.",
]

# 2. Calculate embeddings by calling model.encode()
embeddings = model.encode(sentences)

# Here we want to see the size of the embeddings table
print(embeddings.shape)
# [3, 384] ---- 3: it has 3 sentences in the table. 384: every sentence is defined with 384 numbers.
# sentence-transformers/all-MiniLM-L6-v2 uses 384 numbers instead of the usual 1536

# 3. Calculate the embedding similarities
# We compare the table with itself - every sentence in the table with every sentence. This is why we
# have two embeddings as arguments.
similarities = model.similarity(embeddings, embeddings) 



print(similarities)
# This will be the result (a table of similarity numbers)
# tensor([[1.0000, 0.6660, 0.1046],
#         [0.6660, 1.0000, 0.1411],
#         [0.1046, 0.1411, 1.0000]])