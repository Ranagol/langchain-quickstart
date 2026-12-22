# Exercise 3: Build a personalized recommendation system using embeddings and FAISS.

# faiss is a vector db app. Stores vectors.
import faiss
from sentence_transformers import SentenceTransformer

# Our "shop". FAISS stores only vectors, not texts, so we keep the texts in this list.
# The position in the list is the product's id: 0 = hiking boots, 1 = tent, ...
products = [
    "Waterproof hiking boots with strong grip",  # 0
    "Lightweight camping tent for two people",  # 1
    "Warm sleeping bag for cold nights outdoors",  # 2
    "Large backpack for long mountain hikes",  # 3
    "Wireless headphones with noise cancelling",  # 4
    "Portable Bluetooth speaker with deep bass",  # 5
    "Wired earphones with a built-in microphone",  # 6
    "Stainless steel espresso machine",  # 7
    "Electric coffee grinder for fresh beans",  # 8
    "Ceramic coffee mug with a handle",  # 9
]

# We use this model to create vectors
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# We create embeddings from our products
embeddings = model.encode(products)
print(embeddings.shape) # (10, 384) ---- 10 products, 384 numbers for each, all is ok

# We create an empty Faiss search index for our knowledge base
index = faiss.IndexFlatIP(embeddings.shape[1]) 

# Store the embeddings in FAISS
index.add(embeddings)
print(f"Products stored in the index: {index.ntotal}")

# Now, we want to find the items most similar to hiking boots (that has id 0)
hiking_boot_id = 0
print(f"\nSimilar to: {products[hiking_boot_id]}")

# We take the vector of the hiking boot out of the embeddings. We need it. Because in Faiss we can
# only search with vectors. Give me the vector of the hiking boot.
hiking_boot_vector = embeddings[[hiking_boot_id]]

# Here we ask KB to give us the 4 most similar products to hiking boots
# We ask for 4 results, because the closest one is always the product itself. So, we will have actually 
# 3 valid  products, the first product will be the hiking boot, that we will ignore
# scores = [[1.00, 0.47, 0.29, 0.23]]  # how similar each one is
# ids    = [[0,    3,    2,    1]]     # which product it is
scores, ids = index.search(hiking_boot_vector, 4)

# FAISS gives you the scores and the ids separately, but they belong together, so zip joins them
# zip(scores[0], ids[0]) means: "take the boots' row of scores and the boots' row of ids, and pair them up."
for score, id in zip(scores[0], ids[0]):
    # We do not want to print out the comparison of the hiking boot with itself...
    if id != hiking_boot_id:
        # We use our products array to get the product name. Faiss only gives us the id.
        print(f"  {score:.2f}  {products[id]}")



"""
Similar to: Waterproof hiking boots with strong grip
  0.47  Large backpack for long mountain hikes
  0.29  Warm sleeping bag for cold nights outdoors
  0.23  Lightweight camping tent for two people
"""






















