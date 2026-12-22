# Lab 3: Build an embedding-based retrieval system and measure how well it finds the right documents.
#
# Run it with:  uv run --env-file .env rag.py
#
# The steps:
#   1. Load the documents (short biographies) and the test queries (with the "correct answers").
#   2. Turn every biography into a vector (embedding) with OpenAI's text-embedding-3-small model.
#   3. Draw a 2D map of the vectors (t-SNE), to see which people ended up close to each other.
#   4. Store the vectors in a FAISS index and write a retrieve() function: query in, top 5 ids out.
#   5. Run all test queries and score them with recall@5 or precision@5.
#   6. Print what each query got wrong, and draw a bar chart of the scores.

import json
import os

import faiss
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from adjustText import adjust_text
from matplotlib.patches import Patch
from openai import OpenAI
from sklearn.manifold import TSNE

# How many people the search returns for each question. 
RESULTS_PER_QUERY = 20

EMBEDDING_MODEL = "openai/text-embedding-3-small"


# ---------------------------------------------------------------------------
# Step 1: Load the data from the JSON files in the RAG folder
# ---------------------------------------------------------------------------


with open("RAG/data_source.json") as data_source_file:
    # This documents (plural) is our source. Contains descriptions of important historic figures, in json
    # One document (singular). One biography: one document. There are 68 documents all together.
    documents = json.load(data_source_file)

with open("RAG/queries.json") as queries_file:
    # Contains 10 queries, in json. But, not just queries. Also contains the right answer for the 
    # query ("ground_truth"). Here we can see how many correct answers are there, and which are the 
    # correct answers. This will be important later, when we evaluate. So, this is also the test dataset
    # too, for evaluation.
    test_queries = json.load(queries_file)

# Loaded 68 documents and 10 test queries.
print(f"Loaded {len(documents)} documents and {len(test_queries)} test queries.")

# Sample document: confucius -> Confucius (551-479 BCE) was a Chinese philosopher and politician born 
# in the state of Lu during the ...
print(f"Sample document: {documents[2]['id']} -> {documents[2]['text'][:100]}...\n")

# FAISS only gives back positions (0, 1, 2...), so we need these lists to turn a position back into an id.
# document_ids   = ["aristotle", "plato", "confucius", ...]
# document_names = ["Aristotle", "Plato", "Confucius", ...]
# document_texts = ["Aristotle (384-322 BCE) was...", "Plato (428-348 BCE) was...", ...]
document_ids = []
document_names = []
document_texts = []
for document in documents:
    document_ids.append(document["id"])
    document_names.append(document["name"])
    document_texts.append(document["text"])


# ---------------------------------------------------------------------------
# Step 2: Turn the documents into vectors
# ---------------------------------------------------------------------------

openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)


def create_vectors(texts: list[str]) -> np.ndarray: # np.ndarray is a numpy array (a table of numbers.)
    # Send request to the embedding model, do the transformation
    response = openrouter_client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    # take just the vectors out of the reply
    vectors = []
    for embedding_result in response.data:
        vectors.append(embedding_result.embedding)
    # Later, FAISS will need a numpy table of 32-bit floats: one row per text. So we put the vectors into a table.
    return np.array(vectors, dtype="float32")


# So now we have here vectors, stored in a numpy table
document_vectors = create_vectors(document_texts)
print(f"Document vectors: {document_vectors.shape}\n")


# ---------------------------------------------------------------------------
# Step 3: Draw a 2D map of the documents (t-SNE). Step 3 is not mandatory to understand.
# ---------------------------------------------------------------------------

# We cannot draw 1536 dimensions. t-SNE squeezes them into 2 (x, y), trying to keep
# documents that were close in 1536D close on the 2D map too.
points_2d = TSNE(n_components=2, random_state=41, init="random").fit_transform(document_vectors)

plt.figure(figsize=(10, 7))
plt.scatter(points_2d[:, 0], points_2d[:, 1], s=30)
# Write each person's name next to their dot. points_2d has one row per person: [x, y].
name_labels = []
for position in range(len(document_names)):
    x_coordinate = points_2d[position][0]
    y_coordinate = points_2d[position][1]
    name_label = plt.text(x_coordinate, y_coordinate, document_names[position], fontsize=9)
    name_labels.append(name_label)
adjust_text(name_labels, force_text=(0, 0.1))  # push labels apart so they don't overlap
plt.title(f"t-SNE map of {EMBEDDING_MODEL} embeddings")
plt.savefig("RAG/retrieval_tsne_map.png", dpi=120, bbox_inches="tight")
plt.close()
print("Saved the document map to RAG/retrieval_tsne_map.png\n")


# ---------------------------------------------------------------------------
# Step 4: Store the vectors in FAISS
# ---------------------------------------------------------------------------

# We want to move the vectors from the numpy table to Faiss, because in Faiss we can do RAG retreieval

# make every vector the same length. Each vector has a direction (where the arrow points) and a length 
# (how long it is). Direction carries the meaning: two texts about Greek philosophers point roughly 
# the same way. Length mostly carries noise, such as how long or wordy the text was. We don't want 
# that to affect the search. So, we normalize...
faiss.normalize_L2(document_vectors)

number_of_vector_dimensions = document_vectors.shape[1]  # 1536

# Create an empty search index(where we will store our vectors)
search_index = faiss.IndexFlatIP(number_of_vector_dimensions)

# Put the vectors into the search index
search_index.add(document_vectors)


def retrieve(query: str) -> list[str]:
    query_vector = create_vectors([query])  # shape (1, 1536): a table with one row
    faiss.normalize_L2(query_vector)

    # _similarity_scores is not used, but it must be here, becuase search() returns it anyway
    _similarity_scores, positions = search_index.search(query_vector, RESULTS_PER_QUERY)

    return convert_positions_to_ids(positions[0])


def convert_positions_to_ids(positions: list[int]) -> list[str]:
    retrieved_ids = []
    for position in positions:
        retrieved_ids.append(document_ids[position])
    return retrieved_ids


# Quick check that it works:
print("Test retrieve('Find philosophers from ancient Greece'):")
# This returns:  ['plato', 'aristotle', 'hypatia', 'confucius', 'kant']
print(f"  {retrieve('Find philosophers from ancient Greece')}\n")


# ---------------------------------------------------------------------------
# Step 5: Score every test query
# ---------------------------------------------------------------------------

# Recall: of all the correct documents, what share did we find in our top 5?
#   Used when a query has 5 or fewer correct documents (so finding all of them is possible).
# Precision: of our top 5, what share is correct?
#   Used when a query has more than 5 correct documents (we cannot find all of them in 5 slots,
#   so we only ask: was each of our 5 picks correct?).

def calculate_recall(retrieved_ids: list[str], correct_ids: list[str]) -> float:
    found_correct = set(retrieved_ids) & set(correct_ids)  # & = the ids that are in both
    return len(found_correct) / len(set(correct_ids))


def calculate_precision(retrieved_ids: list[str], correct_ids: list[str]) -> float:
    found_correct = set(retrieved_ids) & set(correct_ids)
    return len(found_correct) / RESULTS_PER_QUERY


result_rows = []
for test_query in test_queries:
    correct_ids = test_query["ground_truth"]
    retrieved_ids = retrieve(test_query["query"])

    if len(set(correct_ids)) <= RESULTS_PER_QUERY:
        metric_name = f"recall@{RESULTS_PER_QUERY}"
        score = calculate_recall(retrieved_ids, correct_ids)
    else:
        metric_name = f"precision@{RESULTS_PER_QUERY}"
        score = calculate_precision(retrieved_ids, correct_ids)

    result_rows.append({
        "difficulty": test_query["difficulty"],
        "query": test_query["query"],
        "metric": metric_name,
        "score": score,
        "correct_count": len(set(correct_ids)),
        "retrieved_ids": retrieved_ids,
        "correct_ids": correct_ids,
        "notes": test_query["notes"],
    })

# A DataFrame is a table: one row per query, one column per key of the dictionaries above.
results_table = pd.DataFrame(result_rows)

print("=" * 70)
print("RESULTS SUMMARY")
print("=" * 70)
for difficulty in ["easy", "hard"]:
    rows_of_difficulty = results_table[results_table["difficulty"] == difficulty]
    print(f"\n  {difficulty.upper()} queries (n={len(rows_of_difficulty)}):")
    print(f"    Mean score (1=perfect match 0=completely wrong ): {rows_of_difficulty['score'].mean():.2f}")
    print(f"    Min: {rows_of_difficulty['score'].min():.2f}, Max: {rows_of_difficulty['score'].max():.2f}")

print("\n" + "=" * 70)
print("DETAILED RESULTS")
print("=" * 70)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 80)
print(results_table[["difficulty", "query", "metric", "score", "correct_count"]].to_string(index=False))


# ---------------------------------------------------------------------------
# Step 6: Look at the mistakes (this is the "Analysis" part of the lab)
# ---------------------------------------------------------------------------

print("\n" + "=" * 70)
print("WHAT EACH QUERY RETRIEVED")
print("=" * 70)
for row in result_rows:
    correct_set = set(row["correct_ids"])
    print(f"\n[{row['difficulty']}] {row['query']}   ({row['metric']} = {row['score']:.2f})")
    print(f"  Note: {row['notes']}")
    for rank, retrieved_id in enumerate(row["retrieved_ids"], start=1):
        mark = "correct" if retrieved_id in correct_set else "WRONG"
        print(f"    {rank}. {retrieved_id:<25} {mark}")
    # Only meaningful for recall queries: correct documents that did not make the top 5.
    if row["metric"].startswith("recall"):
        missed_ids = correct_set - set(row["retrieved_ids"])
        if missed_ids:
            print(f"  Missed: {sorted(missed_ids)}")

# Bar chart: one bar per query, green = easy, red = hard.
difficulty_colors = {"easy": "green", "hard": "red"}
figure, axes = plt.subplots(figsize=(8, 5))
for bar_position, row in enumerate(result_rows):
    axes.barh(bar_position, row["score"], color=difficulty_colors[row["difficulty"]], alpha=0.7)

bar_labels = []
for row in result_rows:
    metric_letter = "R" if row["metric"].startswith("recall") else "P"
    short_query = row["query"] if len(row["query"]) <= 55 else row["query"][:55] + "..."
    bar_labels.append(f"[{metric_letter}@{RESULTS_PER_QUERY}] {short_query}")
axes.set_yticks(range(len(result_rows)))
axes.set_yticklabels(bar_labels, fontsize=8)
axes.set_xlabel("Score")
axes.set_title("Retrieval score per query (R = recall, P = precision)")
axes.legend(
    handles=[Patch(facecolor="green", alpha=0.7, label="Easy"), Patch(facecolor="red", alpha=0.7, label="Hard")],
    loc="lower right",
)
figure.savefig("RAG/retrieval_scores.png", dpi=120, bbox_inches="tight")
plt.close(figure)
print("\nSaved the score chart to RAG/retrieval_scores.png")
