# Python library for searching
import bm25s

# We will search in this material. The item's positions are their ids: 0, 1, 2, 3.
documents = [
    "How to repair a car",      # 0
    "Fixing a broken vehicle",  # 1
    "Car wash opening hours",   # 2
    "Chocolate cake recipe",    # 3
]

# Split the documents into words. Splits each text into words. It also makes them lowercase, so 
# "Car" and "car" match, and drops very common words such as "a" and "to". "How to repair a car" 
# becomes how, repair, car.
document_words = bm25s.tokenize(documents)

# This is a search index, the subtype is keyword index. Because we search by keywords
keyword_index = bm25s.BM25()

# Store the words in a keyword index
keyword_index.index(document_words)

# Split the documents into words. Splits each text into words. It also makes them lowercase, so 
# "Car" and "car" match, and drops very common words such as "a" and "to". "How to repair a car" 
# becomes how, repair, car.
search_words = bm25s.tokenize(["car repair"])

# document_ids   = [[0,    2]]     # which documents. That is  "How to repair a car" and "Car wash opening hours"
# keyword_scores = [[0.79, 0.25]]  # how well each one matches
document_ids, keyword_scores = keyword_index.retrieve(search_words, k=2)

# Display the search result
for document_id in document_ids[0]:
    print(documents[document_id])

"""
How to repair a car                                                                                                
Car wash opening hours
"""