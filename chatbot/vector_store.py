import faiss
import numpy as np
from chatbot.embeddings import get_embeddings


def create_index(embeddings):
    """
    Creates a FAISS index and stores all embeddings.
    """

    vectors = np.array(embeddings).astype("float32")

    dimension = vectors.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(vectors)

    return index


def search_index(index, query_embedding, k=3):
    """
    Search the FAISS index and return the indices
    of the top k most similar vectors.
    """

    query_vector = np.array([query_embedding]).astype("float32")

    distances, indices = index.search(query_vector, k)

    return indices[0]
from chatbot.embeddings import get_embeddings, get_embedding

# if __name__ == "__main__":

#     chunks = [
#         "Java is object oriented.",
#         "Python is used for AI.",
#         "FAISS is used for similarity search."
#     ]

#     embeddings = get_embeddings(chunks)

#     index = create_index(embeddings)

#     question = "What is FAISS?"

#     query_embedding = get_embedding(question)

#     result = search_index(index, query_embedding)

#     print(result)

#     print("\nRelevant Chunks:\n")

#     for i in result:
#         print(chunks[i])