from chatbot.gemini_client import client
def get_embedding(text):
    """
    Generate embedding vector for the given text.
    """

    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text
    )

    return response.embeddings[0].values
def get_embeddings(chunks):
    """
    Generate embeddings for all chunks.
    """
    embeddings = []

    for chunk in chunks:
        vector = get_embedding(chunk)
        embeddings.append(vector)

    return embeddings
# if __name__ == "__main__":

#     chunks = [
#         "Java is an object-oriented programming language.",
#         "Python is widely used in AI.",
#         "FAISS is a vector database."
#     ]

#     vectors = get_embeddings(chunks)

#     print(f"Total Vectors: {len(vectors)}")
#     print(f"Vector Length: {len(vectors[0])}")