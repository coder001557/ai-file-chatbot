from sentence_transformers import SentenceTransformer

# Load embedding model once
model = SentenceTransformer("all-MiniLM-L6-v2")


def get_embedding(text):
    """
    Convert a single text into an embedding vector.
    """
    embedding = model.encode(text)

    return embedding.tolist()


def get_embeddings(chunks):
    """
    Convert multiple chunks into embedding vectors.
    """

    embeddings = model.encode(
        chunks,
        show_progress_bar=False
    )

    return embeddings.tolist()