import json
import numpy as np

from embeddings import embed_texts

from config import (
    VECTORS_FILE,
    METADATA_FILE,
    EMBEDDING_MODEL,
    TOP_K
)

# Load the saved embedding matrix
document_vectors = np.load(VECTORS_FILE)

# Load the original chunks and metadata
with open(METADATA_FILE, "r", encoding="utf-8") as file:
    metadata = json.load(file)

# Verify that the embedding model has not changed
if metadata["embedding_model"] != EMBEDDING_MODEL:
    raise ValueError("Embedding model changed. Rebuild the index.")

chunks = metadata["chunks"]

# Verify that vectors and chunks correspond
if len(document_vectors) != len(chunks):
    raise ValueError("Vectors and metadata do not match.")

# Lecture names (used by the UI's lecture filter)
LECTURES = sorted({chunk["lecture"] for chunk in chunks})
_chunk_lectures = np.array([chunk["lecture"] for chunk in chunks])


def retrieve_chunks(question, top_k=TOP_K, lecture=None):

    # Convert the question into an embedding
    question_vector, response = embed_texts(
        [question],
        task_type="RETRIEVAL_QUERY"
    )

    # Calculate cosine similarity using matrix multiplication
    scores = document_vectors @ question_vector[0]

    # Optional: restrict the search to a single lecture
    if lecture:
        scores = np.where(_chunk_lectures == lecture, scores, -np.inf)

    # Sort the scores from highest to lowest and keep the Top-K
    indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for idx in indices:

        # Skip chunks excluded by the lecture filter
        if not np.isfinite(scores[idx]):
            continue

        # Retrieve the original chunk
        chunk = chunks[int(idx)].copy()

        # Add its similarity score
        chunk["similarity"] = float(scores[idx])

        results.append(chunk)

    # Retrieve available token usage
    usage = getattr(response, "usage_metadata", None)

    model_call = {
        "purpose": "query_embedding",
        "model": EMBEDDING_MODEL,
        "input_tokens": getattr(
            usage, "prompt_token_count", None
        ),
        "output_tokens": None,
        "total_tokens": getattr(
            usage, "total_token_count", None
        )
    }

    return results, model_call


if __name__ == "__main__":

    question = input("Enter your question: ")

    results, model_call = retrieve_chunks(question)

    for result in results:

        print("\nLecture:", result["lecture"])
        print("Slide:", result["slide_number"])
        print("Similarity:", result["similarity"])
        print("Text:", result["text"])