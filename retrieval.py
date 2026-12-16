import json
import re
import numpy as np

from rank_bm25 import BM25Okapi
from embeddings import embed_texts

from config import (
    VECTORS_FILE,
    METADATA_FILE,
    EMBEDDING_MODEL,
    TOP_K,
    CANDIDATE_K,
    RRF_CONSTANT,
    RETRIEVAL_MODE
)


# Load saved document embeddings
document_vectors = np.load(
    VECTORS_FILE,
    allow_pickle=False
)

# Load original lecture chunks
with open(METADATA_FILE, "r", encoding="utf-8") as file:
    metadata = json.load(file)

# Check whether we are using the correct model
if metadata["embedding_model"] != EMBEDDING_MODEL:
    raise ValueError("Embedding model does not match the index.")

chunks = metadata["chunks"]

# Check that vectors and chunks correspond
if len(document_vectors) != len(chunks):
    raise ValueError("Vectors and metadata do not match.")

# Lecture names (used by the UI's lecture filter)
LECTURES = sorted({chunk["lecture"] for chunk in chunks})
_chunk_lectures = np.array([chunk["lecture"] for chunk in chunks])

<<<<<<< HEAD

def retrieve_chunks(question, top_k=TOP_K, lecture=None):
=======
# Convert text into individual lowercase words
def tokenize(text):

    return re.findall(
        r"\w+",
        text.lower()
    )


# Tokenize all original chunks
tokenized_chunks = [
    tokenize(chunk["text"])
    for chunk in chunks
]

# Create the BM25 search index
bm25 = BM25Okapi(tokenized_chunks)


# Combine rankings using Reciprocal Rank Fusion
def reciprocal_rank_fusion(
    semantic_indices,
    keyword_indices
):

    fused_scores = {}

    # Process both rankings
    for ranking in [
        semantic_indices,
        keyword_indices
    ]:

        # The best-ranked document starts at rank 1
        for rank, idx in enumerate(ranking, start=1):

            idx = int(idx)

            # Calculate the RRF contribution
            score = 1 / (RRF_CONSTANT + rank)

            # Add the score to previous contributions
            fused_scores[idx] = (
                fused_scores.get(idx, 0) + score
            )

    # Sort chunks according to combined scores
    ranked_indices = sorted(
        fused_scores,
        key=fused_scores.get,
        reverse=True
    )

    return ranked_indices, fused_scores


# Retrieve the most relevant lecture chunks
def retrieve_chunks(
    question,
    top_k=TOP_K,
    mode=RETRIEVAL_MODE
):

    if top_k < 1:
        raise ValueError("Top-K must be positive.")

    if mode not in ["semantic", "hybrid"]:
        raise ValueError("Unknown retrieval mode.")
>>>>>>> origin/rag-optimization

    # Convert the question into an embedding
    question_vector, response = embed_texts(
        [question],
        task_type="RETRIEVAL_QUERY"
    )

    # Calculate cosine similarity
    semantic_scores = (
        document_vectors @ question_vector[0]
    )

<<<<<<< HEAD
    # Optional: restrict the search to a single lecture
    if lecture:
        scores = np.where(_chunk_lectures == lecture, scores, -np.inf)

    # Sort the scores from highest to lowest and keep the Top-K
    indices = np.argsort(scores)[::-1][:top_k]
=======
    candidate_count = min(
        max(CANDIDATE_K, top_k),
        len(chunks)
    )

    # Rank chunks by semantic similarity
    semantic_indices = np.argsort(
        -semantic_scores,
        kind="stable"
    )[:candidate_count]

    # Calculate BM25 scores
    tokenized_question = tokenize(question)

    keyword_scores = bm25.get_scores(
        tokenized_question
    )

    # Rank chunks that contain matching words
    keyword_indices = [
        idx for idx in np.argsort(
            -keyword_scores,
            kind="stable"
        )
        if keyword_scores[idx] > 0
    ][:candidate_count]

    fused_scores = {}

    # Select retrieval strategy
    if mode == "hybrid":

        ranked_indices, fused_scores = (
            reciprocal_rank_fusion(
                semantic_indices,
                keyword_indices
            )
        )

    else:

        ranked_indices = semantic_indices
>>>>>>> origin/rag-optimization

    results = []

    # Select the final Top-K chunks
    for idx in ranked_indices[:top_k]:

<<<<<<< HEAD
        # Skip chunks excluded by the lecture filter
        if not np.isfinite(scores[idx]):
            continue

        # Retrieve the original chunk
        chunk = chunks[int(idx)].copy()
=======
        idx = int(idx)
>>>>>>> origin/rag-optimization

        chunk = chunks[idx].copy()

        chunk["similarity"] = float(
            semantic_scores[idx]
        )

        chunk["bm25_score"] = float(
            keyword_scores[idx]
        )

        chunk["rrf_score"] = float(
            fused_scores.get(idx, 0)
        )

        results.append(chunk)

    # Read available embedding token usage
    usage = getattr(
        response,
        "usage_metadata",
        None
    )

    input_tokens = getattr(
        usage,
        "prompt_token_count",
        None
    )

    model_call = {
        "purpose": "query_embedding",
        "model": EMBEDDING_MODEL,
        "input_tokens": input_tokens,
        "output_tokens": 0,
        "total_tokens": input_tokens,

        # Rough estimate only if exact usage is unavailable
        "estimated_input_tokens": (
            max(1, (len(question) + 3) // 4)
            if input_tokens is None
            else None
        )
    }

    return results, model_call


# Test this file independently
if __name__ == "__main__":

    question = input("Enter your question: ")

    results, model_call = retrieve_chunks(question)

    for result in results:

        print("\\nLecture:", result["lecture"])

        print("Slide:", result["slide_number"])

        print("Cosine similarity:", result["similarity"])

        print("BM25 score:", result["bm25_score"])

        print("RRF score:", result["rrf_score"])

        print("Text:", result["text"])