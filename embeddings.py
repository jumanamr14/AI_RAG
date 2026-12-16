import json
import time
import hashlib
import numpy as np

from google import genai
from google.genai import types, errors

from config import (
    GEMINI_API_KEY,
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
    BATCH_SIZE,
    BATCH_DELAY,
    RETRY_DELAY,
    MAX_RETRIES,
    CHUNKS_FILE,
    VECTORS_FILE,
    METADATA_FILE,
    CHECKPOINT_FILE
)


# Create the Gemini client
client = genai.Client(api_key=GEMINI_API_KEY)


# Convert text into numerical embeddings
def embed_texts(texts, task_type):

    # Retry the request if a temporary error occurs
    for attempt in range(MAX_RETRIES + 1):

        try:

            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=EMBEDDING_DIMENSION
                )
            )

            # Extract numerical embedding values
            vectors = [
                embedding.values
                for embedding in response.embeddings
            ]

            # Convert embeddings into a NumPy matrix
            vectors = np.array(
                vectors,
                dtype="float32"
            )

            # Verify the expected number of embeddings
            if len(vectors) != len(texts):
                raise ValueError("Unexpected embedding count.")

            # Calculate the magnitude of each vector
            norms = np.linalg.norm(
                vectors,
                axis=1,
                keepdims=True
            )

            # Normalize each embedding
            vectors = vectors / np.maximum(
                norms, 1e-12
            )

            return vectors, response

        except errors.APIError as error:

            # Retry only temporary API errors
            if error.code in [429, 500, 503]:

                # Stop if all retries have been used
                if attempt == MAX_RETRIES:
                    raise

                print(
                    f"Temporary API error: {error.code}"
                )

                print(
                    f"Waiting {RETRY_DELAY} seconds..."
                )

                # Wait before retrying
                time.sleep(RETRY_DELAY)

            else:

                # Raise other errors immediately
                raise


# Build the document vector index
def build_index():

    # Load all lecture chunks
    with open(
        CHUNKS_FILE, "r", encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    if not chunks:
        raise ValueError("The chunks file is empty.")

    # Create a fingerprint of the dataset and settings
    fingerprint = hashlib.sha256(
        json.dumps(
            {
                "chunks": chunks,
                "model": EMBEDDING_MODEL,
                "dimension": EMBEDDING_DIMENSION
            },
            sort_keys=True,
            ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()

    # Initialize an empty embedding matrix
    all_vectors = np.empty(
        (0, EMBEDDING_DIMENSION),
        dtype="float32"
    )

    # Check whether previous progress exists
    if CHECKPOINT_FILE.exists():

        with np.load(
            CHECKPOINT_FILE,
            allow_pickle=False
        ) as checkpoint:

            saved_fingerprint = checkpoint[
                "fingerprint"
            ].item()

            # Resume only if the dataset is unchanged
            if saved_fingerprint == fingerprint:

                all_vectors = checkpoint["vectors"]

                print(
                    f"Resuming from "
                    f"{len(all_vectors)}/{len(chunks)} chunks"
                )

            else:

                print(
                    "Dataset or model changed. "
                    "Starting a new index."
                )

    # Determine how many chunks were already embedded
    start_index = len(all_vectors)

    # Process only the remaining chunks
    for start in range(
        start_index,
        len(chunks),
        BATCH_SIZE
    ):

        # Select the current batch
        batch = chunks[start:start + BATCH_SIZE]

        # Prepare the text sent to Gemini
        texts = [
            f"Lecture: {chunk['lecture']}\n"
            f"{chunk['text']}"
            for chunk in batch
        ]

        # Generate embeddings
        vectors, _ = embed_texts(
            texts,
            task_type="RETRIEVAL_DOCUMENT"
        )

        # Add the new vectors to previous vectors
        all_vectors = np.vstack(
            [all_vectors, vectors]
        )

        # Save progress to a temporary checkpoint
        temporary_file = CHECKPOINT_FILE.with_name(
            "embedding_checkpoint.tmp.npz"
        )

        np.savez(
            temporary_file,
            vectors=all_vectors,
            fingerprint=fingerprint
        )

        # Replace the old checkpoint
        temporary_file.replace(CHECKPOINT_FILE)

        # Display current progress
        print(
            f"Embedded {len(all_vectors)}"
            f"/{len(chunks)} chunks"
        )

        # Wait before processing the next batch
        if len(all_vectors) < len(chunks):

            print(
                f"Waiting {BATCH_DELAY} seconds..."
            )

            time.sleep(BATCH_DELAY)

    # Save the completed embedding matrix
    np.save(VECTORS_FILE, all_vectors)

    # Create metadata
    metadata = {
        "embedding_model": EMBEDDING_MODEL,
        "dimension": all_vectors.shape[1],
        "chunks": chunks
    }

    # Save metadata permanently
    with open(
        METADATA_FILE, "w", encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Delete the checkpoint after successful completion
    if CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()

    print("\nEmbedding completed successfully.")
    print("Embedding matrix shape:", all_vectors.shape)


if __name__ == "__main__":
    build_index()