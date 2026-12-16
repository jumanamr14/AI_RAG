import json

from config import EXTRACTED_FILE, CHUNKS_FILE


def create_chunks():

    # Load the extracted lecture information
    with open(EXTRACTED_FILE, "r", encoding="utf-8") as file:

        slides = json.load(file)

    # Initialize the list of chunks
    chunks = []

    # Loop through every extracted slide
    for slide in slides:

        # Retrieve the slide text
        text = slide["text"].strip()

        # Skip slides that contain no text
        if not text:
            continue

        # Create a unique ID for each chunk
        chunk_id = f"C{len(chunks) + 1:05d}"

        # Create the chunk dictionary
        chunk = {
            "chunk_id": chunk_id,
            "lecture": slide["lecture"],
            "source_file": slide["source_file"],
            "slide_number": slide["slide_number"],
            "text": text
        }

        # Add the chunk to the list
        chunks.append(chunk)

    # Check whether any chunks were created
    if not chunks:
        raise ValueError("No searchable chunks were created.")

    # Save the chunks to a JSON file
    with open(CHUNKS_FILE, "w", encoding="utf-8") as file:

        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"Created {len(chunks)} chunks.")
    print(f"Saved to: {CHUNKS_FILE}")


if __name__ == "__main__":
    create_chunks()