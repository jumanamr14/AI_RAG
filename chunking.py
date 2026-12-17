import json

from config import (
    EXTRACTED_FILE,
    CHUNKS_FILE,
    VISUAL_DESCRIPTIONS_FILE,
    REQUIRE_VISUAL_REVIEW
)


# Load Gemini's slide descriptions, keyed by (file, slide number)
def load_visual_descriptions():

    if not VISUAL_DESCRIPTIONS_FILE.exists():
        return {}, 0

    with open(VISUAL_DESCRIPTIONS_FILE, "r", encoding="utf-8") as file:
        records = json.load(file)

    usable = {}
    skipped = 0

    for record in records:

        description = record.get("description", "").strip()

        # Slides with no visual (or rejected ones) have no text to add
        if not description:
            continue

        # Optionally ignore descriptions that nobody has checked yet
        if REQUIRE_VISUAL_REVIEW and not record.get("reviewed"):
            skipped += 1
            continue

        key = (record["source_file"], int(record["slide_number"]))

        usable[key] = description

    return usable, skipped


def create_chunks():

    # Load the extracted lecture information
    with open(EXTRACTED_FILE, "r", encoding="utf-8") as file:

        slides = json.load(file)

    visuals, skipped = load_visual_descriptions()

    # Initialize the list of chunks
    chunks = []
    visual_count = 0

    # Loop through every extracted slide
    for slide in slides:

        # Retrieve the slide text
        text = slide["text"].strip()

        # Attach the visual description, when there is one
        key = (slide["source_file"], int(slide["slide_number"]))
        description = visuals.get(key)

        if description:

            text = (
                f"{text}\n\n"
                f"[Visual description of this slide, "
                f"generated from the slide image]\n"
                f"{description.strip()}"
            ).strip()

            visual_count += 1

        # Skip slides that contain no text and no visual description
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
    print(f"Slides with visual descriptions: {visual_count}")

    if skipped:
        print(
            f"Skipped {skipped} unreviewed descriptions. "
            f"Set \"reviewed\": true in the descriptions file, "
            f"or set REQUIRE_VISUAL_REVIEW = False in config.py."
        )

    print(f"Saved to: {CHUNKS_FILE}")


if __name__ == "__main__":
    create_chunks()