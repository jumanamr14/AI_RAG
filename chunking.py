import json

from config import (
    EXTRACTED_FILE,
    CHUNKS_FILE,
    INDEX_VARIANT,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    VISUAL_DESCRIPTIONS_FILE
)


# Divide long text into overlapping chunks
def split_text(text):

    words = text.split()

    if len(words) <= CHUNK_SIZE:
        return [text]

    if not 0 <= CHUNK_OVERLAP < CHUNK_SIZE:
        raise ValueError("Invalid chunk overlap.")

    pieces = []

    step = CHUNK_SIZE - CHUNK_OVERLAP

    for start in range(0, len(words), step):

        end = start + CHUNK_SIZE

        piece = " ".join(words[start:end])

        pieces.append(piece)

        if end >= len(words):
            break

    return pieces


# Load manually reviewed visual descriptions
def load_visual_descriptions():

    if not VISUAL_DESCRIPTIONS_FILE.exists():
        raise ValueError("Visual descriptions not found.")

    with open(
        VISUAL_DESCRIPTIONS_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        descriptions = json.load(file)

    if not descriptions:
        raise ValueError("No visual descriptions found.")

    if any(
        item.get("reviewed") is not True
        for item in descriptions
    ):
        raise ValueError(
            "Review every visual description first."
        )

    return {
        (
            item["source_file"],
            item["slide_number"]
        ): item["description"]

        for item in descriptions
    }


def create_chunks():

    # Load extracted slides
    with open(
        EXTRACTED_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        slides = json.load(file)

    if INDEX_VARIANT not in [
        "baseline", "split", "merged",
        "visual", "visual_split"
    ]:
        raise ValueError("Invalid index variant.")

    chunks = []
    prepared_slides = []

    # Load extra descriptions only for visual variants
    visual_descriptions = {}

    if INDEX_VARIANT in [
        "visual",
        "visual_split"
    ]:

        visual_descriptions = load_visual_descriptions()

        known_slides = {
            (s["source_file"], s["slide_number"])
            for s in slides
        }

        if not visual_descriptions.keys() <= known_slides:
            raise ValueError(
                "Visual descriptions do not match extracted slides."
            )

    # Prepare the content of every slide
    for slide in slides:

        text = slide["text"].strip()

        slide_key = (
            slide["source_file"],
            slide["slide_number"]
        )

        # Include visual information if available
        if slide_key in visual_descriptions:

            text += (
                "\nVerified visual description:\n"
                + visual_descriptions[slide_key]
            )

        if not text.strip():
            continue

        prepared_slides.append({
            "lecture": slide["lecture"],
            "source_file": slide["source_file"],
            "slide_number": slide["slide_number"],
            "slide_numbers": [slide["slide_number"]],
            "text": text
        })

    # Strategy 1: Merge consecutive slides
    if INDEX_VARIANT == "merged":

        i = 0

        while i < len(prepared_slides):

            chunk = prepared_slides[i].copy()

            if i + 1 < len(prepared_slides):

                next_slide = prepared_slides[i + 1]

                same_lecture = (
                    chunk["source_file"]
                    == next_slide["source_file"]
                )

                consecutive = (
                    next_slide["slide_number"]
                    == chunk["slide_number"] + 1
                )

                if same_lecture and consecutive:

                    chunk["text"] = (
                        f"Slide {chunk['slide_number']}:\n"
                        + chunk["text"]
                        + f"\nSlide {next_slide['slide_number']}:\n"
                        + next_slide["text"]
                    )

                    chunk["slide_numbers"] += (
                        next_slide["slide_numbers"]
                    )

                    i += 1

            chunks.append(chunk)

            i += 1

    # Strategy 2: Split long slides
    else:

        for slide in prepared_slides:

            if INDEX_VARIANT in [
                "split",
                "visual_split"
            ]:

                pieces = split_text(slide["text"])

            else:

                pieces = [slide["text"]]

            for piece in pieces:

                chunk = slide.copy()

                chunk["text"] = piece

                chunks.append(chunk)

    # Assign unique chunk IDs
    for i, chunk in enumerate(chunks, start=1):

        chunk["chunk_id"] = f"C{i:05d}"

    if not chunks:
        raise ValueError("No chunks were created.")

    # Save the new chunks
    with open(
        CHUNKS_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("Strategy:", INDEX_VARIANT)
    print("Number of chunks:", len(chunks))
    print("Saved to:", CHUNKS_FILE)


if __name__ == "__main__":

    create_chunks()