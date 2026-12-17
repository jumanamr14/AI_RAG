import json
import time
import fitz

from google import genai
from google.genai import types, errors

from config import (
    GEMINI_API_KEY,
    GENERATION_MODEL,
    LECTURES_DIR,
    VISUAL_DESCRIPTIONS_FILE,
    VISUAL_REQUESTS_FILE
)


client = genai.Client(api_key=GEMINI_API_KEY)

# Temporary errors worth retrying: rate limit, server error, overloaded
RETRY_STATUS = (429, 500, 503)
MAX_ATTEMPTS = 5
RETRY_DELAY = 30


PROMPT = """
You are analyzing a university lecture slide.

Describe the important visual information on this slide.

Focus on:
1. Diagrams and system architectures.
2. Charts, graphs and tables.
3. Processes, workflows and relationships.
4. Screenshots and technical illustrations.
5. Labels, arrows, components and connections.

Explain what the visual represents and how its
components relate to one another.

Include important text visible inside diagrams.

Do not invent information.
Do not simply repeat the slide title or surrounding text.

If the slide contains no meaningful visual information,
return exactly: NO_MEANINGFUL_VISUAL
"""


# Load the list of slides that should be described
def load_requested_slides():

    with open(
        VISUAL_REQUESTS_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        items = json.load(file)

    return {
        (item["source_file"], int(item["slide_number"]))
        for item in items
    }


def load_existing_descriptions():

    if not VISUAL_DESCRIPTIONS_FILE.exists():
        return []

    with open(
        VISUAL_DESCRIPTIONS_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def save_descriptions(descriptions):

    temporary_file = VISUAL_DESCRIPTIONS_FILE.with_name(
        "visual_descriptions.tmp.json"
    )

    with open(
        temporary_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            descriptions,
            file,
            indent=4,
            ensure_ascii=False
        )

    temporary_file.replace(VISUAL_DESCRIPTIONS_FILE)


def describe_slide(page):

    # Render the PDF page as an image.
    pixmap = page.get_pixmap(
        matrix=fitz.Matrix(1.5, 1.5),
        alpha=False
    )

    image_bytes = pixmap.tobytes("png")

    # Send the image to Gemini Vision, retrying temporary errors.
    for attempt in range(MAX_ATTEMPTS):

        try:

            response = client.models.generate_content(
                model=GENERATION_MODEL,

                contents=[
                    types.Part.from_bytes(
                        data=image_bytes,
                        mime_type="image/png"
                    ),
                    PROMPT
                ],

                config=types.GenerateContentConfig(
                    temperature=0.1
                )
            )

            return (response.text or "").strip()

        except errors.APIError as error:

            last_attempt = attempt == MAX_ATTEMPTS - 1

            if error.code not in RETRY_STATUS or last_attempt:
                raise

            wait = RETRY_DELAY * (attempt + 1)

            print(
                f"Gemini error {error.code}. "
                f"Retrying in {wait}s..."
            )

            time.sleep(wait)


def process_visuals():

    requested = load_requested_slides()

    descriptions = load_existing_descriptions()

    # Track slides that have already been processed,
    # including slides that had no meaningful visual.
    processed = {
        (item["source_file"], item["slide_number"])
        for item in descriptions
    }

    remaining = requested - processed

    print(f"Requested slides: {len(requested)}")
    print(f"Already processed: {len(requested) - len(remaining)}")
    print(f"To process now: {len(remaining)}")

    # Warn about requested files that are not in the lectures folder
    available = {path.name for path in LECTURES_DIR.glob("*.pdf")}

    for name in sorted({name for name, _ in requested} - available):
        print(f"WARNING: file not found in lectures folder: {name}")

    for pdf_file in sorted(LECTURES_DIR.glob("*.pdf")):

        # Ignore lectures that have no requested slides
        if not any(name == pdf_file.name for name, _ in remaining):
            continue

        print(f"\nProcessing: {pdf_file.name}")

        with fitz.open(pdf_file) as document:

            for page_number, page in enumerate(
                document,
                start=1
            ):

                slide_key = (
                    pdf_file.name,
                    page_number
                )

                # Only process the slides that were requested.
                if slide_key not in remaining:
                    continue

                print(f"Analyzing slide {page_number}...")

                try:

                    description = describe_slide(page)

                    # Remember slides without meaningful visuals,
                    # so they are not sent to Gemini again.
                    no_visual = (
                        not description
                        or "NO_MEANINGFUL_VISUAL" in description
                    )

                    descriptions.append({

                        "source_file": pdf_file.name,

                        "slide_number": page_number,

                        "description": "" if no_visual else description,

                        "no_visual": no_visual,

                        # Review before using in the index.
                        "reviewed": False

                    })

                    processed.add(slide_key)

                    # Save immediately to avoid losing progress.
                    save_descriptions(descriptions)

                    print(
                        "No meaningful visual found."
                        if no_visual
                        else "Visual description saved."
                    )

                except Exception as error:

                    print(
                        f"Error on slide {page_number}: {error}"
                    )

                    print("You can rerun the script later.")

                    save_descriptions(descriptions)

                    # Stop instead of repeatedly consuming API quota.
                    return

                # Pause between Gemini requests.
                time.sleep(15)

    save_descriptions(descriptions)

    not_done = requested - processed

    useful = sum(1 for item in descriptions if item.get("description"))

    print("\nVisual processing completed.")
    print("Descriptions with content:", useful)

    if not_done:
        print(
            f"{len(not_done)} requested slides were not found "
            f"(check file names and slide numbers)."
        )

    print("Saved to:", VISUAL_DESCRIPTIONS_FILE)


if __name__ == "__main__":

    process_visuals()