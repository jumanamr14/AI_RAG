
import json
import time
import fitz

from google import genai
from google.genai import types

from config import (
    GEMINI_API_KEY,
    GENERATION_MODEL,
    LECTURES_DIR,
    VISUAL_DESCRIPTIONS_FILE
)


client = genai.Client(api_key=GEMINI_API_KEY)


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

    # Send the image to Gemini Vision.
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

    return response.text.strip()


def process_visuals():

    descriptions = load_existing_descriptions()

    # Track slides that have already been processed.
    processed = {
        (item["source_file"], item["slide_number"])
        for item in descriptions
    }

    for pdf_file in sorted(LECTURES_DIR.glob("*.pdf")):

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

                # Do not process completed slides again.
                if slide_key in processed:
                    continue

                print(f"Analyzing slide {page_number}...")

                try:

                    description = describe_slide(page)

                    # Skip slides without meaningful visuals.
                    if (
                        not description
                        or "NO_MEANINGFUL_VISUAL"
                        in description
                    ):
                        print("No meaningful visual found.")

                        processed.add(slide_key)
                        continue

                    descriptions.append({

                        "source_file": pdf_file.name,

                        "slide_number": page_number,

                        "description": description,

                        # Review before using in the index.
                        "reviewed": False

                    })

                    processed.add(slide_key)

                    # Save immediately to avoid losing progress.
                    save_descriptions(descriptions)

                    print("Visual description saved.")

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

    print("\nVisual processing completed.")
    print("Descriptions:", len(descriptions))
    print("Saved to:", VISUAL_DESCRIPTIONS_FILE)


if __name__ == "__main__":

    process_visuals()
