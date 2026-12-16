import json
import re
import fitz
from pptx import Presentation

from config import LECTURES_DIR, EXTRACTED_FILE


# Clean extracted text
def clean_text(text):

    # Replace repeated spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Replace excessive empty lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove unnecessary spaces at the beginning and end
    return text.strip()


# Extract information from a PDF
def extract_pdf(file_path):

    # List that will contain all extracted slides
    slides = []

    # Open the PDF document
    with fitz.open(file_path) as document:

        # Loop through every page
        for page_number, page in enumerate(document, start=1):

            # Extract and clean the page text
            text = clean_text(page.get_text(sort=True))

            # Store the slide and its metadata
            slides.append({
                "lecture": file_path.stem,
                "source_file": file_path.name,
                "slide_number": page_number,
                "text": text
            })

    return slides


# Extract information from a PowerPoint file
#for now we are using pdf letures, but leave it for the sake of reusibility
def extract_pptx(file_path):

    slides = []

    # Open the PowerPoint presentation
    presentation = Presentation(file_path)

    # Loop through every slide
    for slide_number, slide in enumerate(
        presentation.slides, start=1
    ):

        text_parts = []

        # Loop through the objects inside the slide
        for shape in slide.shapes:

            # Extract text from text boxes
            if shape.has_text_frame:
                text_parts.append(shape.text)

            # Extract information from tables
            if shape.has_table:

                for row in shape.table.rows:

                    row_text = " | ".join(
                        cell.text for cell in row.cells
                    )

                    text_parts.append(row_text)

        # Combine all extracted text
        text = clean_text("\n".join(text_parts))

        slides.append({
            "lecture": file_path.stem,
            "source_file": file_path.name,
            "slide_number": slide_number,
            "text": text
        })

    return slides


# Process all lecture files
def ingest_documents():

    all_slides = []

    # Loop through the files in the lectures folder
    for file_path in sorted(LECTURES_DIR.iterdir()):

        # Check the file extension
        if file_path.suffix.lower() == ".pdf":

            slides = extract_pdf(file_path)

        elif file_path.suffix.lower() == ".pptx":

            slides = extract_pptx(file_path)

        else:
            continue

        # Add the extracted slides to the main list
        all_slides.extend(slides)

        print(
            f"Processed {file_path.name}: "
            f"{len(slides)} slides"
        )

    # Stop if no slides were found
    if not all_slides:
        raise ValueError("No lecture slides were found.")

    # Save the extracted information as JSON
    with open(EXTRACTED_FILE, "w", encoding="utf-8") as file:

        json.dump(
            all_slides,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"Total extracted slides: {len(all_slides)}")
    print(f"Saved to: {EXTRACTED_FILE}")


# Execute ingestion when this file is run directly
if __name__ == "__main__":
    ingest_documents()