"""
Step 3 of the visual pipeline: check Gemini's slide descriptions.

Keep the lecture PDF open next to this window and compare each description
with the real slide. Approved descriptions are marked "reviewed": true and
are then included by chunking.py.
"""
import json

from config import VISUAL_DESCRIPTIONS_FILE


def save(records):

    temp_file = VISUAL_DESCRIPTIONS_FILE.with_suffix(".tmp")

    with open(temp_file, "w", encoding="utf-8") as file:
        json.dump(records, file, indent=4, ensure_ascii=False)

    temp_file.replace(VISUAL_DESCRIPTIONS_FILE)


def review():

    with open(VISUAL_DESCRIPTIONS_FILE, "r", encoding="utf-8") as file:
        records = json.load(file)

    pending = [
        record for record in records
        if record.get("description")
        and not record.get("reviewed")
        and not record.get("rejected")
    ]

    print(f"{len(pending)} of {len(records)} descriptions need review.")

    for number, record in enumerate(pending, start=1):

        print("\n" + "=" * 72)
        print(
            f"[{number}/{len(pending)}] {record['source_file']}"
            f" - slide {record['slide_number']}"
        )
        print("=" * 72)
        print(record["description"])

        while True:

            choice = input(
                "\nEnter = approve | r = reject | s = skip | "
                "q = save and quit > "
            ).strip().lower()

            if choice in ("", "y"):
                record["reviewed"] = True
                break

            if choice == "r":
                # Keep the record so the slide is not re-processed,
                # but remove the text so it is never indexed
                record["rejected"] = True
                record["reviewed"] = False
                record["description"] = ""
                break

            if choice == "s":
                break

            if choice == "q":
                save(records)
                print("Progress saved.")
                return

        save(records)

    print("\nReview finished.")


if __name__ == "__main__":
    review()