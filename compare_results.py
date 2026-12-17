import pandas as pd
from pathlib import Path
from config import EXPERIMENTS_DIR


def compare_results():

    folder = Path(EXPERIMENTS_DIR)

    files = list(folder.glob("*_summary.csv"))

    print("Summary files found:", len(files))

    if not files:
        print("No experiment summaries found.")
        return

    results = []

    for file in files:

        print("Reading:", file.name)

        df = pd.read_csv(file)

        results.append(df)

    comparison = pd.concat(
        results,
        ignore_index=True
    )

    output_file = folder / "comparison_results.csv"

    comparison.to_csv(
        output_file,
        index=False
    )

    print("\nExperiment Comparison:")
    print(comparison.to_string(index=False))

    print("\nResults saved to:", output_file)


if __name__ == "__main__":

    compare_results()