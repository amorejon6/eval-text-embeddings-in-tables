import argparse
from pathlib import Path
from collections import Counter
import json
from tqdm import tqdm


DATASETS = ["wikitables", "dublin", "sensors"]


def preprocess_dataset(input_dir, output_dir):

    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(input_dir.rglob("*.csv"))
    stats = Counter()

    for file in tqdm(files, desc=input_dir.name):

        # Read original file preserving its encoding and formatting
        content = file.read_bytes()

        # Count occurrences of the reserved character
        occurrences = content.count(b"|")

        # Replace pipes with slashes
        processed_content = content.replace(b"|", b"/")

        # Preserve directory structure
        output_path = output_dir / file.relative_to(input_dir)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save preprocessed file
        output_path.write_bytes(processed_content)

        # Update statistics
        stats["total_tables"] += 1
        stats["total_replacements"] += occurrences

        if occurrences > 0:
            stats["modified_tables"] += 1
        else:
            stats["unmodified_tables"] += 1

    total = stats["total_tables"]

    return {
        "total_tables": total,
        "modified_tables": stats["modified_tables"],
        "unmodified_tables": stats["unmodified_tables"],
        "total_replacements": stats["total_replacements"],
        "modified_tables_percentage": (
            round(100 * stats["modified_tables"] / total, 4)
            if total else 0
        )
    }


def main():
    parser = argparse.ArgumentParser(description="Replace reserved pipe characters in CSV datasets")
    parser.add_argument("--input", default="datasets")
    parser.add_argument("--output", default="datasets_preprocessed")
    parser.add_argument("--dataset", choices=["all"] + DATASETS, default="all")
    args = parser.parse_args()

    input_root = Path(args.input)
    output_root = Path(args.output)

    if (
        input_root.resolve() == output_root.resolve()
        or input_root.resolve() in output_root.resolve().parents
        or output_root.resolve() in input_root.resolve().parents
    ):
        raise ValueError("Input and output directories must be separate")

    datasets = DATASETS if args.dataset == "all" else [args.dataset]

    results = {}

    for dataset in datasets:
        input_dir = input_root / dataset
        output_dir = output_root / dataset

        if not input_dir.is_dir():
            raise FileNotFoundError(input_dir)

        results[dataset] = preprocess_dataset(
            input_dir,
            output_dir
        )

    output_root.mkdir(parents=True, exist_ok=True)

    with open(output_root / "preprocessing_stats.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print(json.dumps(results, indent=4))


if __name__ == "__main__":
    main()