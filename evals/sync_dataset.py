"""Sync the English-only BioShield golden dataset to Langfuse."""

import argparse
from pathlib import Path
from typing import Optional

from evals.dataset_loader import DEFAULT_CSV_PATH, load_english_dataset

DEFAULT_DATASET_NAME = "bioshield-golden-en-v1"


def sync_to_langfuse(
    dataset_name: str = DEFAULT_DATASET_NAME,
    csv_path: Optional[Path] = None,
) -> int:
    """Create or update the Langfuse dataset with English-only evaluation items."""
    from langfuse import Langfuse

    items = load_english_dataset(csv_path=csv_path)
    langfuse = Langfuse()
    langfuse.create_dataset(
        name=dataset_name,
        description="BioShield AI English-only 50-query grounded RAG & safety evaluation set.",
    )

    for item in items:
        langfuse.create_dataset_item(
            dataset_name=dataset_name,
            id=item.id,
            input=item.input,
            expected_output=item.expected,
            metadata=item.metadata,
        )

    langfuse.flush()
    return len(items)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync BioShield EN evaluation dataset to Langfuse")
    parser.add_argument("--dataset", default=DEFAULT_DATASET_NAME, help="Langfuse dataset name")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH, help="Path to evaluation CSV")
    args = parser.parse_args()

    count = sync_to_langfuse(dataset_name=args.dataset, csv_path=args.csv)
    print(f"Synced {count} English-only evaluation items to Langfuse dataset '{args.dataset}'.")


if __name__ == "__main__":
    main()
