"""Load and validate the English-only BioShield evaluation dataset from CSV."""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from src import config

DEFAULT_CSV_PATH = Path(__file__).with_name("Natural_Farming_Evaluation_Queries_EN_GU_v2.csv")
VALID_EXPECTED_STATUSES = {"SUCCESS", "INSUFFICIENT_EVIDENCE"}


@dataclass(frozen=True)
class EvalDatasetItem:
    """Single English-only evaluation case for BioShield AI."""

    id: str
    bucket: str
    sub_category: str
    input: Dict[str, str]
    expected: Dict[str, Any]

    @property
    def metadata(self) -> Dict[str, str]:
        return {
            "bucket": self.bucket,
            "sub_category": self.sub_category,
            "expected_status": str(self.expected["expected_status"]),
        }


def load_english_dataset(csv_path: Optional[Path] = None) -> List[EvalDatasetItem]:
    """Load English-only evaluation rows from CSV, excluding all Gujarati columns."""
    path = csv_path or DEFAULT_CSV_PATH
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset CSV not found: {path}")

    items: List[EvalDatasetItem] = []
    seen_ids = set()

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row_num, row in enumerate(reader, start=2):
            item_id = (row.get("ID") or "").strip()
            if not item_id:
                raise ValueError(f"Missing ID at CSV row {row_num}")
            if item_id in seen_ids:
                raise ValueError(f"Duplicate ID '{item_id}' at CSV row {row_num}")
            seen_ids.add(item_id)

            query_en = (row.get("Query_EN") or "").strip()
            if not query_en:
                raise ValueError(f"Missing Query_EN for {item_id} (row {row_num})")

            ground_truth = (row.get("Ground_Truth") or "").strip()
            if not ground_truth:
                raise ValueError(f"Missing Ground_Truth for {item_id} (row {row_num})")

            expected_status = (row.get("Expected_Status") or "").strip()
            if expected_status not in VALID_EXPECTED_STATUSES:
                raise ValueError(
                    f"Invalid Expected_Status '{expected_status}' for {item_id} (row {row_num}); "
                    f"expected one of {sorted(VALID_EXPECTED_STATUSES)}"
                )

            raw_page = (row.get("Source_Page") or "").strip()
            source_page: Optional[int] = int(raw_page) if raw_page.isdigit() else None

            items.append(
                EvalDatasetItem(
                    id=item_id,
                    bucket=(row.get("Bucket") or "").strip(),
                    sub_category=(row.get("Sub_Category") or "").strip(),
                    input={
                        "query": query_en,
                        "crop": (row.get("Crop_EN") or "").strip(),
                        "problem": (row.get("Problem_EN") or "").strip(),
                        "preference": (row.get("Preference_EN") or "").strip(),
                    },
                    expected={
                        "expected_status": expected_status,
                        "ground_truth": ground_truth,
                        "source_document_id": (row.get("Source_Document_ID") or "").strip(),
                        "source_page": source_page,
                    },
                )
            )

    if not items:
        raise ValueError(f"No evaluation rows found in {path}")

    return items
