#!/usr/bin/env python3
"""Build deterministic split and market-group metadata for paper_34200_with_images.csv."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path


ESTABLISHED_COUNTRIES = {"USA", "UK", "France", "Germany"}
COUNTRY_COLUMNS = [
    "Country - Austria",
    "Country - China",
    "Country - Dutch",
    "Country - France",
    "Country - Germany",
    "Country - Japan",
    "Country - Others",
    "Country - Swiss",
    "Country - UK",
    "Country - USA",
]


def _is_one(value: str) -> bool:
    text = (value or "").strip()
    return text in {"1", "1.0", "True", "true"}


def infer_country_label(row: dict[str, str]) -> str:
    for col in COUNTRY_COLUMNS:
        if _is_one(row.get(col, "")):
            return col.replace("Country - ", "")
    return "Unknown"


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    in_csv = repo_root / "metadata" / "paper_34200_with_images.csv"
    out_csv = repo_root / "metadata" / "paper_34200_splits.csv"
    out_report = repo_root / "metadata" / "paper_34200_splits_report.json"

    split_counts: Counter[str] = Counter()
    market_counts: Counter[str] = Counter()
    market_split_counts: Counter[str] = Counter()
    missing_case_id = 0
    duplicate_case_id = 0
    seen_case_ids: set[str] = set()
    rows = 0

    with in_csv.open("r", encoding="latin-1", newline="") as fin, out_csv.open(
        "w", encoding="utf-8", newline=""
    ) as fout:
        reader = csv.DictReader(fin)
        writer = csv.DictWriter(
            fout,
            fieldnames=[
                "case_id",
                "eventdate",
                "year",
                "train",
                "split",
                "country_label",
                "market_group",
            ],
        )
        writer.writeheader()

        for row in reader:
            rows += 1
            case_id = (row.get("case_id") or "").strip()
            if not case_id:
                missing_case_id += 1
                continue
            if case_id in seen_case_ids:
                duplicate_case_id += 1
            seen_case_ids.add(case_id)

            split = "train" if (row.get("train") or "").strip() == "1" else "test"
            country_label = infer_country_label(row)
            market_group = "established" if country_label in ESTABLISHED_COUNTRIES else "emerging"

            split_counts[split] += 1
            market_counts[market_group] += 1
            market_split_counts[f"{market_group}:{split}"] += 1

            writer.writerow(
                {
                    "case_id": case_id,
                    "eventdate": (row.get("eventdate") or "").strip(),
                    "year": (row.get("year") or "").strip(),
                    "train": (row.get("train") or "").strip(),
                    "split": split,
                    "country_label": country_label,
                    "market_group": market_group,
                }
            )

    report = {
        "inputs": {
            "source_csv": str(in_csv),
        },
        "outputs": {
            "splits_csv": str(out_csv),
            "report_json": str(out_report),
        },
        "counts": {
            "rows": rows,
            "unique_case_ids": len(seen_case_ids),
            "missing_case_id": missing_case_id,
            "duplicate_case_id": duplicate_case_id,
            "split": dict(split_counts),
            "market_group": dict(market_counts),
            "market_group_by_split": dict(market_split_counts),
        },
        "notes": {
            "split_source": "train column from source metadata (1=train, 0=test)",
            "established_market_definition": sorted(list(ESTABLISHED_COUNTRIES)),
            "emerging_market_definition": "all other countries",
        },
    }

    with out_report.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Wrote: {out_csv}")
    print(f"Wrote: {out_report}")
    print(f"rows={rows}")


if __name__ == "__main__":
    main()
