#!/usr/bin/env python3
"""Build canonical metadata for the paper replication subset with local image mappings.

Outputs are written under ./metadata:
- paper_34200_with_images.csv
- paper_34200_image_manifest.csv
- paper_34200_quality_report.json
- replication_scope.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from pathlib import Path


URL_RE = re.compile(r"""src=['"](?P<url>https?://[^'"]+)['"]""", re.IGNORECASE)
HASH_FILE_RE = re.compile(r"^(?P<hash>[0-9a-f]{20})\.(?P<ext>[^.]+)$", re.IGNORECASE)


def read_case_to_url(filtered_transactions_csv: Path) -> tuple[dict[str, str], dict[str, int], int]:
    case_to_url: dict[str, str] = {}
    duplicate_case_ids: dict[str, int] = {}
    rows = 0

    with filtered_transactions_csv.open("r", encoding="latin-1", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows += 1
            case_id = (row.get("case_id") or "").strip()
            html = row.get("img_link", "") or ""
            if not case_id:
                continue
            match = URL_RE.search(html)
            if not match:
                continue
            url = match.group("url")
            if case_id in case_to_url and case_to_url[case_id] != url:
                duplicate_case_ids[case_id] = duplicate_case_ids.get(case_id, 1) + 1
            else:
                case_to_url[case_id] = url

    return case_to_url, duplicate_case_ids, rows


def index_image_hashes(img_dir: Path) -> tuple[dict[str, list[str]], int]:
    hash_to_files: dict[str, list[str]] = {}
    files_seen = 0
    for name in os.listdir(img_dir):
        files_seen += 1
        match = HASH_FILE_RE.match(name)
        if not match:
            continue
        h = match.group("hash").lower()
        hash_to_files.setdefault(h, []).append(name)
    for h in hash_to_files:
        hash_to_files[h].sort()
    return hash_to_files, files_seen


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    data_root = Path("/mnt/d/datasets/24746268")

    metadata_source_csv = data_root / "df_for_ml_improved_up_to_2012.csv"
    filtered_transactions_csv = repo_root / "filtered_transactions.csv"
    img_dir = data_root / "img_all"

    out_dir = repo_root / "metadata"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = out_dir / "paper_34200_with_images.csv"
    out_manifest = out_dir / "paper_34200_image_manifest.csv"
    out_report = out_dir / "paper_34200_quality_report.json"
    out_scope = out_dir / "replication_scope.json"

    case_to_url, duplicate_case_ids, filtered_rows = read_case_to_url(filtered_transactions_csv)
    hash_to_files, img_files_seen = index_image_hashes(img_dir)

    metadata_rows = 0
    written_rows = 0
    missing_case_id_in_filtered = 0
    missing_image_file_for_hash = 0
    ambiguous_hash_matches = 0
    unique_case_ids: set[str] = set()
    missing_case_ids: list[str] = []
    missing_hash_case_ids: list[str] = []

    with metadata_source_csv.open("r", encoding="latin-1", newline="") as fin, out_csv.open(
        "w", encoding="latin-1", newline=""
    ) as fout, out_manifest.open("w", encoding="utf-8", newline="") as fmap:
        reader = csv.DictReader(fin)
        source_fieldnames = reader.fieldnames or []
        cleaned_fieldnames = [c for c in source_fieldnames if c != ""]
        extra_fields = ["img_url", "img_sha1_20", "img_filename", "img_abspath"]
        writer = csv.DictWriter(fout, fieldnames=cleaned_fieldnames + extra_fields)
        writer.writeheader()

        manifest_writer = csv.DictWriter(
            fmap,
            fieldnames=["case_id", "img_url", "img_sha1_20", "img_filename", "img_abspath"],
        )
        manifest_writer.writeheader()

        for row in reader:
            metadata_rows += 1
            clean_row = {k: v for k, v in row.items() if k != ""}

            case_id = (clean_row.get("case_id") or "").strip()
            if case_id:
                unique_case_ids.add(case_id)

            img_url = case_to_url.get(case_id, "")
            if not img_url:
                missing_case_id_in_filtered += 1
                if len(missing_case_ids) < 20:
                    missing_case_ids.append(case_id)
                continue

            img_hash = hashlib.sha1(img_url.encode("utf-8")).hexdigest()[:20]
            candidates = hash_to_files.get(img_hash, [])
            if not candidates:
                missing_image_file_for_hash += 1
                if len(missing_hash_case_ids) < 20:
                    missing_hash_case_ids.append(case_id)
                continue
            if len(candidates) > 1:
                ambiguous_hash_matches += 1

            img_filename = candidates[0]
            img_abspath = str((img_dir / img_filename).resolve())

            out_row = dict(clean_row)
            out_row["img_url"] = img_url
            out_row["img_sha1_20"] = img_hash
            out_row["img_filename"] = img_filename
            out_row["img_abspath"] = img_abspath
            writer.writerow(out_row)

            manifest_writer.writerow(
                {
                    "case_id": case_id,
                    "img_url": img_url,
                    "img_sha1_20": img_hash,
                    "img_filename": img_filename,
                    "img_abspath": img_abspath,
                }
            )
            written_rows += 1

    report = {
        "inputs": {
            "metadata_source_csv": str(metadata_source_csv),
            "filtered_transactions_csv": str(filtered_transactions_csv),
            "img_dir": str(img_dir),
        },
        "scope": {
            "target_dataset": "paper replication subset up to 2012",
            "expected_rows_from_paper": 34200,
        },
        "counts": {
            "filtered_transactions_rows": filtered_rows,
            "metadata_rows": metadata_rows,
            "metadata_unique_case_ids": len(unique_case_ids),
            "img_files_seen": img_files_seen,
            "image_hash_keys": len(hash_to_files),
            "written_rows": written_rows,
            "missing_case_id_in_filtered": missing_case_id_in_filtered,
            "missing_image_file_for_hash": missing_image_file_for_hash,
            "ambiguous_hash_matches": ambiguous_hash_matches,
            "duplicate_case_ids_in_filtered_with_different_url": len(duplicate_case_ids),
        },
        "samples": {
            "missing_case_ids_first_20": missing_case_ids,
            "missing_hash_case_ids_first_20": missing_hash_case_ids,
            "duplicate_case_ids_first_20": sorted(list(duplicate_case_ids.keys()))[:20],
        },
        "checks": {
            "all_metadata_rows_have_downloaded_images": (
                missing_case_id_in_filtered == 0 and missing_image_file_for_hash == 0
            ),
            "matches_paper_row_count_34200": written_rows == 34200,
        },
        "outputs": {
            "paper_34200_with_images_csv": str(out_csv),
            "paper_34200_image_manifest_csv": str(out_manifest),
            "paper_34200_quality_report_json": str(out_report),
            "replication_scope_json": str(out_scope),
        },
    }

    scope = {
        "paper": "s41598-024-60957-z",
        "replication_dataset": str(metadata_source_csv),
        "subset_label": "up_to_2012",
        "expected_rows": 34200,
        "note": "Canonical dataset augmented with local image path mapping is under metadata/.",
    }

    with out_report.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with out_scope.open("w", encoding="utf-8") as f:
        json.dump(scope, f, indent=2)

    print(f"Wrote: {out_csv}")
    print(f"Wrote: {out_manifest}")
    print(f"Wrote: {out_report}")
    print(f"Wrote: {out_scope}")
    print(f"rows_written={written_rows}")


if __name__ == "__main__":
    main()
