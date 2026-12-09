"""Download and verify Anonymous Transactional Dataset (Version 2) from Mendeley Data.

Official page: https://data.mendeley.com/datasets/kcgf45y24m/2
DOI: https://doi.org/10.17632/kcgf45y24m.2
License: CC BY 4.0
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


DATASET_ID = "kcgf45y24m"
DATASET_VERSION = 2
DATASET_META_URL = f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}?version={DATASET_VERSION}"
DATASET_FILES_URL = (
    f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}/files"
    f"?folder_id=root&version={DATASET_VERSION}"
)
EXPECTED_FILES = {"Transactions.csv", "Products.csv"}

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
MANIFEST_PATH = ROOT_DIR / "data" / "source_manifest.json"


def fetch_json(url: str) -> object:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) StatModelingProject/1.0",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) StatModelingProject/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    # Guard against accidental HTML/JSON error pages
    head = data[:256].lstrip().lower()
    if head.startswith(b"<!doctype html") or head.startswith(b"<html") or head.startswith(b"{"):
        raise RuntimeError(f"Downloaded content for {dest.name} looks like HTML/JSON, not CSV.")
    dest.write_bytes(data)


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Fetching dataset metadata from {DATASET_META_URL} ...")
    meta = fetch_json(DATASET_META_URL)
    print(f"Fetching file listing from {DATASET_FILES_URL} ...")
    files_listing = fetch_json(DATASET_FILES_URL)

    if not isinstance(files_listing, list):
        raise RuntimeError(f"Unexpected files listing payload: {type(files_listing)}")

    manifest_files: list[dict[str, object]] = []
    found_names: set[str] = set()

    for entry in files_listing:
        filename = entry.get("filename")
        if filename not in EXPECTED_FILES:
            continue
        found_names.add(filename)
        content_details = entry.get("content_details") or {}
        download_url = content_details.get("download_url")
        expected_size = content_details.get("size")
        expected_sha256 = content_details.get("sha256_hash")

        if not download_url:
            raise RuntimeError(f"Missing download_url for {filename}: {entry}")

        dest = RAW_DIR / filename
        print(f"Downloading {filename} ({expected_size} bytes) ...")
        download_file(download_url, dest)

        actual_size = dest.stat().st_size
        actual_sha256 = sha256_file(dest)

        if expected_size is not None and actual_size != expected_size:
            raise RuntimeError(
                f"Size mismatch for {filename}: expected {expected_size}, got {actual_size}"
            )
        if expected_sha256 and actual_sha256.lower() != str(expected_sha256).lower():
            raise RuntimeError(
                f"SHA-256 mismatch for {filename}: expected {expected_sha256}, got {actual_sha256}"
            )

        print(f"  OK: {filename} | size={actual_size} bytes | sha256={actual_sha256}")
        manifest_files.append(
            {
                "filename": filename,
                "relative_path": f"data/raw/{filename}",
                "size_bytes": actual_size,
                "expected_size_bytes": expected_size,
                "sha256": actual_sha256,
                "expected_sha256": expected_sha256,
                "sha256_verified": bool(
                    expected_sha256 and actual_sha256.lower() == str(expected_sha256).lower()
                ),
                "download_url": download_url,
            }
        )

    missing = EXPECTED_FILES - found_names
    if missing:
        raise RuntimeError(f"Expected files not found in Mendeley listing: {missing}")

    total_bytes = sum(int(f["size_bytes"]) for f in manifest_files)
    manifest = {
        "dataset_name": meta.get("name", "Anonymous Transactional Dataset"),
        "dataset_id": DATASET_ID,
        "version": DATASET_VERSION,
        "doi": f"https://doi.org/{meta.get('doi', {}).get('id', '10.17632/kcgf45y24m.2')}",
        "source_page": f"https://data.mendeley.com/datasets/{DATASET_ID}/{DATASET_VERSION}",
        "publish_date": meta.get("publish_date"),
        "license": (meta.get("license") or {}).get("short_name", "CC BY 4.0"),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_size_bytes": total_bytes,
        "files": sorted(manifest_files, key=lambda x: str(x["filename"])),
    }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Manifest saved to {MANIFEST_PATH} (total raw size: {total_bytes:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
