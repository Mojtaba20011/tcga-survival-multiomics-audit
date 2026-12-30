"""Stage 0: Fetch 6 official UCSC Xena TCGA-BRCA & PanCanAtlas files and lock SHA-256 checksums."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
MANIFEST_PATH = RAW_DIR / "manifest_sha256.json"

SOURCES: list[tuple[str, str, int]] = [
    (
        "Survival_SupplementalTable_S1_20171025_xena_sp",
        "https://pancanatlas.xenahubs.net/download/Survival_SupplementalTable_S1_20171025_xena_sp",
        2419504,
    ),
    (
        "TCGASubtype.20170308.tsv.gz",
        "https://pancanatlas.xenahubs.net/download/TCGASubtype.20170308.tsv.gz",
        45121,
    ),
    (
        "BRCA_clinicalMatrix.tsv",
        "https://tcga.xenahubs.net/download/TCGA.BRCA.sampleMap/BRCA_clinicalMatrix",
        1698413,
    ),
    (
        "HiSeqV2.gz",
        "https://tcga.xenahubs.net/download/TCGA.BRCA.sampleMap/HiSeqV2.gz",
        64286337,
    ),
    (
        "RPPA_RBN.gz",
        "https://tcga.xenahubs.net/download/TCGA.BRCA.sampleMap/RPPA_RBN.gz",
        740774,
    ),
    (
        "Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes.gz",
        "https://tcga.xenahubs.net/download/TCGA.BRCA.sampleMap/Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes.gz",
        2364989,
    ),
]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def download_with_backoff(url: str, dest: Path, expected_bytes: int, max_retries: int = 5) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(dest.suffix + ".part")

    for attempt in range(1, max_retries + 1):
        try:
            print(f"[{attempt}/{max_retries}] Downloading {dest.name} from {url} ...")
            with requests.get(url, stream=True, timeout=60) as resp:
                if resp.status_code in (429, 503):
                    wait = 2 ** attempt * 3
                    print(f"  HTTP {resp.status_code}; backing off {wait}s ...")
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                with tmp_dest.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fh.write(chunk)
            actual = tmp_dest.stat().st_size
            tmp_dest.replace(dest)
            status = "MATCH" if actual == expected_bytes else f"SIZE_DIFF(expected={expected_bytes})"
            print(f"  Saved {dest.name}: {actual:,} bytes [{status}]")
            return
        except requests.RequestException as exc:
            if attempt == max_retries:
                raise
            wait = 2 ** attempt * 2
            print(f"  Error: {exc}; retrying in {wait}s ...")
            time.sleep(wait)

    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts.")


def build_manifest() -> dict:
    files: dict[str, dict] = {}
    for fname, url, expected_bytes in SOURCES:
        p = RAW_DIR / fname
        if p.exists():
            actual = int(p.stat().st_size)
            files[fname] = {
                "url": url,
                "expected_bytes": int(expected_bytes),
                "bytes": actual,
                "size_matches_expected": bool(actual == expected_bytes),
                "sha256": sha256_file(p),
            }
    return {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_hub": "UCSC Xena (Pan-Cancer Atlas Hub + TCGA-BRCA Hub)",
        "files": files,
    }


def verify_manifest() -> int:
    if not MANIFEST_PATH.exists():
        print(f"ERROR: Manifest not found at {MANIFEST_PATH}")
        return 1
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    if not files:
        print("ERROR: Manifest contains no file entries.")
        return 1
    failures = 0
    for rel, meta in files.items():
        p = RAW_DIR / rel
        if not p.exists():
            print(f"MISSING: {rel}")
            failures += 1
            continue
        size = p.stat().st_size
        digest = sha256_file(p)
        if size != meta["bytes"] or digest != meta["sha256"]:
            print(f"MISMATCH: {rel} (size {size} vs {meta['bytes']})")
            failures += 1
        else:
            print(f"OK: {rel} ({size:,} bytes, sha256={digest[:12]}...)")
    return 0 if failures == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch and verify 6 UCSC Xena TCGA-BRCA files.")
    parser.add_argument("--verify-only", action="store_true", help="Verify existing files against manifest_sha256.json.")
    parser.add_argument("--force", action="store_true", help="Re-download even if files already exist.")
    args = parser.parse_args()

    if args.verify_only:
        return verify_manifest()

    for idx, (fname, url, expected_bytes) in enumerate(SOURCES):
        dest = RAW_DIR / fname
        if not args.force and dest.exists() and dest.stat().st_size == expected_bytes:
            print(f"Already present (size matched): {fname} ({expected_bytes:,} bytes)")
            continue
        if idx > 0:
            time.sleep(2.0)
        download_with_backoff(url, dest, expected_bytes)

    manifest = build_manifest()
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote checksum manifest: {MANIFEST_PATH} ({len(manifest['files'])} files locked).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
