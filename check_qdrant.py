"""
poc/check_qdrant.py — Verify Qdrant collection matches live chunk count.

Walks the repo and runs the chunker (no embedding), then compares the result
against what is actually stored in Qdrant.  This is the ground truth — no
hardcoded expected numbers.

Usage:
  python poc/check_qdrant.py [--repo PATH]

  --repo PATH   Override REPO_PATH from .env
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import chunker
import repo_walker
from config import Settings
from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter, FieldCondition, MatchValue

CHUNK_TYPES = [
    "component", "component_ui", "route", "controller",
    "model", "middleware", "utility", "schema", "existing_test",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=None)
    args = parser.parse_args()

    cfg = Settings()
    repo_path = os.path.abspath(args.repo or cfg.REPO_PATH)
    client = QdrantClient(url=cfg.QDRANT_URL)

    # ── Step 1: Walk + chunk (no embedding) ──────────────────────────────────
    print(f"Walking and chunking {repo_path} ...")
    file_list = repo_walker.walk_repo(repo_path)
    all_chunks: list[dict] = []
    zero_chunk_files: list[dict] = []

    for f in file_list:
        chunks = chunker.chunk_file(f)
        if chunks:
            all_chunks.extend(chunks)
        else:
            zero_chunk_files.append(f)

    expected = len(all_chunks)
    expected_by_type: Counter = Counter(c["chunk_type"] for c in all_chunks)
    if not file_list:
        print(f"ERROR: No files found at {repo_path}")
        print("       Pass --repo or set REPO_PATH in .env")
        sys.exit(1)

    chunked_files = len(file_list) - len(zero_chunk_files)
    pct_chunked = chunked_files / len(file_list) * 100
    pct_zero    = len(zero_chunk_files) / len(file_list) * 100
    print(f"Files walked       : {len(file_list)}")
    print(f"Files with chunks  : {chunked_files}  ({pct_chunked:.1f}%)")
    print(f"Files zero chunks  : {len(zero_chunk_files)}  ({pct_zero:.1f}%)")
    print(f"Chunker produced   : {expected} chunks")

    # ── Step 2: Query Qdrant ──────────────────────────────────────────────────
    try:
        info = client.get_collection(cfg.COLLECTION_NAME)
    except Exception as exc:
        print(f"\nERROR: Could not reach collection '{cfg.COLLECTION_NAME}': {exc}")
        sys.exit(1)

    actual = info.points_count or 0
    print(f"Qdrant has         : {actual} vectors")

    # ── Step 3: Overall match ─────────────────────────────────────────────────
    match = actual == expected
    print(f"\nTotal match        : {'✓  YES' if match else '✗  NO'}")
    if not match:
        diff = actual - expected
        print(f"Delta              : {'over' if diff > 0 else 'under'} by {abs(diff)}")

    # ── Step 4: Per-type breakdown ────────────────────────────────────────────
    print("\nBreakdown by chunk_type:")
    print(f"  {'type':<16}  {'expected':>9}  {'in qdrant':>9}  {'match':>6}")
    print(f"  {'-'*16}  {'-'*9}  {'-'*9}  {'-'*6}")

    all_match = True
    for ct in CHUNK_TYPES:
        exp_n = expected_by_type.get(ct, 0)
        act_n = client.count(
            collection_name=cfg.COLLECTION_NAME,
            count_filter=Filter(
                must=[FieldCondition(key="chunk_type", match=MatchValue(value=ct))]
            ),
            exact=True,
        ).count
        ok = exp_n == act_n
        if not ok:
            all_match = False
        flag = "✓" if ok else "✗"
        print(f"  {ct:<16}  {exp_n:>9}  {act_n:>9}  {flag:>6}")

    print(f"  {'-'*16}  {'-'*9}  {'-'*9}  {'-'*6}")
    print(f"  {'TOTAL':<16}  {expected:>9}  {actual:>9}  {'✓' if match else '✗':>6}")

    # ── Step 5: Zero-chunk file report ───────────────────────────────────────
    print(f"\nZero-chunk files ({len(zero_chunk_files)} total):")
    if not zero_chunk_files:
        print("  None — every file produced at least one chunk.")
    else:
        # Group by extension so the list is easier to scan
        by_ext: dict[str, list[str]] = {}
        for f in zero_chunk_files:
            ext = f.get("extension") or "(no ext)"
            by_ext.setdefault(ext, []).append(f["relative_path"])

        for ext, paths in sorted(by_ext.items()):
            print(f"\n  {ext}  ({len(paths)} files):")
            for p in sorted(paths):
                print(f"    {p}")

    # ── Step 6: Truncation stats ──────────────────────────────────────────────
    expected_trunc = sum(1 for c in all_chunks if c["truncated"])
    actual_trunc = client.count(
        collection_name=cfg.COLLECTION_NAME,
        count_filter=Filter(
            must=[FieldCondition(key="truncated", match=MatchValue(value=True))]
        ),
        exact=True,
    ).count
    pct = (actual_trunc / actual * 100) if actual else 0
    print(f"\nTruncated (chunker): {expected_trunc}")
    print(f"Truncated (qdrant) : {actual_trunc}  ({pct:.1f}%)")

    # ── Final verdict ─────────────────────────────────────────────────────────
    print()
    if match and all_match:
        print("Overall: ✓  Qdrant is complete and consistent with the chunker.")
    else:
        print("Overall: ✗  Mismatch detected — re-run ingest.py to fix.")
    print()
    sys.exit(0 if match and all_match else 1)


if __name__ == "__main__":
    main()
