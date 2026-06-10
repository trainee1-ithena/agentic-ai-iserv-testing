"""
poc/ingest.py — Entry point for the full RAG ingestion pipeline.

Usage:
  python poc/ingest.py [--repo PATH] [--dry-run] [--debug]

  --repo      Override REPO_PATH from .env
  --dry-run   Walk, hash, write to MySQL, chunk — but skip embedding/Qdrant
  --debug     Set log level to DEBUG (shows skipped tiny chunks, etc.)
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import time
from collections import Counter

# ---------------------------------------------------------------------------
# Resolve imports whether invoked as  python poc/ingest.py  or
# python -m poc.ingest (adds poc/ to sys.path so sibling modules resolve)
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import chunker
import db
import embedder
import repo_walker
from config import Settings, validate_config

# ---------------------------------------------------------------------------
# Logging — configured before anything runs
# ---------------------------------------------------------------------------
_LOG_FORMAT = "[%(name)s] %(levelname)s: %(message)s"
logging.basicConfig(format=_LOG_FORMAT, level=logging.INFO)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
_TABLE_WIDTH = 45   # total inner width (between the │ chars, including spaces)

_CHUNK_TYPES_ORDERED = [
    "component",
    "component_ui",
    "route",
    "controller",
    "model",
    "middleware",
    "utility",
    "schema",
    "existing_test",
]


def _row(label: str, value: str = "") -> str:
    content = f" {label}{value}"
    return f"│{content:<{_TABLE_WIDTH}}│"


def _divider(left: str = "├", right: str = "┤") -> str:
    return f"{left}{'─' * _TABLE_WIDTH}{right}"


def _print_summary(
    files_walked: int,
    files_in_mysql: int,
    total_chunks: int,
    type_counts: Counter,
    truncated_count: int,
    regex_fallback_files: int,
    vectors_in_qdrant: int,
    collection_name: str,
    elapsed_seconds: float,
    dry_run: bool,
) -> None:
    qdrant_val = str(vectors_in_qdrant) if not dry_run else "(skipped — dry-run)"
    lines = [
        _divider("┌", "┐"),
        _row(" Ingest Complete"),
        _divider(),
        _row(f"{'Files walked:':<28}", str(files_walked)),
        _row(f"{'File hashes in MySQL:':<28}", str(files_in_mysql)),
        _row(f"{'Total chunks produced:':<28}", str(total_chunks)),
        _row("Chunks by type:"),
    ]
    for ct in _CHUNK_TYPES_ORDERED:
        count = type_counts.get(ct, 0)
        lines.append(_row(f"  {ct + ':':<26}", str(count)))
    lines += [
        _row(f"{'Truncated chunks:':<28}", str(truncated_count)),
        _row(f"{'Regex fallback files:':<28}", str(regex_fallback_files)),
        _row(f"{'Vectors in Qdrant:':<28}", qdrant_val),
        _row(f"{'Collection:':<28}", collection_name),
        _row(f"{'Time elapsed:':<28}", f"{elapsed_seconds:.1f}s"),
        _divider("└", "┘"),
    ]
    print()
    for line in lines:
        print(line)
    print()


# ---------------------------------------------------------------------------
# Spot-check: retrieve 3 random points from Qdrant
# ---------------------------------------------------------------------------
def _spot_check(collection_name: str, qdrant_url: str) -> None:
    from qdrant_client import QdrantClient

    client = QdrantClient(url=qdrant_url)

    # Get total count so we can seek to a random offset
    try:
        info = client.get_collection(collection_name)
        total = info.points_count or 0
    except Exception as exc:
        log.warning("Spot-check skipped — could not query collection: %s", exc)
        return

    if total == 0:
        log.warning("Spot-check skipped — collection is empty.")
        return

    # scroll() offset is a point_id (UUID string).  To get "random-ish" points
    # we issue up to 3 separate small scrolls with independently chosen offsets.
    # Fallback: if offset returns nothing just use the top of the collection.
    print("=== Spot-check: 3 random points from Qdrant ===")
    seen_ids: set[str] = set()
    attempts = 0
    results = []

    while len(results) < 3 and attempts < 10:
        attempts += 1
        try:
            # Use a random UUID as the scroll offset for entropy; Qdrant will
            # start at the nearest ID >= offset in its internal ordering.
            import uuid
            offset = str(uuid.uuid4()) if random.random() > 0.3 else None
            points, _ = client.scroll(
                collection_name=collection_name,
                limit=3,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for p in points:
                pid = str(p.id)
                if pid not in seen_ids and len(results) < 3:
                    seen_ids.add(pid)
                    results.append(p)
        except Exception as exc:
            log.debug("Spot-check scroll attempt %d failed: %s", attempts, exc)

    if not results:
        log.warning("Spot-check returned no points.")
        return

    for i, point in enumerate(results, 1):
        payload = point.payload or {}
        print(f"\n  Point {i}:")
        print(f"    symbol_name  : {payload.get('symbol_name')}")
        print(f"    chunk_type   : {payload.get('chunk_type')}")
        print(f"    file_path    : {payload.get('relative_path') or payload.get('file_path')}")
        print(f"    truncated    : {payload.get('truncated')}")
        print(f"    parse_method : {payload.get('parse_method')}")
    print()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    # Ensure UTF-8 output on Windows (box-drawing chars in summary table)
    sys.stdout.reconfigure(encoding="utf-8")

    # ── CLI ──────────────────────────────────────────────────────────────────
    parser = argparse.ArgumentParser(
        description="Ingest a codebase into the RAG pipeline (embed + Qdrant)."
    )
    parser.add_argument(
        "--repo",
        default=None,
        help="Path to the target application repo (overrides REPO_PATH from .env)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Walk, hash, chunk — but skip embedding and Qdrant upsert entirely.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Set log level to DEBUG.",
    )
    parser.add_argument(
        "--token-max",
        type=int,
        default=800,
        metavar="N",
        help="Override the per-chunk token ceiling (default: 800). "
             "Use a higher value (e.g. 2000) to reduce truncation.",
    )
    parser.add_argument(
        "--collection",
        default=None,
        metavar="NAME",
        help="Qdrant collection name to write to (overrides COLLECTION_NAME from .env).",
    )
    args = parser.parse_args()

    # Override chunker's token ceiling before any chunk_file() calls.
    if args.token_max != 800:
        chunker.TOKEN_MAX = args.token_max
        log.info("TOKEN_MAX overridden to %d.", args.token_max)

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        # Propagate to all child loggers
        for name in ("repo_walker", "chunker", "embedder", "db", "ingest"):
            logging.getLogger(name).setLevel(logging.DEBUG)

    start_time = time.monotonic()

    # ── Step 1: Load and validate config ─────────────────────────────────────
    log.info("Loading config...")
    cfg = Settings()
    validate_config(cfg)

    collection_name = args.collection or cfg.COLLECTION_NAME
    if args.collection:
        log.info("Collection overridden to '%s'.", collection_name)

    repo_path = args.repo or cfg.REPO_PATH
    repo_path = os.path.abspath(repo_path)
    log.info("Repo path: %s", repo_path)
    if not os.path.isdir(repo_path):
        log.error("Repo path does not exist or is not a directory: %s", repo_path)
        raise SystemExit(1)

    # ── Step 2: Ensure DB schema ──────────────────────────────────────────────
    log.info("Ensuring MySQL schema...")
    db.setup_database(cfg)

    # ── Step 3: Walk the repo ─────────────────────────────────────────────────
    log.info("Walking repo at %s...", repo_path)
    file_list = repo_walker.walk_repo(repo_path)
    log.info("Files found: %d", len(file_list))

    ext_counts: Counter = Counter(f["extension"] or "(no ext)" for f in file_list)
    for ext, n in sorted(ext_counts.items()):
        log.info("  %s: %d", ext, n)

    # ── Step 4: Write file hashes to MySQL ────────────────────────────────────
    log.info("Writing file hashes to MySQL...")
    db.upsert_file_records(file_list, app_id=cfg.APP_ID, cfg=cfg)
    log.info("File hashes written to MySQL: %d records", len(file_list))

    # ── Step 5: Chunk every file ──────────────────────────────────────────────
    log.info("Chunking %d files...", len(file_list))
    all_chunks: list[dict] = []
    zero_chunk_files: list[str] = []
    regex_fallback_files: int = 0

    for file_info in file_list:
        chunks = chunker.chunk_file(file_info)
        if not chunks:
            zero_chunk_files.append(file_info["relative_path"])
        else:
            if any(c["parse_method"] == "regex_fallback" for c in chunks):
                regex_fallback_files += 1
        all_chunks.extend(chunks)

    total_chunks = len(all_chunks)
    type_counts: Counter = Counter(c["chunk_type"] for c in all_chunks)
    truncated_count = sum(1 for c in all_chunks if c["truncated"])

    log.info("Total chunks produced: %d", total_chunks)
    for ct in _CHUNK_TYPES_ORDERED:
        n = type_counts.get(ct, 0)
        if n:
            log.info("  %s: %d", ct, n)

    for path in zero_chunk_files:
        log.warning("Zero chunks produced for: %s", path)

    if regex_fallback_files:
        log.warning("Regex fallback used for %d file(s).", regex_fallback_files)

    # ── Step 6: Embed and upsert to Qdrant (skipped in dry-run) ──────────────
    vectors_in_qdrant = 0
    if args.dry_run:
        log.info("Dry-run mode — skipping embedding and Qdrant upsert.")
    else:
        log.info("Ensuring Qdrant collection '%s'...", collection_name)
        embedder.ensure_collection(collection_name, cfg.QDRANT_URL)

        log.info("Embedding and upserting %d chunks...", total_chunks)
        vectors_in_qdrant = embedder.embed_chunks(
            all_chunks, collection_name, cfg.QDRANT_URL
        )
        log.info("Vectors stored in Qdrant: %d", vectors_in_qdrant)

        # Mark every file as indexed in MySQL now that embedding succeeded
        db.mark_files_indexed(
            [f["file_path"] for f in file_list], app_id=cfg.APP_ID, cfg=cfg
        )

    # ── Step 7: Summary table ─────────────────────────────────────────────────
    elapsed = time.monotonic() - start_time
    _print_summary(
        files_walked=len(file_list),
        files_in_mysql=len(file_list),
        total_chunks=total_chunks,
        type_counts=type_counts,
        truncated_count=truncated_count,
        regex_fallback_files=regex_fallback_files,
        vectors_in_qdrant=vectors_in_qdrant,
        collection_name=collection_name,
        elapsed_seconds=elapsed,
        dry_run=args.dry_run,
    )

    # ── Step 8: Spot-check (skipped in dry-run) ───────────────────────────────
    if not args.dry_run and vectors_in_qdrant > 0:
        _spot_check(collection_name, cfg.QDRANT_URL)


if __name__ == "__main__":
    main()
