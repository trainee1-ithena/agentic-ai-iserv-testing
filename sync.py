"""
poc/sync.py — Incremental re-indexer for the RAG pipeline.

Walks the repo, compares SHA-256 hashes against what is stored in MySQL,
and re-embeds only new or changed files. Deleted files are purged from
both Qdrant and MySQL.

Usage:
  python poc/sync.py [--repo PATH] [--dry-run] [--debug]

  --repo      Override REPO_PATH from .env
  --dry-run   Show what would change; skip all writes to DB and Qdrant
  --debug     Set log level to DEBUG
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from collections import Counter

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import chunker
import db
import embedder
import repo_walker
from config import Settings, validate_config

_LOG_FORMAT = "[%(name)s] %(levelname)s: %(message)s"
logging.basicConfig(format=_LOG_FORMAT, level=logging.INFO)
log = logging.getLogger(__name__)

_TABLE_WIDTH = 45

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


def _print_diff(
    new_paths: list[str],
    changed_paths: list[str],
    deleted_paths: list[str],
) -> None:
    if not new_paths and not changed_paths and not deleted_paths:
        print("\n  Everything is up to date — nothing to do.\n")
        return

    def _short(fp: str) -> str:
        parts = fp.replace("\\", "/").split("/")
        return "/".join(parts[-3:]) if len(parts) > 3 else fp

    print()
    if new_paths:
        print(f"  NEW ({len(new_paths)}):")
        for fp in new_paths:
            print(f"    + {_short(fp)}")
    if changed_paths:
        print(f"  CHANGED ({len(changed_paths)}):")
        for fp in changed_paths:
            print(f"    ~ {_short(fp)}")
    if deleted_paths:
        print(f"  DELETED ({len(deleted_paths)}):")
        for fp in deleted_paths:
            print(f"    - {_short(fp)}")
    print()


def _print_summary(
    new_count: int,
    changed_count: int,
    deleted_count: int,
    total_chunks: int,
    type_counts: Counter,
    vectors_upserted: int,
    elapsed_seconds: float,
    dry_run: bool,
) -> None:
    header = " Sync Complete" + (" (dry-run)" if dry_run else "")
    chunks_val = "(skipped — dry-run)" if dry_run else str(total_chunks)
    qdrant_val = "(skipped — dry-run)" if dry_run else str(vectors_upserted)

    lines = [
        _divider("┌", "┐"),
        _row(header),
        _divider(),
        _row(f"{'New files:':<28}", str(new_count)),
        _row(f"{'Changed files:':<28}", str(changed_count)),
        _row(f"{'Deleted files:':<28}", str(deleted_count)),
        _row(f"{'Total chunks produced:':<28}", chunks_val),
        _row("Chunks by type:"),
    ]
    for ct in _CHUNK_TYPES_ORDERED:
        count = type_counts.get(ct, 0)
        lines.append(_row(f"  {ct + ':':<26}", str(count)))
    lines += [
        _row(f"{'Vectors upserted:':<28}", qdrant_val),
        _row(f"{'Time elapsed:':<28}", f"{elapsed_seconds:.1f}s"),
        _divider("└", "┘"),
    ]
    print()
    for line in lines:
        print(line)
    print()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Incrementally re-index changed files into the RAG pipeline."
    )
    parser.add_argument(
        "--repo",
        default=None,
        help="Path to the target application repo (overrides REPO_PATH from .env)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show new/changed/deleted files; skip all writes to DB and Qdrant.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Set log level to DEBUG.",
    )
    args = parser.parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        for name in ("repo_walker", "chunker", "embedder", "db", "sync"):
            logging.getLogger(name).setLevel(logging.DEBUG)

    start_time = time.monotonic()

    # ── Step 1: Load and validate config ─────────────────────────────────────
    log.info("Loading config...")
    cfg = Settings()
    validate_config(cfg)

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

    # ── Step 4: Load stored hashes from MySQL ─────────────────────────────────
    log.info("Loading stored file hashes from MySQL...")
    stored: dict[str, str] = db.get_file_hashes(app_id=cfg.APP_ID, cfg=cfg)
    log.info("Stored file records: %d", len(stored))

    # ── Step 5: Diff ──────────────────────────────────────────────────────────
    current: dict[str, dict] = {f["file_path"]: f for f in file_list}

    new_paths = [fp for fp in current if fp not in stored]
    changed_paths = [
        fp for fp in current
        if fp in stored and current[fp]["sha256"] != stored[fp]
    ]
    deleted_paths = [fp for fp in stored if fp not in current]

    log.info(
        "Diff — new: %d  changed: %d  deleted: %d  unchanged: %d",
        len(new_paths),
        len(changed_paths),
        len(deleted_paths),
        len(current) - len(new_paths) - len(changed_paths),
    )

    # ── Step 6: Dry-run — print and exit ─────────────────────────────────────
    if args.dry_run:
        elapsed = time.monotonic() - start_time
        _print_diff(new_paths, changed_paths, deleted_paths)
        _print_summary(
            new_count=len(new_paths),
            changed_count=len(changed_paths),
            deleted_count=len(deleted_paths),
            total_chunks=0,
            type_counts=Counter(),
            vectors_upserted=0,
            elapsed_seconds=elapsed,
            dry_run=True,
        )
        return

    if not new_paths and not changed_paths and not deleted_paths:
        log.info("Everything is up to date — nothing to do.")
        elapsed = time.monotonic() - start_time
        _print_summary(
            new_count=0,
            changed_count=0,
            deleted_count=0,
            total_chunks=0,
            type_counts=Counter(),
            vectors_upserted=0,
            elapsed_seconds=elapsed,
            dry_run=False,
        )
        return

    # ── Step 7: Purge deleted files from Qdrant + MySQL ───────────────────────
    if deleted_paths:
        log.info("Deleting %d removed file(s) from Qdrant...", len(deleted_paths))
        embedder.delete_file_chunks(deleted_paths, cfg.COLLECTION_NAME, cfg.QDRANT_URL)
        log.info("Deleting %d removed file record(s) from MySQL...", len(deleted_paths))
        db.delete_file_records(deleted_paths, app_id=cfg.APP_ID, cfg=cfg)

    # ── Step 8: Purge stale vectors for changed files ─────────────────────────
    # Must delete before re-embedding: line numbers may shift, leaving orphaned
    # points at old line_start positions since point IDs encode line_start.
    if changed_paths:
        log.info(
            "Deleting stale Qdrant vectors for %d changed file(s)...",
            len(changed_paths),
        )
        embedder.delete_file_chunks(changed_paths, cfg.COLLECTION_NAME, cfg.QDRANT_URL)

    # ── Step 9: Chunk and embed new + changed files ───────────────────────────
    to_process = [current[fp] for fp in new_paths + changed_paths]

    vectors_upserted = 0
    total_chunks = 0
    type_counts: Counter = Counter()

    if to_process:
        log.info("Upserting %d file record(s) in MySQL...", len(to_process))
        db.upsert_file_records(to_process, app_id=cfg.APP_ID, cfg=cfg)

        log.info("Chunking %d file(s)...", len(to_process))
        all_chunks: list[dict] = []
        for file_info in to_process:
            chunks = chunker.chunk_file(file_info)
            all_chunks.extend(chunks)

        total_chunks = len(all_chunks)
        type_counts = Counter(c["chunk_type"] for c in all_chunks)
        log.info("Total chunks produced: %d", total_chunks)

        if all_chunks:
            log.info("Ensuring Qdrant collection '%s'...", cfg.COLLECTION_NAME)
            embedder.ensure_collection(cfg.COLLECTION_NAME, cfg.QDRANT_URL)

            log.info("Embedding and upserting %d chunk(s)...", total_chunks)
            vectors_upserted = embedder.embed_chunks(
                all_chunks, cfg.COLLECTION_NAME, cfg.QDRANT_URL
            )
            log.info("Vectors upserted: %d", vectors_upserted)

        db.mark_files_indexed(
            [f["file_path"] for f in to_process], app_id=cfg.APP_ID, cfg=cfg
        )

    # ── Step 10: Summary ──────────────────────────────────────────────────────
    elapsed = time.monotonic() - start_time
    _print_summary(
        new_count=len(new_paths),
        changed_count=len(changed_paths),
        deleted_count=len(deleted_paths),
        total_chunks=total_chunks,
        type_counts=type_counts,
        vectors_upserted=vectors_upserted,
        elapsed_seconds=elapsed,
        dry_run=False,
    )


if __name__ == "__main__":
    main()
