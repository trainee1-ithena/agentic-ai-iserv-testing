"""
poc/patch_embed.py — Embed only chunks that are missing from Qdrant.

Walks the repo, chunks everything, computes the stable point ID for each chunk,
asks Qdrant which IDs already exist, then embeds ONLY the missing ones.
Safe to run at any time — existing points are never touched.

Usage:
  python poc/patch_embed.py [--repo PATH] [--dry-run]

  --repo PATH   Override REPO_PATH from .env
  --dry-run     Show what would be embedded without actually doing it
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import uuid
from uuid import NAMESPACE_URL

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import chunker
import embedder
import repo_walker
from config import Settings
from qdrant_client import QdrantClient

logging.basicConfig(format="[%(name)s] %(levelname)s: %(message)s", level=logging.INFO)
log = logging.getLogger(__name__)

_CHECK_BATCH = 200   # IDs to check per Qdrant request


def _point_id(chunk: dict) -> str:
    return str(uuid.uuid5(
        NAMESPACE_URL,
        f"{chunk['file_path']}::{chunk['chunk_type']}::{chunk['line_start']}",
    ))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = Settings()
    repo_path = os.path.abspath(args.repo or cfg.REPO_PATH)
    client = QdrantClient(url=cfg.QDRANT_URL)

    # ── Step 1: Walk + chunk ──────────────────────────────────────────────────
    log.info("Walking and chunking %s ...", repo_path)
    file_list = repo_walker.walk_repo(repo_path)
    all_chunks: list[dict] = []
    for f in file_list:
        all_chunks.extend(chunker.chunk_file(f))
    log.info("Chunker produced %d chunks total", len(all_chunks))

    # ── Step 2: Compute point IDs ─────────────────────────────────────────────
    id_to_chunk: dict[str, dict] = {_point_id(c): c for c in all_chunks}
    all_ids = list(id_to_chunk.keys())
    log.info("Checking %d point IDs against Qdrant ...", len(all_ids))

    # ── Step 3: Ask Qdrant which IDs already exist ────────────────────────────
    existing_ids: set[str] = set()
    for i in range(0, len(all_ids), _CHECK_BATCH):
        batch_ids = all_ids[i : i + _CHECK_BATCH]
        results = client.retrieve(
            collection_name=cfg.COLLECTION_NAME,
            ids=batch_ids,
            with_payload=False,
            with_vectors=False,
        )
        for pt in results:
            existing_ids.add(str(pt.id))

    # ── Step 4: Identify missing chunks ───────────────────────────────────────
    missing_ids = [pid for pid in all_ids if pid not in existing_ids]
    missing_chunks = [id_to_chunk[pid] for pid in missing_ids]

    log.info("Already in Qdrant : %d", len(existing_ids))
    log.info("Missing (to embed): %d", len(missing_chunks))

    if not missing_chunks:
        log.info("Nothing to do — Qdrant is already complete.")
        return

    # Show a breakdown of what's missing
    from collections import Counter
    by_type = Counter(c["chunk_type"] for c in missing_chunks)
    for ct, n in sorted(by_type.items()):
        log.info("  %s: %d", ct, n)

    # Show which files are contributing missing chunks
    by_file = Counter(c["relative_path"] for c in missing_chunks)
    log.info("From %d files:", len(by_file))
    for path, n in sorted(by_file.items()):
        log.info("  %s  (%d chunk%s)", path, n, "s" if n != 1 else "")

    if args.dry_run:
        log.info("Dry-run — skipping embed.")
        return

    # ── Step 5: Embed and upsert only the missing chunks ─────────────────────
    log.info("Embedding %d missing chunks ...", len(missing_chunks))
    embedder.ensure_collection(cfg.COLLECTION_NAME, cfg.QDRANT_URL)
    upserted = embedder.embed_chunks(missing_chunks, cfg.COLLECTION_NAME, cfg.QDRANT_URL)
    log.info("Done — upserted %d new vectors.", upserted)


if __name__ == "__main__":
    main()
