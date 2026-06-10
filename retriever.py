from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Literal

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Filter,
    FieldCondition,
    MatchValue,
    Record,
    ScoredPoint,
)

from config import load_settings
from embedder import embed_query

logger = logging.getLogger(__name__)

TestType = Literal["playwright", "unit"]

_DEFAULT_K_PER_STEP: dict[TestType, int] = {
    "playwright": 8,
    "unit": 8,
}

_STOP_WORDS = {
    "a", "an", "the", "to", "and", "or", "for", "of", "in", "on", "at",
    "is", "are", "was", "were", "with", "by",
}
_BOOST = 0.15


@dataclass
class RetrievedGroup:
    chunk: ScoredPoint
    ui_pair: Record | None = field(default=None)


def parse_workflow(query: str) -> list[str]:
    """Split 'A -> B -> C' or 'A > B > C' into ['A', 'B', 'C'].

    Single queries with no delimiter pass through as [query], so existing
    call sites using a plain string continue to work unchanged.
    """
    parts = re.split(r"\s*-?>\s*", query.strip())
    parts = [p.strip() for p in parts if p.strip()]
    return parts if parts else [query.strip()]


def _extract_keyword_sets(steps: list[str]) -> list[list[str]]:
    """Return one keyword set per step.

    Each set contains the significant words in that step (stop-words and
    short tokens removed).  A chunk earns the boost only when ALL keywords
    in at least one set are present in its route_path or symbol_name — i.e.
    per-step AND-logic across steps, OR-logic within a step is never used.

    Example:
        ["Login", "Create Ticket", "Submit"]
        -> [["login"], ["create", "ticket"], ["submit"]]

    This prevents the single word "create" from matching every createFoo
    controller; only chunks whose name contains BOTH "create" and "ticket"
    get the boost.
    """
    sets: list[list[str]] = []
    for step in steps:
        words = [
            w for w in step.lower().split()
            if len(w) > 2 and w not in _STOP_WORDS
        ]
        if words:
            sets.append(words)
    return sets


def _metadata_boost(payload: dict, keyword_sets: list[list[str]]) -> float:
    route = (payload.get("route_path") or "").lower()
    symbol = (payload.get("symbol_name") or "").lower()
    combined = route + " " + symbol
    for kw_set in keyword_sets:
        if all(kw in combined for kw in kw_set):
            return _BOOST
    return 0.0


def _build_primary_filter(test_type: TestType) -> Filter:
    if test_type == "playwright":
        return Filter(
            must_not=[
                FieldCondition(key="chunk_type", match=MatchValue(value="component_ui"))
            ]
        )
    # unit: exclude all UI chunks — only backend code is relevant
    return Filter(
        must_not=[
            FieldCondition(key="chunk_type", match=MatchValue(value="component")),
            FieldCondition(key="chunk_type", match=MatchValue(value="component_ui")),
        ]
    )


def _fetch_ui_pair(client: QdrantClient, collection_name: str, hit: ScoredPoint) -> Record | None:
    payload = hit.payload or {}
    file_path = payload.get("file_path")
    symbol_name = payload.get("symbol_name")

    if not file_path or not symbol_name:
        logger.warning(
            "[retriever] component chunk missing file_path or symbol_name — skipping ui_pair fetch"
        )
        return None

    results, _ = client.scroll(
        collection_name=collection_name,
        scroll_filter=Filter(
            must=[
                FieldCondition(key="chunk_type", match=MatchValue(value="component_ui")),
                FieldCondition(key="file_path", match=MatchValue(value=file_path)),
                FieldCondition(key="symbol_name", match=MatchValue(value=symbol_name)),
            ]
        ),
        limit=1,
        with_payload=True,
        with_vectors=False,
    )

    if not results:
        logger.warning(
            "[retriever] No component_ui pair found for %s in %s",
            symbol_name,
            file_path,
        )
        return None

    return results[0]


def retrieve(
    query: str,
    top_k: int | None = None,
    test_type: TestType = "playwright",
    max_results: int = 20,
) -> tuple[list[RetrievedGroup], list[float]]:
    cfg = load_settings()
    k = top_k if top_k is not None else _DEFAULT_K_PER_STEP[test_type]
    client = QdrantClient(url=cfg.QDRANT_URL)
    filt = _build_primary_filter(test_type)

    steps = parse_workflow(query)
    keyword_sets = _extract_keyword_sets(steps)
    logger.info("[retriever] Workflow steps: %s", steps)
    logger.debug("[retriever] Boost keyword sets: %s", keyword_sets)

    # Per-step search: one embed + one Qdrant call per step.
    # Deduplicate by point ID, keeping the highest adjusted score across steps.
    # seen maps point_id -> (chunk, adjusted_score)
    seen: dict[str, tuple[ScoredPoint, float]] = {}

    for step in steps:
        vector = embed_query(step)
        hits = client.query_points(
            collection_name=cfg.COLLECTION_NAME,
            query=vector,
            limit=k,
            query_filter=filt,
            with_payload=True,
        ).points
        logger.debug("[retriever] Step %r -> %d hits", step, len(hits))

        for hit in hits:
            adjusted = hit.score + _metadata_boost(hit.payload or {}, keyword_sets)
            pid = str(hit.id)
            if pid not in seen or adjusted > seen[pid][1]:
                seen[pid] = (hit, adjusted)

    # Sort by adjusted score descending, cap at max_results
    ranked = sorted(seen.values(), key=lambda x: x[1], reverse=True)[:max_results]
    logger.info(
        "[retriever] %d unique chunks after dedup (from %d steps x %d), returning top %d",
        len(seen), len(steps), k, len(ranked),
    )

    # Deterministic component_ui secondary fetch (playwright mode only)
    groups: list[RetrievedGroup] = []
    adjusted_scores: list[float] = []
    for hit, adj_score in ranked:
        payload = hit.payload or {}
        ui_pair = None
        if test_type == "playwright" and payload.get("chunk_type") == "component":
            ui_pair = _fetch_ui_pair(client, cfg.COLLECTION_NAME, hit)
        groups.append(RetrievedGroup(chunk=hit, ui_pair=ui_pair))
        adjusted_scores.append(adj_score)

    return groups, adjusted_scores


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(
        description=(
            "Retrieve relevant chunks from Qdrant. "
            "Accepts a plain query or a '->' delimited workflow string, e.g. "
            "'Login -> Create Ticket -> Submit'."
        )
    )
    parser.add_argument("query", help="Query or workflow string (steps separated by '->')")
    parser.add_argument(
        "--test-type",
        choices=["playwright", "unit"],
        default="playwright",
        dest="test_type",
        help="Type of test to generate (default: playwright)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        dest="top_k",
        help="Qdrant hits per workflow step (default: 8)",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=20,
        dest="max_results",
        help="Maximum total chunks returned after dedup+boost (default: 20)",
    )
    args = parser.parse_args()

    groups, adj_scores = retrieve(
        args.query,
        top_k=args.top_k,
        test_type=args.test_type,
        max_results=args.max_results,
    )

    steps = parse_workflow(args.query)
    print(f"\n=== Retrieved {len(groups)} groups | {len(steps)} step(s) | {args.test_type} mode ===\n")
    for i, (g, adj) in enumerate(zip(groups, adj_scores), 1):
        p = g.chunk.payload or {}
        boosted = adj > g.chunk.score
        boost_tag = f" [+boost -> {adj:.4f}]" if boosted else ""
        print(
            f"[{i}] score={g.chunk.score:.4f}{boost_tag}  type={p.get('chunk_type')}  "
            f"symbol={p.get('symbol_name')}  file={p.get('relative_path')}"
        )
        if g.ui_pair:
            up = g.ui_pair.payload or {}
            print(
                f"     ui_pair -> type={up.get('chunk_type')}  "
                f"lines={up.get('line_start')}+  truncated={up.get('truncated')}"
            )
        print()
