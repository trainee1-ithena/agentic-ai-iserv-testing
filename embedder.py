from __future__ import annotations

import logging
import time
import uuid
from uuid import NAMESPACE_URL
from typing import Any

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    HnswConfigDiff,
    PointStruct,
    VectorParams,
)

logger = logging.getLogger(__name__)

_model: SentenceTransformer | None = None

_BATCH_SIZE = 32
_MAX_RETRIES = 3
_BACKOFF_BASE = 2  # seconds; attempt n waits 2^n seconds


def _get_model() -> SentenceTransformer:
    """Load the Nomic model on first call; return the cached instance thereafter."""
    global _model
    if _model is None:
        logger.info("Loading Nomic embedding model (first call)...")
        _model = SentenceTransformer(
            "nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True
        )
    return _model


def _embed_with_retry(texts: list[str]) -> list[list[float]]:
    model = _get_model()
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            vectors = model.encode(texts, convert_to_numpy=True)
            return [v.tolist() for v in vectors]
        except Exception as exc:
            wait = _BACKOFF_BASE ** attempt
            logger.error(
                "[embedder] Embedding attempt %d/%d failed: %s. Retrying in %ds...",
                attempt,
                _MAX_RETRIES,
                exc,
                wait,
            )
            if attempt == _MAX_RETRIES:
                raise
            time.sleep(wait)
    raise RuntimeError("unreachable")


def embed_query(text: str) -> list[float]:
    prefixed = "search_query: " + text
    vectors = _embed_with_retry([prefixed])
    return vectors[0]


def ensure_collection(collection_name: str, qdrant_url: str) -> None:
    client = QdrantClient(url=qdrant_url)
    existing = {c.name for c in client.get_collections().collections}
    if collection_name in existing:
        logger.info("[embedder] Collection '%s' already exists.", collection_name)
        return
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=768, distance=Distance.COSINE),
        on_disk_payload=True,
        hnsw_config=HnswConfigDiff(m=16, ef_construct=100),
    )
    logger.info("[embedder] Created collection '%s'.", collection_name)


def embed_chunks(chunks: list[dict], collection_name: str, qdrant_url: str) -> int:
    client = QdrantClient(url=qdrant_url)
    total = len(chunks)
    upserted = 0

    for batch_start in range(0, total, _BATCH_SIZE):
        batch = chunks[batch_start : batch_start + _BATCH_SIZE]
        texts = ["search_document: " + c["text"] for c in batch]
        vectors = _embed_with_retry(texts)

        points: list[PointStruct] = []
        for chunk, vector in zip(batch, vectors):
            point_id = str(
                uuid.uuid5(
                    NAMESPACE_URL,
                    f"{chunk['file_path']}::{chunk['chunk_type']}::{chunk['line_start']}",
                )
            )
            payload: dict[str, Any] = {k: v for k, v in chunk.items()}
            points.append(PointStruct(id=point_id, vector=vector, payload=payload))

        client.upsert(collection_name=collection_name, points=points)
        upserted += len(points)

        if upserted % 50 == 0 or upserted == total:
            logger.info("[embedder] Embedded %d/%d chunks...", upserted, total)

    return upserted


def delete_file_chunks(
    file_paths: list[str], collection_name: str, qdrant_url: str
) -> int:
    """Delete all Qdrant points whose file_path payload matches any path in file_paths.

    Returns the number of files whose vectors were deleted (not the raw point count,
    since Qdrant's delete API doesn't report it).
    """
    from qdrant_client.http.models import FieldCondition, Filter, FilterSelector, MatchValue

    if not file_paths:
        return 0

    client = QdrantClient(url=qdrant_url)
    for fp in file_paths:
        client.delete(
            collection_name=collection_name,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[FieldCondition(key="file_path", match=MatchValue(value=fp))]
                )
            ),
        )
    logger.info("[embedder] Deleted vectors for %d file(s) from Qdrant.", len(file_paths))
    return len(file_paths)


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    if not args.test:
        parser.print_help()
        raise SystemExit(0)

    QDRANT_URL = "http://localhost:6333"
    COLLECTION_NAME = "app_code"

    # --- embed_query smoke test ---
    print("\n=== embed_query test ===")
    query_strings = [
        "How does the login form handle validation?",
        "Express route that handles POST /api/users",
        "Sequelize model for the orders table",
    ]
    for qs in query_strings:
        vec = embed_query(qs)
        print(f"  query : {qs!r}")
        print(f"  first5: {vec[:5]}")
        print(f"  length: {len(vec)}  {'OK' if len(vec) == 768 else 'FAIL — expected 768'}")
        print()

    # --- ensure_collection test ---
    print("=== ensure_collection test ===")
    ensure_collection(COLLECTION_NAME, QDRANT_URL)
    from qdrant_client import QdrantClient as _QC
    _client = _QC(url=QDRANT_URL)
    existing_names = {c.name for c in _client.get_collections().collections}
    status = "EXISTS" if COLLECTION_NAME in existing_names else "MISSING"
    print(f"  Collection '{COLLECTION_NAME}': {status}")
    print()

    # --- embed_chunks smoke test ---
    print("=== embed_chunks test ===")
    test_chunks = [
        {
            "text": "const [count, setCount] = useState(0); useEffect(() => { fetchData(); }, []);",
            "file_path": "/app/src/components/Counter.jsx",
            "relative_path": "src/components/Counter.jsx",
            "chunk_type": "component",
            "symbol_name": "Counter",
            "http_method": None,
            "route_path": None,
            "form_fields": None,
            "button_labels": ["Increment"],
            "nav_triggers": None,
            "sql_role": None,
            "imports": ["react"],
            "line_start": 1,
            "truncated": False,
            "parse_method": "ast",
        },
        {
            "text": "return (<div><button onClick={() => setCount(c => c+1)}>Increment</button></div>);",
            "file_path": "/app/src/components/Counter.jsx",
            "relative_path": "src/components/Counter.jsx",
            "chunk_type": "component_ui",
            "symbol_name": "Counter",
            "http_method": None,
            "route_path": None,
            "form_fields": None,
            "button_labels": ["Increment"],
            "nav_triggers": None,
            "sql_role": None,
            "imports": ["react"],
            "line_start": 1,
            "truncated": False,
            "parse_method": "ast",
        },
        {
            "text": "router.post('/api/users', async (req, res) => { const user = await User.create(req.body); res.json(user); });",
            "file_path": "/app/src/routes/users.js",
            "relative_path": "src/routes/users.js",
            "chunk_type": "route",
            "symbol_name": None,
            "http_method": "POST",
            "route_path": "/api/users",
            "form_fields": None,
            "button_labels": None,
            "nav_triggers": None,
            "sql_role": None,
            "imports": ["express"],
            "line_start": 5,
            "truncated": False,
            "parse_method": "ast",
        },
    ]

    count = embed_chunks(test_chunks, COLLECTION_NAME, QDRANT_URL)
    print(f"  Upserted: {count} chunks")
    print()

    # --- ID collision check ---
    print("=== ID collision check ===")
    component_id = str(
        uuid.uuid5(
            NAMESPACE_URL,
            f"{test_chunks[0]['file_path']}::component::{test_chunks[0]['line_start']}",
        )
    )
    component_ui_id = str(
        uuid.uuid5(
            NAMESPACE_URL,
            f"{test_chunks[1]['file_path']}::component_ui::{test_chunks[1]['line_start']}",
        )
    )
    print(f"  component    UUID: {component_id}")
    print(f"  component_ui UUID: {component_ui_id}")
    if component_id != component_ui_id:
        print("  No collision: PASS")
    else:
        print("  COLLISION DETECTED: FAIL")
