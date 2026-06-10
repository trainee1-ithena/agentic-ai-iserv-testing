from __future__ import annotations

import logging
import uuid
from typing import TYPE_CHECKING

import mysql.connector
from mysql.connector import Error as MySQLError

if TYPE_CHECKING:
    from config import Settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# DDL
# ---------------------------------------------------------------------------

_CREATE_DB_SQL = "CREATE DATABASE IF NOT EXISTS `{db_name}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS files (
  id              CHAR(36)       PRIMARY KEY,
  app_id          VARCHAR(255)   NOT NULL,
  file_path       VARCHAR(1024)  NOT NULL,
  relative_path   VARCHAR(1024)  NOT NULL,
  sha256          VARCHAR(64)    NOT NULL,
  extension       VARCHAR(20),
  last_indexed    TIMESTAMP      DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  cache_status    ENUM('indexed', 'stale', 'pending') DEFAULT 'pending',
  UNIQUE KEY uq_app_file (app_id(64), file_path(704))
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
"""


_UPSERT_SQL = """
INSERT INTO files
    (id, app_id, file_path, relative_path, sha256, extension, cache_status)
VALUES
    (%s, %s, %s, %s, %s, %s, 'pending')
ON DUPLICATE KEY UPDATE
    sha256        = VALUES(sha256),
    relative_path = VALUES(relative_path),
    extension     = VALUES(extension),
    cache_status  = 'pending',
    last_indexed  = CURRENT_TIMESTAMP
"""

_COMMIT_BATCH_SIZE = 100


# ---------------------------------------------------------------------------
# Connection helpers
# ---------------------------------------------------------------------------

def get_connection(cfg: "Settings"):
    """Return a mysql-connector connection using config settings."""
    try:
        conn = mysql.connector.connect(
            host=cfg.DB_HOST,
            port=cfg.DB_PORT,
            database=cfg.DB_NAME,
            user=cfg.DB_USER,
            password=cfg.DB_PASSWORD,
            charset="utf8mb4",
            use_unicode=True,
            autocommit=False,
        )
        return conn
    except MySQLError as exc:
        print(
            f"Could not connect to MySQL at {cfg.DB_HOST}:{cfg.DB_PORT} — "
            "check DB_HOST, DB_PORT, DB_USER, DB_PASSWORD in .env"
        )
        logger.debug("Connection error detail: %s", exc)
        raise SystemExit(1)


def _get_root_connection(cfg: "Settings"):
    """Connect without specifying a database (used for CREATE DATABASE)."""
    try:
        conn = mysql.connector.connect(
            host=cfg.DB_HOST,
            port=cfg.DB_PORT,
            user=cfg.DB_USER,
            password=cfg.DB_PASSWORD,
            charset="utf8mb4",
            autocommit=True,
        )
        return conn
    except MySQLError as exc:
        print(
            f"Could not connect to MySQL at {cfg.DB_HOST}:{cfg.DB_PORT} — "
            "check DB_HOST, DB_PORT, DB_USER, DB_PASSWORD in .env"
        )
        logger.debug("Root connection error detail: %s", exc)
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def setup_database(cfg: "Settings") -> None:
    """Create the database and files table if they do not exist.

    Safe to call on every run — all DDL statements use IF NOT EXISTS.
    """
    # Step 1: ensure the database itself exists (connect without DB selected)
    root_conn = _get_root_connection(cfg)
    try:
        cursor = root_conn.cursor()
        cursor.execute(_CREATE_DB_SQL.format(db_name=cfg.DB_NAME))
        cursor.close()
    except MySQLError as exc:
        print(f"[db] ERROR creating database '{cfg.DB_NAME}': {exc}")
        raise SystemExit(1)
    finally:
        root_conn.close()

    # Step 2: create the files table inside the database
    conn = get_connection(cfg)
    try:
        cursor = conn.cursor()
        cursor.execute(_CREATE_TABLE_SQL)
        conn.commit()

        cursor.close()
        logger.info("Database ready.")
        print("Database ready.")
    except MySQLError as exc:
        print(f"[db] ERROR creating files table: {exc}")
        raise SystemExit(1)
    finally:
        conn.close()


def upsert_file_records(file_list: list[dict], app_id: str, cfg: "Settings") -> None:
    """Insert or update one row per file in the files table.

    Each dict in file_list is expected to have the keys returned by
    repo_walker.walk_repo():
      - file_path   (str) absolute path
      - relative_path (str)
      - sha256      (str)
      - extension   (str)

    Uses INSERT … ON DUPLICATE KEY UPDATE so re-runs refresh the hash
    without creating duplicate rows (unique key: app_id + file_path).
    Commits every 100 rows.
    """
    if not file_list:
        logger.info("No files to upsert.")
        return

    conn = get_connection(cfg)
    try:
        cursor = conn.cursor()
        total_upserted = 0

        for i, f in enumerate(file_list):
            row = (
                str(uuid.uuid4()),          # id
                app_id,                     # app_id
                f["file_path"],             # file_path
                f["relative_path"],         # relative_path
                f["sha256"],                # sha256
                f.get("extension", ""),     # extension
            )
            try:
                cursor.execute(_UPSERT_SQL, row)
                total_upserted += 1
            except MySQLError as exc:
                logger.error("Failed to upsert file '%s': %s", f["file_path"], exc)
                # Continue processing remaining files rather than aborting.

            # Commit in batches of _COMMIT_BATCH_SIZE
            if (i + 1) % _COMMIT_BATCH_SIZE == 0:
                conn.commit()
                logger.info("Committed batch — %d/%d rows so far.", i + 1, len(file_list))

        # Final commit for the last (possibly partial) batch
        conn.commit()
        cursor.close()
        logger.info("Upserted %d file records into files table.", total_upserted)
        print(f"[db] Upserted {total_upserted} file records.")
    except MySQLError as exc:
        print(f"[db] ERROR during upsert: {exc}")
        raise SystemExit(1)
    finally:
        conn.close()



def get_file_hashes(app_id: str, cfg: "Settings") -> dict[str, str]:
    """Return {file_path: sha256} for all rows matching app_id."""
    conn = get_connection(cfg)
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT file_path, sha256 FROM files WHERE app_id = %s", (app_id,)
        )
        result = {row[0]: row[1] for row in cursor.fetchall()}
        cursor.close()
        logger.debug("Loaded %d file hashes from DB for app_id=%s.", len(result), app_id)
        return result
    except MySQLError as exc:
        logger.error("Failed to load file hashes: %s", exc)
        raise SystemExit(1)
    finally:
        conn.close()


def delete_file_records(
    file_paths: list[str], app_id: str, cfg: "Settings"
) -> None:
    """Delete rows from the files table for the given file_paths."""
    if not file_paths:
        return
    conn = get_connection(cfg)
    try:
        cursor = conn.cursor()
        deleted = 0
        for i, fp in enumerate(file_paths):
            try:
                cursor.execute(
                    "DELETE FROM files WHERE app_id = %s AND file_path = %s",
                    (app_id, fp),
                )
                deleted += cursor.rowcount
            except MySQLError as exc:
                logger.error("Failed to delete file record '%s': %s", fp, exc)

            if (i + 1) % _COMMIT_BATCH_SIZE == 0:
                conn.commit()

        conn.commit()
        cursor.close()
        logger.info("Deleted %d file records from files table.", deleted)
    except MySQLError as exc:
        logger.error("Failed to delete file records: %s", exc)
        raise SystemExit(1)
    finally:
        conn.close()


def mark_files_indexed(
    file_paths: list[str], app_id: str, cfg: "Settings"
) -> None:
    """Flip cache_status to 'indexed' for every successfully embedded file."""
    if not file_paths:
        return
    conn = get_connection(cfg)
    try:
        cursor = conn.cursor()
        rows = [(app_id, fp) for fp in file_paths]
        cursor.executemany(
            "UPDATE files SET cache_status = 'indexed' WHERE app_id = %s AND file_path = %s",
            rows,
        )
        conn.commit()
        cursor.close()
        logger.info("Marked %d files as indexed.", len(rows))
    except MySQLError as exc:
        logger.error("Failed to mark files as indexed: %s", exc)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# __main__ — quick schema check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import os

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # Resolve .env relative to this file's directory so the script works
    # regardless of the working directory it is invoked from.
    _here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(_here)

    try:
        from config import load_settings
    except ModuleNotFoundError:
        sys.path.insert(0, _here)
        from config import load_settings  # type: ignore[no-redef]

    cfg = load_settings()

    setup_database(cfg)
    print("Schema ready.")

    conn = get_connection(cfg)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM files")
        (row_count,) = cursor.fetchone()
        cursor.close()
        print(f"files table row count: {row_count}")
    except MySQLError as exc:
        print(f"[db] ERROR querying row count: {exc}")
        raise SystemExit(1)
    finally:
        conn.close()
