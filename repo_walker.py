from __future__ import annotations

import hashlib
import logging
import os
from collections import defaultdict

log = logging.getLogger(__name__)

_SKIP_DIRS = {
    "node_modules", "dist", "build", ".next", ".git", "__pycache__", "coverage"
}
_INCLUDE_EXTS = {".js", ".jsx", ".ts", ".tsx", ".sql"}
_EXCLUDE_SUFFIXES = (".min.js", ".map")
_EXCLUDE_NAMES = {"package-lock.json", "yarn.lock"}


def _should_include(abs_path: str, filename: str, parent_dir: str, repo_path: str) -> bool:
    if filename in _EXCLUDE_NAMES:
        return False
    if any(filename.endswith(s) for s in _EXCLUDE_SUFFIXES):
        return False
    if filename.endswith(".pyc"):
        return False

    if filename == ".env.example":
        return True
    if filename == "package.json":
        return os.path.normpath(parent_dir) == os.path.normpath(repo_path)

    _, ext = os.path.splitext(filename)
    return ext in _INCLUDE_EXTS


def walk_repo(repo_path: str) -> list[dict]:
    repo_path = os.path.abspath(repo_path)
    results: list[dict] = []
    ext_counts: defaultdict[str, int] = defaultdict(int)

    for dirpath, dirnames, filenames in os.walk(repo_path):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]

        for filename in filenames:
            abs_path = os.path.join(dirpath, filename)

            if not _should_include(abs_path, filename, dirpath, repo_path):
                continue

            try:
                raw = open(abs_path, "rb").read()
            except OSError as exc:
                log.warning("cannot read %s: %s", abs_path, exc)
                continue

            try:
                content = raw.decode("utf-8")
            except UnicodeDecodeError:
                log.warning("skipping %s: not valid UTF-8", abs_path)
                continue

            sha256 = hashlib.sha256(raw).hexdigest()
            _, ext = os.path.splitext(filename)
            ext_key = ext if ext else filename  # e.g. ".env.example" has no ext

            results.append({
                "file_path": abs_path,
                "relative_path": os.path.relpath(abs_path, repo_path),
                "content": content,
                "sha256": sha256,
                "extension": ext,
            })
            ext_counts[ext_key] += 1

    log.info("walk complete — %d files found", len(results))
    for ext, count in sorted(ext_counts.items()):
        log.info("  %s: %d", ext if ext else "(no ext)", count)

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Walk a repo and list included files.")
    parser.add_argument("--repo", required=True, help="Path to the repository root")
    args = parser.parse_args()

    files = walk_repo(args.repo)

    print(f"\nFirst {min(5, len(files))} results:")
    for f in files[:5]:
        print(f"  {f['relative_path']}  sha256={f['sha256'][:12]}...")
