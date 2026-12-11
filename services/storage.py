"""
services/storage.py — Object-storage abstraction for original reference videos.

Original video binaries are stored outside MongoDB and outside the Python package.
"""

from __future__ import annotations

import logging
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import config

logger = logging.getLogger(__name__)


class LocalObjectStorage:
    """Local filesystem-backed ObjectStorage implementation."""

    backend_name: str = "local"

    def __init__(self, root_dir: Path | None = None) -> None:
        self._root_dir = root_dir

    @property
    def root_dir(self) -> Path:
        return (self._root_dir or config.OBJECT_STORAGE_DIR).resolve()

    def _resolve_key(self, key: str) -> Path:
        clean_key = key.strip().lstrip("/\\")
        if not clean_key:
            raise ValueError("Object storage key cannot be empty.")
        root = self.root_dir
        target = (root / clean_key).resolve()
        if not target.is_relative_to(root) or target == root:
            raise ValueError(f"Unsafe object storage key: {key!r}")
        return target

    def put_file(self, key: str, src_path: Path, content_type: str = "") -> str:
        """Persist *src_path* atomically under *key* and return the storage key."""
        dest = self._resolve_key(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_dest = dest.with_name(f".{dest.name}.part")
        try:
            shutil.copyfile(src_path, tmp_dest)
            tmp_dest.replace(dest)
        except Exception:
            tmp_dest.unlink(missing_ok=True)
            raise
        logger.info("Stored video object '%s' (%d bytes)", key, dest.stat().st_size)
        return key

    @contextmanager
    def open_local_path(self, key: str) -> Iterator[Path]:
        """Yield a readable local Path to the object identified by *key*."""
        target = self._resolve_key(key)
        if not target.is_file():
            raise FileNotFoundError(f"Object not found in storage: {key}")
        yield target

    def exists(self, key: str) -> bool:
        try:
            return self._resolve_key(key).is_file()
        except ValueError:
            return False

    def delete(self, key: str) -> bool:
        try:
            target = self._resolve_key(key)
        except ValueError:
            return False
        if not target.exists():
            return False
        target.unlink(missing_ok=True)
        return True
