"""
services/storage.py — Object-storage abstraction for original reference videos
and portable frame artifacts.

Original video binaries are stored outside MongoDB and outside the Python package
using either ``LocalObjectStorage`` or ``S3ObjectStorage``.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import config
from services.interfaces import ObjectStorage

logger = logging.getLogger(__name__)


def _validate_relative_key(key: str) -> str:
    clean_key = key.strip().lstrip("/\\").replace("\\", "/")
    if not clean_key or ".." in Path(clean_key).parts:
        raise ValueError(f"Unsafe object storage key: {key!r}")
    return clean_key


class LocalObjectStorage:
    """Local filesystem-backed ObjectStorage implementation."""

    backend_name: str = "local"
    bucket_name: str = ""

    def __init__(self, root_dir: Path | None = None) -> None:
        self._root_dir = root_dir

    @property
    def root_dir(self) -> Path:
        return (self._root_dir or config.OBJECT_STORAGE_DIR).resolve()

    def _resolve_key(self, key: str) -> Path:
        clean_key = _validate_relative_key(key)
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

    def put_bytes(self, key: str, data: bytes, content_type: str = "") -> str:
        """Persist raw bytes atomically under *key* and return the storage key."""
        dest = self._resolve_key(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_dest = dest.with_name(f".{dest.name}.part")
        try:
            tmp_dest.write_bytes(data)
            tmp_dest.replace(dest)
        except Exception:
            tmp_dest.unlink(missing_ok=True)
            raise
        return key

    def get_bytes(self, key: str) -> bytes:
        """Read raw bytes for *key* from local object storage."""
        target = self._resolve_key(key)
        if not target.is_file():
            raise FileNotFoundError(f"Object not found in storage: {key}")
        return target.read_bytes()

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


class S3ObjectStorage:
    """AWS S3 / S3-compatible ObjectStorage implementation (lazy boto3 import)."""

    backend_name: str = "s3"

    def __init__(
        self,
        bucket_name: str | None = None,
        region_name: str | None = None,
        prefix: str | None = None,
        endpoint_url: str | None = None,
        s3_client: Any | None = None,
        temp_dir: Path | None = None,
    ) -> None:
        self.bucket_name = (bucket_name if bucket_name is not None else config.S3_BUCKET).strip()
        if not self.bucket_name:
            raise ValueError("S3_BUCKET must be configured when STORAGE_BACKEND='s3'.")
        self.region_name = region_name if region_name is not None else config.S3_REGION
        self.prefix = (prefix if prefix is not None else config.S3_PREFIX).strip().strip("/")
        self.endpoint_url = (
            endpoint_url if endpoint_url is not None else config.S3_ENDPOINT_URL
        ).strip()
        self._client = s3_client
        self._temp_dir = temp_dir

    @property
    def client(self) -> Any:
        if self._client is None:
            try:
                import boto3  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "boto3 is required when STORAGE_BACKEND='s3'. Install boto3 first."
                ) from exc
            kwargs: dict[str, Any] = {"region_name": self.region_name}
            if self.endpoint_url:
                kwargs["endpoint_url"] = self.endpoint_url
            self._client = boto3.client("s3", **kwargs)
        return self._client

    def _s3_key(self, key: str) -> str:
        clean_key = _validate_relative_key(key)
        return f"{self.prefix}/{clean_key}" if self.prefix else clean_key

    def put_file(self, key: str, src_path: Path, content_type: str = "") -> str:
        s3_key = self._s3_key(key)
        extra: dict[str, Any] = {"ServerSideEncryption": "AES256"}
        if content_type:
            extra["ContentType"] = content_type
        self.client.upload_file(str(src_path), self.bucket_name, s3_key, ExtraArgs=extra)
        logger.info("Uploaded video object to s3://%s/%s", self.bucket_name, s3_key)
        return key

    def put_bytes(self, key: str, data: bytes, content_type: str = "") -> str:
        s3_key = self._s3_key(key)
        kwargs: dict[str, Any] = {
            "Bucket": self.bucket_name,
            "Key": s3_key,
            "Body": data,
            "ServerSideEncryption": "AES256",
        }
        if content_type:
            kwargs["ContentType"] = content_type
        self.client.put_object(**kwargs)
        return key

    @staticmethod
    def _is_not_found_error(exc: Exception) -> bool:
        if isinstance(exc, FileNotFoundError):
            return True
        code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
        return str(code) in {"404", "NoSuchKey", "NotFound"}

    def get_bytes(self, key: str) -> bytes:
        s3_key = self._s3_key(key)
        try:
            resp = self.client.get_object(Bucket=self.bucket_name, Key=s3_key)
        except Exception as exc:  # noqa: BLE001
            if self._is_not_found_error(exc):
                raise FileNotFoundError(f"Object not found in S3: {key!r}") from exc
            raise
        body = resp["Body"]
        try:
            return body.read()
        finally:
            if hasattr(body, "close"):
                body.close()

    @contextmanager
    def open_local_path(self, key: str) -> Iterator[Path]:
        """Download S3 object to a scoped temp file and remove it on exit."""
        s3_key = self._s3_key(key)
        scratch_dir = self._temp_dir or config.QUERY_UPLOAD_DIR
        scratch_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(key).suffix or ".mp4"
        fd, raw_path = tempfile.mkstemp(prefix="s3obj_", suffix=suffix, dir=str(scratch_dir))
        tmp_path = Path(raw_path)
        try:
            import os

            os.close(fd)
            self.client.download_file(self.bucket_name, s3_key, str(tmp_path))
            yield tmp_path
        finally:
            tmp_path.unlink(missing_ok=True)

    def exists(self, key: str) -> bool:
        s3_key = self._s3_key(key)
        try:
            self.client.head_object(Bucket=self.bucket_name, Key=s3_key)
            return True
        except Exception as exc:  # noqa: BLE001
            if self._is_not_found_error(exc):
                return False
            raise

    def delete(self, key: str) -> bool:
        s3_key = self._s3_key(key)
        self.client.delete_object(Bucket=self.bucket_name, Key=s3_key)
        return True


def build_object_storage() -> ObjectStorage:
    """Instantiate the configured ObjectStorage backend ('local' or 's3')."""
    backend = (config.STORAGE_BACKEND or "local").strip().lower()
    if backend == "s3":
        return S3ObjectStorage()
    if backend == "local":
        return LocalObjectStorage()
    raise ValueError(f"Unsupported STORAGE_BACKEND: {backend!r}")
