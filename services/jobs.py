"""
services/jobs.py — Background ingestion job queue and idempotent worker.
"""

from __future__ import annotations

import logging
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
from services.ingestion import DiskMongoReferenceIngestor
from services.interfaces import ObjectStorage
from services.storage import build_object_storage
from services.store import MongoFeatureStore

logger = logging.getLogger(__name__)


class JobConflictError(Exception):
    """Raised when a video_id or job state conflicts with an action."""

    def __init__(self, message: str, status_code: int = 409) -> None:
        super().__init__(message)
        self.status_code = status_code


class BackgroundIngestionWorker:
    """Thread-backed background job runner for idempotent reference indexing."""

    def __init__(
        self,
        store: MongoFeatureStore | None = None,
        object_storage: ObjectStorage | None = None,
        max_workers: int = 1,
    ) -> None:
        self._object_storage = object_storage
        self._store = store
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="clipmatch-ingest",
        )
        self._lock = threading.Lock()
        self._futures: dict[str, Future] = {}

    @property
    def object_storage(self) -> ObjectStorage:
        if self._object_storage is None:
            self._object_storage = build_object_storage()
        return self._object_storage

    @property
    def store(self) -> MongoFeatureStore:
        if self._store is None:
            self._store = MongoFeatureStore(object_storage=self.object_storage)
        return self._store

    def enqueue_upload(
        self,
        temp_path: Path,
        video_id: str,
        suffix: str,
        owner: str,
        visibility: str,
        checksum: str,
        media_info: dict[str, Any],
        file_size_bytes: int,
        original_filename: str,
    ) -> tuple[dict[str, Any], dict[str, Any], bool]:
        """
        Persist original video in ObjectStorage and enqueue an idempotent job.

        Returns (video_doc, job_doc, created_new).
        """
        self.store.ensure_indexes()
        db = self.store.db
        idempotency_key = f"{owner}:{checksum}"

        existing_job = db["ingestion_jobs"].find_one(
            {"idempotency_key": idempotency_key},
            {"_id": 0},
        )
        if existing_job:
            existing_video = self.store.get_video_record(existing_job["video_id"])
            if existing_video and existing_video.get("status") != "deleted":
                return existing_video, existing_job, False

        existing_video_by_id = self.store.get_video_record(video_id)
        if existing_video_by_id is not None or self.store.has_video_frames(video_id):
            raise JobConflictError(f"Reference video '{video_id}' already exists.")

        storage_key = f"references/{owner}/{video_id}{suffix}"
        self.object_storage.put_file(
            storage_key,
            temp_path,
            content_type=str(media_info.get("media_type") or ""),
        )

        now = datetime.now(timezone.utc)
        storage_bucket = getattr(self.object_storage, "bucket_name", "")
        video_doc: dict[str, Any] = {
            "video_id": video_id,
            "owner": owner,
            "visibility": visibility,
            "checksum": checksum,
            "sha256": checksum,
            "storage_backend": self.object_storage.backend_name,
            "storage_bucket": storage_bucket,
            "storage_key": storage_key,
            "filename": original_filename,
            "media_type": str(media_info.get("media_type") or "video/mp4"),
            "file_size_bytes": int(file_size_bytes),
            "duration_sec": float(media_info.get("duration_sec") or 0.0),
            "source_fps": float(media_info.get("source_fps") or 0.0),
            "frame_count": 0,
            "status": "queued",
            "error_message": None,
            "retry_count": 0,
            "created_at": now,
            "updated_at": now,
        }
        job_id = uuid.uuid4().hex
        job_doc: dict[str, Any] = {
            "job_id": job_id,
            "video_id": video_id,
            "owner": owner,
            "checksum": checksum,
            "storage_backend": self.object_storage.backend_name,
            "storage_bucket": storage_bucket,
            "storage_key": storage_key,
            "idempotency_key": idempotency_key,
            "status": "queued",
            "attempt": 0,
            "max_attempts": max(1, config.INGESTION_MAX_RETRIES),
            "last_error": None,
            "created_at": now,
            "started_at": None,
            "finished_at": None,
        }

        try:
            db["videos"].insert_one(dict(video_doc))
            db["ingestion_jobs"].insert_one(dict(job_doc))
        except Exception:
            self.object_storage.delete(storage_key)
            db["videos"].delete_many({"video_id": video_id})
            db["ingestion_jobs"].delete_many({"job_id": job_id})
            raise

        self._submit_future(job_id)
        return video_doc, job_doc, True

    def retry_video(self, video_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        """Re-queue a failed reference ingestion job idempotently."""
        video_doc = self.store.get_video_record(video_id)
        if video_doc is None:
            raise FileNotFoundError(f"Reference '{video_id}' not found.")
        if video_doc.get("status") != "failed":
            raise JobConflictError(
                f"Reference '{video_id}' cannot be retried while status is '{video_doc.get('status')}'."
            )

        storage_key = str(video_doc.get("storage_key") or "")
        if not storage_key or not self.object_storage.exists(storage_key):
            raise FileNotFoundError(f"Source video object missing for '{video_id}'.")

        db = self.store.db
        now = datetime.now(timezone.utc)
        db["videos"].update_one(
            {"video_id": video_id},
            {
                "$set": {
                    "status": "queued",
                    "error_message": None,
                    "updated_at": now,
                },
                "$inc": {"retry_count": 1},
            },
        )
        updated_video = self.store.get_video_record(video_id) or video_doc

        job_doc = db["ingestion_jobs"].find_one(
            {"video_id": video_id},
            {"_id": 0},
        )
        if job_doc is None:
            job_id = uuid.uuid4().hex
            job_doc = {
                "job_id": job_id,
                "video_id": video_id,
                "owner": updated_video.get("owner", "system"),
                "checksum": updated_video.get("checksum", ""),
                "storage_key": storage_key,
                "idempotency_key": f"{updated_video.get('owner', 'system')}:{updated_video.get('checksum', video_id)}",
                "status": "queued",
                "attempt": 0,
                "max_attempts": max(1, config.INGESTION_MAX_RETRIES),
                "last_error": None,
                "created_at": now,
                "started_at": None,
                "finished_at": None,
            }
            db["ingestion_jobs"].insert_one(dict(job_doc))
        else:
            job_id = job_doc["job_id"]
            db["ingestion_jobs"].update_one(
                {"job_id": job_id},
                {
                    "$set": {
                        "status": "queued",
                        "attempt": 0,
                        "last_error": None,
                        "finished_at": None,
                    }
                },
            )
            job_doc = db["ingestion_jobs"].find_one({"job_id": job_id}, {"_id": 0}) or job_doc

        self._submit_future(job_id)
        return updated_video, job_doc

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        return self.store.db["ingestion_jobs"].find_one({"job_id": job_id}, {"_id": 0})

    def get_latest_job_for_video(self, video_id: str) -> dict[str, Any] | None:
        return self.store.db["ingestion_jobs"].find_one(
            {"video_id": video_id},
            {"_id": 0},
        )

    def is_job_running(self, video_id: str) -> bool:
        return (
            self.store.db["ingestion_jobs"].count_documents(
                {"video_id": video_id, "status": "running"}
            )
            > 0
        )

    def _submit_future(self, job_id: str) -> Future:
        with self._lock:
            existing = self._futures.get(job_id)
            if existing is not None and not existing.done():
                return existing
            fut = self._executor.submit(self._run_job, job_id)
            self._futures[job_id] = fut
            return fut

    def wait_for_job(self, job_id: str, timeout: float | None = None) -> None:
        """Wait for an in-flight job future (useful in tests and graceful shutdown)."""
        with self._lock:
            fut = self._futures.get(job_id)
        if fut is not None:
            fut.result(timeout=timeout)

    def _run_job(self, job_id: str) -> None:
        db = self.store.db
        job_doc = db["ingestion_jobs"].find_one({"job_id": job_id}, {"_id": 0})
        if job_doc is None:
            return

        video_id = job_doc["video_id"]
        storage_key = job_doc["storage_key"]
        max_attempts = max(1, int(job_doc.get("max_attempts") or config.INGESTION_MAX_RETRIES))
        ingestor = DiskMongoReferenceIngestor(feature_store=self.store)

        attempt = int(job_doc.get("attempt") or 0)
        while attempt < max_attempts:
            attempt += 1
            now = datetime.now(timezone.utc)
            db["ingestion_jobs"].update_one(
                {"job_id": job_id},
                {
                    "$set": {
                        "status": "running",
                        "attempt": attempt,
                        "started_at": now,
                        "last_error": None,
                    }
                },
            )
            db["videos"].update_one(
                {"video_id": video_id},
                {"$set": {"status": "processing", "error_message": None, "updated_at": now}},
            )

            try:
                with self.object_storage.open_local_path(storage_key) as local_path:
                    frames_indexed = 0
                    rates = (
                        (config.COARSE_FPS, config.FINE_FPS)
                        if config.STORE_FINE_FRAMES
                        else (config.COARSE_FPS,)
                    )
                    for fps in rates:
                        count = ingestor._extract_rate(local_path, video_id, fps)
                        if fps == config.COARSE_FPS:
                            frames_indexed = count

                if frames_indexed <= 0:
                    raise RuntimeError("No frames could be extracted from reference video.")

                done_at = datetime.now(timezone.utc)
                db["videos"].update_one(
                    {"video_id": video_id},
                    {
                        "$set": {
                            "status": "ready",
                            "frame_count": frames_indexed,
                            "error_message": None,
                            "updated_at": done_at,
                        }
                    },
                )
                db["ingestion_jobs"].update_one(
                    {"job_id": job_id},
                    {
                        "$set": {
                            "status": "succeeded",
                            "finished_at": done_at,
                            "last_error": None,
                        }
                    },
                )
                logger.info(
                    "Ingestion job '%s' succeeded for '%s' (%d coarse frames).",
                    job_id,
                    video_id,
                    frames_indexed,
                )
                return

            except Exception as exc:  # noqa: BLE001
                err_msg = str(exc)
                logger.warning(
                    "Ingestion job '%s' attempt %d/%d failed for '%s': %s",
                    job_id,
                    attempt,
                    max_attempts,
                    video_id,
                    err_msg,
                )
                if attempt >= max_attempts or isinstance(exc, FileNotFoundError):
                    fail_at = datetime.now(timezone.utc)
                    db["videos"].update_one(
                        {"video_id": video_id},
                        {
                            "$set": {
                                "status": "failed",
                                "error_message": err_msg,
                                "updated_at": fail_at,
                            }
                        },
                    )
                    db["ingestion_jobs"].update_one(
                        {"job_id": job_id},
                        {
                            "$set": {
                                "status": "failed",
                                "finished_at": fail_at,
                                "last_error": err_msg,
                            }
                        },
                    )
                    return

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)
