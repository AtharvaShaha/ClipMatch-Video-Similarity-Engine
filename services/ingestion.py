"""
services/ingestion.py — Reference video ingestion service (no FastAPI dependencies).

Implements ``ReferenceIngestor`` over a ``FeatureStore`` while keeping original
reference video files on local disk (never inside MongoDB or Python packages).
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

import config
from services.interfaces import (
    DirectoryIngestResult,
    FeatureStore,
    IngestResult,
    ObjectStorage,
)
from services.store import MongoFeatureStore

logger = logging.getLogger(__name__)


class MediaValidationError(ValueError):
    """Raised when an uploaded file fails container, frame, or duration checks."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class QuotaExceededError(ValueError):
    """Raised when an owner exceeds reference count or storage quota."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.status_code = 429


_CONTAINER_SIGNATURES: dict[str, tuple[str, ...]] = {
    "video/mp4": (".mp4", ".mov"),
    "video/quicktime": (".mov", ".mp4"),
    "video/x-msvideo": (".avi",),
    "video/x-matroska": (".mkv", ".webm"),
    "video/webm": (".webm", ".mkv"),
    "video/x-flv": (".flv",),
}


def detect_media_container(file_path: Path, expected_suffix: str = "") -> str | None:
    """Inspect magic bytes to identify the actual video container format."""
    with file_path.open("rb") as fh:
        header = fh.read(32)
    if len(header) < 12:
        return None

    suffix = expected_suffix.lower()
    if header[4:8] == b"ftyp":
        return "video/quicktime" if suffix == ".mov" else "video/mp4"
    if header[:4] == b"RIFF" and header[8:12] == b"AVI ":
        return "video/x-msvideo"
    if header[:4] == b"\x1a\x45\xdf\xa3":
        return "video/webm" if suffix == ".webm" else "video/x-matroska"
    if header[:3] == b"FLV":
        return "video/x-flv"
    return None


def validate_media_container(
    file_path: Path,
    expected_suffix: str,
    max_duration_sec: float = 0.0,
) -> dict[str, Any]:
    """
    Validate actual container signature, decodable video stream, resolution, and duration.
    """
    detected_type = detect_media_container(file_path, expected_suffix=expected_suffix)
    if detected_type is None:
        raise MediaValidationError(
            "Uploaded file signature does not match a supported video container.",
            status_code=415,
        )

    allowed_exts = _CONTAINER_SIGNATURES.get(detected_type, ())
    if expected_suffix.lower() not in allowed_exts:
        raise MediaValidationError(
            f"File extension '{expected_suffix}' does not match detected media '{detected_type}'.",
            status_code=415,
        )

    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        raise MediaValidationError("Invalid or unreadable video file.", status_code=400)

    try:
        width = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0.0)
        height = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0)
        source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        ret, _ = cap.read()
        if not ret or width <= 0 or height <= 0:
            raise MediaValidationError(
                "Uploaded file does not contain decodable video frames.",
                status_code=400,
            )

        duration_sec = (
            frame_count / source_fps if source_fps > 0 and frame_count > 0 else 0.0
        )
        if duration_sec <= 0.0:
            raise MediaValidationError(
                "Unable to determine a positive video duration.",
                status_code=400,
            )
        if max_duration_sec > 0 and duration_sec > max_duration_sec:
            raise MediaValidationError(
                f"Video exceeds maximum allowed duration of {max_duration_sec:.0f}s.",
                status_code=413,
            )
        return {
            "media_type": detected_type,
            "width": int(width),
            "height": int(height),
            "source_fps": round(source_fps, 2),
            "frame_count": int(frame_count),
            "duration_sec": round(duration_sec, 2),
        }
    finally:
        cap.release()


def check_owner_quota(
    store: MongoFeatureStore,
    owner: str,
    new_file_bytes: int,
) -> None:
    """Enforce per-owner reference count and total storage-byte limits."""
    count, total_bytes = store.get_owner_usage(owner)
    if config.MAX_USER_REFERENCE_COUNT > 0 and count >= config.MAX_USER_REFERENCE_COUNT:
        raise QuotaExceededError(
            f"Reference quota exceeded: max {config.MAX_USER_REFERENCE_COUNT} videos per user."
        )
    if (
        config.MAX_USER_REFERENCE_BYTES > 0
        and (total_bytes + new_file_bytes) > config.MAX_USER_REFERENCE_BYTES
    ):
        raise QuotaExceededError(
            f"Storage quota exceeded: limit is {config.MAX_USER_REFERENCE_BYTES} bytes per user."
        )


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute a streaming SHA-256 digest for duplicate-content detection."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def preprocess_uint8_frame(frame: np.ndarray) -> np.ndarray:
    """BGR -> grayscale -> resize to FRAME_SIZE x FRAME_SIZE -> uint8 [0, 255]."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(
        gray, (config.FRAME_SIZE, config.FRAME_SIZE), interpolation=cv2.INTER_AREA
    )


def save_frame_png(frame: np.ndarray, dest: Path) -> bool:
    """Save a preprocessed uint8 grayscale frame as PNG."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(dest), frame)
    if not ok:
        logger.error("Failed to write frame to '%s'", dest)
    return ok


def build_video_metadata(
    video_path: Path,
    video_id: str,
    sha256: str,
    frame_count: int,
    owner: str = "system",
    visibility: str = "public",
    storage_backend: str = "local",
    storage_bucket: str = "",
    storage_key: str = "",
    media_type: str = "",
    status: str = "ready",
) -> dict:
    """Build lightweight metadata doc for the 'videos' collection (no video bytes)."""
    cap = cv2.VideoCapture(str(video_path))
    source_fps = 0.0
    total_frames = 0
    if cap.isOpened():
        try:
            source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        finally:
            cap.release()
    duration_sec = (
        total_frames / source_fps if source_fps > 0 and total_frames > 0 else 0.0
    )
    now = datetime.now(timezone.utc)
    return {
        "video_id": video_id,
        "owner": owner,
        "visibility": visibility,
        "checksum": sha256,
        "sha256": sha256,
        "storage_backend": storage_backend,
        "storage_bucket": storage_bucket,
        "storage_key": storage_key,
        "filename": video_path.name,
        "media_type": media_type or (detect_media_container(video_path, video_path.suffix) or "video/mp4"),
        "file_size_bytes": video_path.stat().st_size,
        "duration_sec": round(duration_sec, 2),
        "source_fps": round(source_fps, 2),
        "frame_count": frame_count,
        "status": status,
        "error_message": None,
        "retry_count": 0,
        "updated_at": now,
    }


def extract_and_store_video_frames(
    video_path: Path,
    video_id: str,
    target_fps: int,
    save_docs_fn: Callable[[list[dict]], None],
    processed_frames_dir: Path | None = None,
    object_storage: ObjectStorage | None = None,
    store_frame_data: bool | None = None,
) -> int:
    """
    Extract frames from *video_path* at *target_fps*, save PNGs, and persist
    portable frame docs (frame_key + optional frame_data) via *save_docs_fn*.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.error("Cannot open video: %s", video_path)
        return 0

    source_fps: float = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_interval: int = max(1, round(source_fps / target_fps))
    include_frame_data = (
        config.STORE_FRAME_DATA_IN_DB if store_frame_data is None else store_frame_data
    )

    frames_root = processed_frames_dir or config.PROCESSED_FRAMES_DIR
    frame_dir = frames_root / video_id / f"{target_fps}fps"
    frame_dir.mkdir(parents=True, exist_ok=True)

    docs: list[dict] = []
    frame_index = 0
    saved_count = 0

    logger.info(
        "  Extracting @ %d FPS (source %.1f FPS, interval=%d) from '%s'",
        target_fps,
        source_fps,
        frame_interval,
        video_path.name,
    )

    try:
        while True:
            ret, raw = cap.read()
            if not ret:
                break

            if frame_index % frame_interval == 0:
                timestamp_sec = frame_index / source_fps
                processed = preprocess_uint8_frame(raw)

                success, buffer = cv2.imencode(".png", processed)
                if not success:
                    logger.error(
                        "Failed to encode frame at %.2fs to PNG", timestamp_sec
                    )
                    frame_index += 1
                    continue
                frame_bytes = buffer.tobytes()

                frame_filename = f"frame_{frame_index:08d}.png"
                frame_dest = frame_dir / frame_filename
                save_frame_png(processed, frame_dest)
                frame_key = f"frames/{video_id}/{target_fps}fps/{frame_filename}"

                doc: dict[str, Any] = {
                    "video_id": video_id,
                    "frame_key": frame_key,
                    "timestamp_sec": round(timestamp_sec, 4),
                    "fps": target_fps,
                }
                if include_frame_data:
                    doc["frame_data"] = frame_bytes
                elif object_storage is not None:
                    object_storage.put_bytes(
                        frame_key,
                        frame_bytes,
                        content_type="image/png",
                    )

                docs.append(doc)
                saved_count += 1

                if len(docs) >= 200:
                    save_docs_fn(docs)
                    docs.clear()

            frame_index += 1
    finally:
        cap.release()

    if docs:
        save_docs_fn(docs)
        docs.clear()

    logger.info(
        "  Inserted %d frame docs (frame_data=%s) @ %d FPS for video_id='%s'",
        saved_count,
        include_frame_data,
        target_fps,
        video_id,
    )
    return saved_count


class DiskMongoReferenceIngestor:
    """ReferenceIngestor coordinating OpenCV extraction and FeatureStore persistence."""

    def __init__(
        self,
        feature_store: FeatureStore | None = None,
        frame_extractor_fn: Callable[[Path, str, int], int] | None = None,
        metadata_builder: Callable[[Path, str, str, int], dict] | None = None,
    ) -> None:
        self.feature_store: FeatureStore = feature_store or MongoFeatureStore()
        self._frame_extractor_fn = frame_extractor_fn
        self._metadata_builder = metadata_builder or build_video_metadata

    def _extract_rate(self, video_path: Path, video_id: str, fps: int) -> int:
        if self._frame_extractor_fn is not None:
            return self._frame_extractor_fn(video_path, video_id, fps)
        processed_dir = getattr(self.feature_store, "processed_frames_dir", None)
        save_fn = getattr(
            self.feature_store,
            "upsert_frame_docs",
            self.feature_store.save_frame_docs,
        )
        max_ts = -1.0
        count = extract_and_store_video_frames(
            video_path,
            video_id,
            fps,
            save_fn,
            processed_frames_dir=processed_dir,
            object_storage=getattr(self.feature_store, "object_storage", None),
        )
        if count > 0 and hasattr(self.feature_store, "delete_trailing_frames"):
            # Clean trailing stale frames only when re-ingesting with shorter clip
            cap = cv2.VideoCapture(str(video_path))
            if cap.isOpened():
                try:
                    sfps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
                    fcnt = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
                    if sfps > 0 and fcnt > 0:
                        max_ts = round(fcnt / sfps, 4) + 0.001
                finally:
                    cap.release()
            if max_ts > 0:
                self.feature_store.delete_trailing_frames(video_id, fps, max_ts)
        return count

    def ingest_video(
        self,
        video_path: Path,
        video_id: str | None = None,
        force: bool = False,
        file_hash: str | None = None,
    ) -> IngestResult:
        resolved_id = video_id or video_path.stem
        self.feature_store.ensure_indexes()

        if not force:
            if self.feature_store.has_video_frames(resolved_id):
                return IngestResult(
                    video_id=resolved_id,
                    filename=video_path.name,
                    skipped=True,
                    reason="already_indexed",
                )
        else:
            deleted = self.feature_store.delete_video(resolved_id)
            if deleted.get("deleted_frames", 0):
                logger.info(
                    "  Removed %d stale docs and cached frames for video_id='%s'.",
                    deleted["deleted_frames"],
                    resolved_id,
                )

        sha256 = file_hash or compute_file_sha256(video_path)
        duplicate = self.feature_store.find_duplicate_by_sha256(
            sha256, exclude_video_id=resolved_id
        )
        if duplicate:
            dup_id = duplicate.get("video_id", "unknown")
            logger.warning(
                "Skipping '%s' (video_id='%s'): duplicate content matches '%s'.",
                video_path.name,
                resolved_id,
                dup_id,
            )
            return IngestResult(
                video_id=resolved_id,
                filename=video_path.name,
                skipped=True,
                reason=f"duplicate_of:{dup_id}",
            )

        logger.info("Ingesting '%s' (video_id='%s') …", video_path.name, resolved_id)
        rates = (
            (config.COARSE_FPS, config.FINE_FPS)
            if config.STORE_FINE_FRAMES
            else (config.COARSE_FPS,)
        )
        coarse_count = 0
        for fps in rates:
            count = self._extract_rate(video_path, resolved_id, fps)
            if fps == config.COARSE_FPS:
                coarse_count = count

        if coarse_count > 0:
            metadata = self._metadata_builder(video_path, resolved_id, sha256, coarse_count)
            self.feature_store.upsert_video_metadata(metadata)

        return IngestResult(
            video_id=resolved_id,
            filename=video_path.name,
            frames_indexed=coarse_count,
        )

    def ingest_directory(
        self,
        videos_dir: Path,
        force: bool = False,
    ) -> DirectoryIngestResult:
        config.ensure_directories()
        self.feature_store.ensure_indexes()

        summary = DirectoryIngestResult()
        if not videos_dir.exists():
            return summary

        video_files = [
            p
            for p in sorted(videos_dir.iterdir(), key=config.video_sort_key)
            if p.is_file() and p.suffix.lower() in config.ALLOWED_VIDEO_EXTENSIONS
        ]
        if not video_files:
            logger.warning("No video files found in '%s'. Nothing to ingest.", videos_dir)
            return summary

        logger.info("Found %d video(s) in '%s'.", len(video_files), videos_dir)
        for video_path in video_files:
            try:
                res = self.ingest_video(video_path, force=force)
                if res.skipped:
                    summary.skipped.append(res.video_id)
                elif res.frames_indexed > 0:
                    summary.indexed.append(res.video_id)
                else:
                    summary.failed.append(res.video_id)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Failed indexing '%s': %s", video_path.name, exc)
                summary.failed.append(video_path.stem)

        return summary
