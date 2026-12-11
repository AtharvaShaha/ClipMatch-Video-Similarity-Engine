"""
services/store.py — Feature persistence and local-video lookup adapters.

Implements ``FeatureStore`` without FastAPI dependencies:
  - ``MongoFeatureStore``: MongoDB 'frames'/'videos' + local PNG fallback/cleanup.
  - ``LocalFeatureStore``: Disk/live-extraction store requiring no MongoDB.
"""

from __future__ import annotations

import logging
import shutil
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
import pymongo
from pymongo import ReplaceOne
from pymongo.errors import OperationFailure

import config
from database import get_sync_database
from services.auth import Principal, can_view_video
from services.frame_extractor import (
    extract_frames_at_fps,
    load_frame_from_bytes,
    load_frame_from_disk,
)
from services.interfaces import ObjectStorage
from services.storage import build_object_storage

logger = logging.getLogger(__name__)


def _resolve_legacy_frame_path(
    raw_path: str,
    processed_frames_dir: Path | None = None,
) -> Path:
    """Resolve an exact frame_path or remap a stale Windows/Unix processed_frames tail."""
    direct = Path(raw_path)
    if direct.exists():
        return direct

    base_dir = processed_frames_dir or config.PROCESSED_FRAMES_DIR
    parts = [part for part in raw_path.replace("\\", "/").split("/") if part]
    lower_parts = [part.lower() for part in parts]
    if "processed_frames" in lower_parts:
        idx = lower_parts.index("processed_frames")
        tail = parts[idx + 1 :]
        if tail:
            candidate = base_dir.joinpath(*tail)
            if candidate.exists():
                return candidate
    if len(parts) >= 3:
        candidate = base_dir.joinpath(*parts[-3:])
        if candidate.exists():
            return candidate
    return direct


def _resolve_frame_key_path(
    frame_key: str,
    processed_frames_dir: Path | None = None,
) -> Path | None:
    """Return local processed_frames path for a portable frame_key when present on disk."""
    normalized = frame_key.replace("\\", "/").lstrip("/")
    rel = normalized[len("frames/") :] if normalized.startswith("frames/") else normalized
    if not rel:
        return None
    candidate = (processed_frames_dir or config.PROCESSED_FRAMES_DIR).joinpath(*rel.split("/"))
    return candidate if candidate.exists() else None


def decode_coarse_docs(
    docs: list[dict[str, Any]],
    object_storage: ObjectStorage | None = None,
    processed_frames_dir: Path | None = None,
) -> list[tuple[np.ndarray, float]]:
    """Decode and sort (frame, timestamp_sec) pairs from MongoDB frame docs."""
    frames: list[tuple[np.ndarray, float]] = []
    for doc in docs:
        try:
            frame: np.ndarray | None = None
            if doc.get("frame_data"):
                frame = load_frame_from_bytes(bytes(doc["frame_data"]))
            elif doc.get("frame_key"):
                local_key_path = _resolve_frame_key_path(
                    str(doc["frame_key"]),
                    processed_frames_dir=processed_frames_dir,
                )
                if local_key_path is not None:
                    frame = load_frame_from_disk(local_key_path)
                elif object_storage is not None and object_storage.exists(str(doc["frame_key"])):
                    frame = load_frame_from_bytes(object_storage.get_bytes(str(doc["frame_key"])))
                elif doc.get("frame_path"):
                    frame = load_frame_from_disk(
                        _resolve_legacy_frame_path(
                            str(doc["frame_path"]),
                            processed_frames_dir=processed_frames_dir,
                        )
                    )
                else:
                    raise FileNotFoundError(f"Missing frame_key '{doc['frame_key']}'")
            elif doc.get("frame_path"):
                frame = load_frame_from_disk(
                    _resolve_legacy_frame_path(
                        str(doc["frame_path"]),
                        processed_frames_dir=processed_frames_dir,
                    )
                )
            else:
                continue

            if frame is not None:
                frames.append((frame, float(doc["timestamp_sec"])))
        except (FileNotFoundError, IOError, OSError, ValueError) as exc:
            logger.warning("Skipping frame for '%s': %s", doc.get("video_id"), exc)

    frames.sort(key=lambda item: item[1])
    return frames


def cleanup_processed_frames(
    video_id: str,
    processed_frames_dir: Path | None = None,
) -> None:
    """Remove cached processed PNGs for *video_id* within PROCESSED_FRAMES_DIR."""
    frames_root = (processed_frames_dir or config.PROCESSED_FRAMES_DIR).resolve()
    target_dir = (frames_root / video_id).resolve()
    if (
        target_dir.is_relative_to(frames_root)
        and target_dir != frames_root
        and target_dir.exists()
    ):
        shutil.rmtree(target_dir, ignore_errors=True)


def resolve_video_paths_in_dir(
    video_ids: list[str],
    db_videos_dir: Path,
    allowed_extensions: tuple[str, ...] | None = None,
) -> dict[str, Path]:
    """Map each *video_id* to its local source file in *db_videos_dir*."""
    extensions = allowed_extensions or config.ALLOWED_VIDEO_EXTENSIONS
    mapping: dict[str, Path] = {}
    for vid in video_ids:
        for ext in extensions:
            candidate = db_videos_dir / f"{vid}{ext}"
            if candidate.exists():
                mapping[vid] = candidate
                break
        else:
            logger.warning(
                "No video file found for video_id='%s' in '%s'",
                vid,
                db_videos_dir,
            )
    return mapping


class MongoFeatureStore:
    """MongoDB-backed FeatureStore that streams coarse frames per video_id."""

    def __init__(
        self,
        db: Any | None = None,
        db_videos_dir: Path | None = None,
        processed_frames_dir: Path | None = None,
        coarse_fps: int | None = None,
        object_storage: ObjectStorage | None = None,
    ) -> None:
        self._db = db
        self._db_videos_dir = db_videos_dir
        self._processed_frames_dir = processed_frames_dir
        self._coarse_fps = coarse_fps
        self._object_storage = object_storage

    @property
    def object_storage(self) -> ObjectStorage:
        if self._object_storage is None:
            self._object_storage = build_object_storage()
        return self._object_storage

    def _get_col(self, name: str) -> Any | None:
        if isinstance(self.db, dict):
            return self.db.get(name)
        return self.db[name]

    @property
    def db(self) -> Any:
        return self._db if self._db is not None else get_sync_database()

    @property
    def db_videos_dir(self) -> Path:
        return self._db_videos_dir or config.DB_VIDEOS_DIR

    @property
    def processed_frames_dir(self) -> Path:
        return self._processed_frames_dir or config.PROCESSED_FRAMES_DIR

    @property
    def coarse_fps(self) -> int:
        return config.COARSE_FPS if self._coarse_fps is None else self._coarse_fps

    @staticmethod
    def _existing_indexes_by_key(col: Any) -> dict[tuple[tuple[str, Any], ...], tuple[str, dict[str, Any]]]:
        """Return {key_spec_tuple: (index_name, index_info)} for real PyMongo collections."""
        if not hasattr(col, "index_information"):
            return {}
        try:
            info = col.index_information()
        except Exception:
            return {}
        if not isinstance(info, dict):
            return {}
        by_key: dict[tuple[tuple[str, Any], ...], tuple[str, dict[str, Any]]] = {}
        for name, spec in info.items():
            key_list = spec.get("key") if isinstance(spec, dict) else None
            if isinstance(key_list, list):
                by_key[tuple(tuple(item) for item in key_list)] = (str(name), spec)
        return by_key

    def ensure_indexes(self) -> None:
        frames_col = self.db["frames"]
        existing_frames = self._existing_indexes_by_key(frames_col)

        vid_fps_key = (("video_id", pymongo.ASCENDING), ("fps", pymongo.ASCENDING))
        if vid_fps_key not in existing_frames:
            frames_col.create_index(list(vid_fps_key))

        fps_key = (("fps", pymongo.ASCENDING),)
        if fps_key not in existing_frames:
            frames_col.create_index(list(fps_key))

        ts_key = (
            ("video_id", pymongo.ASCENDING),
            ("fps", pymongo.ASCENDING),
            ("timestamp_sec", pymongo.ASCENDING),
        )
        existing_ts = existing_frames.get(ts_key)
        if existing_ts is not None:
            existing_ts_name, existing_ts_spec = existing_ts
            if not existing_ts_spec.get("unique", False):
                logger.info(
                    "Keeping existing non-unique frames index '%s' on (video_id, fps, timestamp_sec).",
                    existing_ts_name,
                )
        else:
            try:
                frames_col.create_index(
                    list(ts_key),
                    name="video_fps_timestamp_idx",
                    unique=True,
                )
            except OperationFailure as exc:
                logger.warning(
                    "Could not enforce unique (video_id, fps, timestamp_sec) index on 'frames' (%s); "
                    "keeping existing index.",
                    exc,
                )
                frames_col.create_index(list(ts_key), name="video_fps_timestamp_idx")

        videos_col = self._get_col("videos")
        if videos_col is not None:
            videos_col.create_index([("video_id", pymongo.ASCENDING)], unique=True)
            try:
                videos_col.create_index(
                    [("owner", pymongo.ASCENDING), ("checksum", pymongo.ASCENDING)],
                    unique=True,
                    partialFilterExpression={"checksum": {"$type": "string"}},
                )
            except OperationFailure as exc:
                logger.warning("Could not create (owner, checksum) index on 'videos': %s", exc)
            videos_col.create_index([("owner", pymongo.ASCENDING), ("status", pymongo.ASCENDING)])
            videos_col.create_index([("visibility", pymongo.ASCENDING), ("status", pymongo.ASCENDING)])

        jobs_col = self._get_col("ingestion_jobs")
        if jobs_col is not None:
            jobs_col.create_index([("job_id", pymongo.ASCENDING)], unique=True)
            jobs_col.create_index([("idempotency_key", pymongo.ASCENDING)], unique=True)
            jobs_col.create_index([("video_id", pymongo.ASCENDING)])
            jobs_col.create_index([("status", pymongo.ASCENDING), ("created_at", pymongo.ASCENDING)])

    def list_coarse_video_ids(self) -> list[str]:
        video_ids = self.db["frames"].distinct("video_id", {"fps": self.coarse_fps})
        return sorted(video_ids, key=config.video_sort_key)

    def load_coarse_frames(self, video_id: str) -> list[tuple[np.ndarray, float]]:
        cursor = self.db["frames"].find(
            {"video_id": video_id, "fps": self.coarse_fps},
            {
                "_id": 0,
                "video_id": 1,
                "frame_data": 1,
                "frame_key": 1,
                "frame_path": 1,
                "timestamp_sec": 1,
                "fps": 1,
            },
        ).sort("timestamp_sec", pymongo.ASCENDING)
        return decode_coarse_docs(
            list(cursor),
            object_storage=self.object_storage,
            processed_frames_dir=self.processed_frames_dir,
        )

    def save_frame_docs(self, docs: list[dict]) -> None:
        if docs:
            self.db["frames"].insert_many(docs, ordered=False)

    def upsert_frame_docs(self, docs: list[dict]) -> None:
        """Idempotently upsert frame documents so retries never create duplicates."""
        if not docs:
            return
        frames_col = self.db["frames"]
        if hasattr(frames_col, "bulk_write"):
            ops = [
                ReplaceOne(
                    {
                        "video_id": doc["video_id"],
                        "fps": doc["fps"],
                        "timestamp_sec": doc["timestamp_sec"],
                    },
                    doc,
                    upsert=True,
                )
                for doc in docs
            ]
            frames_col.bulk_write(ops, ordered=False)
        else:
            frames_col.insert_many(docs, ordered=False)

    def delete_trailing_frames(
        self, video_id: str, fps: int, max_timestamp_sec: float
    ) -> None:
        frames_col = self.db["frames"]
        if hasattr(frames_col, "delete_many"):
            frames_col.delete_many(
                {
                    "video_id": video_id,
                    "fps": fps,
                    "timestamp_sec": {"$gt": max_timestamp_sec},
                }
            )

    def has_video_frames(self, video_id: str) -> bool:
        return self.db["frames"].count_documents({"video_id": video_id}) > 0

    def find_duplicate_by_sha256(
        self,
        sha256: str,
        exclude_video_id: str | None = None,
        owner: str | None = None,
    ) -> dict | None:
        query: dict[str, Any] = {"$or": [{"checksum": sha256}, {"sha256": sha256}]}
        if exclude_video_id is not None:
            query["video_id"] = {"$ne": exclude_video_id}
        if owner is not None:
            query["owner"] = owner
        return self.db["videos"].find_one(query)

    def get_video_record(self, video_id: str) -> dict | None:
        videos_col = self._get_col("videos")
        if videos_col is None or not hasattr(videos_col, "find_one"):
            return None
        return videos_col.find_one({"video_id": video_id}, {"_id": 0})

    def get_owner_usage(self, owner: str) -> tuple[int, int]:
        """Return (active_video_count, total_bytes) owned by *owner*."""
        videos_col = self.db["videos"]
        if hasattr(videos_col, "aggregate"):
            rows = list(
                videos_col.aggregate(
                    [
                        {"$match": {"owner": owner, "status": {"$ne": "deleted"}}},
                        {
                            "$group": {
                                "_id": None,
                                "count": {"$sum": 1},
                                "total_bytes": {"$sum": "$file_size_bytes"},
                            }
                        },
                    ]
                )
            )
            if not rows:
                return 0, 0
            return int(rows[0].get("count", 0)), int(rows[0].get("total_bytes", 0))
        return 0, 0

    def upsert_video_metadata(self, metadata: dict) -> None:
        now = datetime.now(timezone.utc)
        payload = {
            **metadata,
            "updated_at": metadata.get("updated_at") or now,
        }
        self.db["videos"].update_one(
            {"video_id": metadata["video_id"]},
            {
                "$set": payload,
                "$setOnInsert": {"created_at": metadata.get("created_at") or now},
            },
            upsert=True,
        )

    def list_visible_coarse_video_ids(self, principal: Principal) -> list[str]:
        """Return coarse-indexed video_ids visible to *principal*."""
        all_ids = self.list_coarse_video_ids()
        if principal.is_admin:
            return all_ids
        records_by_id: dict[str, dict] = {}
        videos_col = self.db["videos"]
        if hasattr(videos_col, "find"):
            for doc in videos_col.find({"video_id": {"$in": all_ids}}, {"_id": 0}):
                records_by_id[doc["video_id"]] = doc
        return [
            vid
            for vid in all_ids
            if can_view_video(principal, records_by_id.get(vid))
            and (records_by_id.get(vid, {}).get("status", "ready") == "ready")
        ]

    def list_video_summaries(self) -> list[dict]:
        pipeline = [
            {"$match": {"fps": self.coarse_fps}},
            {
                "$group": {
                    "_id": "$video_id",
                    "frame_count": {"$sum": 1},
                    "max_ts": {"$max": "$timestamp_sec"},
                }
            },
        ]
        rows = list(self.db["frames"].aggregate(pipeline))
        return sorted(rows, key=lambda row: config.video_sort_key(str(row["_id"])))

    def delete_video(self, video_id: str) -> dict[str, int]:
        video_doc = self.get_video_record(video_id)
        frame_keys: list[str] = []
        frames_col = self.db["frames"]
        if hasattr(frames_col, "find"):
            for doc in frames_col.find(
                {"video_id": video_id},
                {"_id": 0, "frame_key": 1},
            ):
                fkey = doc.get("frame_key")
                if fkey:
                    frame_keys.append(str(fkey))

        frames_res = frames_col.delete_many({"video_id": video_id})
        videos_res = self.db["videos"].delete_many({"video_id": video_id})
        jobs_deleted = 0
        jobs_col = self._get_col("ingestion_jobs")
        if jobs_col is not None and hasattr(jobs_col, "delete_many"):
            jobs_res = jobs_col.delete_many({"video_id": video_id})
            jobs_deleted = int(getattr(jobs_res, "deleted_count", 0))

        storage_deleted = False
        storage_key = (video_doc or {}).get("storage_key")
        if storage_key:
            storage_deleted = self.object_storage.delete(storage_key)

        for fkey in frame_keys:
            try:
                self.object_storage.delete(fkey)
            except Exception as exc:
                logger.warning("Failed deleting stored frame '%s': %s", fkey, exc)

        cleanup_processed_frames(video_id, processed_frames_dir=self.processed_frames_dir)
        return {
            "deleted_frames": int(frames_res.deleted_count),
            "deleted_videos": int(videos_res.deleted_count),
            "deleted_jobs": jobs_deleted,
            "deleted_object": int(storage_deleted),
        }

    @contextmanager
    def open_video_for_fine_match(self, video_id: str) -> Iterator[Path]:
        """Yield a local video path for Pass 2 fine matching, keeping temp downloads alive."""
        doc = self.get_video_record(video_id)
        storage_key = (doc or {}).get("storage_key")
        if storage_key and self.object_storage.exists(storage_key):
            with self.object_storage.open_local_path(storage_key) as local_path:
                yield local_path
            return
        local_paths = resolve_video_paths_in_dir([video_id], self.db_videos_dir)
        if video_id in local_paths:
            yield local_paths[video_id]
            return
        raise FileNotFoundError(
            f"No stored or local reference video found for video_id={video_id!r}"
        )

    def resolve_video_paths(
        self, video_ids: list[str] | None = None
    ) -> dict[str, Path]:
        target_ids = video_ids if video_ids is not None else self.list_coarse_video_ids()
        mapping: dict[str, Path] = {}
        fallback_ids: list[str] = []
        for vid in target_ids:
            doc = self.get_video_record(vid)
            storage_key = (doc or {}).get("storage_key")
            if storage_key and self.object_storage.exists(storage_key):
                with self.object_storage.open_local_path(storage_key) as local_path:
                    mapping[vid] = local_path
            else:
                fallback_ids.append(vid)
        if fallback_ids:
            mapping.update(resolve_video_paths_in_dir(fallback_ids, self.db_videos_dir))
        return mapping


class LocalFeatureStore:
    """Disk/live-extraction FeatureStore for standalone CLI and offline execution."""

    def __init__(
        self,
        db_videos_dir: Path | None = None,
        video_paths: dict[str, str | Path] | None = None,
        processed_frames_dir: Path | None = None,
        coarse_fps: int | None = None,
        use_stored_frames: bool | None = None,
    ) -> None:
        self._db_videos_dir = db_videos_dir
        self._video_paths = (
            {vid: Path(path) for vid, path in video_paths.items()}
            if video_paths is not None
            else None
        )
        self._processed_frames_dir = processed_frames_dir
        self._coarse_fps = coarse_fps
        # Avoid mixing global processed_frames cache with an isolated custom db_videos_dir
        if use_stored_frames is not None:
            self._use_stored_frames = use_stored_frames
        else:
            self._use_stored_frames = (
                processed_frames_dir is not None
                or (db_videos_dir is None and video_paths is None)
            )

    @property
    def db_videos_dir(self) -> Path:
        return self._db_videos_dir or config.DB_VIDEOS_DIR

    @property
    def processed_frames_dir(self) -> Path:
        return self._processed_frames_dir or config.PROCESSED_FRAMES_DIR

    @property
    def coarse_fps(self) -> int:
        return config.COARSE_FPS if self._coarse_fps is None else self._coarse_fps

    def _discovered_paths(self) -> dict[str, Path]:
        if self._video_paths is not None:
            return dict(self._video_paths)
        mapping: dict[str, Path] = {}
        if not self.db_videos_dir.exists():
            return mapping
        for f in sorted(self.db_videos_dir.iterdir(), key=config.video_sort_key):
            if f.is_file() and f.suffix.lower() in config.ALLOWED_VIDEO_EXTENSIONS:
                mapping[f.stem] = f
        return mapping

    def _load_stored_from_dir(
        self, video_id: str, video_path: Path
    ) -> list[tuple[np.ndarray, float]]:
        frame_dir = self.processed_frames_dir / video_id / f"{self.coarse_fps}fps"
        frame_paths = sorted(
            frame_dir.glob("frame_*.png"),
            key=lambda p: int(p.stem.split("_")[-1]),
        )
        if not frame_paths:
            raise FileNotFoundError(f"No stored {self.coarse_fps} FPS frames for '{video_id}'")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise IOError(f"Cannot open video file: {video_path}")
        try:
            source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        finally:
            cap.release()

        return [
            (load_frame_from_disk(p), int(p.stem.split("_")[-1]) / source_fps)
            for p in frame_paths
        ]

    def ensure_indexes(self) -> None:
        return None

    def list_coarse_video_ids(self) -> list[str]:
        return sorted(self._discovered_paths().keys(), key=config.video_sort_key)

    def load_coarse_frames(self, video_id: str) -> list[tuple[np.ndarray, float]]:
        video_path = self._discovered_paths().get(video_id)
        if video_path is None:
            return []
        if self._use_stored_frames:
            try:
                return self._load_stored_from_dir(video_id, video_path)
            except (FileNotFoundError, IOError):
                pass
        try:
            return extract_frames_at_fps(video_path, self.coarse_fps)
        except IOError as exc:
            logger.warning("Cannot open '%s': %s", video_path, exc)
            return []

    def save_frame_docs(self, docs: list[dict]) -> None:
        raise NotImplementedError("LocalFeatureStore is read-only for MongoDB frame docs.")

    def has_video_frames(self, video_id: str) -> bool:
        return video_id in self._discovered_paths()

    def find_duplicate_by_sha256(
        self,
        sha256: str,
        exclude_video_id: str | None = None,
    ) -> dict | None:
        return None

    def upsert_video_metadata(self, metadata: dict) -> None:
        return None

    def list_video_summaries(self) -> list[dict]:
        return [{"_id": vid, "frame_count": 0, "max_ts": 0.0} for vid in self.list_coarse_video_ids()]

    def delete_video(self, video_id: str) -> dict[str, int]:
        cleanup_processed_frames(video_id)
        return {"deleted_frames": 0, "deleted_videos": 0}

    def resolve_video_paths(
        self, video_ids: list[str] | None = None
    ) -> dict[str, Path]:
        paths = self._discovered_paths()
        if video_ids is None:
            return paths
        return {vid: paths[vid] for vid in video_ids if vid in paths}
