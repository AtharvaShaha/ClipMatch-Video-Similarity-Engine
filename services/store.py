"""
services/store.py — Feature persistence and local-video lookup adapters.

Implements ``FeatureStore`` without FastAPI dependencies:
  - ``MongoFeatureStore``: MongoDB 'frames'/'videos' + local PNG fallback/cleanup.
  - ``LocalFeatureStore``: Disk/live-extraction store requiring no MongoDB.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymongo
from pymongo.errors import OperationFailure

import config
from database import get_sync_database
from services.frame_extractor import (
    extract_frames_at_fps,
    load_frame_from_bytes,
    load_frame_from_disk,
)

logger = logging.getLogger(__name__)


def decode_coarse_docs(docs: list[dict[str, Any]]) -> list[tuple[np.ndarray, float]]:
    """Decode and sort (frame, timestamp_sec) pairs from MongoDB frame docs."""
    frames: list[tuple[np.ndarray, float]] = []
    for doc in docs:
        try:
            if doc.get("frame_data"):
                frame = load_frame_from_bytes(doc["frame_data"])
            elif doc.get("frame_path"):
                frame = load_frame_from_disk(doc["frame_path"])
            else:
                continue
            frames.append((frame, float(doc["timestamp_sec"])))
        except (FileNotFoundError, IOError) as exc:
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
    ) -> None:
        self._db = db
        self._db_videos_dir = db_videos_dir
        self._processed_frames_dir = processed_frames_dir
        self._coarse_fps = coarse_fps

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

    def ensure_indexes(self) -> None:
        frames_col = self.db["frames"]
        frames_col.create_index([("video_id", pymongo.ASCENDING), ("fps", pymongo.ASCENDING)])
        frames_col.create_index([("fps", pymongo.ASCENDING)])
        try:
            frames_col.create_index(
                [
                    ("video_id", pymongo.ASCENDING),
                    ("fps", pymongo.ASCENDING),
                    ("timestamp_sec", pymongo.ASCENDING),
                ],
                unique=True,
            )
        except OperationFailure as exc:
            logger.warning(
                "Could not enforce unique (video_id, fps, timestamp_sec) index on 'frames' (%s); "
                "keeping existing index.",
                exc,
            )
            frames_col.create_index(
                [
                    ("video_id", pymongo.ASCENDING),
                    ("fps", pymongo.ASCENDING),
                    ("timestamp_sec", pymongo.ASCENDING),
                ]
            )

        videos_col = self.db["videos"]
        videos_col.create_index([("video_id", pymongo.ASCENDING)], unique=True)
        videos_col.create_index([("sha256", pymongo.ASCENDING)], unique=True)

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
                "frame_path": 1,
                "timestamp_sec": 1,
                "fps": 1,
            },
        ).sort("timestamp_sec", pymongo.ASCENDING)
        return decode_coarse_docs(list(cursor))

    def save_frame_docs(self, docs: list[dict]) -> None:
        if docs:
            self.db["frames"].insert_many(docs, ordered=False)

    def has_video_frames(self, video_id: str) -> bool:
        return self.db["frames"].count_documents({"video_id": video_id}) > 0

    def find_duplicate_by_sha256(
        self,
        sha256: str,
        exclude_video_id: str | None = None,
    ) -> dict | None:
        query: dict[str, Any] = {"sha256": sha256}
        if exclude_video_id is not None:
            query["video_id"] = {"$ne": exclude_video_id}
        return self.db["videos"].find_one(query)

    def upsert_video_metadata(self, metadata: dict) -> None:
        self.db["videos"].update_one(
            {"video_id": metadata["video_id"]},
            {"$set": metadata},
            upsert=True,
        )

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
        frames_res = self.db["frames"].delete_many({"video_id": video_id})
        videos_res = self.db["videos"].delete_many({"video_id": video_id})
        cleanup_processed_frames(video_id, processed_frames_dir=self.processed_frames_dir)
        return {
            "deleted_frames": int(frames_res.deleted_count),
            "deleted_videos": int(videos_res.deleted_count),
        }

    def resolve_video_paths(
        self, video_ids: list[str] | None = None
    ) -> dict[str, Path]:
        target_ids = video_ids if video_ids is not None else self.list_coarse_video_ids()
        return resolve_video_paths_in_dir(target_ids, self.db_videos_dir)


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
