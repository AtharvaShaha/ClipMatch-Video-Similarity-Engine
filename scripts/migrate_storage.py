"""
scripts/migrate_storage.py — Safe, idempotent storage migration & rollback tool.

Migrates legacy ClipMatch installations (local DB videos + processed_frames +
MongoDB `frames` docs containing machine-specific `frame_path`) to portable
`frame_key` references, `videos` ownership/storage metadata, and ObjectStorage
(local or AWS S3).

Safety defaults:
  - Runs in --dry-run mode by default; pass --execute to write changes.
  - Never modifies or deletes original files in --videos-dir or --frames-dir.
  - Keeps --drop-legacy-paths separate so rollback remains effortless until verified.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import pymongo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from database import get_sync_database
from services.ingestion import build_video_metadata, compute_file_sha256
from services.interfaces import ObjectStorage
from services.storage import build_object_storage
from services.store import MongoFeatureStore, resolve_video_paths_in_dir

logger = logging.getLogger("clipmatch.migrate_storage")


@dataclass
class MigrationSummary:
    mode: str
    execute: bool
    storage_backend: str
    storage_bucket: str
    videos_scanned: int = 0
    videos_uploaded: int = 0
    videos_backfilled: int = 0
    videos_skipped_existing: int = 0
    videos_missing_source: int = 0
    videos_rolled_back: int = 0
    frames_scanned: int = 0
    frames_deduplicated: int = 0
    frames_key_backfilled: int = 0
    frames_data_populated: int = 0
    frames_uploaded_to_storage: int = 0
    frames_legacy_path_dropped: int = 0
    frames_legacy_path_restored: int = 0
    objects_deleted_on_rollback: int = 0


def _split_any_path(raw_path: str) -> list[str]:
    return [part for part in raw_path.replace("\\", "/").split("/") if part]


def derive_frame_key(doc: dict[str, Any]) -> str | None:
    """Build portable frame_key ('frames/<video_id>/<fps>fps/<filename>') from a frame doc."""
    existing = doc.get("frame_key")
    if existing:
        return str(existing).replace("\\", "/").lstrip("/")

    video_id = doc.get("video_id")
    fps = doc.get("fps")
    raw_path = str(doc.get("frame_path") or "")
    if not raw_path or not video_id or fps is None:
        return None

    parts = _split_any_path(raw_path)
    lower_parts = [part.lower() for part in parts]
    if "processed_frames" in lower_parts:
        idx = lower_parts.index("processed_frames")
        tail = parts[idx + 1 :]
        if tail:
            return "frames/" + "/".join(tail)

    filename = parts[-1] if parts else ""
    if not filename:
        return None
    return f"frames/{video_id}/{fps}fps/{filename}"


def resolve_local_frame_png(
    doc: dict[str, Any],
    frames_dir: Path,
    frame_key: str | None = None,
) -> Path | None:
    """Locate the local PNG corresponding to a frame doc without relying on CWD/drive."""
    if frame_key:
        norm = frame_key.replace("\\", "/").lstrip("/")
        rel = norm[len("frames/") :] if norm.startswith("frames/") else norm
        if rel:
            candidate = frames_dir.joinpath(*rel.split("/"))
            if candidate.is_file():
                return candidate

    raw_path = str(doc.get("frame_path") or "")
    if raw_path:
        direct = Path(raw_path)
        if direct.is_file():
            return direct
        parts = _split_any_path(raw_path)
        lower_parts = [p.lower() for p in parts]
        if "processed_frames" in lower_parts:
            idx = lower_parts.index("processed_frames")
            tail = parts[idx + 1 :]
            if tail:
                candidate = frames_dir.joinpath(*tail)
                if candidate.is_file():
                    return candidate
        if len(parts) >= 3:
            candidate = frames_dir.joinpath(*parts[-3:])
            if candidate.is_file():
                return candidate
    return None


def _doc_filter(doc: dict[str, Any]) -> dict[str, Any]:
    if "_id" in doc:
        return {"_id": doc["_id"]}
    return {
        "video_id": doc.get("video_id"),
        "fps": doc.get("fps"),
        "timestamp_sec": doc.get("timestamp_sec"),
    }


def _deduplicate_frames(frames_col: Any, execute: bool) -> int:
    """Remove duplicate (video_id, fps, timestamp_sec) frame docs keeping the richest copy."""
    seen: dict[tuple[Any, Any, Any], dict[str, Any]] = {}
    duplicates: list[dict[str, Any]] = []

    def _richness(d: dict[str, Any]) -> tuple[int, int, int]:
        return (
            1 if d.get("frame_data") else 0,
            1 if d.get("frame_key") else 0,
            1 if d.get("frame_path") else 0,
        )

    for doc in frames_col.find({}):
        key = (doc.get("video_id"), doc.get("fps"), doc.get("timestamp_sec"))
        if key not in seen:
            seen[key] = doc
            continue
        prev = seen[key]
        if _richness(doc) > _richness(prev):
            duplicates.append(prev)
            seen[key] = doc
        else:
            duplicates.append(doc)

    if execute:
        for dup in duplicates:
            if hasattr(frames_col, "delete_one"):
                frames_col.delete_one(_doc_filter(dup))
            else:
                frames_col.delete_many(_doc_filter(dup))
    return len(duplicates)


def migrate_storage(
    db: Any | None = None,
    object_storage: ObjectStorage | None = None,
    videos_dir: Path | None = None,
    frames_dir: Path | None = None,
    owner: str = "system",
    visibility: str = "public",
    execute: bool = False,
    dedup: bool = False,
    upload_frames_to_storage: bool = False,
    populate_frame_data: bool = False,
    drop_legacy_paths: bool = False,
) -> MigrationSummary:
    """Run forward storage migration (dry-run unless execute=True)."""
    database = db if db is not None else get_sync_database()
    storage = object_storage if object_storage is not None else build_object_storage()
    ref_videos_dir = videos_dir or config.DB_VIDEOS_DIR
    ref_frames_dir = frames_dir or config.PROCESSED_FRAMES_DIR
    storage_bucket = getattr(storage, "bucket_name", "")

    summary = MigrationSummary(
        mode="migrate",
        execute=execute,
        storage_backend=storage.backend_name,
        storage_bucket=storage_bucket,
    )

    frames_col = database["frames"]
    videos_col = database["videos"]

    if dedup:
        summary.frames_deduplicated = _deduplicate_frames(frames_col, execute=execute)

    # ── 1. Backfill videos metadata & upload originals to ObjectStorage ──────
    frame_video_ids = set(frames_col.distinct("video_id"))
    disk_paths = (
        resolve_video_paths_in_dir(sorted(frame_video_ids, key=config.video_sort_key), ref_videos_dir)
        if frame_video_ids
        else {}
    )
    if ref_videos_dir.exists():
        for entry in sorted(ref_videos_dir.iterdir(), key=config.video_sort_key):
            if entry.is_file() and entry.suffix.lower() in config.ALLOWED_VIDEO_EXTENSIONS:
                disk_paths.setdefault(entry.stem, entry)

    all_video_ids = sorted(frame_video_ids | set(disk_paths.keys()), key=config.video_sort_key)
    for vid in all_video_ids:
        summary.videos_scanned += 1
        existing_video = videos_col.find_one({"video_id": vid}, {"_id": 0})
        if existing_video and existing_video.get("storage_key") and existing_video.get("checksum"):
            summary.videos_skipped_existing += 1
            continue

        local_video = disk_paths.get(vid)
        if local_video is None or not local_video.is_file():
            summary.videos_missing_source += 1
            logger.warning("No local reference file found for video_id='%s'; skipping upload.", vid)
            continue

        storage_key = f"references/{owner}/{vid}{local_video.suffix.lower()}"
        needs_upload = not storage.exists(storage_key)
        if needs_upload:
            summary.videos_uploaded += 1
            if execute:
                storage.put_file(storage_key, local_video)

        coarse_count = int(frames_col.count_documents({"video_id": vid, "fps": config.COARSE_FPS}))
        sha256 = compute_file_sha256(local_video)
        meta = build_video_metadata(
            local_video,
            video_id=vid,
            sha256=sha256,
            frame_count=coarse_count,
            owner=owner,
            visibility=visibility,
            storage_backend=storage.backend_name,
            storage_bucket=storage_bucket,
            storage_key=storage_key,
            status="ready" if coarse_count > 0 else "queued",
        )
        now = datetime.now(timezone.utc)
        meta["migrated_from_legacy"] = True
        meta["created_at"] = (existing_video or {}).get("created_at", now)
        meta["updated_at"] = now
        summary.videos_backfilled += 1
        if execute:
            videos_col.update_one({"video_id": vid}, {"$set": meta}, upsert=True)

    # ── 2. Backfill portable frame_key (+ optional frame_data / S3 PNGs) ──────
    for doc in frames_col.find({}):
        summary.frames_scanned += 1
        set_fields: dict[str, Any] = {}
        unset_fields: dict[str, Any] = {}

        frame_key = derive_frame_key(doc)
        if frame_key and doc.get("frame_key") != frame_key:
            set_fields["frame_key"] = frame_key
            summary.frames_key_backfilled += 1

        local_png = resolve_local_frame_png(doc, ref_frames_dir, frame_key=frame_key)
        raw_png_bytes: bytes | None = None
        if local_png is not None and (populate_frame_data or upload_frames_to_storage):
            raw_png_bytes = local_png.read_bytes()

        has_frame_data = bool(doc.get("frame_data"))
        if populate_frame_data and not has_frame_data and raw_png_bytes is not None:
            set_fields["frame_data"] = raw_png_bytes
            has_frame_data = True
            summary.frames_data_populated += 1

        has_stored_frame = bool(frame_key and storage.exists(frame_key))
        if (
            upload_frames_to_storage
            and frame_key
            and raw_png_bytes is not None
            and not has_stored_frame
        ):
            summary.frames_uploaded_to_storage += 1
            has_stored_frame = True
            if execute:
                storage.put_bytes(frame_key, raw_png_bytes, content_type="image/png")

        if (
            drop_legacy_paths
            and "frame_path" in doc
            and frame_key
            and (has_frame_data or has_stored_frame or local_png is not None)
        ):
            unset_fields["frame_path"] = ""
            summary.frames_legacy_path_dropped += 1

        if execute and (set_fields or unset_fields):
            update_op: dict[str, Any] = {}
            if set_fields:
                update_op["$set"] = set_fields
            if unset_fields:
                update_op["$unset"] = unset_fields
            frames_col.update_one(_doc_filter(doc), update_op)

    if execute:
        MongoFeatureStore(
            db=database,
            db_videos_dir=ref_videos_dir,
            processed_frames_dir=ref_frames_dir,
            object_storage=storage,
        ).ensure_indexes()

    return summary


def rollback_storage(
    db: Any | None = None,
    object_storage: ObjectStorage | None = None,
    frames_dir: Path | None = None,
    execute: bool = False,
    delete_migrated_objects: bool = False,
) -> MigrationSummary:
    """Restore legacy frame_path fields from frame_key and remove migrated metadata rows."""
    database = db if db is not None else get_sync_database()
    storage = object_storage if object_storage is not None else build_object_storage()
    ref_frames_dir = frames_dir or config.PROCESSED_FRAMES_DIR

    summary = MigrationSummary(
        mode="rollback",
        execute=execute,
        storage_backend=storage.backend_name,
        storage_bucket=getattr(storage, "bucket_name", ""),
    )

    frames_col = database["frames"]
    videos_col = database["videos"]

    for doc in frames_col.find({}):
        summary.frames_scanned += 1
        frame_key = doc.get("frame_key")
        if not frame_key:
            continue

        local_png = resolve_local_frame_png(doc, ref_frames_dir, frame_key=str(frame_key))
        set_fields: dict[str, Any] = {}
        if local_png is not None and not doc.get("frame_path"):
            set_fields["frame_path"] = str(local_png.resolve())
            summary.frames_legacy_path_restored += 1

        if execute and set_fields:
            frames_col.update_one(_doc_filter(doc), {"$set": set_fields})

    migrated_videos = list(videos_col.find({"migrated_from_legacy": True}))
    for vdoc in migrated_videos:
        summary.videos_scanned += 1
        storage_key = vdoc.get("storage_key")
        if delete_migrated_objects and storage_key and storage.exists(storage_key):
            summary.objects_deleted_on_rollback += 1
            if execute:
                storage.delete(storage_key)

    summary.videos_rolled_back = len(migrated_videos)
    if execute and migrated_videos:
        videos_col.delete_many({"migrated_from_legacy": True})

    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Migrate ClipMatch legacy local storage to ObjectStorage and portable frame keys."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Preview planned changes without writing (default).",
    )
    mode_group.add_argument(
        "--execute",
        action="store_true",
        help="Apply migration or rollback changes.",
    )
    parser.add_argument(
        "--rollback",
        action="store_true",
        help="Roll back migration metadata and restore legacy frame_path values.",
    )
    parser.add_argument(
        "--videos-dir",
        type=Path,
        default=config.DB_VIDEOS_DIR,
        help=f"Directory of reference videos (default: {config.DB_VIDEOS_DIR}).",
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=config.PROCESSED_FRAMES_DIR,
        help=f"Directory of extracted frame PNGs (default: {config.PROCESSED_FRAMES_DIR}).",
    )
    parser.add_argument(
        "--owner",
        default="system",
        help="Owner assigned to backfilled legacy videos (default: system).",
    )
    parser.add_argument(
        "--visibility",
        choices=("public", "private"),
        default="public",
        help="Visibility assigned to backfilled legacy videos (default: public).",
    )
    parser.add_argument(
        "--dedup",
        action="store_true",
        help="Remove duplicate (video_id, fps, timestamp_sec) frame docs before indexing.",
    )
    parser.add_argument(
        "--upload-frames-to-storage",
        action="store_true",
        help="Upload extracted frame PNGs to configured ObjectStorage under frame_key.",
    )
    parser.add_argument(
        "--populate-frame-data",
        action="store_true",
        help="Populate MongoDB frame_data PNG bytes when missing and local PNG exists.",
    )
    parser.add_argument(
        "--drop-legacy-paths",
        action="store_true",
        help="Unset legacy machine-specific frame_path after frame_key & frame backup exist.",
    )
    parser.add_argument(
        "--delete-migrated-objects",
        action="store_true",
        help="During --rollback --execute, delete uploaded copies created for migrated_from_legacy videos.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)
    execute = bool(args.execute)

    if args.rollback:
        summary = rollback_storage(
            frames_dir=args.frames_dir,
            execute=execute,
            delete_migrated_objects=bool(args.delete_migrated_objects),
        )
    else:
        summary = migrate_storage(
            videos_dir=args.videos_dir,
            frames_dir=args.frames_dir,
            owner=args.owner,
            visibility=args.visibility,
            execute=execute,
            dedup=bool(args.dedup),
            upload_frames_to_storage=bool(args.upload_frames_to_storage),
            populate_frame_data=bool(args.populate_frame_data),
            drop_legacy_paths=bool(args.drop_legacy_paths),
        )

    print(json.dumps(asdict(summary), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
