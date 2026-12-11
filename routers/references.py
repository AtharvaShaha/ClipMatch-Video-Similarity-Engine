"""
routers/references.py — Reference library management endpoints.

Provides protected endpoints under /api/references to list indexed videos,
upload and index new reference videos (saving original videos to DB_VIDEOS_DIR,
never inside MongoDB), index existing files in DB_VIDEOS_DIR, and remove
entries from the MongoDB index.
"""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
from pathlib import Path

import cv2
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

import config
from database import get_database, get_sync_database
from routers.match import (
    _cleanup,
    _save_upload,
    _validate_upload_metadata,
    _validate_video_file,
    verify_api_key,
)
from services.ingestion import DiskMongoReferenceIngestor, compute_file_sha256
from services.store import (
    MongoFeatureStore,
    cleanup_processed_frames,
    resolve_video_paths_in_dir,
)

logger = logging.getLogger(__name__)
router = APIRouter(
    prefix="/api/references",
    tags=["References"],
    dependencies=[Depends(verify_api_key)],
)

_SAFE_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _sanitize_video_id(filename: str | None) -> str:
    """Derive a safe, path-traversal-free video_id from an uploaded filename."""
    stem = Path(filename or "").stem
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    if not cleaned or not _SAFE_VIDEO_ID_RE.fullmatch(cleaned):
        raise HTTPException(
            status_code=400,
            detail="Filename must contain alphanumeric characters, '-' or '_'.",
        )
    return cleaned


def _validate_video_id_param(video_id: str) -> str:
    """Validate a path parameter video_id against safe identifier rules."""
    if not _SAFE_VIDEO_ID_RE.fullmatch(video_id):
        raise HTTPException(status_code=400, detail="Invalid video_id format.")
    return video_id


def _format_duration(seconds: float) -> str:
    total_sec = max(0, int(round(seconds)))
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes}m"
    if minutes > 0:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def _find_video_file(video_id: str) -> Path | None:
    if not config.DB_VIDEOS_DIR.exists():
        return None
    return resolve_video_paths_in_dir([video_id], config.DB_VIDEOS_DIR).get(video_id)


def _probe_video_metadata(video_path: Path) -> tuple[str, float]:
    """Return ('WxH', duration_sec) via OpenCV without failing on unreadable files."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return "unknown", 0.0
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        duration = frame_count / fps if fps > 0 and frame_count > 0 else 0.0
        resolution = f"{width}x{height}" if width > 0 and height > 0 else "unknown"
        return resolution, duration
    finally:
        cap.release()


def _build_reference_inventory(grouped_docs: list[dict]) -> dict:
    """Build library cards and aggregate stats from MongoDB aggregation output."""
    videos: list[dict] = []
    total_frames = 0
    total_duration_sec = 0.0

    grouped_sorted = sorted(grouped_docs, key=lambda d: config.video_sort_key(d["_id"]))
    for row in grouped_sorted:
        video_id = str(row["_id"])
        frame_count = int(row.get("frame_count", 0))
        max_ts = float(row.get("max_ts") or 0.0)
        total_frames += frame_count

        video_file = _find_video_file(video_id)
        if video_file is not None:
            resolution, duration_sec = _probe_video_metadata(video_file)
            if duration_sec <= 0:
                duration_sec = max_ts
            filename = video_file.name
            status = "indexed"
        else:
            resolution = "unknown"
            duration_sec = max_ts
            filename = video_id
            status = "missing_file"

        total_duration_sec += duration_sec
        videos.append(
            {
                "id": video_id,
                "title": video_id,
                "filename": filename,
                "frame_count": frame_count,
                "duration_sec": round(duration_sec, 2),
                "duration_formatted": _format_duration(duration_sec),
                "resolution": resolution,
                "status": status,
            }
        )

    return {
        "success": True,
        "videos": videos,
        "stats": {
            "indexed_videos": len(videos),
            "total_frames": total_frames,
            "total_duration_sec": round(total_duration_sec, 2),
            "total_duration_formatted": _format_duration(total_duration_sec),
        },
    }


def _ingest_single_video_sync(
    video_path: Path,
    video_id: str,
    file_hash: str | None = None,
) -> int:
    """Delegate single-video ingestion to DiskMongoReferenceIngestor."""
    store = MongoFeatureStore(db=get_sync_database())
    ingestor = DiskMongoReferenceIngestor(feature_store=store)
    result = ingestor.ingest_video(video_path, video_id=video_id, file_hash=file_hash)
    return result.frames_indexed


def _index_directory_sync() -> dict:
    """Delegate directory ingestion to DiskMongoReferenceIngestor."""
    store = MongoFeatureStore(db=get_sync_database())
    ingestor = DiskMongoReferenceIngestor(feature_store=store)
    summary = ingestor.ingest_directory(config.DB_VIDEOS_DIR, force=False)
    return {
        "success": True,
        "indexed": summary.indexed,
        "skipped": summary.skipped,
        "failed": summary.failed,
    }


@router.get("", summary="List indexed reference videos")
async def list_references() -> JSONResponse:
    """Return indexed reference videos and aggregate statistics."""
    db = get_database()
    pipeline = [
        {"$match": {"fps": config.COARSE_FPS}},
        {
            "$group": {
                "_id": "$video_id",
                "frame_count": {"$sum": 1},
                "max_ts": {"$max": "$timestamp_sec"},
            }
        },
    ]
    grouped = await db["frames"].aggregate(pipeline).to_list(length=None)
    loop = asyncio.get_running_loop()
    payload = await loop.run_in_executor(None, _build_reference_inventory, grouped)
    return JSONResponse(status_code=200, content=payload)


@router.post("", summary="Upload and index a new reference video")
async def upload_reference(
    video: UploadFile = File(..., description="Reference video file to index"),
) -> JSONResponse:
    """
    Validate and store an uploaded reference video under DB_VIDEOS_DIR (never
    in MongoDB), extract coarse frames, and store frame metadata in MongoDB.
    """
    suffix = _validate_upload_metadata(video)
    video_id = _sanitize_video_id(video.filename)

    db = get_database()
    existing_docs = await db["frames"].count_documents({"video_id": video_id})
    if existing_docs > 0 or _find_video_file(video_id) is not None:
        raise HTTPException(
            status_code=409,
            detail=f"Reference video '{video_id}' already exists.",
        )

    config.DB_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    db_root = config.DB_VIDEOS_DIR.resolve()
    final_path = (db_root / f"{video_id}{suffix}").resolve()
    if not final_path.is_relative_to(db_root):
        raise HTTPException(status_code=400, detail="Invalid reference destination path.")

    temp_path: Path | None = None
    moved_to_final = False
    try:
        temp_path = await _save_upload(
            video,
            suffix,
            dest_dir=config.QUERY_UPLOAD_DIR,
            max_bytes=config.MAX_REFERENCE_UPLOAD_BYTES,
        )
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _validate_video_file, temp_path, 0.0)
        file_hash = await loop.run_in_executor(None, compute_file_sha256, temp_path)

        dup_doc = await db["videos"].find_one({"sha256": file_hash}, {"video_id": 1})
        if dup_doc:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Duplicate video content: matches existing reference "
                    f"'{dup_doc.get('video_id')}'."
                ),
            )

        shutil.move(str(temp_path), str(final_path))
        moved_to_final = True
        temp_path = None

        frames_indexed = await loop.run_in_executor(
            None, _ingest_single_video_sync, final_path, video_id, file_hash
        )
        if frames_indexed == 0:
            raise HTTPException(
                status_code=400,
                detail="No frames could be extracted from uploaded reference video.",
            )

        return JSONResponse(
            status_code=201,
            content={
                "success": True,
                "video_id": video_id,
                "filename": final_path.name,
                "frames_indexed": frames_indexed,
            },
        )
    except HTTPException:
        if moved_to_final:
            _cleanup(final_path)
            await db["frames"].delete_many({"video_id": video_id})
            await db["videos"].delete_many({"video_id": video_id})
            cleanup_processed_frames(video_id)
        raise
    except Exception as exc:
        if moved_to_final:
            _cleanup(final_path)
            await db["frames"].delete_many({"video_id": video_id})
            await db["videos"].delete_many({"video_id": video_id})
            cleanup_processed_frames(video_id)
        logger.exception("Failed uploading reference '%s': %s", video_id, exc)
        raise HTTPException(status_code=500, detail="Failed to index reference video.") from exc
    finally:
        if temp_path is not None:
            _cleanup(temp_path)


@router.post("/index-directory", summary="Index unindexed videos in DB_VIDEOS_DIR")
async def index_directory() -> JSONResponse:
    """Scan DB_VIDEOS_DIR and ingest any videos not yet present in MongoDB."""
    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(None, _index_directory_sync)
    return JSONResponse(status_code=200, content=result)


@router.delete("/{video_id}", summary="Remove a reference video from the index")
async def delete_reference(video_id: str) -> JSONResponse:
    """Delete indexed frame docs and cached processed PNGs for *video_id*."""
    safe_id = _validate_video_id_param(video_id)
    db = get_database()
    frames_res = await db["frames"].delete_many({"video_id": safe_id})
    videos_res = await db["videos"].delete_many({"video_id": safe_id})
    if frames_res.deleted_count == 0 and videos_res.deleted_count == 0:
        raise HTTPException(
            status_code=404,
            detail=f"Reference '{safe_id}' is not indexed.",
        )

    cleanup_processed_frames(safe_id)

    return JSONResponse(
        status_code=200,
        content={
            "success": True,
            "video_id": safe_id,
            "deleted_frames": frames_res.deleted_count,
        },
    )
