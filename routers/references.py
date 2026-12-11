"""
routers/references.py — Dynamic reference-video ingestion and library management API.

Provides endpoints under /api/references:
  - GET    /api/references                 — List visible references & job statuses
  - POST   /api/references                 — Validate, store in ObjectStorage, queue background job (202)
  - POST   /api/references/index-directory — Admin-only local DB_VIDEOS_DIR directory indexing
  - GET    /api/references/jobs/{job_id}   — Poll background ingestion job state
  - GET    /api/references/{video_id}      — Get single visible reference & latest job status
  - POST   /api/references/{video_id}/retry — Retry a failed ingestion job idempotently
  - DELETE /api/references/{video_id}      — Delete indexed frames, job, record & ObjectStorage object
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse

import config
from database import get_database, get_sync_database
from routers.match import (
    _cleanup,
    _save_upload,
    _validate_upload_metadata,
    _validate_video_file,
)
from services.auth import (
    Principal,
    authenticate_request,
    can_view_video,
    require_admin,
    require_manage_permission,
    require_uploader,
)
from services.ingestion import (
    DiskMongoReferenceIngestor,
    QuotaExceededError,
    check_owner_quota,
    compute_file_sha256,
)
from services.jobs import BackgroundIngestionWorker, JobConflictError
from services.storage import LocalObjectStorage
from services.store import MongoFeatureStore, resolve_video_paths_in_dir

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/references", tags=["References"])

_SAFE_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_VALID_VISIBILITIES = {"private", "public"}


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


def _serialize_doc(doc: dict[str, Any] | None) -> dict[str, Any] | None:
    if doc is None:
        return None
    out: dict[str, Any] = {}
    for k, v in doc.items():
        if k == "_id":
            continue
        out[k] = v.isoformat() if isinstance(v, datetime) else v
    return out


def _get_ingestion_worker(request: Request) -> BackgroundIngestionWorker:
    worker = getattr(request.app.state, "ingestion_worker", None)
    if worker is None:
        worker = BackgroundIngestionWorker()
        request.app.state.ingestion_worker = worker
    return worker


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


def _build_reference_inventory(
    grouped_docs: list[dict],
    video_records: list[dict],
    principal: Principal,
    status_filter: str | None = None,
) -> dict:
    """Combine MongoDB frames stats and videos metadata into visible library cards."""
    frame_stats = {str(row["_id"]): row for row in grouped_docs}
    records_by_id = {str(doc["video_id"]): doc for doc in video_records}
    all_ids = sorted(
        set(frame_stats.keys()) | set(records_by_id.keys()),
        key=config.video_sort_key,
    )

    videos: list[dict] = []
    total_frames = 0
    total_duration_sec = 0.0

    for video_id in all_ids:
        rec = records_by_id.get(video_id)
        if not can_view_video(principal, rec):
            continue

        fstat = frame_stats.get(video_id)
        frame_count = int((fstat or {}).get("frame_count", (rec or {}).get("frame_count", 0)))
        max_ts = float((fstat or {}).get("max_ts") or 0.0)

        if rec is not None:
            status = str(rec.get("status") or "ready")
            duration_sec = float(rec.get("duration_sec") or max_ts)
            filename = str(rec.get("filename") or video_id)
            owner = str(rec.get("owner") or "system")
            visibility = str(rec.get("visibility") or "public")
            checksum = str(rec.get("checksum") or rec.get("sha256") or "")
            error_message = rec.get("error_message")
            resolution = "unknown"
            storage_key = str(rec.get("storage_key") or "")
            if not storage_key:
                local_file = _find_video_file(video_id)
                if local_file is not None:
                    resolution, probed_dur = _probe_video_metadata(local_file)
                    if duration_sec <= 0:
                        duration_sec = probed_dur
        else:
            video_file = _find_video_file(video_id)
            owner = "system"
            visibility = "public"
            checksum = ""
            error_message = None
            if video_file is not None:
                resolution, duration_sec = _probe_video_metadata(video_file)
                if duration_sec <= 0:
                    duration_sec = max_ts
                filename = video_file.name
                status = "ready"
            else:
                resolution = "unknown"
                duration_sec = max_ts
                filename = video_id
                status = "missing_file"

        if status_filter and status != status_filter.lower():
            continue

        total_frames += frame_count
        total_duration_sec += duration_sec
        videos.append(
            {
                "id": video_id,
                "title": video_id,
                "filename": filename,
                "owner": owner,
                "visibility": visibility,
                "checksum": checksum,
                "frame_count": frame_count,
                "duration_sec": round(duration_sec, 2),
                "duration_formatted": _format_duration(duration_sec),
                "resolution": resolution,
                "status": status,
                "error_message": error_message,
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


def _index_directory_sync() -> dict:
    """Delegate local DB_VIDEOS_DIR ingestion to DiskMongoReferenceIngestor."""
    store = MongoFeatureStore(db=get_sync_database())
    ingestor = DiskMongoReferenceIngestor(feature_store=store)
    summary = ingestor.ingest_directory(config.DB_VIDEOS_DIR, force=False)
    return {
        "success": True,
        "indexed": summary.indexed,
        "skipped": summary.skipped,
        "failed": summary.failed,
    }


@router.get("", summary="List visible reference videos")
async def list_references(
    status: str | None = Query(default=None, description="Optional status filter"),
    principal: Principal = Depends(authenticate_request),
) -> JSONResponse:
    """Return reference videos visible to the authenticated caller."""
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
    video_records: list[dict] = []
    videos_col = db["videos"]
    if hasattr(videos_col, "find"):
        cursor = videos_col.find({}, {"_id": 0})
        if hasattr(cursor, "to_list"):
            video_records = await cursor.to_list(length=None)

    loop = asyncio.get_running_loop()
    payload = await loop.run_in_executor(
        None,
        _build_reference_inventory,
        grouped,
        video_records,
        principal,
        status,
    )
    return JSONResponse(status_code=200, content=payload)


@router.post("", summary="Submit a reference video for background ingestion")
async def upload_reference(
    request: Request,
    video: UploadFile = File(..., description="Reference video file to index"),
    visibility: str = Form("private", description="Visibility: 'private' or 'public'"),
    principal: Principal = Depends(require_uploader),
) -> JSONResponse:
    """
    Validate media container, size, duration, and user quota; store original
    video in ObjectStorage (never MongoDB); queue an idempotent background job.
    """
    vis = visibility.strip().lower()
    if vis not in _VALID_VISIBILITIES:
        raise HTTPException(
            status_code=400,
            detail="Visibility must be 'private' or 'public'.",
        )

    suffix = _validate_upload_metadata(video)
    video_id = _sanitize_video_id(video.filename)
    worker = _get_ingestion_worker(request)

    temp_path: Path | None = None
    try:
        temp_path = await _save_upload(
            video,
            suffix,
            dest_dir=config.QUERY_UPLOAD_DIR,
            max_bytes=config.MAX_REFERENCE_UPLOAD_BYTES,
        )
        file_size_bytes = temp_path.stat().st_size

        loop = asyncio.get_running_loop()
        media_info = await loop.run_in_executor(
            None,
            _validate_video_file,
            temp_path,
            config.MAX_REFERENCE_DURATION_SEC,
            suffix,
        )
        checksum = await loop.run_in_executor(None, compute_file_sha256, temp_path)

        def _enqueue() -> tuple[dict[str, Any], dict[str, Any], bool]:
            # Idempotent hit skips quota rejection for an identical retry
            existing = worker.store.find_duplicate_by_sha256(
                checksum, owner=principal.user_id
            )
            if existing is None:
                check_owner_quota(worker.store, principal.user_id, file_size_bytes)
            return worker.enqueue_upload(
                temp_path=temp_path,
                video_id=video_id,
                suffix=suffix,
                owner=principal.user_id,
                visibility=vis,
                checksum=checksum,
                media_info=media_info,
                file_size_bytes=file_size_bytes,
                original_filename=Path(video.filename or f"{video_id}{suffix}").name,
            )

        video_doc, job_doc, created = await loop.run_in_executor(None, _enqueue)
        status_code = 202 if created else 200
        return JSONResponse(
            status_code=status_code,
            content={
                "success": True,
                "idempotent": not created,
                "video_id": video_doc["video_id"],
                "job_id": job_doc["job_id"],
                "owner": video_doc["owner"],
                "visibility": video_doc["visibility"],
                "checksum": video_doc["checksum"],
                "status": video_doc["status"],
                "job_status": job_doc["status"],
                "filename": video_doc["filename"],
            },
        )
    except QuotaExceededError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except JobConflictError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed queuing reference '%s': %s", video_id, exc)
        raise HTTPException(status_code=500, detail="Failed to queue reference video.") from exc
    finally:
        if temp_path is not None:
            _cleanup(temp_path)


@router.post("/index-directory", summary="Index unindexed videos in DB_VIDEOS_DIR")
async def index_directory(
    _principal: Principal = Depends(require_admin),
) -> JSONResponse:
    """Admin-only: scan DB_VIDEOS_DIR and ingest unindexed local dataset files."""
    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(None, _index_directory_sync)
    return JSONResponse(status_code=200, content=result)


@router.get("/jobs/{job_id}", summary="Get background ingestion job status")
async def get_ingestion_job(
    job_id: str,
    request: Request,
    principal: Principal = Depends(authenticate_request),
) -> JSONResponse:
    """Return status of a queued/running/completed ingestion job."""
    safe_job_id = _validate_video_id_param(job_id)
    worker = _get_ingestion_worker(request)
    loop = asyncio.get_running_loop()
    job_doc = await loop.run_in_executor(None, worker.get_job, safe_job_id)
    if job_doc is None:
        raise HTTPException(status_code=404, detail="Ingestion job not found.")
    if not principal.is_admin and job_doc.get("owner") != principal.user_id:
        raise HTTPException(status_code=403, detail="Not permitted to view this job.")
    return JSONResponse(status_code=200, content={"success": True, "job": _serialize_doc(job_doc)})


@router.get("/{video_id}", summary="Get reference video details and job status")
async def get_reference(
    video_id: str,
    request: Request,
    principal: Principal = Depends(authenticate_request),
) -> JSONResponse:
    safe_id = _validate_video_id_param(video_id)
    worker = _get_ingestion_worker(request)
    loop = asyncio.get_running_loop()
    video_doc = await loop.run_in_executor(None, worker.store.get_video_record, safe_id)
    if video_doc is None:
        raise HTTPException(status_code=404, detail=f"Reference '{safe_id}' not found.")
    if not can_view_video(principal, video_doc):
        raise HTTPException(status_code=403, detail="Not permitted to view this reference.")
    job_doc = await loop.run_in_executor(None, worker.get_latest_job_for_video, safe_id)
    return JSONResponse(
        status_code=200,
        content={
            "success": True,
            "video": _serialize_doc(video_doc),
            "job": _serialize_doc(job_doc),
        },
    )


@router.post("/{video_id}/retry", summary="Retry a failed reference ingestion job")
async def retry_reference(
    video_id: str,
    request: Request,
    principal: Principal = Depends(require_uploader),
) -> JSONResponse:
    safe_id = _validate_video_id_param(video_id)
    worker = _get_ingestion_worker(request)
    loop = asyncio.get_running_loop()
    video_doc = await loop.run_in_executor(None, worker.store.get_video_record, safe_id)
    if video_doc is None:
        raise HTTPException(status_code=404, detail=f"Reference '{safe_id}' not found.")
    require_manage_permission(principal, video_doc)
    try:
        updated_video, job_doc = await loop.run_in_executor(None, worker.retry_video, safe_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except JobConflictError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    return JSONResponse(
        status_code=202,
        content={
            "success": True,
            "video_id": safe_id,
            "job_id": job_doc["job_id"],
            "status": updated_video["status"],
            "job_status": job_doc["status"],
        },
    )


@router.delete("/{video_id}", summary="Remove a reference video, its frames, and stored object")
async def delete_reference(
    video_id: str,
    request: Request,
    principal: Principal = Depends(require_uploader),
) -> JSONResponse:
    """
    Delete indexed frames, video record, ingestion job, processed PNG cache,
    and ObjectStorage video object (preserving local DB_VIDEOS_DIR dataset).
    """
    safe_id = _validate_video_id_param(video_id)
    worker = _get_ingestion_worker(request)
    loop = asyncio.get_running_loop()

    video_doc = await loop.run_in_executor(None, worker.store.get_video_record, safe_id)
    if video_doc is not None:
        require_manage_permission(principal, video_doc)
    elif not principal.is_admin:
        # Legacy frames-only records belong to 'system'; only admins can delete them
        db = get_database()
        has_legacy = await db["frames"].count_documents({"video_id": safe_id}) > 0
        if has_legacy:
            raise HTTPException(status_code=403, detail="Administrator privileges required.")

    is_running = await loop.run_in_executor(None, worker.is_job_running, safe_id)
    if is_running:
        raise HTTPException(
            status_code=409,
            detail=f"Cannot delete '{safe_id}' while ingestion job is running.",
        )

    deleted = await loop.run_in_executor(None, worker.store.delete_video, safe_id)
    if deleted["deleted_frames"] == 0 and deleted["deleted_videos"] == 0:
        raise HTTPException(
            status_code=404,
            detail=f"Reference '{safe_id}' is not indexed.",
        )

    return JSONResponse(
        status_code=200,
        content={
            "success": True,
            "video_id": safe_id,
            **deleted,
        },
    )
