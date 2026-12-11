"""
routers/match.py — POST /match endpoint.

Responsibilities:
  1. Accept multipart/form-data video upload.
  2. Persist the query clip to QUERY_UPLOAD_DIR.
  3. Fetch coarse DB frame metadata from MongoDB (async).
  4. Build the db_video_paths mapping (video_id → file path).
  5. Delegate CPU-bound matching to the thread pool via run_in_executor,
     keeping the ASGI event loop unblocked.
  6. Clean up the temporary query file after matching.
  7. Return a structured JSON response.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import time
import uuid
from functools import partial
from pathlib import Path

import cv2
from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse

import config
from database import get_database
from services.matcher import ClipMatchEngine, MatchResult
from services.store import MongoFeatureStore, resolve_video_paths_in_dir

logger = logging.getLogger(__name__)
router = APIRouter()


# ── Helpers ───────────────────────────────────────────────────────────────────

_UPLOAD_CHUNK_BYTES = 1024 * 1024


def verify_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> None:
    """Enforce server-side API key authorization unless explicitly disabled."""
    expected = config.CLIPMATCH_API_KEY
    if not expected:
        if config.ALLOW_UNAUTHENTICATED:
            return
        raise HTTPException(
            status_code=503,
            detail="Server authentication is not configured.",
        )

    provided = (x_api_key or "").strip()
    if not provided and authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() == "bearer":
            provided = token.strip()

    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key.",
        )


def _validate_upload_metadata(upload: UploadFile) -> str:
    """Validate uploaded filename extension and MIME content-type."""
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in config.ALLOWED_VIDEO_EXTENSIONS:
        logger.warning("Rejected upload with extension='%s'", suffix or "<none>")
        raise HTTPException(
            status_code=415,
            detail="Unsupported media type. Please upload a valid video file.",
        )

    content_type = (upload.content_type or "").lower()
    if not (
        content_type.startswith("video/")
        or content_type == "application/octet-stream"
    ):
        logger.warning("Rejected upload with content_type='%s'", content_type)
        raise HTTPException(
            status_code=415,
            detail="Unsupported media type. Please upload a video file.",
        )
    return suffix


async def _save_upload(
    upload: UploadFile,
    suffix: str,
    dest_dir: Path | None = None,
    max_bytes: int | None = None,
) -> Path:
    """
    Stream an uploaded file to *dest_dir* (default QUERY_UPLOAD_DIR) under *max_bytes*.

    Returns the path to the saved temporary file.
    """
    target_dir = dest_dir or config.QUERY_UPLOAD_DIR
    limit_bytes = config.MAX_UPLOAD_BYTES if max_bytes is None else max_bytes
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / f"{uuid.uuid4().hex}{suffix}"

    total_bytes = 0
    try:
        with dest.open("wb") as out:
            while True:
                chunk = await upload.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > limit_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"Uploaded file exceeds maximum allowed size of "
                            f"{limit_bytes} bytes."
                        ),
                    )
                out.write(chunk)
    except Exception:
        _cleanup(dest)
        raise

    if total_bytes == 0:
        _cleanup(dest)
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    logger.info("Saved upload to: %s (%d bytes)", dest, total_bytes)
    return dest


def _validate_video_file(
    video_path: Path,
    max_duration_sec: float | None = None,
) -> dict[str, float]:
    """Verify the uploaded file decodes as a real video within duration limits."""
    duration_limit = (
        config.MAX_QUERY_DURATION_SEC if max_duration_sec is None else max_duration_sec
    )
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Invalid or unreadable video file.")

    try:
        width = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0.0)
        height = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0)
        source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        ret, _ = cap.read()
        if not ret or width <= 0 or height <= 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file does not contain decodable video frames.",
            )

        duration_sec = (
            frame_count / source_fps if source_fps > 0 and frame_count > 0 else 0.0
        )
        if duration_limit > 0 and duration_sec > duration_limit:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Query clip exceeds maximum allowed duration of "
                    f"{duration_limit:.0f}s."
                ),
            )
        return {
            "width": width,
            "height": height,
            "source_fps": source_fps,
            "frame_count": frame_count,
            "duration_sec": duration_sec,
        }
    finally:
        cap.release()


async def _fetch_coarse_video_ids() -> list[str]:
    """Async: fetch distinct video_ids that have coarse frames ingested."""
    db = get_database()
    return await db["frames"].distinct("video_id", {"fps": config.COARSE_FPS})


async def _fetch_db_video_paths(
    video_ids: list[str] | None = None,
) -> dict[str, Path]:
    """Map ingested video_ids to their expected file paths under DB_VIDEOS_DIR."""
    if video_ids is None:
        db = get_database()
        video_ids = await db["frames"].distinct("video_id")
    return resolve_video_paths_in_dir(video_ids, config.DB_VIDEOS_DIR)


def _cleanup(path: Path) -> None:
    """Silently remove the temporary query file."""
    try:
        path.unlink(missing_ok=True)
        logger.debug("Cleaned up temporary file: %s", path)
    except OSError as exc:
        logger.warning("Could not remove temp file '%s': %s", path, exc)


def _format_response(result: MatchResult, processing_time: float = 0.0) -> JSONResponse:
    """Serialize a MatchResult into the API response schema."""
    if result.matched:
        return JSONResponse(
            status_code=200,
            content={
                "status": "match_found",
                "video_id": result.video_id,
                "timestamp": result.timestamp_str,
                "start_timestamp": result.start_timestamp_str,
                "end_timestamp": result.end_timestamp_str,
                "start_timestamp_sec": result.start_timestamp_sec,
                "end_timestamp_sec": result.end_timestamp_sec,
                "confidence": result.confidence,
                "orientation": result.match_orientation,
                "processing_time": round(processing_time, 2),
            },
        )
    return JSONResponse(
        status_code=200,
        content={
            "status": "no_match",
            "message": "Query clip not found in database.",
            "processing_time": round(processing_time, 2),
        },
    )


async def _run_matching(
    query_path: Path,
    video_ids: list[str],
    db_video_paths: dict[str, Path],
) -> MatchResult:
    """
    Run the standalone ClipMatchEngine in the default thread-pool executor
    so it does not block the asyncio event loop.
    """
    loop = asyncio.get_running_loop()
    engine = ClipMatchEngine(feature_store=MongoFeatureStore())
    fn = partial(
        engine.match,
        query_path,
        method="standard",
        stop_on_first_hit=False,
        video_ids=video_ids,
        video_paths=db_video_paths,
    )
    return await loop.run_in_executor(None, fn)


# ── Route handler ─────────────────────────────────────────────────────────────

@router.post(
    "/match",
    summary="Match a query video clip against the database",
    response_description="Match result with video_id, timestamp, and confidence",
    tags=["Matching"],
    dependencies=[Depends(verify_api_key)],
)
@router.post(
    "/api/match",
    summary="Match a query video clip against the database",
    response_description="Match result with video_id, timestamp, and confidence",
    tags=["Matching"],
    dependencies=[Depends(verify_api_key)],
)
async def match_endpoint(
    file: UploadFile = File(..., description="Query video clip to match"),
) -> JSONResponse:
    """
    Upload a query video clip and find its best match in the database.

    - **Pass 1 (Coarse)**: 1-FPS NCC across all ingested DB frames.
    - **Pass 2 (Fine)**: 32-FPS sliding-window NCC within the candidate window.

    Returns JSON with `status`, `video_id`, `timestamp` (MM:SS), and `confidence`.
    """
    started = time.monotonic()
    suffix = _validate_upload_metadata(file)

    query_path: Path | None = None
    try:
        # ── 1. Stream upload with size validation ─────────────────────────────
        query_path = await _save_upload(file, suffix)

        # ── 2. Verify container decodes as a real video within duration limits ─
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _validate_video_file, query_path)

        # ── 3. Fetch ingested video IDs (async, non-blocking, lightweight) ────
        video_ids = await _fetch_coarse_video_ids()
        if not video_ids:
            raise HTTPException(
                status_code=503,
                detail="Database is empty. Please run ingest.py first.",
            )

        db_video_paths = await _fetch_db_video_paths(video_ids)

        # ── 4. CPU-bound matching (per-video coarse streaming in thread pool) ─
        result: MatchResult = await _run_matching(query_path, video_ids, db_video_paths)

        return _format_response(result, time.monotonic() - started)

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected error during matching: %s", exc)
        raise HTTPException(status_code=500, detail="Internal matching error.") from exc
    finally:
        if query_path:
            _cleanup(query_path)
