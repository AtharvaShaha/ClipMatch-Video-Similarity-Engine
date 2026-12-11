"""
ingest.py — Offline database ingestion script for ClipMatch.

Run this script once (or whenever new videos are added) to:
  1. Scan DB_VIDEOS_DIR for video files.
  2. Extract frames at COARSE_FPS (1 FPS). Fine frames are extracted live by
      the matcher unless STORE_FINE_FRAMES=true.
  3. Save each frame as a lossless PNG to PROCESSED_FRAMES_DIR.
  4. Store frame metadata in MongoDB (collection: "frames").

MongoDB document schema:
  {
    "video_id":      str,    # Stem of the video filename (e.g. "vid_042")
    "frame_path":    str,    # Absolute path to the saved PNG file
    "timestamp_sec": float,  # Position in the source video (seconds)
    "fps":           int,    # Extraction rate used (1 or 24)
  }

Usage:
  python ingest.py [--videos-dir PATH] [--force]

  --videos-dir: Override DB_VIDEOS_DIR from .env (optional)
  --force:      Re-ingest videos that already exist in MongoDB (default: skip)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pymongo

import config
from config import (
    COARSE_FPS,
    DB_VIDEOS_DIR,
    FINE_FPS,
    FRAME_SIZE,
    MONGO_DB_NAME,
    MONGO_URI,
    PROCESSED_FRAMES_DIR,
    STORE_FINE_FRAMES,
    ensure_directories,
    mask_mongo_uri,
    video_sort_key,
)
from services.ingestion import (
    DiskMongoReferenceIngestor,
    build_video_metadata,
    compute_file_sha256,
    extract_and_store_video_frames,
    preprocess_uint8_frame,
    save_frame_png,
)
from services.store import MongoFeatureStore, cleanup_processed_frames

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ingest")

VIDEO_EXTENSIONS = set(config.ALLOWED_VIDEO_EXTENSIONS)


def _preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """BGR -> grayscale -> resize to FRAME_SIZE x FRAME_SIZE -> uint8 [0, 255]."""
    return preprocess_uint8_frame(frame)


def _save_frame(frame: np.ndarray, dest: Path) -> bool:
    """Save a preprocessed uint8 grayscale frame as PNG. Returns True on success."""
    return save_frame_png(frame, dest)


def ensure_ingestion_indexes(db: pymongo.database.Database) -> None:
    """Create required indexes on 'frames' and 'videos' collections safely."""
    MongoFeatureStore(db=db).ensure_indexes()


def upsert_video_metadata(
    videos_col: pymongo.collection.Collection,
    metadata: dict,
) -> None:
    """Insert or update a reference video metadata document."""
    videos_col.update_one(
        {"video_id": metadata["video_id"]},
        {"$set": metadata},
        upsert=True,
    )


def _ingest_video(
    video_path: Path,
    video_id: str,
    target_fps: int,
    collection: pymongo.collection.Collection,
) -> int:
    """Extract frames from *video_path* at *target_fps* and insert docs into *collection*."""
    return extract_and_store_video_frames(
        video_path=video_path,
        video_id=video_id,
        target_fps=target_fps,
        save_docs_fn=lambda docs: collection.insert_many(docs, ordered=False),
        processed_frames_dir=config.PROCESSED_FRAMES_DIR,
    )


def ingest(videos_dir: Path, force: bool = False) -> None:
    """
    Scan *videos_dir* for video files and ingest each one into MongoDB.

    Args:
        videos_dir: Directory containing raw DB video files.
        force:      If True, re-ingest even if the video_id already exists in MongoDB.
    """
    ensure_directories()

    client = pymongo.MongoClient(MONGO_URI)
    db = client[MONGO_DB_NAME]
    frames_col = db["frames"]
    store = MongoFeatureStore(
        db=db,
        db_videos_dir=videos_dir,
        processed_frames_dir=config.PROCESSED_FRAMES_DIR,
    )
    ingestor = DiskMongoReferenceIngestor(
        feature_store=store,
        frame_extractor_fn=lambda path, vid, fps: _ingest_video(path, vid, fps, frames_col),
        metadata_builder=build_video_metadata,
    )

    try:
        result = ingestor.ingest_directory(videos_dir, force=force)
        logger.info(
            "Ingestion complete. Indexed=%d, Skipped=%d, Failed=%d.",
            len(result.indexed),
            len(result.skipped),
            len(result.failed),
        )
    finally:
        client.close()


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ClipMatch offline video ingestion script.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--videos-dir",
        type=Path,
        default=DB_VIDEOS_DIR,
        help=f"Directory containing source video files (default: {DB_VIDEOS_DIR})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Re-ingest videos already present in MongoDB (deletes existing docs first).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    videos_dir: Path = args.videos_dir.resolve()
    if not videos_dir.exists():
        logger.error("Videos directory does not exist: %s", videos_dir)
        sys.exit(1)

    logger.info("=== ClipMatch Ingestion ===")
    logger.info("Videos dir    : %s", videos_dir)
    logger.info("Frames dir    : %s", PROCESSED_FRAMES_DIR.resolve())
    logger.info("MongoDB URI   : %s", mask_mongo_uri(MONGO_URI))
    logger.info("Coarse FPS    : %d", COARSE_FPS)
    logger.info("Fine FPS      : %d", FINE_FPS)
    logger.info("Store fine frames: %s", STORE_FINE_FRAMES)
    logger.info("Frame size    : %dx%d", FRAME_SIZE, FRAME_SIZE)
    logger.info("Force re-ingest: %s", args.force)
    logger.info("=" * 40)

    ingest(videos_dir, force=args.force)
