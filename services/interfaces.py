"""
services/interfaces.py — Explicit engine boundaries for ClipMatch.

Defines runtime-checkable Protocol interfaces separating HTTP transport from:
  - FeatureStore:       Feature persistence & per-video coarse frame loading.
  - CandidateRetriever: Pass 1 coarse NCC candidate retrieval.
  - FineMatcher:        Pass 2 fine NCC localization at FINE_FPS.
  - ReferenceIngestor:  Offline/API reference video indexing & deduplication.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, ContextManager, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from services.matcher import MatchResult


@dataclass(frozen=True)
class IngestResult:
    """Outcome of ingesting a single reference video."""

    video_id: str
    filename: str
    frames_indexed: int = 0
    skipped: bool = False
    reason: str = ""


@dataclass
class DirectoryIngestResult:
    """Summary of ingesting a directory of reference videos."""

    indexed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


@dataclass
class VideoRecord:
    """Metadata record for an ingested or queued reference video."""

    video_id: str
    owner: str
    visibility: str
    checksum: str
    storage_backend: str
    storage_key: str
    filename: str
    media_type: str
    file_size_bytes: int
    duration_sec: float
    source_fps: float
    storage_bucket: str = ""
    frame_count: int = 0
    status: str = "queued"
    error_message: str | None = None
    retry_count: int = 0
    created_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass
class IngestionJob:
    """Background frame-extraction and indexing job state."""

    job_id: str
    video_id: str
    owner: str
    checksum: str
    storage_key: str
    idempotency_key: str
    status: str = "queued"
    attempt: int = 0
    max_attempts: int = 3
    last_error: str | None = None
    created_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


@runtime_checkable
class ObjectStorage(Protocol):
    """Abstraction for storing original reference video binaries outside MongoDB."""

    backend_name: str
    bucket_name: str

    def put_file(self, key: str, src_path: Path, content_type: str = "") -> str: ...

    def put_bytes(self, key: str, data: bytes, content_type: str = "") -> str: ...

    def get_bytes(self, key: str) -> bytes: ...

    def open_local_path(self, key: str) -> ContextManager[Path]: ...

    def exists(self, key: str) -> bool: ...

    def delete(self, key: str) -> bool: ...


@runtime_checkable
class FeatureStore(Protocol):
    """Persistence boundary for coarse frame features and video metadata."""

    def ensure_indexes(self) -> None: ...

    def list_coarse_video_ids(self) -> list[str]: ...

    def load_coarse_frames(self, video_id: str) -> list[tuple[np.ndarray, float]]: ...

    def save_frame_docs(self, docs: list[dict]) -> None: ...

    def has_video_frames(self, video_id: str) -> bool: ...

    def find_duplicate_by_sha256(
        self,
        sha256: str,
        exclude_video_id: str | None = None,
    ) -> dict | None: ...

    def upsert_video_metadata(self, metadata: dict) -> None: ...

    def list_video_summaries(self) -> list[dict]: ...

    def delete_video(self, video_id: str) -> dict[str, int]: ...

    def resolve_video_paths(
        self, video_ids: list[str] | None = None
    ) -> dict[str, Path]: ...


@runtime_checkable
class CandidateRetriever(Protocol):
    """Pass 1 coarse NCC candidate retrieval over a FeatureStore."""

    def retrieve_candidates(
        self,
        query_frames: list[np.ndarray],
        video_ids: list[str] | None = None,
        method: str = "standard",
        stop_on_first_hit: bool = False,
    ) -> tuple[dict[str, list[tuple[float, float]]], dict[str, tuple[float, float]]]: ...


@runtime_checkable
class FineMatcher(Protocol):
    """Pass 2 fine NCC matching across candidate windows."""

    def match_candidates(
        self,
        query_clip_path: str | Path,
        candidates: dict[str, list[tuple[float, float]]],
        video_paths: dict[str, str | Path],
        query_duration_sec: float,
        method: str = "standard",
        coarse_scores: dict[str, tuple[float, float]] | None = None,
    ) -> MatchResult: ...


@runtime_checkable
class ReferenceIngestor(Protocol):
    """Ingestion boundary for single reference videos and directories."""

    def ingest_video(
        self,
        video_path: Path,
        video_id: str | None = None,
        force: bool = False,
        file_hash: str | None = None,
    ) -> IngestResult: ...

    def ingest_directory(
        self,
        videos_dir: Path,
        force: bool = False,
    ) -> DirectoryIngestResult: ...
