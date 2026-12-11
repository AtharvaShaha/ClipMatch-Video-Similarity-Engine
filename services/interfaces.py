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
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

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
