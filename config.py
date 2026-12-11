"""
config.py — Centralized configuration loader using python-dotenv.
All environment variables are parsed here and exposed as typed constants.
"""

import os
import re
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from dotenv import load_dotenv

# Load .env from the project root (one level up from this file if inside a package,
# or the same directory if run from project root).
load_dotenv(dotenv_path=Path(__file__).parent / ".env")


def _parse_bool(name: str, default: str = "false") -> bool:
    """Parse a boolean environment variable consistently."""
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def _parse_csv_list(raw: str) -> list[str]:
    """Parse a comma-separated environment setting into non-empty entries."""
    return [item.strip() for item in raw.split(",") if item.strip()]


def mask_mongo_uri(uri: str) -> str:
    """Redact userinfo password from a MongoDB URI before logging."""
    try:
        parts = urlsplit(uri)
        if parts.password is None:
            return uri
        user = parts.username or ""
        host = parts.hostname or ""
        if parts.port:
            host = f"{host}:{parts.port}"
        netloc = f"{user}:***@{host}" if user else f"***@{host}"
        return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    except ValueError:
        return "<redacted-mongo-uri>"


# ── MongoDB ──────────────────────────────────────────────────────────────────
MONGO_URI: str = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB_NAME: str = os.getenv("MONGO_DB_NAME", "clipmatch")

# ── Directory paths ───────────────────────────────────────────────────────────
DB_VIDEOS_DIR: Path = Path(os.getenv("DB_VIDEOS_DIR", "./db_videos"))
PROCESSED_FRAMES_DIR: Path = Path(os.getenv("PROCESSED_FRAMES_DIR", "./processed_frames"))
QUERY_UPLOAD_DIR: Path = Path(os.getenv("QUERY_UPLOAD_DIR", "./tmp/queries"))
OBJECT_STORAGE_DIR: Path = Path(os.getenv("OBJECT_STORAGE_DIR", "./object_storage"))

# ── Object Storage (local or AWS S3 / S3-compatible) ─────────────────────────
STORAGE_BACKEND: str = os.getenv("STORAGE_BACKEND", "local").strip().lower()
S3_BUCKET: str = os.getenv("S3_BUCKET", "").strip()
S3_REGION: str = os.getenv("S3_REGION", "us-east-1").strip()
S3_PREFIX: str = os.getenv("S3_PREFIX", "clipmatch").strip().strip("/")
S3_ENDPOINT_URL: str = os.getenv("S3_ENDPOINT_URL", "").strip()
STORE_FRAME_DATA_IN_DB: bool = _parse_bool("STORE_FRAME_DATA_IN_DB", "true")

# ── NCC matching thresholds ───────────────────────────────────────────────────
NCC_COARSE_THRESHOLD: float = float(os.getenv("NCC_COARSE_THRESHOLD", "0.75"))
NCC_FINE_THRESHOLD: float = float(os.getenv("NCC_FINE_THRESHOLD", "0.60"))

# ── Matching optimization settings ──────────────────────────────────────────
FINE_SEARCH_WINDOW_SEC: float = float(os.getenv("FINE_SEARCH_WINDOW_SEC", "20"))
WINDOW_PADDING_SEC: float = float(os.getenv("WINDOW_PADDING_SEC", "5"))
ENABLE_MIRROR_MATCHING: bool = _parse_bool("ENABLE_MIRROR_MATCHING", "false")
ENABLE_PATCH_EARLY_REJECTION: bool = _parse_bool("ENABLE_PATCH_EARLY_REJECTION", "true")
PATCH_GRID_SIZE: int = int(os.getenv("PATCH_GRID_SIZE", "4"))
PATCH_SCORE_THRESHOLD: float = float(os.getenv("PATCH_SCORE_THRESHOLD", "0.20"))
PATCH_MIN_PASS_RATIO: float = float(os.getenv("PATCH_MIN_PASS_RATIO", "0.50"))

# ── Frame extraction settings ─────────────────────────────────────────────────
COARSE_FPS: int = int(os.getenv("COARSE_FPS", "1"))
FINE_FPS: int = int(os.getenv("FINE_FPS", "32"))
FRAME_SIZE: int = int(os.getenv("FRAME_SIZE", "256"))
STORE_FINE_FRAMES: bool = _parse_bool("STORE_FINE_FRAMES", "false")

# ── API security & upload limits ─────────────────────────────────────────────
ALLOWED_VIDEO_EXTENSIONS: tuple[str, ...] = (
    ".mp4",
    ".avi",
    ".mkv",
    ".mov",
    ".webm",
    ".flv",
)
MAX_UPLOAD_BYTES: int = int(os.getenv("MAX_UPLOAD_BYTES", str(100 * 1024 * 1024)))
MAX_REFERENCE_UPLOAD_BYTES: int = int(
    os.getenv("MAX_REFERENCE_UPLOAD_BYTES", str(500 * 1024 * 1024))
)
MAX_QUERY_DURATION_SEC: float = float(os.getenv("MAX_QUERY_DURATION_SEC", "120"))
MAX_REFERENCE_DURATION_SEC: float = float(
    os.getenv("MAX_REFERENCE_DURATION_SEC", "3600")
)
MAX_USER_REFERENCE_COUNT: int = int(os.getenv("MAX_USER_REFERENCE_COUNT", "50"))
MAX_USER_REFERENCE_BYTES: int = int(
    os.getenv("MAX_USER_REFERENCE_BYTES", str(2 * 1024 * 1024 * 1024))
)
INGESTION_MAX_RETRIES: int = int(os.getenv("INGESTION_MAX_RETRIES", "3"))
CLIPMATCH_API_KEY: str = os.getenv("CLIPMATCH_API_KEY", "").strip()
CLIPMATCH_USER_TOKENS: str = os.getenv("CLIPMATCH_USER_TOKENS", "").strip()
ALLOW_UNAUTHENTICATED: bool = _parse_bool("ALLOW_UNAUTHENTICATED", "false")
ALLOWED_CORS_ORIGINS: list[str] = _parse_csv_list(
    os.getenv("ALLOWED_CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000")
)


def video_sort_key(value: str | Path) -> tuple[int, str]:
    """Sort numbered video names numerically with a stable name tie-breaker."""
    name = Path(value).name
    match = re.search(r"(\d+)", name)
    return (int(match.group(1)) if match else 2**31 - 1, name.casefold())


def ensure_directories() -> None:
    """Create required local directories if they don't exist."""
    for d in (DB_VIDEOS_DIR, PROCESSED_FRAMES_DIR, QUERY_UPLOAD_DIR, OBJECT_STORAGE_DIR):
        d.mkdir(parents=True, exist_ok=True)
