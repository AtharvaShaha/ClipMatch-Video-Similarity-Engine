import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
from fastapi.testclient import TestClient

import config
from main import app
from services.matcher import (
    MatchResult,
    _coarse_search,
    _fine_search,
    match_query_clip_live,
    match_query_clip_per_video,
)
from services.ncc import (
    ncc_score,
    score_query_against_db_frames_oriented,
)


class MatchingFeaturesTests(unittest.TestCase):
    def setUp(self):
        base = np.arange(256 * 256, dtype=np.float32).reshape(256, 256) / 65536.0
        self.frame = base

    def test_ncc_handles_brightness_shift(self):
        brighter = np.clip(self.frame + 0.2, 0.0, 1.0)
        self.assertGreater(ncc_score(self.frame, brighter), 0.95)

    def test_mirror_matching_reports_orientation(self):
        mirrored = np.fliplr(self.frame)
        score, orientation = score_query_against_db_frames_oriented(
            [self.frame],
            [mirrored],
            mirror_matching=True,
        )
        self.assertGreater(score, 0.99)
        self.assertEqual(orientation, "mirrored")

    def test_patch_gate_rejects_unrelated_frame(self):
        score, orientation = score_query_against_db_frames_oriented(
            [self.frame],
            [np.zeros_like(self.frame)],
            enable_patch_early_rejection=True,
        )
        self.assertEqual(score, 0.0)
        self.assertEqual(orientation, "normal")

    def test_match_result_preserves_timestamp_alias(self):
        result = MatchResult(
            matched=True,
            timestamp_sec=12.5,
            end_timestamp_sec=20.0,
        )
        self.assertEqual(result.start_timestamp_sec, 12.5)
        self.assertEqual(result.timestamp_sec, 12.5)
        self.assertEqual(result.start_timestamp_str, "00:12")
        self.assertEqual(result.end_timestamp_str, "00:20")
        self.assertEqual(result.timestamp_str, result.start_timestamp_str)

    @patch("services.matcher.sliding_window_ncc_oriented")
    @patch("services.matcher.extract_frames_in_window")
    @patch("services.matcher.get_video_duration_sec", return_value=100.0)
    def test_fine_search_is_bounded(
        self,
        _duration,
        extract_window,
        score_windows,
    ):
        extract_window.return_value = [(self.frame, 5.0)]
        score_windows.return_value = [(0.9, 5.0, "normal")]

        result = _fine_search(
            "query.mp4",
            "database.mp4",
            [(0.8, 10.0)],
            query_duration_sec=4.0,
            query_frames_fine=[(self.frame, 0.0)],
        )

        self.assertIsNotNone(result)
        start, end = extract_window.call_args.args[1:3]
        self.assertLessEqual(end - start, 20.0)
        self.assertEqual(result[2], "normal")

    def test_load_frame_from_bytes_and_coarse_search(self):
        import cv2
        from services.frame_extractor import load_frame_from_bytes
        from services.matcher import _coarse_search

        # Create a synthetic 256x256 uint8 image
        raw_uint8 = (self.frame * 255.0).astype(np.uint8)
        ok, buf = cv2.imencode(".png", raw_uint8)
        self.assertTrue(ok)
        frame_bytes = buf.tobytes()

        # Test decoding from bytes
        decoded = load_frame_from_bytes(frame_bytes)
        self.assertEqual(decoded.shape, (256, 256))
        self.assertAlmostEqual(float(decoded[0, 0]), float(self.frame[0, 0]), places=2)

        # Test _coarse_search using frame_data directly from doc
        docs = [
            {"video_id": "test_vid", "frame_data": frame_bytes, "timestamp_sec": 0.0, "fps": 1},
            {"video_id": "test_vid", "frame_data": frame_bytes, "timestamp_sec": 1.0, "fps": 1},
        ]
        candidates = _coarse_search([self.frame], docs)
        self.assertIn("test_vid", candidates)
        self.assertGreater(candidates["test_vid"][0][0], 0.99)

    def test_ncc_alternate_mode_preserves_similarity(self):
        brighter = np.clip(self.frame + 0.15, 0.0, 1.0)
        self.assertGreater(ncc_score(self.frame, brighter, method="alternate"), 0.95)
        self.assertEqual(ncc_score(self.frame, np.zeros_like(self.frame), method="alternate"), 0.0)

    def test_coarse_search_supports_mirror_matching(self):
        import cv2

        raw_uint8 = (self.frame * 255.0).astype(np.uint8)
        ok, buf = cv2.imencode(".png", raw_uint8)
        self.assertTrue(ok)
        docs = [
            {"video_id": "mirror_vid", "frame_data": buf.tobytes(), "timestamp_sec": 0.0, "fps": 1},
        ]
        mirrored_query = [np.fliplr(self.frame)]
        with patch("services.matcher.ENABLE_MIRROR_MATCHING", True):
            candidates = _coarse_search(mirrored_query, docs)
        self.assertIn("mirror_vid", candidates)
        self.assertGreater(candidates["mirror_vid"][0][0], 0.99)

    @patch("services.matcher._fine_search")
    @patch("services.matcher._coarse_search_live")
    @patch("services.matcher.get_video_duration_sec", return_value=5.0)
    @patch("services.matcher.extract_frames_at_fps")
    def test_live_match_ranks_all_candidates_by_default(
        self,
        extract_frames,
        _duration,
        coarse_live,
        fine_search,
    ):
        extract_frames.return_value = [(self.frame, 0.0)]
        coarse_live.return_value = (
            {
                "Video_01": [(0.78, 1.0)],
                "Video_02": [(0.92, 4.0)],
            },
            {"Video_01": (0.78, 1.0), "Video_02": (0.92, 4.0)},
        )
        # Video_02 is evaluated first (higher coarse score) and wins over Video_01
        fine_search.side_effect = [
            (0.95, 4.0, "normal"),
            (0.80, 1.0, "normal"),
        ]

        result = match_query_clip_live(
            "query.mp4",
            {"Video_01": Path("Video_01.mp4"), "Video_02": Path("Video_02.mp4")},
        )

        self.assertTrue(result.matched)
        self.assertEqual(result.video_id, "Video_02")
        self.assertEqual(result.confidence, 0.95)
        self.assertFalse(coarse_live.call_args.kwargs["stop_on_first_hit"])

    def test_mask_mongo_uri_redacts_password(self):
        masked = config.mask_mongo_uri("mongodb+srv://alice:s3cr3t@cluster.example.net/clipmatch")
        self.assertIn("alice:***@cluster.example.net", masked)
        self.assertNotIn("s3cr3t", masked)

    @patch("services.matcher._evaluate_fine_candidates")
    @patch("services.matcher.get_video_duration_sec", return_value=2.0)
    @patch("services.matcher.extract_frames_at_fps")
    def test_match_query_clip_per_video_streams_one_video_at_a_time(
        self,
        extract_frames,
        _duration,
        eval_fine,
    ):
        import cv2

        extract_frames.return_value = [(self.frame, 0.0)]
        ok_match, buf_match = cv2.imencode(".png", (self.frame * 255.0).astype(np.uint8))
        ok_miss, buf_miss = cv2.imencode(".png", np.zeros((256, 256), dtype=np.uint8))
        self.assertTrue(ok_match and ok_miss)

        docs_by_video = {
            "Video_01": [{"video_id": "Video_01", "frame_data": buf_miss.tobytes(), "timestamp_sec": 0.0, "fps": 1}],
            "Video_02": [{"video_id": "Video_02", "frame_data": buf_match.tobytes(), "timestamp_sec": 3.0, "fps": 1}],
        }
        fetched_order = []

        def fetch_one(video_id: str):
            fetched_order.append(video_id)
            return docs_by_video[video_id]

        eval_fine.return_value = MatchResult(
            matched=True,
            video_id="Video_02",
            timestamp_sec=3.0,
            confidence=0.99,
        )

        result = match_query_clip_per_video(
            "query.mp4",
            ["Video_02", "Video_01"],
            fetch_one,
            {"Video_01": Path("Video_01.mp4"), "Video_02": Path("Video_02.mp4")},
        )

        self.assertTrue(result.matched)
        self.assertEqual(fetched_order, ["Video_01", "Video_02"])
        candidates = eval_fine.call_args.kwargs["candidates"]
        self.assertEqual(list(candidates.keys()), ["Video_02"])
        self.assertEqual(candidates["Video_02"][0][1], 3.0)


class MatchEndpointSecurityTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.upload_dir = Path(self.temp_dir.name) / "uploads"
        self.client = TestClient(app)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_match_auth_fail_closed_and_key_check(self):
        with (
            patch.object(config, "CLIPMATCH_API_KEY", ""),
            patch.object(config, "ALLOW_UNAUTHENTICATED", False),
        ):
            res = self.client.post(
                "/match",
                files={"file": ("clip.mp4", b"0" * 32, "video/mp4")},
            )
            self.assertEqual(res.status_code, 503)

        with (
            patch.object(config, "CLIPMATCH_API_KEY", "top-secret"),
            patch.object(config, "ALLOW_UNAUTHENTICATED", False),
        ):
            res_missing = self.client.post(
                "/match",
                files={"file": ("clip.mp4", b"0" * 32, "video/mp4")},
            )
            self.assertEqual(res_missing.status_code, 401)

            res_wrong = self.client.post(
                "/match",
                headers={"X-API-Key": "wrong"},
                files={"file": ("clip.mp4", b"0" * 32, "video/mp4")},
            )
            self.assertEqual(res_wrong.status_code, 401)

    def test_match_rejects_invalid_extension_empty_and_oversized(self):
        with (
            patch.object(config, "CLIPMATCH_API_KEY", "top-secret"),
            patch.object(config, "QUERY_UPLOAD_DIR", self.upload_dir),
            patch.object(config, "MAX_UPLOAD_BYTES", 16),
        ):
            headers = {"X-API-Key": "top-secret"}

            bad_ext = self.client.post(
                "/match",
                headers=headers,
                files={"file": ("notes.txt", b"hello", "text/plain")},
            )
            self.assertEqual(bad_ext.status_code, 415)

            empty = self.client.post(
                "/match",
                headers=headers,
                files={"file": ("clip.mp4", b"", "video/mp4")},
            )
            self.assertEqual(empty.status_code, 400)

            too_big = self.client.post(
                "/match",
                headers=headers,
                files={"file": ("clip.mp4", b"x" * 32, "video/mp4")},
            )
            self.assertEqual(too_big.status_code, 413)
            self.assertEqual(list(self.upload_dir.glob("*")), [])

    def test_match_rejects_non_video_bytes_and_cleans_up(self):
        with (
            patch.object(config, "CLIPMATCH_API_KEY", "top-secret"),
            patch.object(config, "QUERY_UPLOAD_DIR", self.upload_dir),
        ):
            spoofed = self.client.post(
                "/match",
                headers={"Authorization": "Bearer top-secret"},
                files={"file": ("fake.mp4", b"not-actually-a-video-stream" * 5, "video/mp4")},
            )
            self.assertEqual(spoofed.status_code, 415)
            self.assertEqual(list(self.upload_dir.glob("*")), [])

            corrupt_mp4 = self.client.post(
                "/match",
                headers={"Authorization": "Bearer top-secret"},
                files={"file": ("corrupt.mp4", b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64, "video/mp4")},
            )
            self.assertEqual(corrupt_mp4.status_code, 400)
            self.assertEqual(list(self.upload_dir.glob("*")), [])

    def test_match_succeeds_with_bearer_and_cleans_temp_file(self):
        mock_result = MatchResult(
            matched=True,
            video_id="Video_01",
            timestamp_sec=12.0,
            start_timestamp_sec=12.0,
            end_timestamp_sec=17.0,
            confidence=0.91,
            match_orientation="normal",
        )
        fake_async_db = _FakeDatabase().async_view()
        with (
            patch.object(config, "CLIPMATCH_API_KEY", "top-secret"),
            patch.object(config, "QUERY_UPLOAD_DIR", self.upload_dir),
            patch("routers.match.get_database", return_value=fake_async_db),
            patch("routers.match._validate_video_file"),
            patch("routers.match._fetch_coarse_video_ids", new=AsyncMock(return_value=["Video_01"])),
            patch("routers.match._fetch_db_video_paths", new=AsyncMock(return_value={"Video_01": Path("Video_01.mp4")})),
            patch("routers.match._run_matching", new=AsyncMock(return_value=mock_result)),
        ):
            res = self.client.post(
                "/match",
                headers={"Authorization": "Bearer top-secret"},
                files={"file": ("clip.mp4", b"valid-bytes", "video/mp4")},
            )
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["status"], "match_found")
            self.assertEqual(body["video_id"], "Video_01")
            self.assertEqual(list(self.upload_dir.glob("*")), [])

    def test_validate_video_file_enforces_duration_limit(self):
        from fastapi import HTTPException
        from unittest.mock import MagicMock
        from routers.match import _validate_video_file

        fake_mp4 = Path(self.temp_dir.name) / "long.mp4"
        fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00")

        cap = MagicMock()
        cap.isOpened.return_value = True
        cap.read.return_value = (True, np.zeros((16, 16, 3), dtype=np.uint8))
        cap.get.side_effect = lambda prop: {
            3: 640.0,   # CAP_PROP_FRAME_WIDTH
            4: 480.0,   # CAP_PROP_FRAME_HEIGHT
            5: 30.0,    # CAP_PROP_FPS
            7: 6000.0,  # CAP_PROP_FRAME_COUNT -> 200s
        }.get(prop, 0.0)

        with (
            patch("services.ingestion.cv2.VideoCapture", return_value=cap),
            patch.object(config, "MAX_QUERY_DURATION_SEC", 120.0),
        ):
            with self.assertRaises(HTTPException) as ctx:
                _validate_video_file(fake_mp4)
            self.assertEqual(ctx.exception.status_code, 413)
            cap.release.assert_called_once()

    def test_health_does_not_leak_internal_exception(self):
        with patch("main.get_database", side_effect=RuntimeError("internal-host:27017 auth error")):
            res = self.client.get("/health")
            self.assertEqual(res.status_code, 503)
            self.assertNotIn("internal-host", res.text)
            self.assertEqual(res.json()["detail"], "Database connectivity check failed.")

    def test_api_match_alias_and_ui_serving(self):
        mock_result = MatchResult(
            matched=False,
        )
        fake_async_db = _FakeDatabase().async_view()
        with (
            patch.object(config, "CLIPMATCH_API_KEY", "top-secret"),
            patch.object(config, "QUERY_UPLOAD_DIR", self.upload_dir),
            patch("routers.match.get_database", return_value=fake_async_db),
            patch("routers.match._validate_video_file"),
            patch("routers.match._fetch_coarse_video_ids", new=AsyncMock(return_value=["Video_01"])),
            patch("routers.match._fetch_db_video_paths", new=AsyncMock(return_value={"Video_01": Path("Video_01.mp4")})),
            patch("routers.match._run_matching", new=AsyncMock(return_value=mock_result)),
        ):
            res = self.client.post(
                "/api/match",
                headers={"X-API-Key": "top-secret"},
                files={"file": ("clip.mp4", b"valid-bytes", "video/mp4")},
            )
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["status"], "no_match")
            self.assertIn("processing_time", body)

        ui_res = self.client.get("/ui/index.html")
        self.assertEqual(ui_res.status_code, 200)
        self.assertIn("CLIPMATCH", ui_res.text)

    def test_match_filters_private_references_by_owner_while_preserving_legacy_public(self):
        fake_sync_db = _FakeDatabase()
        fake_sync_db["videos"].insert_one(
            {"video_id": "Alice_Private", "owner": "alice", "visibility": "private", "status": "ready"}
        )
        fake_sync_db["videos"].insert_one(
            {"video_id": "Alice_Public", "owner": "alice", "visibility": "public", "status": "ready"}
        )
        fake_sync_db["videos"].insert_one(
            {"video_id": "Pending_Ref", "owner": "bob", "visibility": "public", "status": "queued"}
        )
        fake_async_db = fake_sync_db.async_view()
        tokens_json = (
            '{"alice-key": {"user_id": "alice", "roles": ["uploader", "reader"]}, '
            '"bob-key": {"user_id": "bob", "roles": ["reader"]}}'
        )
        with (
            patch.object(config, "CLIPMATCH_API_KEY", ""),
            patch.object(config, "CLIPMATCH_USER_TOKENS", tokens_json),
            patch("routers.match.get_database", return_value=fake_async_db),
            patch("routers.match._validate_video_file"),
            patch(
                "routers.match._fetch_coarse_video_ids",
                new=AsyncMock(return_value=["Video_01", "Alice_Private", "Alice_Public", "Pending_Ref"]),
            ),
            patch("routers.match._fetch_db_video_paths", new=AsyncMock(return_value={})),
            patch("routers.match._run_matching", new=AsyncMock(return_value=MatchResult(matched=False))) as run_mock,
        ):
            bob_res = self.client.post(
                "/match",
                headers={"X-API-Key": "bob-key"},
                files={"file": ("clip.mp4", b"valid-bytes", "video/mp4")},
            )
            self.assertEqual(bob_res.status_code, 200)
            # Bob sees legacy 'Video_01' (200-video dataset) + 'Alice_Public', NOT 'Alice_Private' or 'Pending_Ref'
            self.assertEqual(run_mock.call_args.args[1], ["Video_01", "Alice_Public"])

            alice_res = self.client.post(
                "/match",
                headers={"X-API-Key": "alice-key"},
                files={"file": ("clip.mp4", b"valid-bytes", "video/mp4")},
            )
            self.assertEqual(alice_res.status_code, 200)
            self.assertEqual(run_mock.call_args.args[1], ["Video_01", "Alice_Private", "Alice_Public"])


class _InMemoryCursor:
    def __init__(self, rows: list[dict]):
        self._rows = list(rows)

    def sort(self, key: str, direction: int = 1):
        self._rows = sorted(self._rows, key=lambda r: r.get(key, 0), reverse=(direction < 0))
        return self

    def __iter__(self):
        return iter(self._rows)

    async def to_list(self, length=None):
        return list(self._rows)


class _InMemoryCollection:
    def __init__(self):
        self.docs: list[dict] = []

    def create_index(self, *args, **kwargs):
        return None

    @staticmethod
    def _matches(doc: dict, query: dict) -> bool:
        for k, v in query.items():
            if k == "$or":
                if not any(_InMemoryCollection._matches(doc, sub) for sub in v):
                    return False
                continue
            val = doc.get(k)
            if isinstance(v, dict):
                if "$ne" in v and val == v["$ne"]:
                    return False
                if "$in" in v and val not in v["$in"]:
                    return False
                if "$gt" in v and not (val is not None and val > v["$gt"]):
                    return False
            elif val != v:
                return False
        return True

    def find_one(self, query: dict, projection=None):
        for d in self.docs:
            if self._matches(d, query):
                return dict(d)
        return None

    def find(self, query: dict, projection=None):
        return _InMemoryCursor([dict(d) for d in self.docs if self._matches(d, query)])

    def count_documents(self, query: dict) -> int:
        return sum(1 for d in self.docs if self._matches(d, query))

    def distinct(self, field: str, filt: dict | None = None) -> list:
        seen = []
        for d in self.docs:
            if filt and not self._matches(d, filt):
                continue
            val = d.get(field)
            if val not in seen:
                seen.append(val)
        return seen

    def insert_one(self, doc: dict):
        self.docs.append(dict(doc))

    def insert_many(self, docs: list[dict], ordered=False):
        for d in docs:
            self.docs.append(dict(d))

    def bulk_write(self, ops, ordered=False):
        for op in ops:
            filt = op._filter
            doc = dict(op._doc)
            self.update_one(filt, {"$set": doc}, upsert=op._upsert)

    def update_one(self, filt: dict, update: dict, upsert: bool = False):
        target = None
        for d in self.docs:
            if self._matches(d, filt):
                target = d
                break
        if target is None:
            if not upsert:
                return
            target = dict(filt)
            for k, v in update.get("$setOnInsert", {}).items():
                target[k] = v
            self.docs.append(target)
        for k, v in update.get("$set", {}).items():
            target[k] = v
        for k in update.get("$unset", {}):
            target.pop(k, None)
        for k, v in update.get("$inc", {}).items():
            target[k] = target.get(k, 0) + v

    def delete_one(self, query: dict):
        from types import SimpleNamespace
        for idx, d in enumerate(self.docs):
            if self._matches(d, query):
                del self.docs[idx]
                return SimpleNamespace(deleted_count=1)
        return SimpleNamespace(deleted_count=0)

    def delete_many(self, query: dict):
        from types import SimpleNamespace
        before = len(self.docs)
        self.docs[:] = [d for d in self.docs if not self._matches(d, query)]
        return SimpleNamespace(deleted_count=before - len(self.docs))

    def aggregate(self, pipeline: list[dict]):
        rows = list(self.docs)
        for stage in pipeline:
            if "$match" in stage:
                rows = [d for d in rows if self._matches(d, stage["$match"])]
            elif "$group" in stage:
                spec = stage["$group"]
                key_expr = spec["_id"]
                grouped: dict = {}
                for d in rows:
                    gkey = None if key_expr is None else d.get(key_expr.lstrip("$"))
                    bucket = grouped.setdefault(
                        gkey,
                        {"_id": gkey, "frame_count": 0, "count": 0, "max_ts": 0.0, "total_bytes": 0},
                    )
                    bucket["frame_count"] += 1
                    bucket["count"] += 1
                    bucket["max_ts"] = max(bucket["max_ts"], float(d.get("timestamp_sec") or 0.0))
                    bucket["total_bytes"] += int(d.get("file_size_bytes") or 0)
                rows = list(grouped.values())
        return _InMemoryCursor(rows)


class _AsyncCollectionProxy:
    def __init__(self, sync_col: _InMemoryCollection):
        self._col = sync_col

    async def count_documents(self, query: dict) -> int:
        return self._col.count_documents(query)

    async def distinct(self, field: str, filt: dict | None = None) -> list:
        return self._col.distinct(field, filt)

    async def find_one(self, query: dict, projection=None):
        return self._col.find_one(query, projection)

    def find(self, query: dict, projection=None):
        return self._col.find(query, projection)

    def aggregate(self, pipeline: list[dict]):
        return self._col.aggregate(pipeline)

    async def delete_many(self, query: dict):
        return self._col.delete_many(query)


class _FakeDatabase:
    def __init__(self):
        self.collections = {
            "frames": _InMemoryCollection(),
            "videos": _InMemoryCollection(),
            "ingestion_jobs": _InMemoryCollection(),
        }

    def __getitem__(self, name: str):
        return self.collections.setdefault(name, _InMemoryCollection())

    def list_collection_names(self):
        return list(self.collections.keys())

    def async_view(self) -> dict[str, _AsyncCollectionProxy]:
        return {k: _AsyncCollectionProxy(v) for k, v in self.collections.items()}


class ReferencesEndpointTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.db_dir = self.root / "db_videos"
        self.frames_dir = self.root / "processed_frames"
        self.upload_dir = self.root / "uploads"
        self.object_dir = self.root / "object_storage"
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.object_dir.mkdir(parents=True, exist_ok=True)

        self.sample_video = self.root / "Sample Ref!.mp4"
        frames = [
            _make_distinct_frame(sec, sub, seed_offset=0)
            for sec in range(2)
            for sub in range(32)
        ]
        _write_synthetic_video(self.sample_video, frames, fps=32.0)
        self.sample_bytes = self.sample_video.read_bytes()

        self.fake_sync_db = _FakeDatabase()
        self.fake_async_db = self.fake_sync_db.async_view()
        self.client = TestClient(app)

    def tearDown(self):
        worker = getattr(app.state, "ingestion_worker", None)
        if worker is not None:
            worker.shutdown(wait=True)
            app.state.ingestion_worker = None
        self.temp_dir.cleanup()

    def test_references_requires_auth(self):
        with (
            patch.object(config, "CLIPMATCH_API_KEY", "top-secret"),
            patch.object(config, "CLIPMATCH_USER_TOKENS", ""),
            patch.object(config, "ALLOW_UNAUTHENTICATED", False),
        ):
            res = self.client.get("/api/references")
            self.assertEqual(res.status_code, 401)

    def test_dynamic_queued_upload_idempotency_visibility_and_delete_cleanup(self):
        from services.jobs import BackgroundIngestionWorker
        from services.storage import LocalObjectStorage
        from services.store import MongoFeatureStore

        storage = LocalObjectStorage(root_dir=self.object_dir)
        store = MongoFeatureStore(
            db=self.fake_sync_db,
            db_videos_dir=self.db_dir,
            processed_frames_dir=self.frames_dir,
            object_storage=storage,
        )
        worker = BackgroundIngestionWorker(store=store, object_storage=storage)
        app.state.ingestion_worker = worker

        tokens_json = (
            '{"alice-key": {"user_id": "alice", "roles": ["uploader", "reader"]}, '
            '"bob-key": {"user_id": "bob", "roles": ["reader"]}}'
        )
        with (
            patch.object(config, "CLIPMATCH_API_KEY", "admin-key"),
            patch.object(config, "CLIPMATCH_USER_TOKENS", tokens_json),
            patch.object(config, "DB_VIDEOS_DIR", self.db_dir),
            patch.object(config, "PROCESSED_FRAMES_DIR", self.frames_dir),
            patch.object(config, "QUERY_UPLOAD_DIR", self.upload_dir),
            patch.object(config, "OBJECT_STORAGE_DIR", self.object_dir),
            patch("routers.references.get_database", return_value=self.fake_async_db),
            patch("routers.references.get_sync_database", return_value=self.fake_sync_db),
        ):
            # 1. Reader-only user Bob cannot submit reference video (403)
            forbidden = self.client.post(
                "/api/references",
                headers={"X-API-Key": "bob-key"},
                data={"visibility": "private"},
                files={"video": ("Sample Ref!.mp4", self.sample_bytes, "video/mp4")},
            )
            self.assertEqual(forbidden.status_code, 403)

            # 2. Uploader Alice submits valid MP4 -> 202 queued; original stored in ObjectStorage, not MongoDB
            up = self.client.post(
                "/api/references",
                headers={"X-API-Key": "alice-key"},
                data={"visibility": "private"},
                files={"video": ("Sample Ref!.mp4", self.sample_bytes, "video/mp4")},
            )
            self.assertEqual(up.status_code, 202)
            up_body = up.json()
            self.assertEqual(up_body["video_id"], "Sample_Ref")
            self.assertEqual(up_body["owner"], "alice")
            self.assertEqual(up_body["visibility"], "private")
            self.assertFalse(up_body["idempotent"])

            job_id = up_body["job_id"]
            worker.wait_for_job(job_id, timeout=15.0)

            # Original video stored in ObjectStorage, NEVER in MongoDB videos doc, and NOT in db_videos
            video_doc = store.get_video_record("Sample_Ref")
            self.assertEqual(video_doc["status"], "ready")
            self.assertGreater(video_doc["frame_count"], 0)
            self.assertTrue(storage.exists(video_doc["storage_key"]))
            self.assertFalse((self.db_dir / "Sample_Ref.mp4").exists())
            self.assertNotIn("video_bytes", video_doc)

            # Job endpoint reports succeeded
            job_res = self.client.get(
                f"/api/references/jobs/{job_id}",
                headers={"X-API-Key": "alice-key"},
            )
            self.assertEqual(job_res.status_code, 200)
            self.assertEqual(job_res.json()["job"]["status"], "succeeded")

            # 3. Re-submitting identical checksum by Alice is idempotent (no duplicate video/frame/job docs)
            frame_count_before = self.fake_sync_db["frames"].count_documents({"video_id": "Sample_Ref"})
            dup = self.client.post(
                "/api/references",
                headers={"X-API-Key": "alice-key"},
                data={"visibility": "private"},
                files={"video": ("Retry_Name.mp4", self.sample_bytes, "video/mp4")},
            )
            self.assertEqual(dup.status_code, 200)
            self.assertTrue(dup.json()["idempotent"])
            self.assertEqual(dup.json()["video_id"], "Sample_Ref")
            self.assertEqual(
                self.fake_sync_db["frames"].count_documents({"video_id": "Sample_Ref"}),
                frame_count_before,
            )

            # 4. Private visibility: Bob cannot see or delete Alice's private video
            bob_list = self.client.get("/api/references", headers={"X-API-Key": "bob-key"})
            self.assertEqual(bob_list.status_code, 200)
            self.assertEqual(bob_list.json()["videos"], [])

            bob_get = self.client.get("/api/references/Sample_Ref", headers={"X-API-Key": "bob-key"})
            self.assertEqual(bob_get.status_code, 403)

            alice_list = self.client.get("/api/references", headers={"X-API-Key": "alice-key"})
            self.assertEqual(alice_list.status_code, 200)
            self.assertEqual(len(alice_list.json()["videos"]), 1)
            self.assertEqual(alice_list.json()["videos"][0]["status"], "ready")

            # 5. Invalid traversal video_id rejected (400)
            bad_del = self.client.delete("/api/references/bad$id", headers={"X-API-Key": "alice-key"})
            self.assertEqual(bad_del.status_code, 400)

            # 6. Alice deletes her video -> frames, videos, jobs, PNG cache & ObjectStorage all cleaned
            del_res = self.client.delete("/api/references/Sample_Ref", headers={"X-API-Key": "alice-key"})
            self.assertEqual(del_res.status_code, 200)
            self.assertEqual(del_res.json()["deleted_frames"], frame_count_before)
            self.assertEqual(del_res.json()["deleted_object"], 1)
            self.assertFalse(storage.exists(video_doc["storage_key"]))
            self.assertFalse((self.frames_dir / "Sample_Ref").exists())
            self.assertEqual(self.fake_sync_db["ingestion_jobs"].count_documents({"video_id": "Sample_Ref"}), 0)

            # 7. Deleting missing reference returns 404
            miss_del = self.client.delete("/api/references/Sample_Ref", headers={"X-API-Key": "alice-key"})
            self.assertEqual(miss_del.status_code, 404)

    def test_references_validates_magic_bytes_duration_quota_and_retry(self):
        from services.jobs import BackgroundIngestionWorker
        from services.storage import LocalObjectStorage
        from services.store import MongoFeatureStore

        storage = LocalObjectStorage(root_dir=self.object_dir)
        store = MongoFeatureStore(
            db=self.fake_sync_db,
            db_videos_dir=self.db_dir,
            processed_frames_dir=self.frames_dir,
            object_storage=storage,
        )
        worker = BackgroundIngestionWorker(store=store, object_storage=storage)
        app.state.ingestion_worker = worker

        with (
            patch.object(config, "CLIPMATCH_API_KEY", "admin-key"),
            patch.object(config, "CLIPMATCH_USER_TOKENS", ""),
            patch.object(config, "DB_VIDEOS_DIR", self.db_dir),
            patch.object(config, "PROCESSED_FRAMES_DIR", self.frames_dir),
            patch.object(config, "QUERY_UPLOAD_DIR", self.upload_dir),
            patch.object(config, "OBJECT_STORAGE_DIR", self.object_dir),
            patch.object(config, "INGESTION_MAX_RETRIES", 2),
            patch("routers.references.get_database", return_value=self.fake_async_db),
            patch("routers.references.get_sync_database", return_value=self.fake_sync_db),
        ):
            headers = {"X-API-Key": "admin-key"}

            # 1. Reject spoofed non-MP4 magic bytes -> 415
            spoofed = self.client.post(
                "/api/references",
                headers=headers,
                files={"video": ("spoofed.mp4", b"NOT_A_VALID_MP4_HEADER_BYTES", "video/mp4")},
            )
            self.assertEqual(spoofed.status_code, 415)

            # 2. Reject over-duration upload -> 413
            with patch.object(config, "MAX_REFERENCE_DURATION_SEC", 1.0):
                too_long = self.client.post(
                    "/api/references",
                    headers=headers,
                    files={"video": ("Long_Ref.mp4", self.sample_bytes, "video/mp4")},
                )
                self.assertEqual(too_long.status_code, 413)

            # 3. Reject when user exceeds count quota -> 429
            with patch.object(config, "MAX_USER_REFERENCE_COUNT", 0):
                # 0 disables limit; test with 1 after inserting 1 existing doc
                pass
            with patch.object(config, "MAX_USER_REFERENCE_BYTES", 10):
                over_quota = self.client.post(
                    "/api/references",
                    headers=headers,
                    files={"video": ("Quota_Ref.mp4", self.sample_bytes, "video/mp4")},
                )
                self.assertEqual(over_quota.status_code, 429)

            # 4. Simulated extraction failure -> failed state -> retry -> ready without duplicate frames
            with patch(
                "services.ingestion.DiskMongoReferenceIngestor._extract_rate",
                side_effect=RuntimeError("transient decode failure"),
            ):
                fail_up = self.client.post(
                    "/api/references",
                    headers=headers,
                    data={"visibility": "public"},
                    files={"video": ("Retry_Ref.mp4", self.sample_bytes, "video/mp4")},
                )
                self.assertEqual(fail_up.status_code, 202)
                job_id = fail_up.json()["job_id"]
                worker.wait_for_job(job_id, timeout=15.0)

            failed_doc = store.get_video_record("Retry_Ref")
            self.assertEqual(failed_doc["status"], "failed")
            self.assertIn("transient decode failure", failed_doc["error_message"])
            failed_job = worker.get_job(job_id)
            self.assertEqual(failed_job["status"], "failed")
            self.assertEqual(failed_job["attempt"], 2)

            # Retry succeeds and produces exact unique coarse frames
            retry_res = self.client.post("/api/references/Retry_Ref/retry", headers=headers)
            self.assertEqual(retry_res.status_code, 202)
            worker.wait_for_job(retry_res.json()["job_id"], timeout=15.0)

            ready_doc = store.get_video_record("Retry_Ref")
            self.assertEqual(ready_doc["status"], "ready")
            self.assertEqual(ready_doc["retry_count"], 1)
            self.assertEqual(ready_doc["frame_count"], 2)
            self.assertEqual(self.fake_sync_db["frames"].count_documents({"video_id": "Retry_Ref"}), 2)

            # Retrying a 'ready' video returns 409 Conflict
            conflict_retry = self.client.post("/api/references/Retry_Ref/retry", headers=headers)
            self.assertEqual(conflict_retry.status_code, 409)


class IngestionSafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.videos_dir = self.root / "db_videos"
        self.frames_dir = self.root / "processed_frames"
        self.videos_dir.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_compute_sha256_and_cleanup_processed_frames(self):
        import hashlib
        import ingest

        sample = self.root / "sample.bin"
        payload = b"abc" * 5000
        sample.write_bytes(payload)
        self.assertEqual(
            ingest.compute_file_sha256(sample, chunk_size=64),
            hashlib.sha256(payload).hexdigest(),
        )

        target = self.frames_dir / "Video_01" / "1fps"
        target.mkdir(parents=True, exist_ok=True)
        (target / "frame_00000000.png").write_bytes(b"png")
        ingest.cleanup_processed_frames("Video_01", processed_frames_dir=self.frames_dir)
        self.assertFalse((self.frames_dir / "Video_01").exists())

    def test_ingest_skips_duplicate_sha256_and_cleans_stale_pngs_on_force(self):
        from unittest.mock import MagicMock
        import ingest

        (self.videos_dir / "Video_111.mp4").write_bytes(b"duplicate-content")
        (self.videos_dir / "Video_114.mp4").write_bytes(b"duplicate-content")
        stale_dir = self.frames_dir / "Video_111" / "1fps"
        stale_dir.mkdir(parents=True, exist_ok=True)
        stale_png = stale_dir / "stale.png"
        stale_png.write_bytes(b"old")

        fake_db = _FakeDatabase()
        fake_client = MagicMock()
        fake_client.__getitem__.return_value = fake_db

        with (
            patch.object(config, "DB_VIDEOS_DIR", self.videos_dir),
            patch.object(config, "PROCESSED_FRAMES_DIR", self.frames_dir),
            patch.object(config, "QUERY_UPLOAD_DIR", self.root / "uploads"),
            patch("ingest.pymongo.MongoClient", return_value=fake_client),
            patch("ingest._ingest_video", return_value=5) as ingest_vid_mock,
            patch(
                "ingest.build_video_metadata",
                side_effect=lambda p, vid, sha, cnt: {
                    "video_id": vid,
                    "checksum": sha,
                    "sha256": sha,
                    "filename": p.name,
                    "frame_count": cnt,
                },
            ),
        ):
            ingest.ingest(self.videos_dir, force=True)

        self.assertFalse(stale_png.exists())
        ingest_vid_mock.assert_called_once()
        stored_videos = {d["video_id"]: d for d in fake_db["videos"].docs}
        self.assertEqual(list(stored_videos.keys()), ["Video_111"])
        self.assertNotIn("video_bytes", stored_videos["Video_111"])

    def test_ensure_ingestion_indexes_handles_legacy_index_conflict(self):
        from unittest.mock import MagicMock
        from pymongo.errors import OperationFailure
        import ingest

        frames_col = MagicMock()
        frames_col.create_index.side_effect = [
            "ok1",
            "ok2",
            OperationFailure("Index already exists with different options"),
            "ok3",
        ]
        videos_col = MagicMock()
        fake_db = {"frames": frames_col, "videos": videos_col}

        ingest.ensure_ingestion_indexes(fake_db)
        self.assertEqual(frames_col.create_index.call_count, 4)
        self.assertEqual(videos_col.create_index.call_count, 4)


def _make_distinct_frame(sec_idx: int, sub_idx: int, seed_offset: int, size: int = 64) -> np.ndarray:
    """Create a deterministic BGR frame with high spatial variance and unique per-second structure."""
    y = np.linspace(0, 1, size, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, size, dtype=np.float32)[None, :]
    freq_x = 1.5 + ((seed_offset * 3 + sec_idx) % 5) * 0.9
    freq_y = 1.2 + ((seed_offset * 2 + sec_idx * 2) % 5) * 0.8
    phase = 0.4 * seed_offset + 0.7 * sec_idx + 0.02 * sub_idx
    if seed_offset % 3 == 0:
        pattern = 0.5 + 0.45 * np.sin(2.0 * np.pi * (freq_x * x + freq_y * y) + phase)
    elif seed_offset % 3 == 1:
        pattern = 0.5 + 0.45 * np.cos(2.0 * np.pi * (freq_x * (x - y) + phase))
    else:
        pattern = 0.5 + 0.45 * np.sin(2.0 * np.pi * freq_x * x + phase) * np.cos(
            2.0 * np.pi * freq_y * y - phase
        )
    gray = np.clip(pattern * 255.0, 0, 255).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


def _write_synthetic_video(path: Path, frames: list[np.ndarray], fps: float = 32.0) -> None:
    """Write BGR frames to an MP4 file for non-destructive integration testing."""
    import cv2

    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Unable to open VideoWriter for {path}")
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


class BaselineValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.db_dir = self.root / "db_videos"
        self.queries_dir = self.root / "test_queries"
        (self.queries_dir / "positive").mkdir(parents=True, exist_ok=True)
        (self.queries_dir / "negative").mkdir(parents=True, exist_ok=True)
        self.db_dir.mkdir(parents=True, exist_ok=True)

        self.fps = 32
        self.vid_a_frames = [
            _make_distinct_frame(sec, sub, seed_offset=0)
            for sec in range(4)
            for sub in range(self.fps)
        ]
        self.vid_b_frames = [
            _make_distinct_frame(sec, sub, seed_offset=1)
            for sec in range(4)
            for sub in range(self.fps)
        ]
        self.neg_frames = [
            _make_distinct_frame(sec, sub, seed_offset=2)
            for sec in range(2)
            for sub in range(self.fps)
        ]
        # Exact 2-second clip sliced from Video_02 starting at t=1.0s
        self.pos_frames = self.vid_b_frames[self.fps : 3 * self.fps]

        self.vid_a_path = self.db_dir / "Video_01.mp4"
        self.vid_b_path = self.db_dir / "Video_02.mp4"
        self.pos_query_path = self.queries_dir / "positive" / "positive1_Video_02_1-3.mp4"
        self.neg_query_path = self.queries_dir / "negative" / "negative_1.mp4"

        _write_synthetic_video(self.vid_a_path, self.vid_a_frames, fps=float(self.fps))
        _write_synthetic_video(self.vid_b_path, self.vid_b_frames, fps=float(self.fps))
        _write_synthetic_video(self.pos_query_path, self.pos_frames, fps=float(self.fps))
        _write_synthetic_video(self.neg_query_path, self.neg_frames, fps=float(self.fps))

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_end_to_end_positive_and_source_identification_live(self):
        db_paths = {"Video_01": self.vid_a_path, "Video_02": self.vid_b_path}
        with (
            patch("services.matcher.extract_stored_frames_from_db", side_effect=FileNotFoundError),
            patch("services.matcher.extract_stored_frames_at_fps", side_effect=FileNotFoundError),
            patch("services.matcher.NCC_COARSE_THRESHOLD", 0.65),
            patch("services.matcher.NCC_FINE_THRESHOLD", 0.70),
        ):
            result = match_query_clip_live(self.pos_query_path, db_paths, method="standard")

        self.assertTrue(result.matched)
        self.assertEqual(result.video_id, "Video_02")
        self.assertLessEqual(abs(result.start_timestamp_sec - 1.0), 0.25)
        self.assertGreaterEqual(result.confidence, 0.90)

    def test_end_to_end_positive_per_video_pipeline(self):
        import cv2
        from services.frame_extractor import extract_frames_at_fps

        docs_by_vid: dict[str, list[dict]] = {}
        for vid, path in [("Video_01", self.vid_a_path), ("Video_02", self.vid_b_path)]:
            coarse = extract_frames_at_fps(path, 1)
            docs = []
            for frame_arr, ts in coarse:
                ok, buf = cv2.imencode(".png", (frame_arr * 255.0).astype(np.uint8))
                self.assertTrue(ok)
                docs.append(
                    {"video_id": vid, "frame_data": buf.tobytes(), "timestamp_sec": ts, "fps": 1}
                )
            docs_by_vid[vid] = docs

        with (
            patch("services.matcher.NCC_COARSE_THRESHOLD", 0.65),
            patch("services.matcher.NCC_FINE_THRESHOLD", 0.70),
        ):
            result = match_query_clip_per_video(
                self.pos_query_path,
                ["Video_01", "Video_02"],
                lambda vid: docs_by_vid[vid],
                {"Video_01": self.vid_a_path, "Video_02": self.vid_b_path},
            )

        self.assertTrue(result.matched)
        self.assertEqual(result.video_id, "Video_02")
        self.assertLessEqual(abs(result.start_timestamp_sec - 1.0), 0.25)
        self.assertGreaterEqual(result.confidence, 0.90)

    def test_end_to_end_known_negative_returns_no_match(self):
        db_paths = {"Video_01": self.vid_a_path, "Video_02": self.vid_b_path}
        with (
            patch("services.matcher.extract_stored_frames_from_db", side_effect=FileNotFoundError),
            patch("services.matcher.extract_stored_frames_at_fps", side_effect=FileNotFoundError),
            patch("services.matcher.NCC_COARSE_THRESHOLD", 0.65),
            patch("services.matcher.NCC_FINE_THRESHOLD", 0.70),
        ):
            result = match_query_clip_live(self.neg_query_path, db_paths, method="standard")

        self.assertFalse(result.matched)
        self.assertEqual(result.video_id, "")

    def test_duplicate_ingestion_force_false_and_index_directory(self):
        from unittest.mock import MagicMock
        import ingest
        from routers.references import _index_directory_sync

        # 1. ingest(..., force=False) skips already-ingested video_id without re-extracting
        frames_col = MagicMock()
        frames_col.count_documents.return_value = 10
        videos_col = MagicMock()
        videos_col.find_one.return_value = None
        fake_db = {"frames": frames_col, "videos": videos_col}
        fake_client = MagicMock()
        fake_client.__getitem__.return_value = fake_db

        with (
            patch("ingest.pymongo.MongoClient", return_value=fake_client),
            patch("ingest._ingest_video") as ingest_vid_mock,
        ):
            ingest.ingest(self.db_dir, force=False)
        ingest_vid_mock.assert_not_called()

        # 2. _index_directory_sync skips existing video_id and duplicate SHA-256 file
        dup_path = self.db_dir / "Video_02_dup.mp4"
        dup_path.write_bytes(self.vid_b_path.read_bytes())

        vid_b_hash = ingest.compute_file_sha256(self.vid_b_path)
        idx_db = _FakeDatabase()
        idx_db["frames"].insert_one({"video_id": "Video_01", "fps": 1, "timestamp_sec": 0.0})
        idx_db["frames"].insert_one({"video_id": "Video_02", "fps": 1, "timestamp_sec": 0.0})
        idx_db["videos"].insert_one({"video_id": "Video_02", "checksum": vid_b_hash, "sha256": vid_b_hash})

        with (
            patch.object(config, "DB_VIDEOS_DIR", self.db_dir),
            patch.object(config, "PROCESSED_FRAMES_DIR", self.root / "processed"),
            patch.object(config, "QUERY_UPLOAD_DIR", self.root / "uploads"),
            patch("routers.references.get_sync_database", return_value=idx_db),
            patch("services.ingestion.extract_and_store_video_frames", return_value=0) as extract_mock,
        ):
            summary = _index_directory_sync()

        self.assertTrue(summary["success"])
        self.assertEqual(summary["indexed"], [])
        self.assertEqual(summary["skipped"], ["Video_01", "Video_02", "Video_02_dup"])
        self.assertEqual(summary["failed"], [])
        extract_mock.assert_not_called()

    def test_invalid_inputs_api_and_ncc_edge_cases(self):
        from services.ncc import patch_pass_ratio

        # Mismatched shapes and flat frames return 0.0 safely
        self.assertEqual(patch_pass_ratio(np.ones((64, 64), np.float32), np.ones((32, 32), np.float32)), 0.0)
        self.assertEqual(ncc_score(np.ones((64, 64), np.float32), np.ones((64, 64), np.float32)), 0.0)

        from services.frame_extractor import extract_frames_at_fps

        # Missing/unreadable query file raises IOError cleanly; empty frame extraction returns matched=False
        with self.assertRaises(IOError):
            extract_frames_at_fps(self.root / "missing.mp4", 1)

        with patch("services.matcher.extract_frames_at_fps", return_value=[]):
            empty_res = match_query_clip_per_video(
                self.root / "empty.mp4",
                ["Video_01"],
                lambda _vid: [],
                {"Video_01": self.vid_a_path},
            )
            self.assertFalse(empty_res.matched)

        client = TestClient(app)
        upload_dir = self.root / "uploads"
        with (
            patch.object(config, "CLIPMATCH_API_KEY", "top-secret"),
            patch.object(config, "QUERY_UPLOAD_DIR", upload_dir),
            patch.object(config, "MAX_REFERENCE_UPLOAD_BYTES", 16),
        ):
            headers = {"X-API-Key": "top-secret"}

            # Disallowed content-type even with .mp4 extension -> 415
            bad_mime = client.post(
                "/match",
                headers=headers,
                files={"file": ("clip.mp4", b"0" * 32, "text/plain")},
            )
            self.assertEqual(bad_mime.status_code, 415)

            # Invalid reference filename -> 400
            bad_ref_name = client.post(
                "/api/references",
                headers=headers,
                files={"video": ("___!.mp4", b"0" * 8, "video/mp4")},
            )
            self.assertEqual(bad_ref_name.status_code, 400)

            # Oversized reference upload -> 413 with cleanup
            big_ref = client.post(
                "/api/references",
                headers=headers,
                files={"video": ("Valid_Ref.mp4", b"0" * 32, "video/mp4")},
            )
            self.assertEqual(big_ref.status_code, 413)
            self.assertEqual(list(upload_dir.glob("*")), [])

    def test_benchmark_parsing_metrics_and_smoke_run(self):
        import json
        import benchmark

        available = ["Video_01", "Video_12", "Video_126", "Video_200"]
        self.assertEqual(
            benchmark.parse_ground_truth_from_name("positive/positive1_Video_01_0-35-0.mp4", available),
            (True, "Video_01", None, None),
        )
        self.assertEqual(
            benchmark.parse_ground_truth_from_name("positive/positive18_Video_126_17_0-32.mp4", available),
            (True, "Video_126", None, None),
        )
        self.assertEqual(
            benchmark.parse_ground_truth_from_name("positive/positive25Video_200_0-12-0.mp4", available),
            (True, "Video_200", None, None),
        )
        self.assertEqual(
            benchmark.parse_ground_truth_from_name("negative/negative_1.mp4", available),
            (False, None, None, None),
        )
        self.assertEqual(
            benchmark.parse_ground_truth_from_name("Video_12(0_10-0_25).mp4", available),
            (True, "Video_12", 10.0, 25.0),
        )

        sweep_csv = self.root / "sweep.csv"
        details_csv = self.root / "details.csv"
        summary_json = self.root / "summary.json"
        with (
            patch("benchmark.extract_stored_frames_from_db", side_effect=FileNotFoundError),
            patch("benchmark.extract_stored_frames_at_fps", side_effect=FileNotFoundError),
            patch("benchmark.NCC_COARSE_THRESHOLD", 0.65),
            patch("benchmark.NCC_FINE_THRESHOLD", 0.70),
        ):
            summary = benchmark.run_benchmark(
                queries_dir=self.queries_dir,
                db_videos_dir=self.db_dir,
                method="standard",
                output_sweep_csv=sweep_csv,
                output_details_csv=details_csv,
                use_configured_thresholds=True,
                output_summary_json=summary_json,
            )

        self.assertIsNotNone(summary)
        self.assertEqual(summary["dataset_videos"], 2)
        self.assertGreater(summary["dataset_duration_sec"], 7.0)
        self.assertEqual(summary["evaluated_queries"], 2)
        baseline = summary["configured_baseline"]
        self.assertEqual(baseline["true_positives"], 1)
        self.assertEqual(baseline["true_negatives"], 1)
        self.assertEqual(baseline["false_positives"], 0)
        self.assertEqual(baseline["false_negatives"], 0)
        self.assertEqual(baseline["specificity"], 1.0)
        self.assertEqual(baseline["timestamp_labelled_queries"], 0)
        self.assertTrue(details_csv.is_file() and sweep_csv.is_file() and summary_json.is_file())
        parsed_json = json.loads(summary_json.read_text(encoding="utf-8"))
        self.assertGreater(parsed_json["max_peak_rss_mb"], 0.0)
        self.assertGreater(parsed_json["max_peak_traced_mb"], 0.0)


class StandaloneEngineArchitectureTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.db_dir = self.root / "db_videos"
        self.frames_dir = self.root / "processed_frames"
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)

        self.fps = 32
        self.vid_a_frames = [
            _make_distinct_frame(sec, sub, seed_offset=0)
            for sec in range(4)
            for sub in range(self.fps)
        ]
        self.vid_b_frames = [
            _make_distinct_frame(sec, sub, seed_offset=1)
            for sec in range(4)
            for sub in range(self.fps)
        ]
        self.pos_frames = self.vid_b_frames[self.fps : 3 * self.fps]
        self.neg_frames = [
            _make_distinct_frame(sec, sub, seed_offset=2)
            for sec in range(2)
            for sub in range(self.fps)
        ]

        _write_synthetic_video(self.db_dir / "Video_01.mp4", self.vid_a_frames, fps=float(self.fps))
        _write_synthetic_video(self.db_dir / "Video_02.mp4", self.vid_b_frames, fps=float(self.fps))
        self.pos_query = self.root / "pos_query.mp4"
        self.neg_query = self.root / "neg_query.mp4"
        _write_synthetic_video(self.pos_query, self.pos_frames, fps=float(self.fps))
        _write_synthetic_video(self.neg_query, self.neg_frames, fps=float(self.fps))

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_protocol_compliance_and_standalone_engine_without_fastapi(self):
        from services.ingestion import DiskMongoReferenceIngestor
        from services.interfaces import (
            CandidateRetriever,
            FeatureStore,
            FineMatcher,
            ReferenceIngestor,
        )
        from services.matcher import (
            ClipMatchEngine,
            StreamingCandidateRetriever,
            WindowFineMatcher,
        )
        from services.store import LocalFeatureStore, MongoFeatureStore

        local_store = LocalFeatureStore(db_videos_dir=self.db_dir)
        mongo_store = MongoFeatureStore(db={}, db_videos_dir=self.db_dir, processed_frames_dir=self.frames_dir)
        retriever = StreamingCandidateRetriever(local_store)
        fine_matcher = WindowFineMatcher()
        ingestor = DiskMongoReferenceIngestor(feature_store=mongo_store)

        self.assertIsInstance(local_store, FeatureStore)
        self.assertIsInstance(mongo_store, FeatureStore)
        self.assertIsInstance(retriever, CandidateRetriever)
        self.assertIsInstance(fine_matcher, FineMatcher)
        self.assertIsInstance(ingestor, ReferenceIngestor)

        engine = ClipMatchEngine(feature_store=local_store)
        with (
            patch("services.matcher.NCC_COARSE_THRESHOLD", 0.65),
            patch("services.matcher.NCC_FINE_THRESHOLD", 0.70),
        ):
            pos_res = engine.match(self.pos_query, method="standard", stop_on_first_hit=False)
            neg_res = engine.match(self.neg_query, method="standard", stop_on_first_hit=False)

        self.assertTrue(pos_res.matched)
        self.assertEqual(pos_res.video_id, "Video_02")
        self.assertLessEqual(abs(pos_res.start_timestamp_sec - 1.0), 0.25)
        self.assertFalse(neg_res.matched)

    def test_mongo_feature_store_streams_one_video_and_ingests_standalone(self):
        from services.ingestion import DiskMongoReferenceIngestor
        from services.matcher import ClipMatchEngine
        from services.store import MongoFeatureStore

        fake_db = _FakeDatabase()
        queried_video_ids: list[str] = []
        orig_find = fake_db["frames"].find

        def tracking_find(query, projection=None):
            if "video_id" in query:
                queried_video_ids.append(query["video_id"])
            return orig_find(query, projection)

        fake_db["frames"].find = tracking_find
        store = MongoFeatureStore(
            db=fake_db,
            db_videos_dir=self.db_dir,
            processed_frames_dir=self.frames_dir,
        )
        ingestor = DiskMongoReferenceIngestor(feature_store=store)
        dir_summary = ingestor.ingest_directory(self.db_dir, force=False)

        self.assertEqual(dir_summary.indexed, ["Video_01", "Video_02"])
        self.assertEqual(len(fake_db["videos"].docs), 2)

        engine = ClipMatchEngine(feature_store=store)
        with (
            patch("services.matcher.NCC_COARSE_THRESHOLD", 0.65),
            patch("services.matcher.NCC_FINE_THRESHOLD", 0.70),
        ):
            res = engine.match(self.pos_query, method="standard")

        self.assertTrue(res.matched)
        self.assertEqual(res.video_id, "Video_02")
        # Streaming queried one video_id at a time in sorted order
        self.assertEqual(queried_video_ids, ["Video_01", "Video_02"])


class _FakeS3Client:
    """In-memory mock of boto3 S3 client supporting put/upload/download/head/delete."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], dict] = {}

    def upload_file(self, filename: str, bucket: str, key: str, ExtraArgs=None) -> None:
        self.objects[(bucket, key)] = {
            "Body": Path(filename).read_bytes(),
            "ExtraArgs": dict(ExtraArgs or {}),
        }

    def put_object(self, Bucket: str, Key: str, Body: bytes, **kwargs) -> None:
        self.objects[(Bucket, Key)] = {"Body": bytes(Body), "ExtraArgs": kwargs}

    def get_object(self, Bucket: str, Key: str) -> dict:
        import io

        if (Bucket, Key) not in self.objects:
            raise FileNotFoundError(Key)
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)]["Body"])}

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        if (bucket, key) not in self.objects:
            raise FileNotFoundError(key)
        Path(filename).write_bytes(self.objects[(bucket, key)]["Body"])

    def head_object(self, Bucket: str, Key: str) -> dict:
        if (Bucket, Key) not in self.objects:
            err = RuntimeError("Not Found")
            err.response = {"Error": {"Code": "404"}}  # type: ignore[attr-defined]
            raise err
        return {"ContentLength": len(self.objects[(Bucket, Key)]["Body"])}

    def delete_object(self, Bucket: str, Key: str) -> None:
        self.objects.pop((Bucket, Key), None)


class StorageRedesignTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.db_dir = self.root / "videos"
        self.frames_dir = self.root / "processed_frames"
        self.storage_dir = self.root / "object_storage"
        self.query_dir = self.root / "queries"
        for d in (self.db_dir, self.frames_dir, self.storage_dir, self.query_dir):
            d.mkdir(parents=True, exist_ok=True)

        fps = 32.0
        v1_frames = [_make_distinct_frame(sec, sub, seed_offset=1) for sec in range(3) for sub in range(32)]
        v2_frames = [_make_distinct_frame(sec, sub, seed_offset=2) for sec in range(4) for sub in range(32)]
        self.v1_path = self.db_dir / "Video_01.avi"
        self.v2_path = self.db_dir / "Video_02.avi"
        _write_synthetic_video(self.v1_path, v1_frames, fps=fps)
        _write_synthetic_video(self.v2_path, v2_frames, fps=fps)

        self.pos_query = self.root / "pos_query.avi"
        _write_synthetic_video(self.pos_query, v2_frames[32:96], fps=fps)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_s3_object_storage_lifecycle_and_temp_download(self):
        from services.storage import S3ObjectStorage

        fake_client = _FakeS3Client()
        storage = S3ObjectStorage(
            bucket_name="clipmatch-test-bucket",
            prefix="prod/",
            s3_client=fake_client,
        )
        self.assertEqual(storage.backend_name, "s3")
        self.assertEqual(storage.bucket_name, "clipmatch-test-bucket")

        key = "references/alice/Video_01.avi"
        with patch("config.QUERY_UPLOAD_DIR", self.query_dir):
            storage.put_file(key, self.v1_path, content_type="video/x-msvideo")
            self.assertTrue(storage.exists(key))
            self.assertIn(("clipmatch-test-bucket", "prod/references/alice/Video_01.avi"), fake_client.objects)

            with storage.open_local_path(key) as downloaded:
                self.assertTrue(downloaded.exists())
                self.assertEqual(downloaded.read_bytes(), self.v1_path.read_bytes())
            self.assertFalse(downloaded.exists())

            storage.put_bytes("frames/Video_01/1fps/frame_00000000.png", b"png-bytes", content_type="image/png")
            self.assertEqual(storage.get_bytes("frames/Video_01/1fps/frame_00000000.png"), b"png-bytes")
            self.assertTrue(storage.delete(key))
            self.assertFalse(storage.exists(key))

        with self.assertRaises(ValueError):
            storage.exists("../escape.avi")

    def test_build_object_storage_selects_local_or_s3(self):
        from services.storage import LocalObjectStorage, S3ObjectStorage, build_object_storage

        with patch("config.STORAGE_BACKEND", "local"), patch("config.OBJECT_STORAGE_DIR", self.storage_dir):
            local = build_object_storage()
            self.assertIsInstance(local, LocalObjectStorage)

        fake_boto = unittest.mock.MagicMock()
        fake_boto.client.return_value = _FakeS3Client()
        with (
            patch("config.STORAGE_BACKEND", "s3"),
            patch("config.S3_BUCKET", "my-bucket"),
            patch.dict("sys.modules", {"boto3": fake_boto}),
        ):
            s3 = build_object_storage()
            self.assertIsInstance(s3, S3ObjectStorage)
            self.assertEqual(s3.bucket_name, "my-bucket")

    def test_decode_coarse_docs_resolves_frame_key_and_legacy_windows_tail(self):
        from services.ingestion import preprocess_uint8_frame, save_frame_png
        from services.storage import LocalObjectStorage
        from services.store import decode_coarse_docs

        frame_img = preprocess_uint8_frame(_make_distinct_frame(0, 0, seed_offset=3))
        disk_png = self.frames_dir / "Video_01" / "1fps" / "frame_00000000.png"
        save_frame_png(frame_img, disk_png)

        storage = LocalObjectStorage(self.storage_dir)
        storage.put_bytes("frames/Video_99/1fps/frame_00000000.png", disk_png.read_bytes(), "image/png")

        docs = [
            {
                "video_id": "Video_01",
                "frame_path": r"D:\Project\Final_year_project\ClipMatch-Video-Similarity-Engine\processed_frames\Video_01\1fps\frame_00000000.png",
                "timestamp_sec": 0.0,
                "fps": 1,
            },
            {
                "video_id": "Video_99",
                "frame_key": "frames/Video_99/1fps/frame_00000000.png",
                "timestamp_sec": 1.0,
                "fps": 1,
            },
        ]
        decoded = decode_coarse_docs(
            docs,
            object_storage=storage,
            processed_frames_dir=self.frames_dir,
        )
        self.assertEqual(len(decoded), 2)
        self.assertEqual([ts for _, ts in decoded], [0.0, 1.0])

    def test_ensure_indexes_preserves_existing_live_frames_indexes(self):
        from unittest.mock import MagicMock
        from services.store import MongoFeatureStore

        frames_col = MagicMock()
        frames_col.index_information.return_value = {
            "_id_": {"key": [("_id", 1)]},
            "video_fps_timestamp_idx": {
                "key": [("video_id", 1), ("fps", 1), ("timestamp_sec", 1)],
            },
            "fps_video_idx": {"key": [("fps", 1), ("video_id", 1)]},
            "video_id_1_fps_1": {"key": [("video_id", 1), ("fps", 1)]},
            "fps_1": {"key": [("fps", 1)]},
        }
        videos_col = MagicMock()
        jobs_col = MagicMock()
        fake_db = {"frames": frames_col, "videos": videos_col, "ingestion_jobs": jobs_col}

        store = MongoFeatureStore(db=fake_db)
        store.ensure_indexes()
        self.assertEqual(frames_col.create_index.call_count, 0)
        self.assertEqual(videos_col.create_index.call_count, 4)
        self.assertEqual(jobs_col.create_index.call_count, 4)

    def test_engine_pass2_keeps_opener_context_alive_for_fine_search(self):
        from services.ingestion import DiskMongoReferenceIngestor, build_video_metadata
        from services.matcher import ClipMatchEngine
        from services.storage import S3ObjectStorage
        from services.store import MongoFeatureStore

        fake_client = _FakeS3Client()
        s3_storage = S3ObjectStorage(
            bucket_name="clipmatch-bucket",
            prefix="",
            s3_client=fake_client,
        )
        fake_db = _FakeDatabase()
        store = MongoFeatureStore(
            db=fake_db,
            db_videos_dir=self.root / "empty_local_videos",
            processed_frames_dir=self.frames_dir,
            object_storage=s3_storage,
        )

        with patch("config.QUERY_UPLOAD_DIR", self.query_dir), patch("config.STORE_FRAME_DATA_IN_DB", False):
            ingestor = DiskMongoReferenceIngestor(feature_store=store)
            ingestor.ingest_video(self.v2_path, video_id="Video_02")
            s3_storage.put_file("references/system/Video_02.avi", self.v2_path)
            fake_db["videos"].update_one(
                {"video_id": "Video_02"},
                {
                    "$set": build_video_metadata(
                        self.v2_path,
                        "Video_02",
                        "abc",
                        4,
                        storage_backend="s3",
                        storage_bucket="clipmatch-bucket",
                        storage_key="references/system/Video_02.avi",
                    )
                },
                upsert=True,
            )

            # Frame docs should use portable frame_key in S3 without binary frame_data or frame_path
            for fdoc in fake_db["frames"].docs:
                self.assertIn("frame_key", fdoc)
                self.assertNotIn("frame_data", fdoc)
                self.assertNotIn("frame_path", fdoc)

            engine = ClipMatchEngine(feature_store=store)
            with (
                patch("services.matcher.NCC_COARSE_THRESHOLD", 0.65),
                patch("services.matcher.NCC_FINE_THRESHOLD", 0.70),
            ):
                res = engine.match(self.pos_query, method="standard")

            self.assertTrue(res.matched)
            self.assertEqual(res.video_id, "Video_02")
            self.assertEqual(list(self.query_dir.iterdir()), [])

    def test_migrate_storage_dry_run_execute_and_rollback(self):
        from scripts.migrate_storage import migrate_storage, rollback_storage
        from services.ingestion import preprocess_uint8_frame, save_frame_png
        from services.storage import LocalObjectStorage

        fake_db = _FakeDatabase()
        storage = LocalObjectStorage(self.storage_dir)

        for vid, sec_count in (("Video_01", 3), ("Video_02", 4)):
            for idx in range(sec_count):
                frame_img = preprocess_uint8_frame(_make_distinct_frame(idx, 0, seed_offset=1))
                png_path = self.frames_dir / vid / "1fps" / f"frame_{idx * 32:08d}.png"
                save_frame_png(frame_img, png_path)
                fake_db["frames"].insert_one(
                    {
                        "_id": f"{vid}_{idx}",
                        "video_id": vid,
                        "frame_path": rf"D:\OldMachine\Repo\processed_frames\{vid}\1fps\frame_{idx * 32:08d}.png",
                        "timestamp_sec": float(idx),
                        "fps": 1,
                    }
                )

        # Duplicate doc to verify --dedup
        fake_db["frames"].insert_one(
            {
                "_id": "Video_01_dup",
                "video_id": "Video_01",
                "frame_path": r"D:\OldMachine\Repo\processed_frames\Video_01\1fps\frame_00000000.png",
                "timestamp_sec": 0.0,
                "fps": 1,
            }
        )

        # 1. Dry-run must make zero mutations
        dry = migrate_storage(
            db=fake_db,
            object_storage=storage,
            videos_dir=self.db_dir,
            frames_dir=self.frames_dir,
            execute=False,
            dedup=True,
            populate_frame_data=True,
            drop_legacy_paths=True,
        )
        self.assertFalse(dry.execute)
        self.assertEqual(dry.videos_uploaded, 2)
        self.assertEqual(dry.frames_deduplicated, 1)
        self.assertEqual(len(fake_db["videos"].docs), 0)
        self.assertEqual(len(fake_db["frames"].docs), 8)
        self.assertFalse(storage.exists("references/system/Video_01.avi"))

        # 2. Execute migration (keeping legacy frame_path first, populating frame_key + frame_data)
        mig1 = migrate_storage(
            db=fake_db,
            object_storage=storage,
            videos_dir=self.db_dir,
            frames_dir=self.frames_dir,
            execute=True,
            dedup=True,
            populate_frame_data=True,
            drop_legacy_paths=True,
        )
        self.assertEqual(mig1.videos_uploaded, 2)
        self.assertEqual(mig1.videos_backfilled, 2)
        self.assertEqual(mig1.frames_deduplicated, 1)
        self.assertEqual(mig1.frames_key_backfilled, 7)
        self.assertEqual(mig1.frames_data_populated, 7)
        self.assertEqual(mig1.frames_legacy_path_dropped, 7)
        self.assertEqual(len(fake_db["frames"].docs), 7)
        self.assertTrue(storage.exists("references/system/Video_01.avi"))
        self.assertTrue(storage.exists("references/system/Video_02.avi"))
        for fdoc in fake_db["frames"].docs:
            self.assertIn("frame_key", fdoc)
            self.assertIn("frame_data", fdoc)
            self.assertNotIn("frame_path", fdoc)

        # 3. Re-running migration must be idempotent
        mig2 = migrate_storage(
            db=fake_db,
            object_storage=storage,
            videos_dir=self.db_dir,
            frames_dir=self.frames_dir,
            execute=True,
        )
        self.assertEqual(mig2.videos_uploaded, 0)
        self.assertEqual(mig2.videos_backfilled, 0)
        self.assertEqual(mig2.videos_skipped_existing, 2)
        self.assertEqual(mig2.frames_key_backfilled, 0)

        # 4. Rollback restores frame_path cleanly and never deletes original videos_dir / frames_dir
        rb = rollback_storage(
            db=fake_db,
            object_storage=storage,
            frames_dir=self.frames_dir,
            execute=True,
            delete_migrated_objects=True,
        )
        self.assertEqual(rb.frames_legacy_path_restored, 7)
        self.assertEqual(rb.videos_rolled_back, 2)
        self.assertEqual(rb.objects_deleted_on_rollback, 2)
        self.assertEqual(len(fake_db["videos"].docs), 0)
        self.assertFalse(storage.exists("references/system/Video_01.avi"))
        self.assertTrue(self.v1_path.exists())
        self.assertTrue((self.frames_dir / "Video_01" / "1fps" / "frame_00000000.png").exists())
        for fdoc in fake_db["frames"].docs:
            self.assertIn("frame_path", fdoc)


if __name__ == "__main__":
    unittest.main()
