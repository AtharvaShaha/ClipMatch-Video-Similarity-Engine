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
            res = self.client.post(
                "/match",
                headers={"Authorization": "Bearer top-secret"},
                files={"file": ("fake.mp4", b"not-actually-a-video-stream" * 5, "video/mp4")},
            )
            self.assertEqual(res.status_code, 400)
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
        with (
            patch.object(config, "CLIPMATCH_API_KEY", "top-secret"),
            patch.object(config, "QUERY_UPLOAD_DIR", self.upload_dir),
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
            patch("routers.match.cv2.VideoCapture", return_value=cap),
            patch.object(config, "MAX_QUERY_DURATION_SEC", 120.0),
        ):
            with self.assertRaises(HTTPException) as ctx:
                _validate_video_file(Path("long.mp4"))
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
        with (
            patch.object(config, "CLIPMATCH_API_KEY", "top-secret"),
            patch.object(config, "QUERY_UPLOAD_DIR", self.upload_dir),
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


class ReferencesEndpointTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.db_dir = self.root / "db_videos"
        self.frames_dir = self.root / "processed_frames"
        self.upload_dir = self.root / "uploads"
        self.client = TestClient(app)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_references_requires_auth(self):
        with (
            patch.object(config, "CLIPMATCH_API_KEY", "top-secret"),
            patch.object(config, "ALLOW_UNAUTHENTICATED", False),
        ):
            res = self.client.get("/api/references")
            self.assertEqual(res.status_code, 401)

    def test_references_list_upload_duplicate_and_delete(self):
        from unittest.mock import MagicMock

        frames_col = MagicMock()
        frames_col.count_documents = AsyncMock(side_effect=[0, 10])
        frames_col.delete_many = AsyncMock(
            side_effect=[MagicMock(deleted_count=10), MagicMock(deleted_count=0)]
        )
        agg_cursor = MagicMock()
        agg_cursor.to_list = AsyncMock(
            return_value=[{"_id": "Sample_Ref", "frame_count": 10, "max_ts": 9.0}]
        )
        frames_col.aggregate.return_value = agg_cursor

        videos_col = MagicMock()
        videos_col.find_one = AsyncMock(return_value=None)
        videos_col.delete_many = AsyncMock(
            side_effect=[MagicMock(deleted_count=1), MagicMock(deleted_count=0)]
        )

        fake_db = {"frames": frames_col, "videos": videos_col}

        with (
            patch.object(config, "CLIPMATCH_API_KEY", "top-secret"),
            patch.object(config, "DB_VIDEOS_DIR", self.db_dir),
            patch.object(config, "PROCESSED_FRAMES_DIR", self.frames_dir),
            patch.object(config, "QUERY_UPLOAD_DIR", self.upload_dir),
            patch("routers.references.get_database", return_value=fake_db),
            patch("routers.references._validate_video_file"),
            patch("routers.references._ingest_single_video_sync", return_value=10),
        ):
            headers = {"X-API-Key": "top-secret"}

            # 1. Upload reference video
            up = self.client.post(
                "/api/references",
                headers=headers,
                files={"video": ("Sample Ref!.mp4", b"fake-video-bytes", "video/mp4")},
            )
            self.assertEqual(up.status_code, 201)
            up_body = up.json()
            self.assertEqual(up_body["video_id"], "Sample_Ref")
            self.assertEqual(up_body["frames_indexed"], 10)
            saved_ref = self.db_dir / "Sample_Ref.mp4"
            self.assertTrue(saved_ref.is_file())

            # 2. Reject duplicate reference upload
            dup = self.client.post(
                "/api/references",
                headers=headers,
                files={"video": ("Sample_Ref.mp4", b"fake-video-bytes", "video/mp4")},
            )
            self.assertEqual(dup.status_code, 409)

            # 3. List references
            with patch("routers.references._probe_video_metadata", return_value=("1280x720", 10.0)):
                listed = self.client.get("/api/references", headers=headers)
            self.assertEqual(listed.status_code, 200)
            list_body = listed.json()
            self.assertEqual(list_body["stats"]["indexed_videos"], 1)
            self.assertEqual(list_body["videos"][0]["resolution"], "1280x720")

            # 4. Reject invalid/traversal video_id on delete
            bad_del = self.client.delete("/api/references/bad$id", headers=headers)
            self.assertEqual(bad_del.status_code, 400)

            # 5. Delete from index removes processed PNG cache, preserves raw source video
            ref_png_dir = self.frames_dir / "Sample_Ref" / "1fps"
            ref_png_dir.mkdir(parents=True, exist_ok=True)
            (ref_png_dir / "frame_00000000.png").write_bytes(b"png")

            ok_del = self.client.delete("/api/references/Sample_Ref", headers=headers)
            self.assertEqual(ok_del.status_code, 200)
            self.assertEqual(ok_del.json()["deleted_frames"], 10)
            self.assertFalse((self.frames_dir / "Sample_Ref").exists())
            self.assertTrue(saved_ref.is_file())

            # 6. Deleting missing reference returns 404
            miss_del = self.client.delete("/api/references/Sample_Ref", headers=headers)
            self.assertEqual(miss_del.status_code, 404)

    def test_references_rejects_duplicate_sha256_content(self):
        from unittest.mock import MagicMock

        frames_col = MagicMock()
        frames_col.count_documents = AsyncMock(return_value=0)
        videos_col = MagicMock()
        videos_col.find_one = AsyncMock(return_value={"video_id": "Video_111"})
        fake_db = {"frames": frames_col, "videos": videos_col}

        with (
            patch.object(config, "CLIPMATCH_API_KEY", "top-secret"),
            patch.object(config, "DB_VIDEOS_DIR", self.db_dir),
            patch.object(config, "QUERY_UPLOAD_DIR", self.upload_dir),
            patch("routers.references.get_database", return_value=fake_db),
            patch("routers.references._validate_video_file"),
        ):
            res = self.client.post(
                "/api/references",
                headers={"X-API-Key": "top-secret"},
                files={"video": ("Video_114.mp4", b"identical-video-bytes", "video/mp4")},
            )
            self.assertEqual(res.status_code, 409)
            self.assertIn("Video_111", res.json()["detail"])
            self.assertEqual(list(self.upload_dir.glob("*")), [])
            self.assertFalse((self.db_dir / "Video_114.mp4").exists())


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

        frames_col = MagicMock()
        frames_col.delete_many.return_value = MagicMock(deleted_count=3)
        stored_videos = {}

        class FakeVideosCol:
            def create_index(self, *args, **kwargs):
                return None

            def delete_many(self, query):
                stored_videos.pop(query.get("video_id"), None)
                return MagicMock(deleted_count=1)

            def find_one(self, query):
                sha = query.get("sha256")
                excluded = (query.get("video_id") or {}).get("$ne")
                for vid, doc in stored_videos.items():
                    if doc["sha256"] == sha and vid != excluded:
                        return doc
                return None

            def update_one(self, filt, update, upsert=False):
                stored_videos[filt["video_id"]] = update["$set"]

        fake_db = {"frames": frames_col, "videos": FakeVideosCol()}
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
                    "sha256": sha,
                    "filename": p.name,
                    "frame_count": cnt,
                },
            ),
        ):
            ingest.ingest(self.videos_dir, force=True)

        self.assertFalse(stale_png.exists())
        ingest_vid_mock.assert_called_once()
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
        self.assertEqual(videos_col.create_index.call_count, 2)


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
        idx_frames = MagicMock()
        idx_frames.count_documents.side_effect = lambda q: 1 if q.get("video_id") == "Video_01" else 0
        idx_videos = MagicMock()
        idx_videos.find_one.side_effect = (
            lambda q: {"video_id": "Video_02"} if q.get("sha256") == vid_b_hash else None
        )
        idx_db = {"frames": idx_frames, "videos": idx_videos}

        with (
            patch.object(config, "DB_VIDEOS_DIR", self.db_dir),
            patch.object(config, "PROCESSED_FRAMES_DIR", self.root / "processed"),
            patch.object(config, "QUERY_UPLOAD_DIR", self.root / "uploads"),
            patch("routers.references.get_sync_database", return_value=idx_db),
            patch("services.ingestion.extract_and_store_video_frames") as extract_mock,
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

        stored_frames: list[dict] = []
        stored_videos: dict[str, dict] = {}
        queried_video_ids: list[str] = []

        class FakeCursor:
            def __init__(self, rows):
                self._rows = rows

            def sort(self, key, direction):
                self._rows = sorted(self._rows, key=lambda r: r[key])
                return self

            def __iter__(self):
                return iter(self._rows)

        class FakeFramesCol:
            def create_index(self, *args, **kwargs):
                return None

            def insert_many(self, docs, ordered=False):
                stored_frames.extend(docs)

            def count_documents(self, query):
                vid = query.get("video_id")
                return sum(1 for d in stored_frames if d["video_id"] == vid)

            def distinct(self, field, filt=None):
                fps = (filt or {}).get("fps")
                return list({d[field] for d in stored_frames if fps is None or d["fps"] == fps})

            def find(self, query, projection=None):
                vid = query["video_id"]
                fps = query["fps"]
                queried_video_ids.append(vid)
                return FakeCursor([d for d in stored_frames if d["video_id"] == vid and d["fps"] == fps])

            def delete_many(self, query):
                from types import SimpleNamespace
                vid = query["video_id"]
                before = len(stored_frames)
                stored_frames[:] = [d for d in stored_frames if d["video_id"] != vid]
                return SimpleNamespace(deleted_count=before - len(stored_frames))

        class FakeVideosCol:
            def create_index(self, *args, **kwargs):
                return None

            def find_one(self, query):
                sha = query.get("sha256")
                excluded = (query.get("video_id") or {}).get("$ne")
                for vid, doc in stored_videos.items():
                    if doc["sha256"] == sha and vid != excluded:
                        return doc
                return None

            def update_one(self, filt, update, upsert=False):
                stored_videos[filt["video_id"]] = update["$set"]

            def delete_many(self, query):
                from types import SimpleNamespace
                removed = 1 if stored_videos.pop(query["video_id"], None) else 0
                return SimpleNamespace(deleted_count=removed)

        fake_db = {"frames": FakeFramesCol(), "videos": FakeVideosCol()}
        store = MongoFeatureStore(
            db=fake_db,
            db_videos_dir=self.db_dir,
            processed_frames_dir=self.frames_dir,
        )
        ingestor = DiskMongoReferenceIngestor(feature_store=store)
        dir_summary = ingestor.ingest_directory(self.db_dir, force=False)

        self.assertEqual(dir_summary.indexed, ["Video_01", "Video_02"])
        self.assertEqual(len(stored_videos), 2)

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


if __name__ == "__main__":
    unittest.main()
