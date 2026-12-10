import asyncio
import io
import json
import unittest
from unittest.mock import patch

import _support  # noqa: F401

import config
import unifi_protect as up
import user_memory as um


try:
    from PIL import Image as _PIL_Image  # noqa: F401
    _HAS_REAL_PIL = not _support.is_stubbed("PIL") and not _support.is_stubbed("PIL.Image")
except Exception:
    _HAS_REAL_PIL = False


def _make_sample_jpeg(color=(120, 180, 210), gradient=True, size=(160, 90)) -> bytes:
    if not _HAS_REAL_PIL:
        # Minimal valid JPEG SOI + filler (>128 bytes) when Pillow is stubbed locally
        return b"\xff\xd8\xff\xe0" + (b"\x00" * 200) + b"\xff\xd9"
    from PIL import Image, ImageDraw
    im = Image.new("RGB", size, color)
    if gradient:
        dr = ImageDraw.Draw(im)
        dr.rectangle([10, 10, 80, 70], fill=(240, 240, 240))
        dr.rectangle([90, 20, 150, 80], fill=(20, 20, 20))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


class UniFiProtectPhase1Tests(unittest.TestCase):
    def setUp(self):
        up._camera_list_cache = {"ts": 0.0, "cameras": []}
        up._hq_unsupported_camera_ids.clear()
        up._camera_snapshot_params_cache.clear()
        up._gemma_vision_cooldown_until.clear()
        up._resolved_console_id_cache = ""
        up._snapshot_semaphore = None
        up.cancel_all_protect_peeks()

    def tearDown(self):
        up.cancel_all_protect_peeks()

    def test_base_url_resolution_cloud_connector_custom_and_auto_hosts(self):
        with (
            patch.object(config, "UNIFI_API_KEY", "ui-secret-key-123456"),
            patch.object(config, "UNIFI_CONSOLE_ID", "CONS-999"),
            patch.object(config, "UNIFI_PROTECT_BASE_URL", ""),
        ):
            url = asyncio.run(up.resolve_protect_base_url_async())
            self.assertEqual(
                url,
                "https://api.ui.com/v1/connector/consoles/CONS-999/proxy/protect/integration/v1",
            )

        with (
            patch.object(config, "UNIFI_PROTECT_BASE_URL", "https://192.168.1.1/proxy/protect/integration/v1/"),
        ):
            url_custom = asyncio.run(up.resolve_protect_base_url_async())
            self.assertEqual(url_custom, "https://192.168.1.1/proxy/protect/integration/v1")

        # Auto-discover console running Protect via `/v1/hosts` when UNIFI_CONSOLE_ID is empty
        fake_hosts = [
            {"id": "NET-ONLY-1", "name": "Office", "has_protect": False},
            {"id": "HOME-NVR-2", "name": "Home UCG Fiber", "has_protect": True},
        ]
        with (
            patch.object(config, "UNIFI_API_KEY", "ui-secret-key-123456"),
            patch.object(config, "UNIFI_CONSOLE_ID", ""),
            patch.object(config, "UNIFI_PROTECT_BASE_URL", ""),
            patch.object(up, "list_unifi_hosts_async", return_value=fake_hosts),
        ):
            url_auto = asyncio.run(up.resolve_protect_base_url_async())
            self.assertIn("/consoles/HOME-NVR-2/proxy/protect/integration/v1", url_auto)

    def test_onvif_hq_400_falls_back_to_standard_and_caches_per_camera(self):
        sample_jpg = _make_sample_jpeg(gradient=True)
        calls = []

        async def _fake_req(method, rel_path, **kwargs):
            params = kwargs.get("params")
            calls.append((rel_path, params))
            if params and params.get("highQuality") == "true":
                return 400, {"content-type": "application/json"}, b'{"error":"highQuality not supported for ONVIF"}'
            return 200, {"content-type": "image/jpeg"}, sample_jpg

        with patch.object(up, "_protect_request_async", side_effect=_fake_req):
            raw1, meta1 = asyncio.run(up.fetch_camera_snapshot_async("cam-onvif-01", high_quality=True))
            self.assertEqual(raw1, sample_jpg)
            self.assertFalse(meta1["hq_used"])
            self.assertIn("cam-onvif-01", up._hq_unsupported_camera_ids)
            self.assertEqual(len(calls), 2)

            # Second call skips `highQuality=true` directly because capability was cached!
            raw2, meta2 = asyncio.run(up.fetch_camera_snapshot_async("cam-onvif-01", high_quality=True))
            self.assertEqual(raw2, sample_jpg)
            self.assertFalse(meta2["hq_used"])
            self.assertEqual(len(calls), 3)
            self.assertIsNone(calls[-1][1])

    def test_camera_grouping_sorting_aliases_and_target_resolution(self):
        raw_cams = [
            {"id": "c1", "name": "Living Room", "state": "CONNECTED", "modelKey": "camera", "isThirdPartyCamera": True},
            {"id": "c2", "name": "Front Gate", "state": "CONNECTED", "modelKey": "camera", "isThirdPartyCamera": True},
            {"id": "c3", "name": "Front Porch", "state": "CONNECTED", "modelKey": "camera"},
            {"id": "c4", "name": "Garage", "state": "DISCONNECTED", "modelKey": "camera"},
        ]
        saved_cfg = {
            "groups": {"c2": "outdoor", "c3": "outdoor", "c1": "indoor"},
            "aliases": {"c2": "หน้าบ้าน", "c1": "ห้องนั่งเล่น"},
        }
        cams = up._enrich_and_sort_cameras(raw_cams, saved_cfg=saved_cfg)
        # Display sorted by group (Outdoor -> Indoor -> Unassigned), while Stable alphabetical #index NEVER shifts!
        self.assertEqual([c["name"] for c in cams], ["Front Gate", "Front Porch", "Living Room", "Garage"])
        self.assertEqual([c["index"] for c in cams], [1, 2, 4, 3])

        # Changing groups must NOT change any camera's `#index`
        cams_regrouped = up._enrich_and_sort_cameras(raw_cams, saved_cfg={"groups": {"c4": "outdoor"}, "aliases": {}})
        idx_before = {c["id"]: c["index"] for c in cams}
        idx_after = {c["id"]: c["index"] for c in cams_regrouped}
        self.assertEqual(idx_before, idx_after)

        # Resolve by #index (#4 = Living Room), Thai alias, exact name, and detect ambiguous substring
        c_idx, err1 = up.resolve_camera_target("#4", cams)
        self.assertEqual(err1, "")
        self.assertEqual(c_idx["id"], "c1")

        c_alias, err2 = up.resolve_camera_target("หน้าบ้าน", cams)
        self.assertEqual(err2, "")
        self.assertEqual(c_alias["id"], "c2")

        c_amb, err3 = up.resolve_camera_target("Front", cams)
        self.assertIsNone(c_amb)
        self.assertIn("หลายตัว", err3)

    def test_protect_config_persists_in_user_memory_meta_and_secrets_are_scrubbed(self):
        orig_meta = dict(um.user_profiles.get(um.META_KEY) or {})
        try:
            with (
                patch.object(um, "save_user_profiles_local_async", return_value=None),
                patch.object(um, "backup_user_profiles_to_discord", return_value=None),
            ):
                asyncio.run(um.save_protect_config({"groups": {"camA": "outdoor"}, "aliases": {"camA": "ประตูหน้า"}}))
            loaded = um.get_protect_config()
            self.assertEqual(loaded["groups"]["camA"], "outdoor")
            self.assertEqual(loaded["aliases"]["camA"], "ประตูหน้า")
        finally:
            um.user_profiles[um.META_KEY] = orig_meta

        # Debug secret scrubbing covers UNIFI_API_KEY and UNIFI_CONSOLE_ID + 'protect' filter valid
        self.assertIn("protect", config.DEBUG_VALID_FILTERS)
        with (
            patch.object(config, "UNIFI_API_KEY", "unifi_super_secret_key_98765"),
            patch.object(config, "UNIFI_CONSOLE_ID", "CONSOLE-SECRET-ID-4321"),
        ):
            scrubbed = config._scrub_debug_text("key=unifi_super_secret_key_98765 console=CONSOLE-SECRET-ID-4321")
        self.assertNotIn("unifi_super_secret_key_98765", scrubbed)
        self.assertNotIn("CONSOLE-SECRET-ID-4321", scrubbed)
        self.assertIn("[REDACTED]", scrubbed)

    @unittest.skipUnless(_HAS_REAL_PIL, "Pillow not installed in local test environment")
    def test_snapshot_blank_detection_and_grid_composition(self):
        blank_jpg = _make_sample_jpeg(color=(10, 10, 10), gradient=False)
        normal_jpg = _make_sample_jpeg(color=(80, 120, 160), gradient=True)
        m_blank = up._inspect_snapshot_image_sync(blank_jpg)
        m_norm = up._inspect_snapshot_image_sync(normal_jpg)
        self.assertTrue(m_blank["is_blank_frame"])
        self.assertFalse(m_norm["is_blank_frame"])

        grid = up.compose_camera_grid_jpeg_sync([("#1 Front", normal_jpg), ("#2 Back", normal_jpg)])
        self.assertIsNotNone(grid)
        self.assertTrue(grid.startswith(b"\xff\xd8"))

    def test_gemma_4_on_demand_inspect_uses_26b_primary_and_falls_back_to_31b(self):
        sample_jpg = _make_sample_jpeg(gradient=True)
        called_urls = []

        class _FakeResp:
            def __init__(self, status, data):
                self.status = status
                self._data = data

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def json(self):
                return self._data

        class _FakeSession:
            def post(self, url, **kwargs):
                called_urls.append(url)
                if "gemma-4-26b-a4b-it" in url:
                    return _FakeResp(503, {})
                return _FakeResp(
                    200,
                    {"candidates": [{"content": {"parts": [{"text": "- ไม่พบบุคคลในภาพค่ะ"}]}}]},
                )

        with (
            patch.object(config, "GEMINI_API_KEY", "test-gemini-key"),
            patch.object(config, "GEMMA_PROTECT_VISION_MODEL", "gemma-4-31b-it"),
            patch.object(config, "GEMMA_VISION_MODEL", "gemma-4-26b-a4b-it"),
            patch.object(up, "get_http_session", return_value=_FakeSession()),
        ):
            out = asyncio.run(up.inspect_camera_snapshot_with_gemma_async(sample_jpg, "Front Gate", "outdoor"))

        self.assertIn("ไม่พบบุคคล", out)
        self.assertEqual(len(called_urls), 2)
        self.assertIn("gemma-4-26b-a4b-it", called_urls[0])
        self.assertIn("gemma-4-31b-it", called_urls[1])


    def test_doorbell_http_500_falls_back_to_standard_and_channel_main_and_caches(self):
        sample_jpg = _make_sample_jpeg(gradient=True)

        # Case A: Doorbell rejects `highQuality=true` with HTTP 500, succeeds on standard snapshot
        calls_a = []

        async def _fake_req_a(method, rel_path, **kwargs):
            p = kwargs.get("params")
            calls_a.append(p)
            if p and p.get("highQuality") == "true":
                return 500, {"content-type": "application/json"}, b'{"error":"Unexpected error","name":"UNKNOWN_ERROR"}'
            return 200, {"content-type": "image/jpeg"}, sample_jpg

        with patch.object(up, "_protect_request_async", side_effect=_fake_req_a):
            raw_a, meta_a = asyncio.run(up.fetch_camera_snapshot_async("cam-doorbell-a", high_quality=True))
            self.assertEqual(raw_a, sample_jpg)
            self.assertFalse(meta_a["hq_used"])
            self.assertIn("cam-doorbell-a", up._hq_unsupported_camera_ids)
            self.assertEqual(len(calls_a), 2)

        # Case B: Doorbell fails HQ, omitted params, and explicit false with 500, succeeds on `channel=main`
        calls_b = []

        async def _fake_req_b(method, rel_path, **kwargs):
            p = kwargs.get("params")
            calls_b.append(p)
            if p and p.get("channel") == "main":
                return 200, {"content-type": "image/jpeg"}, sample_jpg
            return 500, {"content-type": "application/json"}, b'{"error":"Unexpected error","name":"UNKNOWN_ERROR"}'

        with patch.object(up, "_protect_request_async", side_effect=_fake_req_b):
            raw_b1, meta_b1 = asyncio.run(up.fetch_camera_snapshot_async("cam-doorbell-b", high_quality=True))
            self.assertEqual(raw_b1, sample_jpg)
            self.assertEqual(meta_b1["quality_label"], "Std-Main")
            self.assertEqual(
                up._camera_snapshot_params_cache["cam-doorbell-b"],
                {"channel": "main", "highQuality": "false"},
            )
            first_count = len(calls_b)
            # Second call goes straight to cached `channel=main` in 1 request!
            raw_b2, _ = asyncio.run(up.fetch_camera_snapshot_async("cam-doorbell-b", high_quality=True))
            self.assertEqual(raw_b2, sample_jpg)
            self.assertEqual(len(calls_b), first_count + 1)
            self.assertEqual(calls_b[-1], {"channel": "main", "highQuality": "false"})

    def test_gemma_inspect_falls_back_to_cloudflare_when_ai_studio_503s(self):
        sample_jpg = _make_sample_jpeg(gradient=True)
        cf_calls = []

        class _Fail503Resp:
            status = 503

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def json(self):
                return {}

        class _FailSession:
            def post(self, url, **kwargs):
                return _Fail503Resp()

        async def _fake_cf_vision(prompt_text, mime_type, b64_img, **kwargs):
            cf_calls.append((mime_type, kwargs.get("purpose")))
            return "- ไม่พบบุคคลในภาพค่ะ (Cloudflare Gemma 4)"

        import llm_providers

        with (
            patch.object(config, "GEMINI_API_KEY", "test-gemini-key"),
            patch.object(config, "CF_ACCOUNT_ID", "cf-acc"),
            patch.object(config, "CF_API_TOKEN", "cf-tok"),
            patch.object(up, "get_http_session", return_value=_FailSession()),
            patch.object(llm_providers, "call_cloudflare_vision_chat", side_effect=_fake_cf_vision),
        ):
            out = asyncio.run(up.inspect_camera_snapshot_with_gemma_async(sample_jpg, "Front Outdoor", "outdoor"))

        self.assertIn("Cloudflare Gemma 4", out)
        self.assertEqual(len(cf_calls), 1)
        self.assertEqual(cf_calls[0][1], "ProtectVisionCF")

    def test_sanitize_inline_code_removes_backticks_and_newlines(self):
        dirty = 'Snapshot cam=001265 `HTTP 500`: {"error":"bad"}\nnext line'
        clean = up._sanitize_inline_code(dirty, 80)
        self.assertNotIn("`", clean)
        self.assertNotIn("\n", clean)


    def test_quiet_api_log_suppresses_background_snapshot_api_spam_while_keeping_debug_event(self):
        sample_jpg = _make_sample_jpeg(gradient=True)

        async def _fake_req(method, rel_path, **kwargs):
            return 200, {"content-type": "image/jpeg"}, sample_jpg

        api_lines = []
        dbg_calls = []
        with (
            patch.object(up, "_protect_request_async", side_effect=_fake_req),
            patch.object(up, "api_log", side_effect=lambda msg: api_lines.append(msg)),
            patch.object(up, "debug_log", side_effect=lambda *a, **kw: dbg_calls.append((a, kw))),
        ):
            # Quiet background poll: NO `[API]` spam, but `debug_log("protect", "Snapshot", ...)` still emits
            asyncio.run(up.fetch_camera_snapshot_async("cam-quiet-01", high_quality=False, quiet_api_log=True))
            self.assertEqual(api_lines, [])
            self.assertEqual(len(dbg_calls), 1)
            self.assertEqual(dbg_calls[0][0][:2], ("protect", "Snapshot"))

            # Normal manual call (`quiet_api_log=False`): `[API]` log still prints as usual
            asyncio.run(up.fetch_camera_snapshot_async("cam-quiet-01", high_quality=False))
            self.assertEqual(len(api_lines), 1)
            self.assertIn("UniFi Protect Snapshot", api_lines[0])


if __name__ == "__main__":
    unittest.main()
