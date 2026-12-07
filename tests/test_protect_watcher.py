import asyncio
import io
import types
import unittest
from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

import _support  # noqa: F401

import config
import protect_watcher as pw
import unifi_protect as up
import user_memory as um

try:
    from PIL import Image as _PIL_Image  # noqa: F401
    _HAS_REAL_PIL = not _support.is_stubbed("PIL") and not _support.is_stubbed("PIL.Image")
except Exception:
    _HAS_REAL_PIL = False

try:
    import cv2 as _CV2  # noqa: F401
    import numpy as _NP  # noqa: F401
    _HAS_REAL_CV2 = not _support.is_stubbed("cv2") and not _support.is_stubbed("numpy")
except Exception:
    _HAS_REAL_CV2 = False


def _make_frame_jpeg(
    base_rgb=(90, 100, 110),
    top_clock_rgb=(250, 250, 250),
    object_box=None,
    object_rgb=(240, 40, 40),
    size=(320, 180),
) -> bytes:
    if not _HAS_REAL_PIL:
        return b"\xff\xd8\xff\xe0" + (b"\x00" * 200) + b"\xff\xd9"
    from PIL import Image, ImageDraw

    im = Image.new("RGB", size, base_rgb)
    dr = ImageDraw.Draw(im)
    for x in range(0, size[0], 32):
        dr.rectangle([x, 30, x + 12, 145], fill=(base_rgb[0] + 15, base_rgb[1] + 15, base_rgb[2] + 15))
    dr.rectangle([4, 4, 150, 18], fill=top_clock_rgb)
    if object_box:
        dr.rectangle(object_box, fill=object_rgb)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class ProtectWatcherPhase2Tests(unittest.TestCase):
    def setUp(self):
        pw._prev_gray_frames.clear()
        pw._last_sweep_ts.clear()
        pw._last_alert_state.clear()
        pw._camera_snoozed_until.clear()
        pw._camera_fail_backoff_until.clear()
        pw._camera_consec_errors.clear()
        pw._daily_stats["date"] = ""
        pw._reset_daily_stats_if_needed()
        up._gemma_vision_cooldown_until.clear()

    def test_schedule_midnight_wrap_and_arming_modes(self):
        tz = ZoneInfo("Asia/Bangkok")
        self.assertTrue(pw.is_time_in_schedule("22.00-06.00", datetime(2026, 12, 7, 23, 15, tzinfo=tz)))
        self.assertTrue(pw.is_time_in_schedule("22.00-06.00", datetime(2026, 12, 8, 5, 59, tzinfo=tz)))
        self.assertFalse(pw.is_time_in_schedule("22.00-06.00", datetime(2026, 12, 8, 6, 0, tzinfo=tz)))
        self.assertFalse(pw.is_time_in_schedule("22.00-06.00", datetime(2026, 12, 7, 14, 0, tzinfo=tz)))
        self.assertTrue(pw.is_time_in_schedule("24h", datetime(2026, 12, 7, 14, 0, tzinfo=tz)))
        self.assertFalse(pw.is_time_in_schedule("off", datetime(2026, 12, 7, 23, 0, tzinfo=tz)))

        out_cam = {"id": "c_out", "name": "Front Outdoor", "group": "outdoor", "state": "CONNECTED"}
        in_cam = {"id": "c_in", "name": "Office", "group": "indoor", "state": "CONNECTED"}

        cfg_home = pw.normalize_watch_config({"mode": "home"})
        t_night = datetime(2026, 12, 7, 23, 30, tzinfo=tz)
        t_day = datetime(2026, 12, 7, 14, 0, tzinfo=tz)
        self.assertTrue(pw.is_camera_armed_now(out_cam, cfg_home, t_night)[0])
        self.assertFalse(pw.is_camera_armed_now(out_cam, cfg_home, t_day)[0])
        self.assertFalse(pw.is_camera_armed_now(in_cam, cfg_home, t_night)[0])

        cfg_night = pw.normalize_watch_config({"mode": "night"})
        self.assertTrue(pw.is_camera_armed_now(out_cam, cfg_night, t_night)[0])
        self.assertTrue(pw.is_camera_armed_now(in_cam, cfg_night, t_night)[0])

        cfg_away = pw.normalize_watch_config({"mode": "away", "camera_overrides": {"c_in": "off"}})
        self.assertTrue(pw.is_camera_armed_now(out_cam, cfg_away, t_day)[0])
        self.assertFalse(pw.is_camera_armed_now(in_cam, cfg_away, t_day)[0])

    @unittest.skipUnless(_HAS_REAL_PIL or _HAS_REAL_CV2, "Neither Pillow nor OpenCV installed in local test environment")
    def test_motion_gate_masks_osd_clock_detects_person_and_guards_ptz_shift(self):
        f1 = _make_frame_jpeg(base_rgb=(90, 100, 110), top_clock_rgb=(250, 250, 250))
        r1 = pw.analyze_motion_diff_sync("cam6", f1, cam_group="outdoor", sensitivity="normal", is_ptz=True)
        self.assertEqual(r1["status"], "baseline_init")

        f2 = _make_frame_jpeg(base_rgb=(90, 100, 110), top_clock_rgb=(15, 15, 15))
        r2 = pw.analyze_motion_diff_sync("cam6", f2, cam_group="outdoor", sensitivity="normal", is_ptz=True)
        self.assertEqual(r2["status"], "still")
        self.assertFalse(r2["has_motion"])

        f3 = _make_frame_jpeg(base_rgb=(90, 100, 110), object_box=[110, 60, 195, 150], object_rgb=(245, 245, 245))
        r3 = pw.analyze_motion_diff_sync("cam6", f3, cam_group="outdoor", sensitivity="normal", is_ptz=True)
        self.assertEqual(r3["status"], "motion")
        self.assertTrue(r3["has_motion"])

        if _HAS_REAL_PIL:
            from PIL import Image, ImageDraw
            im_pan = Image.new("RGB", (320, 180), (20, 20, 20))
            dr = ImageDraw.Draw(im_pan)
            dr.rectangle([0, 22, 160, 180], fill=(220, 220, 220))
            dr.rectangle([160, 22, 320, 180], fill=(15, 15, 15))
            buf = io.BytesIO()
            im_pan.save(buf, format="JPEG", quality=90)
            f4 = buf.getvalue()
            r4 = pw.analyze_motion_diff_sync("cam6", f4, cam_group="outdoor", sensitivity="normal", is_ptz=True)
            self.assertEqual(r4["status"], "ptz_shift")
            self.assertFalse(r4["has_motion"])

    def test_vision_json_parser_and_alert_cooldown_escalation_and_snooze(self):
        raw_json = (
            '```json\n'
            '{"human_detected": true, "human_count": 1, "foreign_object_detected": false, '
            '"vehicle_detected": false, "animal_detected": false, "alert_categories": ["human"], '
            '"severity": "high", "summary_th": "พบบุคคล 1 คนเดินใกล้ประตูรั้วหน้าบ้านค่ะ", '
            '"objects_seen": ["person", "white car"]}\n```'
        )
        parsed = pw.parse_vision_detection_json(raw_json)
        self.assertTrue(parsed["parse_ok"])
        self.assertTrue(parsed["human_detected"])
        self.assertEqual(parsed["human_count"], 1)
        self.assertEqual(parsed["alert_categories"], ["human"])

        ok1, cats1 = pw.should_emit_alert("c1", ["human"], 1, cooldown_min=5, now_mono=1000.0, now_wall=5000.0)
        self.assertTrue(ok1)
        self.assertEqual(cats1, ["human"])
        pw.record_alert_emitted("c1", ["human"], 1, now_mono=1000.0)

        ok2, _ = pw.should_emit_alert("c1", ["human"], 1, cooldown_min=5, now_mono=1060.0, now_wall=5060.0)
        self.assertFalse(ok2)

        ok3, cats3 = pw.should_emit_alert("c1", ["human"], 2, cooldown_min=5, now_mono=1060.0, now_wall=5060.0)
        self.assertTrue(ok3)
        self.assertEqual(cats3, ["human"])

        pw._camera_snoozed_until["c1"] = 6000.0
        ok4, _ = pw.should_emit_alert("c1", ["human"], 3, cooldown_min=5, now_mono=2000.0, now_wall=5500.0)
        self.assertFalse(ok4)

    def test_fast_google_timeout_sets_cooldown_and_fails_over_to_cloudflare(self):
        sample_jpg = _make_frame_jpeg()
        google_calls = []
        cf_calls = []

        class _TimeoutSession:
            def post(self, url, **kwargs):
                google_calls.append((url, kwargs.get("timeout")))
                raise asyncio.TimeoutError("simulated slow google")

        async def _fake_cf(prompt_text, mime_type, b64_img, **kwargs):
            cf_calls.append(kwargs.get("purpose"))
            return '{"human_detected": false, "human_count": 0, "foreign_object_detected": false, "alert_categories": [], "severity": "none", "summary_th": "ปกติค่ะ", "objects_seen": []}'

        import llm_providers

        cam = {"id": "c6", "name": "Front Outdoor", "group": "outdoor", "state": "CONNECTED", "index": 6}
        wcfg = pw.normalize_watch_config({"mode": "home", "provider": "auto", "cf_daily_cap": 250})

        with (
            patch.object(config, "GEMINI_API_KEY", "test-key"),
            patch.object(config, "CF_ACCOUNT_ID", "cf-acc"),
            patch.object(config, "CF_API_TOKEN", "cf-tok"),
            patch.object(up, "get_http_session", return_value=_TimeoutSession()),
            patch.object(llm_providers, "call_cloudflare_vision_chat", side_effect=_fake_cf),
        ):
            det1, mod1 = asyncio.run(pw.classify_camera_frame_async(sample_jpg, cam, wcfg, check_kind="motion"))
            self.assertTrue(det1["parse_ok"])
            self.assertTrue(mod1.startswith("cf/"))
            self.assertEqual(len(google_calls), 2)
            det2, mod2 = asyncio.run(pw.classify_camera_frame_async(sample_jpg, cam, wcfg, check_kind="motion"))
            self.assertTrue(mod2.startswith("cf/"))
            self.assertEqual(len(google_calls), 2)
            self.assertEqual(len(cf_calls), 2)
            self.assertEqual(pw._daily_stats["vision_cf"], 2)

    def test_watch_command_owner_only_and_meta_watch_persistence(self):
        sent = []

        class _NonOwnerCtx:
            author = types.SimpleNamespace(id=999)
            channel = types.SimpleNamespace(id=12345)

            async def send(self, msg, **kw):
                sent.append(msg)

        asyncio.run(pw.handle_watch_command(_NonOwnerCtx(), "mode home"))
        self.assertEqual(len(sent), 1)
        self.assertIn("เฉพาะเจ้าของบอท", sent[0])

        orig_meta = dict(um.user_profiles.get(um.META_KEY) or {})
        try:
            with (
                patch.object(um, "save_user_profiles_local_async", return_value=None),
                patch.object(um, "backup_user_profiles_to_discord", return_value=None),
            ):
                asyncio.run(um.save_protect_config({"groups": {"c6": "outdoor"}, "aliases": {"c6": "หน้าบ้าน"}}))
                asyncio.run(pw.save_watch_config({"mode": "home", "alert_channel_id": 777888, "ptz_cameras": {"c6": True}}))
            loaded_all = um.get_protect_config()
            self.assertEqual(loaded_all["groups"]["c6"], "outdoor")
            self.assertEqual(loaded_all["aliases"]["c6"], "หน้าบ้าน")
            self.assertEqual(loaded_all["watch"]["mode"], "home")
            self.assertEqual(loaded_all["watch"]["alert_channel_id"], 777888)
            self.assertTrue(loaded_all["watch"]["ptz_cameras"]["c6"])
            with (
                patch.object(um, "save_user_profiles_local_async", return_value=None),
                patch.object(um, "backup_user_profiles_to_discord", return_value=None),
            ):
                asyncio.run(um.save_protect_config({"groups": {"c6": "outdoor", "c1": "indoor"}, "aliases": {"c6": "หน้าบ้าน"}}))
            loaded_after = um.get_protect_config()
            self.assertEqual(loaded_after["watch"]["mode"], "home")
            self.assertEqual(loaded_after["watch"]["alert_channel_id"], 777888)
        finally:
            um.user_profiles[um.META_KEY] = orig_meta

    def test_end_to_end_watch_tick_sends_alert_to_locked_channel(self):
        posted = []

        class _FakeChannel:
            id = 555666

            async def send(self, **kwargs):
                posted.append(kwargs)
                return types.SimpleNamespace(id=999111)

        class _FakeBot:
            def is_ready(self):
                return True

            def get_channel(self, cid):
                return _FakeChannel() if cid == 555666 else None

        fake_cam = {"id": "c6", "index": 6, "name": "Front Outdoor", "group": "outdoor", "state": "CONNECTED", "is_ptz": True}
        wcfg = pw.normalize_watch_config({"mode": "away", "alert_channel_id": 555666})
        sample_jpg = _make_frame_jpeg()

        async def _fake_eval(cam, cfg, **kw):
            return {
                "cam": cam,
                "status": "vision_checked",
                "check_kind": "motion",
                "motion": {"changed_pct": 4.2, "largest_blob_pct": 2.1},
                "jpeg_bytes": sample_jpg,
                "detection": {
                    "human_detected": True,
                    "human_count": 1,
                    "foreign_object_detected": False,
                    "alert_categories": ["human"],
                    "severity": "high",
                    "summary_th": "พบบุคคล 1 คนเดินอยู่หน้าประตูรั้วค่ะ",
                    "objects_seen": ["person"],
                    "parse_ok": True,
                },
                "used_model": "gemma-4-31b-it",
                "matched_categories": ["human"],
                "fire_categories": ["human"],
                "should_alert": True,
            }

        with (
            patch.object(pw, "is_protect_configured", return_value=True),
            patch.object(pw, "get_watch_config", return_value=wcfg),
            patch.object(pw, "_should_skip_tick_for_resources", return_value=""),
            patch.object(pw, "list_cameras_async", return_value=[fake_cam]),
            patch.object(pw, "evaluate_camera_once_async", side_effect=_fake_eval),
        ):
            summary = asyncio.run(pw.run_watch_tick_async(_FakeBot()))

        self.assertEqual(summary["armed"], 1)
        self.assertEqual(summary["alerts"], 1)
        self.assertEqual(len(posted), 1)
        self.assertIn("embed", posted[0])
        self.assertIn("view", posted[0])


    def test_owner_only_help_headers_button_label_and_vision_sanitizer(self):
        # 1. Owner-only help headers across modules must NOT display `(เฉพาะเจ้าของบอท)`
        self.assertNotIn("เฉพาะเจ้าของบอท", up.CAM_HELP_TEXT)
        self.assertNotIn("เฉพาะเจ้าของบอท", pw.WATCH_HELP_TEXT)
        self.assertNotIn("เฉพาะเจ้าของบอท", config._DEBUG_HELP_TEXT)

        # 2. Rename "AI ตรวจภาพนี้" button -> natural Thai label without "AI"
        self.assertNotIn("AI ตรวจภาพนี้", up.CAM_HELP_TEXT)
        self.assertIn("ช่วยดูภาพนี้", up.CAM_HELP_TEXT)

        # 3. Vision JSON summary_th passes through Yukino sanitizer (strips male particle / stiff apology)
        raw = (
            '{"human_detected": false, "human_count": 0, "foreign_object_detected": false, '
            '"alert_categories": [], "severity": "none", '
            '"summary_th": "ขออภัยครับ หน้าบ้านปกติครับ", "objects_seen": []}'
        )
        parsed = pw.parse_vision_detection_json(raw)
        self.assertTrue(parsed["parse_ok"])
        self.assertNotIn("ครับ", parsed["summary_th"])
        self.assertNotIn("ขออภัย", parsed["summary_th"])

        # 4. Non-owner interaction_check blocks CameraSnapshotView, GroupGridRefreshView, and ProtectAlertView
        blocked_msgs = []

        class _FakeResp:
            async def send_message(self, msg, **kw):
                blocked_msgs.append(msg)

        non_owner_inter = types.SimpleNamespace(user=types.SimpleNamespace(id=999), response=_FakeResp())
        v1 = up.CameraSnapshotView({"id": "c1", "name": "Front", "group": "outdoor", "state": "CONNECTED", "index": 1}, b"", 1)
        v2 = up.GroupGridRefreshView("outdoor")
        v3 = pw.ProtectAlertView({"id": "c1", "name": "Front", "group": "outdoor", "state": "CONNECTED", "index": 1}, b"", [])
        self.assertFalse(asyncio.run(v1.interaction_check(non_owner_inter)))
        self.assertFalse(asyncio.run(v2.interaction_check(non_owner_inter)))
        self.assertFalse(asyncio.run(v3.interaction_check(non_owner_inter)))
        self.assertEqual(len(blocked_msgs), 3)


if __name__ == "__main__":
    unittest.main()
