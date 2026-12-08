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
    dr.rectangle([4, 4, 110, 16], fill=top_clock_rgb)
    if object_box:
        dr.rectangle(object_box, fill=object_rgb)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class ProtectWatcherPhase2Tests(unittest.TestCase):
    def setUp(self):
        pw._prev_gray_frames.clear()
        pw._clear_gray_frames.clear()
        pw._camera_had_target.clear()
        pw._last_poll_ts.clear()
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


    def test_camera_cache_ttl_5min_and_10s_interval_and_overlay_config(self):
        self.assertEqual(up.CAMERA_CACHE_TTL_SEC, 300.0)
        self.assertEqual(pw.MIN_WATCH_INTERVAL_SEC, 10)

        cfg_fast = pw.normalize_watch_config({"interval_sec": 10, "overlay": True})
        self.assertEqual(cfg_fast["interval_sec"], 10)
        self.assertTrue(cfg_fast["overlay"])

        cfg_clamped = pw.normalize_watch_config({"interval_sec": 3, "overlay": False})
        self.assertEqual(cfg_clamped["interval_sec"], 10)
        self.assertFalse(cfg_clamped["overlay"])

        cfg_hi = pw.normalize_watch_config({"interval_sec": 999})
        self.assertEqual(cfg_hi["interval_sec"], 600)

    def test_vision_json_parses_detections_box_2d_and_filters_invalid_boxes(self):
        raw = (
            '{"human_detected": true, "human_count": 1, "foreign_object_detected": false, '
            '"alert_categories": ["human"], "severity": "high", '
            '"summary_th": "มีคนเดินอยู่หน้าบ้านค่ะ", "objects_seen": ["person"], '
            '"detections": ['
            '  {"label": "person", "confidence": 0.93, "box_2d": [200, 300, 750, 480]},'
            '  {"label": "human", "confidence": 0.88, "box_2d": [0, 0, 995, 995]},'
            '  {"label": "car", "confidence": 85, "box_2d": [400, 100, 620, 350]},'
            '  {"label": "human", "confidence": 0.5, "box_2d": [500, 500, 400, 600]}'
            ']}'
        )
        parsed = pw.parse_vision_detection_json(raw)
        self.assertTrue(parsed["parse_ok"])
        dets = parsed["detections"]
        # Full-frame (995x995) and inverted (500 > 400) boxes are rejected; person->human & car->vehicle kept!
        self.assertEqual(len(dets), 2)
        self.assertEqual(dets[0]["label"], "human")
        self.assertEqual(dets[0]["confidence"], 0.93)
        self.assertEqual(dets[0]["box_2d"], [200, 300, 750, 480])
        self.assertEqual(dets[1]["label"], "vehicle")
        self.assertEqual(dets[1]["confidence"], 0.85)

    @unittest.skipUnless(_HAS_REAL_PIL, "Pillow not installed in local test environment")
    def test_minimal_bounding_box_overlay_renders_valid_jpeg_and_preserves_size(self):
        from PIL import Image

        src_jpg = _make_frame_jpeg(base_rgb=(90, 100, 110), object_box=[110, 60, 195, 150], size=(640, 360))
        dets = [{"label": "human", "confidence": 0.94, "box_2d": [330, 170, 830, 310], "source": "vision"}]

        # With valid detection -> modified JPEG with identical resolution
        annotated = pw.render_detection_overlay_jpeg_sync(src_jpg, dets, matched_categories=["human"])
        self.assertNotEqual(annotated, src_jpg)
        self.assertTrue(annotated.startswith(b"\xff\xd8"))
        with Image.open(io.BytesIO(annotated)) as im:
            self.assertEqual(im.size, (640, 360))

        # With fallback motion box when Vision omitted `detections` -> still annotates cleanly
        annotated_fb = pw.render_detection_overlay_jpeg_sync(
            src_jpg, [], matched_categories=["human"], fallback_motion_box_2d=[330, 170, 830, 310]
        )
        self.assertNotEqual(annotated_fb, src_jpg)

        # With empty detections & no fallback -> returns original bytes untouched
        untouched = pw.render_detection_overlay_jpeg_sync(src_jpg, [], matched_categories=["human"])
        self.assertEqual(untouched, src_jpg)


    @unittest.skipUnless(_HAS_REAL_PIL, "Pillow not installed in local test environment")
    def test_unifi_protect_blue_corner_brackets_and_white_pill_style(self):
        from PIL import Image

        # Neutral dark-gray test frame so drawn UniFi blue corners & white badge text stand out cleanly
        src_jpg = _make_frame_jpeg(base_rgb=(70, 72, 75), size=(640, 360))
        dets = [{"label": "human", "confidence": 0.96, "box_2d": [300, 350, 820, 560], "source": "vision"}]

        out_jpg = pw.render_detection_overlay_jpeg_sync(src_jpg, dets, matched_categories=["human"])
        self.assertEqual(pw.OVERLAY_BOX_COLORS["human"], pw.OVERLAY_UNIFI_BLUE)
        with Image.open(io.BytesIO(out_jpg)) as im:
            self.assertEqual(im.size, (640, 360))
            px = im.load()
            # Top-left corner bracket pixel (x1=224, y1=108) must be UniFi sky-blue (B > R + 60)
            r_c, g_c, b_c = px[224, 108]
            self.assertGreater(b_c, r_c + 60)
            # Midpoint of top edge (x=291, y=108) must NOT have a closed line (corner brackets only!)
            r_m, g_m, b_m = px[291, 108]
            self.assertLess(abs(b_m - r_m), 25)


    def test_schedule_overnight_repeat_weekdays_and_once_expiration(self):
        tz = ZoneInfo("Asia/Bangkok")
        # 1. Overnight 08.00-05.30 daily
        self.assertEqual(pw.normalize_schedule_spec("08.00-05.30"), "08.00-05.30")
        self.assertTrue(pw.is_time_in_schedule("08.00-05.30", datetime(2026, 12, 8, 8, 0, tzinfo=tz)))
        self.assertTrue(pw.is_time_in_schedule("08.00-05.30", datetime(2026, 12, 8, 23, 59, tzinfo=tz)))
        self.assertTrue(pw.is_time_in_schedule("08.00-05.30", datetime(2026, 12, 9, 5, 29, tzinfo=tz)))
        self.assertFalse(pw.is_time_in_schedule("08.00-05.30", datetime(2026, 12, 9, 5, 30, tzinfo=tz)))
        self.assertFalse(pw.is_time_in_schedule("08.00-05.30", datetime(2026, 12, 9, 7, 59, tzinfo=tz)))

        # 2. Overnight weekdays: Fri 08.00 -> Sat 05.30 finishes on Saturday morning, then rests all weekend!
        # 2026-12-11 is Friday, 2026-12-12 is Saturday, 2026-12-13 is Sunday, 2026-12-14 is Monday
        spec_wd = pw.normalize_schedule_spec("08.00-05.30 weekdays")
        self.assertEqual(spec_wd, "08.00-05.30 weekdays")
        self.assertTrue(pw.is_time_in_schedule(spec_wd, datetime(2026, 12, 11, 22, 0, tzinfo=tz)))
        self.assertTrue(pw.is_time_in_schedule(spec_wd, datetime(2026, 12, 12, 4, 30, tzinfo=tz)))
        self.assertFalse(pw.is_time_in_schedule(spec_wd, datetime(2026, 12, 12, 5, 30, tzinfo=tz)))
        self.assertFalse(pw.is_time_in_schedule(spec_wd, datetime(2026, 12, 12, 14, 0, tzinfo=tz)))
        self.assertFalse(pw.is_time_in_schedule(spec_wd, datetime(2026, 12, 13, 3, 0, tzinfo=tz)))
        self.assertTrue(pw.is_time_in_schedule(spec_wd, datetime(2026, 12, 14, 8, 5, tzinfo=tz)))

        # 3. Non-repeating `once`: created Tue 19:00 -> active until Wed 05:30, then expires and prunes!
        t_set = datetime(2026, 12, 8, 19, 0, tzinfo=tz)
        spec_once = pw.normalize_schedule_spec("08.00-05.30 once", now_dt=t_set)
        self.assertEqual(spec_once, "08.00-05.30 once@2026-12-08")
        self.assertTrue(pw.is_time_in_schedule(spec_once, datetime(2026, 12, 8, 20, 0, tzinfo=tz)))
        self.assertTrue(pw.is_time_in_schedule(spec_once, datetime(2026, 12, 9, 5, 25, tzinfo=tz)))
        self.assertFalse(pw.is_time_in_schedule(spec_once, datetime(2026, 12, 9, 5, 30, tzinfo=tz)))
        self.assertTrue(pw.is_schedule_expired(spec_once, datetime(2026, 12, 9, 5, 30, tzinfo=tz)))

        cfg = pw.normalize_watch_config({"mode": "home", "camera_settings": {"c9": {"schedule": spec_once, "interval_sec": 10}}})
        self.assertTrue(pw.prune_expired_once_schedules(cfg, datetime(2026, 12, 9, 5, 35, tzinfo=tz)))
        self.assertNotIn("schedule", cfg["camera_settings"]["c9"])
        self.assertEqual(cfg["camera_settings"]["c9"]["interval_sec"], 10)

    def test_per_camera_settings_inheritance_and_independent_polling(self):
        cam9 = {"id": "c9", "index": 9, "name": "Rear Side", "group": "outdoor", "state": "CONNECTED"}
        cam6 = {"id": "c6", "index": 6, "name": "Front Outdoor", "group": "outdoor", "state": "CONNECTED"}
        wcfg = pw.normalize_watch_config({
            "mode": "away",
            "alert_channel_id": 555666,
            "interval_sec": 60,
            "sensitivity": "normal",
            "camera_settings": {
                "c9": {"interval_sec": 10, "sensitivity": "high", "zone": [25, 0, 58, 38], "cooldown_min": 2},
            },
        })
        eff9 = pw.get_effective_camera_settings(cam9, wcfg)
        eff6 = pw.get_effective_camera_settings(cam6, wcfg)
        self.assertEqual(eff9["interval_sec"], 10)
        self.assertEqual(eff9["sensitivity"], "high")
        self.assertEqual(eff9["zone"], [25, 0, 58, 38])
        self.assertEqual(eff9["cooldown_min"], 2)
        self.assertEqual(eff6["interval_sec"], 60)
        self.assertEqual(eff6["sensitivity"], "normal")
        self.assertIsNone(eff6["zone"])

        # Independent polling: after first poll, advancing 12s polls ONLY cam9 (10s), skipping cam6 (60s)!
        polled_ids = []

        async def _fake_eval(cam, cfg, **kw):
            polled_ids.append(cam["id"])
            return {"cam": cam, "status": "still", "should_alert": False}

        class _FakeBot:
            def get_channel(self, cid):
                return types.SimpleNamespace(id=cid)

        pw._last_poll_ts.clear()
        with (
            patch.object(pw, "is_protect_configured", return_value=True),
            patch.object(pw, "get_watch_config", return_value=wcfg),
            patch.object(pw, "_should_skip_tick_for_resources", return_value=""),
            patch.object(pw, "list_cameras_async", return_value=[cam9, cam6]),
            patch.object(pw, "evaluate_camera_once_async", side_effect=_fake_eval),
        ):
            r1 = asyncio.run(pw.run_watch_tick_async(_FakeBot(), respect_per_camera_interval=True))
            self.assertEqual(r1["polled"], 2)
            # Simulate 12 seconds elapsed since both were polled
            now_m = pw.time.monotonic()
            pw._last_poll_ts["c9"] = now_m - 12.0
            pw._last_poll_ts["c6"] = now_m - 12.0
            polled_ids.clear()
            r2 = asyncio.run(pw.run_watch_tick_async(_FakeBot(), respect_per_camera_interval=True))
            self.assertEqual(r2["polled"], 1)
            self.assertEqual(polled_ids, ["c9"])

    @unittest.skipUnless(_HAS_REAL_PIL and _HAS_REAL_CV2, "Requires Pillow + OpenCV")
    def test_top_left_osd_mask_roi_zone_and_empty_scene_departure_skip(self):
        # 1. Motion in top-center door area (x=125..170, y=4..42) is NO LONGER masked by top-left OSD clock!
        empty = _make_frame_jpeg(base_rgb=(90, 100, 110), top_clock_rgb=(250, 250, 250))
        door_person = _make_frame_jpeg(
            base_rgb=(90, 100, 110),
            top_clock_rgb=(20, 20, 20),
            object_box=[125, 4, 165, 48],
            object_rgb=(245, 245, 245),
        )
        # Inside door ROI [35, 0, 58, 35], that small door person is a HUGE fraction of the ROI -> motion!
        pw._clear_gray_frames.clear()
        pw._camera_had_target.clear()
        r_init = pw.analyze_motion_diff_sync("c9", empty, cam_group="outdoor", sensitivity="normal", roi_zone=[35, 0, 58, 35])
        self.assertEqual(r_init["status"], "baseline_init")
        r_enter = pw.analyze_motion_diff_sync("c9", door_person, cam_group="outdoor", sensitivity="normal", roi_zone=[35, 0, 58, 35])
        self.assertEqual(r_enter["status"], "motion")
        self.assertTrue(r_enter["has_motion"])

        # 2. Simulate Vision confirmed target present, then person walks out (returns to `empty`) -> departure_clear!
        pw._camera_had_target["c9"] = True
        r_leave = pw.analyze_motion_diff_sync("c9", empty, cam_group="outdoor", sensitivity="normal", roi_zone=[35, 0, 58, 35])
        self.assertEqual(r_leave["status"], "departure_clear")
        self.assertFalse(r_leave["has_motion"])

        # 3. Motion OUTSIDE the ROI (right side x=240..300) is ignored completely!
        outside = _make_frame_jpeg(base_rgb=(90, 100, 110), object_box=[240, 60, 305, 140], object_rgb=(245, 245, 245))
        r_out = pw.analyze_motion_diff_sync("c9", outside, cam_group="outdoor", sensitivity="normal", roi_zone=[35, 0, 58, 35])
        self.assertEqual(r_out["status"], "still")
        self.assertFalse(r_out["has_motion"])

    @unittest.skipUnless(_HAS_REAL_PIL, "Pillow not installed in local test environment")
    def test_supersampled_small_icon_pill_stacking_distant_box_and_zone_preview(self):
        from PIL import Image

        # Distant small human box (width 10/1000) is now preserved instead of discarded!
        raw = '{"human_detected": true, "human_count": 1, "alert_categories": ["human"], "detections": [{"label": "human", "confidence": 0.90, "box_2d": [290, 585, 385, 595]}]}'
        parsed = pw.parse_vision_detection_json(raw)
        self.assertEqual(len(parsed["detections"]), 1)

        # Two closely overlapping humans render cleanly on 640x360 without crashing or corrupting dimensions
        src = _make_frame_jpeg(base_rgb=(75, 78, 82), size=(640, 360))
        close_dets = [
            {"label": "human", "confidence": 0.95, "box_2d": [260, 510, 590, 560], "source": "vision"},
            {"label": "human", "confidence": 0.92, "box_2d": [270, 540, 590, 600], "source": "vision"},
        ]
        out = pw.render_detection_overlay_jpeg_sync(src, close_dets, matched_categories=["human"])
        with Image.open(io.BytesIO(out)) as im:
            self.assertEqual(im.size, (640, 360))

        # Oversized tree/shadow motion fallback (>24% width) is ignored cleanly
        untouched = pw.render_detection_overlay_jpeg_sync(
            src, [], matched_categories=["human"], fallback_motion_box_2d=[100, 500, 550, 820]
        )
        self.assertEqual(untouched, src)

        # Zone preview helper renders valid JPEG with identical dimensions
        zp = pw.render_zone_preview_jpeg_sync(src, [25, 0, 58, 38], cam_label="Rear Side")
        self.assertNotEqual(zp, src)
        with Image.open(io.BytesIO(zp)) as im:
            self.assertEqual(im.size, (640, 360))

    def test_gemma_vision_sends_minimal_thinking_and_26b_first(self):
        captured = []

        class _FakeResp:
            status = 200
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            async def json(self):
                return {"candidates": [{"content": {"parts": [{"text": '{"human_detected": false}'}]}}]}

        class _FakeSession:
            def post(self, url, **kwargs):
                captured.append((url, kwargs.get("json"), kwargs.get("timeout")))
                return _FakeResp()

        with (
            patch.object(config, "GEMINI_API_KEY", "test-key"),
            patch.object(up, "get_http_session", return_value=_FakeSession()),
        ):
            txt, mod = asyncio.run(
                up.call_protect_gemma_vision_async(_make_frame_jpeg(), "check", provider_mode="google")
            )
        self.assertIn("human_detected", txt)
        self.assertEqual(mod, "gemma-4-26b-a4b-it")
        self.assertEqual(captured[0][1]["generationConfig"]["thinkingConfig"]["thinkingLevel"], "MINIMAL")
        self.assertIn("inlineData", captured[0][1]["contents"][0]["parts"][0])


if __name__ == "__main__":
    unittest.main()
