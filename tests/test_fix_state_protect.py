import asyncio
import types
import unittest
from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

import _support

import config
import protect_watcher as pw
import unifi_protect as up
import user_memory as um

JPEG = b"\xff\xd8\xff\xe0" + (b"\x00" * 200) + b"\xff\xd9"
CAM = {"id": "c6", "index": 6, "name": "Front", "group": "outdoor", "state": "CONNECTED", "is_ptz": False}
TZ = ZoneInfo("Asia/Bangkok")


class _Channel:
    id = 555

    def __init__(self, fail=0):
        self.fail = fail
        self.posted = []

    async def send(self, **kwargs):
        if self.fail:
            self.fail -= 1
            raise RuntimeError("discord 500")
        self.posted.append(kwargs)
        return types.SimpleNamespace(id=1)


def _bot(channel):
    return types.SimpleNamespace(get_channel=lambda cid: channel)


def _reset():
    for d in (
        pw._prev_gray_frames, pw._clear_gray_frames, pw._camera_had_target, pw._last_poll_ts,
        pw._last_alert_state, pw._camera_snoozed_until, pw._camera_fail_backoff_until,
        pw._camera_consec_errors, pw._camera_blank_count, pw._camera_problem, pw._pending_vision,
        pw._send_fail_count,
    ):
        d.clear()
    pw._notices_sent.clear()
    pw._skip_state.update({"reason": "", "since": 0.0, "since_th": ""})


class ProtectFixTests(unittest.TestCase):
    def setUp(self):
        _reset()
        self._persist = _support.NoPersistence()
        self._persist.__enter__()

    def tearDown(self):
        self._persist.__exit__(None, None, None)
        _reset()

    def test_old_persisted_watch_config_loads(self):
        cfg = pw.normalize_watch_config({"mode": "home", "alert_channel_id": 0, "schedules": {"outdoor": "off"}})
        self.assertEqual(cfg["schedules_once"], {})
        self.assertEqual(cfg["snoozed_until"], {})
        self.assertEqual(cfg["alert_channel_id"], 0)

    def test_cleared_channel_disables_env_fallback(self):
        with patch.object(config, "PROTECT_ALERT_CHANNEL_ID", 42):
            self.assertEqual(pw._resolve_alert_channel_id(pw.normalize_watch_config({"alert_channel_id": -1})), 0)
            self.assertEqual(pw._resolve_alert_channel_id(pw.normalize_watch_config({})), 42)

    def test_night_mode_honours_off_and_once_window_keeps_permanent_schedule(self):
        late = datetime(2026, 12, 7, 23, 30, tzinfo=TZ)
        cfg = pw.normalize_watch_config({"mode": "night", "schedules": {"outdoor": "off"}})
        self.assertFalse(pw.is_camera_armed_now(CAM, cfg, late)[0])
        cfg = pw.normalize_watch_config(
            {"mode": "night", "schedules": {"outdoor": "off"}, "schedules_once": {"outdoor": "23.00-01.00 once@2026-12-07"}}
        )
        self.assertTrue(pw.is_camera_armed_now(CAM, cfg, late)[0])
        self.assertTrue(pw.prune_expired_once_schedules(cfg, datetime(2026, 12, 8, 2, 0, tzinfo=TZ)))
        self.assertEqual(cfg["schedules_once"], {})
        self.assertEqual(cfg["schedules"]["outdoor"], "off")

    def test_string_false_and_truncated_reply(self):
        self.assertEqual(pw.parse_vision_detection_json('{"human_detected": "false"}')["alert_categories"], [])
        cut = pw.parse_vision_detection_json('{"human_detected": true, "human_count": 2, "summary_th": "มี')
        self.assertTrue(cut["parse_ok"])
        self.assertEqual((cut["alert_categories"], cut["human_count"]), (["human"], 2))
        self.assertFalse(pw.parse_vision_detection_json('{"human_detected": false, "veh')["parse_ok"])

    def test_failed_vision_is_retried_on_a_still_scene(self):
        calls = []

        async def _snap(*a, **k):
            return JPEG, {}

        async def _classify(*a, **k):
            calls.append(k["check_kind"])
            if len(calls) == 1:
                raise RuntimeError("down")
            return pw.parse_vision_detection_json('{"human_detected": true}'), "m"

        cfg = pw.normalize_watch_config({"mode": "away", "sweep_min": 0})
        statuses = iter(["motion", "still", "still"])

        def _motion(*a, **k):
            s = next(statuses)
            return {"status": s, "has_motion": s == "motion", "changed_pct": 0.0}

        with (
            patch.object(pw, "fetch_camera_snapshot_async", _snap),
            patch.object(pw, "classify_camera_frame_async", _classify),
            patch.object(pw, "analyze_motion_diff_sync", _motion),
        ):
            results = [asyncio.run(pw.evaluate_camera_once_async(CAM, cfg)) for _ in range(3)]
        self.assertEqual([r["status"] for r in results], ["vision_error", "vision_checked", "still"])
        self.assertEqual(calls, ["motion", "retry"])

    def test_snoozed_camera_skips_vision(self):
        async def _snap(*a, **k):
            return JPEG, {}

        pw._camera_snoozed_until["c6"] = pw.time.time() + 60
        cfg = pw.normalize_watch_config({"mode": "away"})
        with (
            patch.object(pw, "fetch_camera_snapshot_async", _snap),
            patch.object(pw, "analyze_motion_diff_sync", lambda *a, **k: {"status": "motion", "has_motion": True}),
        ):
            self.assertEqual(asyncio.run(pw.evaluate_camera_once_async(CAM, cfg))["status"], "snoozed")

    def _tick(self, channel, cams, result):
        async def _eval(cam, cfg, **k):
            return dict(result, cam=cam)

        cfg = pw.normalize_watch_config({"mode": "away", "alert_channel_id": 555})
        with (
            patch.object(pw, "is_protect_configured", return_value=True),
            patch.object(pw, "get_watch_config", return_value=cfg),
            patch.object(pw, "_should_skip_tick_for_resources", return_value=""),
            patch.object(pw, "list_cameras_async", return_value=cams),
            patch.object(pw, "evaluate_camera_once_async", side_effect=_eval),
            patch.object(pw.asyncio, "sleep", return_value=None),
        ):
            return asyncio.run(pw.run_watch_tick_async(_bot(channel)))

    def test_failed_send_keeps_alert_eligible(self):
        channel = _Channel(fail=2)
        result = {
            "status": "vision_checked", "jpeg_bytes": JPEG, "should_alert": True,
            "fire_categories": ["human"], "detection": {"human_count": 1},
        }
        self.assertEqual(self._tick(channel, [CAM], result)["alerts"], 0)
        self.assertTrue(pw.should_emit_alert("c6", ["human"], 1, 5)[0])
        self.assertIn("c6", pw._pending_vision)

    def test_disconnect_is_reported_once_and_recovery_once(self):
        channel = _Channel()
        down = dict(CAM, state="DISCONNECTED")
        self._tick(channel, [down], {"status": "still"})
        self._tick(channel, [down], {"status": "still"})
        self.assertEqual(len(channel.posted), 1)
        self._tick(channel, [CAM], {"status": "still"})
        self.assertEqual(len(channel.posted), 2)

    def test_transient_503_does_not_mark_hq_forever(self):
        replies = iter([(503, {}, b""), (200, {}, JPEG), (200, {}, JPEG)])
        seen = []

        async def _req(method, path, **k):
            seen.append(k.get("params"))
            return next(replies)

        up._hq_unsupported_camera_ids.clear()
        up._camera_snapshot_params_cache.clear()
        with patch.object(up, "_protect_request_async", _req):
            asyncio.run(up.fetch_camera_snapshot_async("abc"))
            up._hq_retry_after["abc"] = 0.0
            asyncio.run(up.fetch_camera_snapshot_async("abc"))
        self.assertEqual(seen[-1], {"highQuality": "true"})

    def test_camera_output_in_shared_channel_goes_to_owner_dm(self):
        dm, public = [], []

        async def _dm(msg, **k):
            dm.append(msg)

        async def _send(msg, **k):
            public.append(msg)

        channel = types.SimpleNamespace(id=9, permissions_for=lambda r: types.SimpleNamespace(read_messages=True))
        ctx = types.SimpleNamespace(
            author=types.SimpleNamespace(id=111, send=_dm), channel=channel,
            guild=types.SimpleNamespace(default_role=None), send=_send,
        )
        wrapped = up.private_reply_ctx(ctx)
        asyncio.run(wrapped.send("secret"))
        self.assertEqual(dm, ["secret"])
        self.assertNotIn("secret", public[0])

    def test_chat_error_line_hides_raw_text(self):
        line = up.chat_error_line(RuntimeError("UNIFI_API_KEY boom"), "t")
        self.assertNotIn("UNIFI", line)
        self.assertNotIn("boom", line)


if __name__ == "__main__":
    unittest.main()
