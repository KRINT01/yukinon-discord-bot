import asyncio
import io
import time
import unittest
from unittest.mock import patch

import _support  # noqa: F401

import config


class DebugCommandAndTraceTests(unittest.TestCase):
    def setUp(self):
        config.set_debug_mode(enabled=False, level="summary", cat_filter="all")
        config.channel_debug_traces.clear()
        config._DEBUG_TRACE_CTX.set(None)

    def tearDown(self):
        config.set_debug_mode(enabled=False, level="summary", cat_filter="all")
        config.channel_debug_traces.clear()
        config._DEBUG_TRACE_CTX.set(None)

    def test_bare_toggle_and_numeric_ttl_and_off(self):
        # Bare `!debug` turns ON with default 60m auto-off
        reply_on, att, _ = config.handle_debug_command_args("", channel_id=101)
        self.assertIsNone(att)
        self.assertIn("เปิดโหมด Debug", reply_on)
        st = config.get_debug_status(101)
        self.assertTrue(st["enabled"])
        self.assertFalse(st["unlimited"])
        self.assertGreaterEqual(st["remaining_minutes"], 59)

        # Bare `!debug` again toggles OFF
        reply_off, _, _ = config.handle_debug_command_args("", channel_id=101)
        self.assertIn("ปิดโหมด Debug", reply_off)
        self.assertFalse(config.get_debug_status(101)["enabled"])

        # Bare numeric `!debug 30` turns ON for 30m
        reply_30, _, _ = config.handle_debug_command_args("30", channel_id=101)
        self.assertIn("30", reply_30)
        self.assertTrue(config.get_debug_status(101)["enabled"])

        # `!debug 0` turns ON without auto-off timer
        reply_0, _, _ = config.handle_debug_command_args("0", channel_id=101)
        self.assertIn("ไม่จำกัดเวลา", reply_0)
        self.assertTrue(config.get_debug_status(101)["unlimited"])

        # `!debug off` disables
        config.handle_debug_command_args("off", channel_id=101)
        self.assertFalse(config.get_debug_status(101)["enabled"])

    def test_auto_expiry_turns_debug_off(self):
        config.set_debug_mode(enabled=True, minutes=1)
        self.assertTrue(config.is_debug_enabled("web"))
        config._debug_runtime_cfg["expires_at"] = time.time() - 5.0
        self.assertFalse(config.is_debug_enabled("web"))
        self.assertFalse(config.get_debug_status()["enabled"])

    def test_level_and_filter_controls_live_stderr_output(self):
        config.handle_debug_command_args("on 15", channel_id=202)
        config.handle_debug_command_args("filter web", channel_id=202)
        config.handle_debug_command_args("level verbose", channel_id=202)
        st = config.get_debug_status(202)
        self.assertEqual(st["filter"], "web")
        self.assertEqual(st["level"], "verbose")

        buf = io.StringIO()
        with patch.object(config.sys, "stderr", buf):
            config.begin_turn_trace(202, "https://example.com/manga", kind="chat")
            config.debug_log("ocr", "SingleImageOCR", "ignored by web filter", preview="ocr preview")
            config.debug_log("web", "FetchWebpage", "status=200", preview="alpha " * 90)

        out = buf.getvalue()
        self.assertIn("[web] FetchWebpage", out)
        self.assertNotIn("[ocr] SingleImageOCR", out)
        # Verbose level keeps >260 chars
        self.assertIn("alpha " * 60, out)

    def test_secret_and_base64_scrubbing(self):
        with patch.object(config, "GEMINI_API_KEY", "AIzaSyFakeSecretKey987654321"):
            raw = (
                "url=https://api.example.com?key=AIzaSyFakeSecretKey987654321 "
                "Authorization: Bearer super_secret_token_123456 "
                "data:image/jpeg;base64,ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+/== "
                + ("Ab9+/Cd8" * 24)
            )
            scrubbed = config._scrub_debug_text(raw)
        self.assertNotIn("AIzaSyFakeSecretKey987654321", scrubbed)
        self.assertNotIn("super_secret_token_123456", scrubbed)
        self.assertIn("[REDACTED]", scrubbed)
        self.assertIn("<data-uri-base64-omitted>", scrubbed)
        self.assertIn("<base64-omitted>", scrubbed)

    def test_ring_buffer_records_last_5_turns_even_when_live_debug_off_and_supports_debug_last(self):
        # Live debug is OFF, yet ring buffer still records last 5 turns for `!debug last`
        self.assertFalse(config.is_debug_enabled("web"))
        for i in range(1, 8):
            config.begin_turn_trace(303, f"turn {i}", kind="chat")
            config.debug_log("web", "Step", f"n={i}", preview=f"body-{i} " + ("detail " * 70))

        self.assertEqual(len(config.channel_debug_traces[303]), config.DEBUG_MAX_TRACES_PER_CHANNEL)

        # `!debug last` shows newest turn (#7) in summary mode
        rep_last, att_last, _ = config.handle_debug_command_args("last", channel_id=303)
        self.assertIsNone(att_last)
        self.assertIn("turn 7", rep_last)
        self.assertIn("n=7", rep_last)

        # `!debug last 2 full` shows turn #6 with verbose preview
        rep_prev, att_prev, _ = config.handle_debug_command_args("last 2 full", channel_id=303)
        combined = rep_prev + (att_prev or "")
        self.assertIn("turn 6", combined)
        self.assertIn("detail " * 50, combined)

    def test_contextvar_isolates_concurrent_async_turns(self):
        async def _worker(ch_id: int, label: str):
            config.begin_turn_trace(ch_id, label, kind="chat")
            await asyncio.sleep(0.01)
            config.debug_log("route", "Chosen", f"label={label}")

        async def _run():
            await asyncio.gather(_worker(401, "alpha"), _worker(402, "beta"))

        asyncio.run(_run())
        _, t1 = config.format_channel_trace(401)
        _, t2 = config.format_channel_trace(402)
        self.assertIn("label=alpha", t1)
        self.assertNotIn("label=beta", t1)
        self.assertIn("label=beta", t2)
        self.assertNotIn("label=alpha", t2)


    def test_verbose_expands_detail_and_preview_and_debug_last_inherits_level(self):
        config.handle_debug_command_args("on 15", channel_id=505)
        config.handle_debug_command_args("level verbose", channel_id=505)
        self.assertTrue(config.is_debug_verbose("manga"))
        self.assertFalse(config.has_active_turn_trace())

        long_detail = "d=" + ("x" * 650)
        long_preview = "p=" + ("คำแปลตัวอย่าง " * 140)
        buf = io.StringIO()
        with patch.object(config.sys, "stderr", buf):
            config.begin_turn_trace(505, "manga button test", kind="manga")
            self.assertTrue(config.has_active_turn_trace())
            config.debug_log("manga", "Stage2Polish", long_detail, preview=long_preview)

        out = buf.getvalue()
        # Verbose keeps >320 chars of detail and >1100 chars of preview without cutting off at summary caps
        self.assertIn("x" * 600, out)
        self.assertIn("คำแปลตัวอย่าง " * 100, out)

        # `!debug last` inherits active `level == "verbose"` automatically (and attaches .txt when >1850 chars)
        rep_auto, att_auto, _ = config.handle_debug_command_args("last", channel_id=505)
        combined_auto = rep_auto + (att_auto or "")
        self.assertIn("x" * 600, combined_auto)
        self.assertIn("คำแปลตัวอย่าง " * 100, combined_auto)

        # `!debug last summary` explicitly overrides back to concise summary mode
        rep_sum, att_sum, _ = config.handle_debug_command_args("last summary", channel_id=505)
        self.assertIsNone(att_sum)
        self.assertNotIn("x" * 600, rep_sum)

        # Ring buffer holds >32 events per trace (up to 96) for multi-chapter manga runs
        for i in range(45):
            config.debug_log("manga", f"Step{i}", f"idx={i}")
        _, trace_txt = config.format_channel_trace(505, verbose=True)
        self.assertIn("Step44", trace_txt)


    def test_multifilter_exclusions_and_incremental_updates(self):
        config.handle_debug_command_args("on 15", channel_id=606)

        # 1) Multi-include (space-separated and comma-separated)
        rep_multi, _, _ = config.handle_debug_command_args("filter ocr manga llm", channel_id=606)
        self.assertIn("llm,manga,ocr", rep_multi)
        self.assertEqual(config.get_debug_status(606)["filter"], "llm,manga,ocr")
        self.assertTrue(config.is_debug_enabled("ocr"))
        self.assertTrue(config.is_debug_enabled("manga"))
        self.assertTrue(config.is_debug_enabled("llm"))
        self.assertFalse(config.is_debug_enabled("protect"))
        self.assertFalse(config.is_debug_enabled("web"))

        # Incremental +add and -remove on multi-include
        config.handle_debug_command_args("filter +web", channel_id=606)
        self.assertEqual(config.get_debug_status(606)["filter"], "llm,manga,ocr,web")
        config.handle_debug_command_args("filter -llm", channel_id=606)
        self.assertEqual(config.get_debug_status(606)["filter"], "manga,ocr,web")
        self.assertFalse(config.is_debug_enabled("llm"))

        # 2) Exclude from all (`all -protect` and bare `-protect`)
        config.handle_debug_command_args("filter all -protect", channel_id=606)
        self.assertEqual(config.get_debug_status(606)["filter"], "all,-protect")
        self.assertFalse(config.is_debug_enabled("protect"))
        self.assertTrue(config.is_debug_enabled("manga"))
        self.assertTrue(config.is_debug_enabled("ocr"))
        self.assertTrue(config.is_debug_enabled("turn"))

        # Chain another exclusion (`-ui`) and then re-enable (`+protect`)
        config.handle_debug_command_args("filter -ui", channel_id=606)
        self.assertEqual(config.get_debug_status(606)["filter"], "all,-protect,-ui")
        self.assertFalse(config.is_debug_enabled("ui"))
        self.assertFalse(config.is_debug_enabled("protect"))

        config.handle_debug_command_args("filter +protect", channel_id=606)
        self.assertEqual(config.get_debug_status(606)["filter"], "all,-ui")
        self.assertTrue(config.is_debug_enabled("protect"))
        self.assertFalse(config.is_debug_enabled("ui"))

        # Bare `-protect` from a single-category filter (`manga`) switches cleanly to `all,-protect`
        config.handle_debug_command_args("filter manga", channel_id=606)
        config.handle_debug_command_args("filter -protect", channel_id=606)
        self.assertEqual(config.get_debug_status(606)["filter"], "all,-protect")

        # Live stderr output respects `all,-protect`
        buf = io.StringIO()
        with patch.object(config.sys, "stderr", buf):
            config.begin_turn_trace(606, "test all minus protect", kind="chat")
            config.debug_log("protect", "Snapshot", "cam=00046c")
            config.debug_log("ocr", "MultiImageOCR", "pages=12")
            config.debug_log("manga", "Stage2Polish", "updated=10/10")
        out = buf.getvalue()
        self.assertNotIn("[protect] Snapshot", out)
        self.assertIn("[ocr] MultiImageOCR", out)
        self.assertIn("[manga] Stage2Polish", out)

        # Invalid filter tokens (`-all` or unknown category) are rejected cleanly without mutating state
        rep_bad, _, _ = config.handle_debug_command_args("filter -all", channel_id=606)
        self.assertIn("ตัวกรองรองรับ", rep_bad)
        self.assertEqual(config.get_debug_status(606)["filter"], "all,-protect")


if __name__ == "__main__":
    unittest.main()
