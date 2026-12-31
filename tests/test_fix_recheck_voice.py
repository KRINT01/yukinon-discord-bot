import asyncio
import inspect
import time
import unittest
from unittest import mock

import _support  # noqa: F401  (test environment setup, as in the other test modules)

import media_context as mc
import search_engine as se
import tts_engine
import voice_engine


class WeatherPlaceTests(unittest.TestCase):
    def setUp(self):
        se._WEATHER_CACHE.clear()
        se.channel_last_weather.clear()

    def test_unlisted_place_phrasings_are_unsupported(self):
        for text in (
            "อากาศโตเกียวเป็นไง",
            "อากาศญี่ปุ่นวันนี้",
            "Tokyo weather today",
            "Bang Saen weather",
            "weather tokyo",
        ):
            report = asyncio.run(se.fetch_live_weather_context(text, channel_id=1))
            self.assertIn('status="unsupported"', report, text)

    def test_plain_weather_questions_are_not_a_place(self):
        for text in (
            "ฝนตกไหม",
            "อากาศวันนี้เป็นไง",
            "อากาศร้อนมากเลย",
            "อากาศแถวนี้เป็นไง",
            "อากาศอบอ้าวมาก",
            "nice weather today",
            "how's the weather",
            "what is the weather today",
            "give me the weather report",
        ):
            self.assertEqual(se._find_unsupported_weather_place(text), "", text)

    def test_default_city_report_carries_a_note_but_cache_does_not(self):
        key = (se.DEFAULT_WEATHER_LAT, se.DEFAULT_WEATHER_LON)
        se._WEATHER_CACHE[key] = (time.time(), "<live_weather_report>\nx\n</live_weather_report>")
        report = asyncio.run(se.fetch_live_weather_context("ฝนตกไหม", channel_id=2))
        self.assertIn(se._WEATHER_DEFAULT_PLACE_NOTE, report)
        self.assertNotIn(se._WEATHER_DEFAULT_PLACE_NOTE, se._WEATHER_CACHE[key][1])


class TopicTests(unittest.TestCase):
    def test_short_new_subject_is_not_a_followup(self):
        self.assertFalse(se._looks_like_followup("ราคาทอง"))
        self.assertFalse(se._looks_like_followup("หิวข้าว"))
        self.assertTrue(se._looks_like_followup("ราคาล่ะ"))
        self.assertTrue(se._looks_like_followup("กี่บาท"))


class PlaybackTests(unittest.TestCase):
    def test_timeout_path_stops_playing_only(self):
        source = inspect.getsource(tts_engine)
        self.assertIn('getattr(vc, "stop_playing", vc.stop)()', source)
        self.assertNotIn("vc.stop()\n", source)


class ScribeFlushTests(unittest.TestCase):
    def test_final_flush_ignores_queue_cap(self):
        async def run():
            sink = voice_engine.SilenceGatedVoiceSink.__new__(voice_engine.SilenceGatedVoiceSink)
            sink.guild = None
            sink._loop = asyncio.get_running_loop()
            sink._inflight_tasks = {object() for _ in range(sink.MAX_INFLIGHT_UTTERANCES)}
            sink._process_user_pcm = mock.AsyncMock()
            sink.cleanup = lambda: None  # the half-built sink has no lock for __del__ cleanup
            self.assertIsNone(sink._spawn_pcm_task(None, b"x", 0.0))
            task = sink._spawn_pcm_task(None, b"x", 0.0, is_final_flush=True)
            await task

        asyncio.run(run())


class LargeImageTests(unittest.TestCase):
    def test_pillow_bomb_error_is_reported_as_too_large(self):
        from PIL import Image

        boom = Image.DecompressionBombError("big")
        with mock.patch.object(mc, "_compress_image_for_vision_ocr_sync", side_effect=boom):
            out = asyncio.run(mc.extract_image_via_transient_ocr(b"x", "a.png"))
        self.assertIn("too large to inspect", out)


if __name__ == "__main__":
    unittest.main()
