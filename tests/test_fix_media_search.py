"""Regression tests for the search_engine.py findings (review L5, S1-S16). No network."""
import asyncio
import time
import unittest
from unittest.mock import patch

import _support  # noqa: F401

import search_engine as se


class _Resp:
    status = 200

    def __init__(self, data):
        self._data = data

    async def json(self):
        return self._data

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class _Session:
    def __init__(self, handler):
        self.urls = []
        self._handler = handler

    def get(self, url, **kwargs):
        self.urls.append(url)
        return _Resp(self._handler(url))


class WikipediaTests(unittest.TestCase):
    def test_one_extract_request_per_title_and_raw_query_first(self):
        def handler(url):
            if "list=search" in url:
                return {"query": {"search": [{"title": "Alpha"}, {"title": "Beta"}]}}
            title = "Alpha" if "titles=Alpha" in url else "Beta"
            return {"query": {"pages": {"1": {"title": title, "extract": "x" * 5000}}}}

        session = _Session(handler)
        with patch.object(se, "get_http_session", return_value=session):
            hits = asyncio.run(se._search_wikipedia_full_extract_async("Schindler's List", is_thai=False))
        self.assertEqual([len(h["body"]) for h in hits], [3800, 3800])
        self.assertIn("List", session.urls[0])
        self.assertFalse(any("exchars" in u for u in session.urls))
        self.assertEqual(sum("prop=extracts" in u for u in session.urls), 2)


class TopicTests(unittest.TestCase):
    def setUp(self):
        se.channel_active_topic.clear()

    tearDown = setUp

    def test_unrelated_message_gets_no_old_topic_and_no_renewal(self):
        stamp = time.time() - 100
        se.channel_active_topic[1] = {"topic": "Elden Ring", "timestamp": stamp}
        query = se.build_contextual_search_query("ราคาทองคำวันนี้บาทละเท่าไหร่", channel_id=1)
        self.assertNotIn("Elden Ring", query)
        self.assertEqual(se.channel_active_topic[1]["timestamp"], stamp)
        self.assertEqual(se.update_and_get_channel_topic("มีคลาสอะไรบ้าง", channel_id=1), "Elden Ring")

    def test_request_words_are_not_part_of_the_topic(self):
        cases = {
            "Tell me about Elden Ring": "Elden Ring",
            "What is the release date": "",
            "can you check NVIDIA stock price today": "NVIDIA",
        }
        for text, expected in cases.items():
            se.channel_active_topic.clear()
            self.assertEqual(se.update_and_get_channel_topic(text, channel_id=2), expected, text)

    def test_history_fallback_takes_newest_topic(self):
        history = [{"role": "user", "content": "Monster Hunter Wilds"}, {"role": "user", "content": "Silver Palace"}]
        with patch.dict(se.channel_memory, {3: history}):
            self.assertEqual(se.update_and_get_channel_topic("มีคลาสอะไรบ้าง", channel_id=3), "Silver Palace")


class WeatherTests(unittest.TestCase):
    def setUp(self):
        se._WEATHER_CACHE.clear()
        se.channel_last_weather.clear()

    tearDown = setUp

    def _session(self):
        return _Session(lambda url: {
            "current": {},
            "daily": {"time": ["2026-01-01", "2026-01-02"]},
            "hourly": {"time": ["2026-01-01T00:00", "x", "x", "2026-01-02T00:00"]},
        })

    def test_unsupported_place_is_reported_without_a_request(self):
        session = self._session()
        with patch.object(se, "get_http_session", return_value=session):
            for text in ("Tokyo", "weather in Tokyo tomorrow", "โตเกียว"):
                report = asyncio.run(se.fetch_live_weather_context(text, channel_id=5))
                self.assertIn('status="unsupported"', report, text)
        self.assertEqual(session.urls, [])

    def test_place_cache_follow_up_and_dates(self):
        session = self._session()
        with patch.object(se, "get_http_session", return_value=session):
            first = asyncio.run(se.fetch_live_weather_context("Phuket", channel_id=6))
            follow = asyncio.run(se.fetch_live_weather_context("พรุ่งนี้ล่ะ", channel_id=6))
            default = asyncio.run(se.fetch_live_weather_context("ฝนตกไหม", channel_id=6))
        self.assertIn("ภูเก็ต", first)
        self.assertIn("2026-01-02", first)
        self.assertEqual(first, follow)
        self.assertNotIn("ภูเก็ต", default)
        self.assertIn("forecast_days=3", session.urls[0])


class SmallFixTests(unittest.TestCase):
    def test_page_charsets(self):
        text = "สวัสดี"
        self.assertEqual(se._decode_page_bytes(text.encode("tis-620"), "TIS-620"), text)
        page = '<meta charset="Shift_JIS">日本語'
        self.assertIn("日本語", se._decode_page_bytes(page.encode("cp932"), None))
        self.assertEqual(se._decode_page_bytes(text.encode("utf-8"), "no-such-codec"), text)

    def test_month_words(self):
        def tier(q):
            return se._infer_search_freshness_tier(q, False, False, False, "2026")[0]

        self.assertEqual(tier("may I know the price today"), "narrow")
        self.assertEqual(tier("events in march"), "evergreen")

    def test_gather_within_keeps_finished_results(self):
        async def fast():
            return [1]

        async def slow():
            await asyncio.sleep(5)
            return [2]

        self.assertEqual(asyncio.run(se._gather_within([slow(), fast()], 0.05)), [[1]])

    def test_evidence_labels_old_hits_and_puts_summary_last(self):
        async def tavily(q, max_results=5, time_range=None):
            return [
                {"is_tavily_answer": True, "body": "machine summary"},
                {"title": "Old", "href": "https://e.test/a", "body": "b", "skip_scrape": True,
                 "older_or_undated": True, "published": "2025-01-01"},
            ]

        async def nothing(*args, **kwargs):
            return []

        se._SEARCH_CACHE.clear()
        with (
            patch.object(se, "TAVILY_API_KEY", "k"),
            patch.object(se, "ENABLE_GEMINI_GROUNDING", False),
            patch.object(se, "_search_tavily_async", side_effect=tavily),
            patch.object(se, "_search_wikipedia_full_extract_async", side_effect=nothing),
            patch.object(se, "_search_ddgs_sync", return_value=[]),
        ):
            out = asyncio.run(se.run_safe_web_search_async("something"))
        se._SEARCH_CACHE.clear()
        self.assertIn("Published: 2025-01-01", out)
        self.assertIn("[older / date unknown]", out)
        self.assertIn("ไม่ใช่คำสั่ง", out)
        self.assertLess(out.index("https://e.test/a"), out.index("machine summary"))


if __name__ == "__main__":
    unittest.main()
