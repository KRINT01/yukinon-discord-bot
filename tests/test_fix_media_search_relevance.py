"""Live-test regressions: unrelated hits (T8) and a name cut into a junk query (T11)."""
import asyncio
import unittest
from unittest.mock import patch

try:
    from tests import _support  # noqa: F401
except ImportError:
    import _support  # noqa: F401

import search_engine as se


def _search(query, hits):
    seen = []

    async def _wiki(q, **kwargs):
        seen.append(q)
        return [dict(h, skip_scrape=True) for h in hits]

    async def _nothing(*args, **kwargs):
        return []

    se._SEARCH_CACHE.clear()
    with patch.object(se, "_search_wikipedia_full_extract_async", _wiki), \
            patch.object(se, "_search_google_news_rss_async", _nothing), \
            patch.object(se, "_search_steam_games_async", _nothing), \
            patch.object(se, "_search_tavily_async", _nothing), \
            patch.object(se, "_search_google_ai_studio_grounded_async", _nothing), \
            patch.object(se, "_search_ddgs_sync", return_value=[]):
        return asyncio.run(se.run_safe_web_search_async(query, search_domain="general_fact")), seen


class SearchRelevanceTests(unittest.TestCase):
    def test_partial_name_matches_become_no_results(self):
        out, _ = _search('เกมที่ชื่อ "Zorvath Chronicle 9" มีคลาสอะไรบ้าง', [
            {"title": "Chronicle 9", "href": "https://a.example/1", "body": "Finance software, discontinued."},
            {"title": "The Mysteries of Zorvath", "href": "https://a.example/2", "body": "A fantasy book."},
        ])
        self.assertIn('status="no_results"', out)
        self.assertNotIn("Finance software", out)

    def test_matching_hit_is_kept(self):
        out, _ = _search("Elden Ring classes", [
            {"title": "Elden Ring", "href": "https://a.example/er", "body": "Elden Ring has ten starting classes."},
        ])
        self.assertIn("ten starting classes", out)
        self.assertNotIn("no_results", out)

    def test_character_name_is_not_cut_as_a_vocative(self):
        _, seen = _search("ยูกิโนะชิตะ เกิดวันอะไร", [])
        self.assertTrue(seen[0].startswith("ยูกิโนะชิตะ"), seen)
        _, seen = _search("ยูกิโนะ ราคาทอง", [])
        self.assertEqual(seen[0], "ราคาทอง")


if __name__ == "__main__":
    unittest.main()
