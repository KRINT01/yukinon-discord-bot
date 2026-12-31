"""Live-test regression: unrelated hits passed as facts about a made-up one-word name."""
import asyncio
import unittest
from unittest.mock import patch

try:
    from tests import _support  # noqa: F401
except ImportError:
    import _support  # noqa: F401

import search_engine as se

JUNK = [
    {"title": "Character classes", "href": "https://a.example/1", "body": "List of weapons and classes in RPGs."},
    {"title": "Velarion", "href": "https://a.example/2", "body": "Velarion is not a role-playing game."},
    {"title": "Job list", "href": "https://a.example/3", "body": "Warrior, mage and thief."},
]


def _summary(body):
    return {"title": "[Google Search Grounded Summary]", "href": "", "body": body}


def _search(query, hits):
    async def _wiki(q, **kwargs):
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
        return asyncio.run(se.run_safe_web_search_async(query, search_domain="general_fact"))


class LoneNameTests(unittest.TestCase):
    def test_name_no_page_mentions_is_no_results(self):
        echo = _summary("There is no clear information about Qelvarion.")
        for query in ("Qelvarion class weapons list wiki", "เกมชื่อ Qelvarion มีคลาสอะไรบ้าง"):
            for hits in (JUNK, JUNK + [echo]):
                out = _search(query, hits)
                self.assertIn('status="no_results"', out, query)
                self.assertNotIn("role-playing", out, query)

    def test_one_mention_keeps_every_hit(self):
        out = _search("Frieren มีกี่ตอน", [
            {"title": "ฟรีเรน", "href": "https://a.example/th", "body": "อนิเมะมี 28 ตอน"},
            {"title": "Frieren", "href": "https://a.example/en", "body": "Fantasy series."},
        ])
        self.assertIn("28 ตอน", out)

    def test_normal_lookups_keep_their_hits(self):
        pages = [{"title": "ราเมงอร่อย", "href": f"https://a.example/{i}", "body": "ร้านราเมงย่านสีลม"} for i in range(4)]
        named = pages[:3] + [{"title": "Elden Ring", "href": "https://a.example/er", "body": "ร้านราเมงย่านสีลม"}]
        for query, hits in (("ร้าน ramen แถวสีลม", pages), ("ร้านราเมงแถวสีลม", pages),
                            ("Frieren 何話ある", pages), ("Elden Ring ภาคใหม่", named)):
            self.assertIn("ร้านราเมงย่านสีลม", _search(query, hits), query)

    def test_spaced_spelling_counts_as_a_mention(self):
        pages = [{"title": "Silver Palace", "href": f"https://a.example/{i}", "body": "เกมใหม่"} for i in range(3)]
        self.assertIn("เกมใหม่", _search("Silverpalace คืออะไร", pages))

    def test_two_pages_are_too_few_to_judge(self):
        self.assertIn("role-playing", _search("Qelvarion มีคลาสอะไร", JUNK[:2]))
    def test_a_summary_alone_is_kept(self):
        out = _search("Frieren มีกี่ตอน", [_summary("อนิเมะมี 28 ตอน")])
        self.assertIn("28 ตอน", out)


if __name__ == "__main__":
    unittest.main()
