import asyncio
import types
import unittest
from unittest.mock import patch

import _support  # noqa: F401

import search_engine as se
import ui_interactions as ui


class WebpageHeadMetaAndBareUrlSearchTests(unittest.TestCase):
    def test_extract_html_head_metadata_reads_og_jsonld_and_relative_cover(self):
        spa_html = (
            "<!doctype html><html><head>"
            "<title>『魔女とJK』 【無料公開中】 | ヤンマガWeb</title>"
            '<meta content="『魔女とJK』 【無料公開中】 | ヤンマガWeb" property="og:title">'
            '<meta property="og:description" content="幼馴染であり親友のエミの後を寧々はこっそりついて行った。">'
            '<meta property="og:image" content="/assets/2499.jpg">'
            '<meta property="og:site_name" content="ヤンマガWeb">'
            '<script type="application/ld+json">{"@type":"Book","author":{"@type":"Person","name":"Noise"},"genre":["ファンタジー"]}</script>'
            "</head><body><div id='app'></div></body></html>"
        )
        meta = se._extract_html_head_metadata_sync(spa_html, "https://yanmaga.jp/comics/%E9%AD%94%E5%A5%B3%E3%81%A8JK")
        self.assertEqual(meta["author"], "Noise")
        self.assertEqual(meta["site_name"], "ヤンマガWeb")
        self.assertEqual(meta["image"], "https://yanmaga.jp/assets/2499.jpg")
        self.assertIn("幼馴染", meta["description"])

    def test_build_contextual_search_query_falls_back_to_page_title_or_decoded_url_slug(self):
        # 1) Bare URL with Page Title in fallback_context -> uses clean page title
        q1 = se.build_contextual_search_query(
            "https://yanmaga.jp/comics/%E9%AD%94%E5%A5%B3%E3%81%A8JK",
            fallback_context="Page Title: 『魔女とJK』 【無料公開中】 | ヤンマガWeb\nPage Synopsis: ...",
        )
        self.assertIn("魔女とJK", q1)
        self.assertNotIn("無料公開中", q1)

        # 2) Bare URL with no context at all -> decodes percent-encoded Japanese slug + host!
        q2 = se.build_contextual_search_query(
            "https://yanmaga.jp/comics/%E9%AD%94%E5%A5%B3%E3%81%A8JK",
            fallback_context="",
        )
        self.assertIn("魔女とJK", q2)
        self.assertIn("yanmaga.jp", q2)


class UiDeepInspectAndStaticFallbackGuardTests(unittest.TestCase):
    def test_social_art_static_fallback_hides_deep_image_button_when_no_visual_image(self):
        class _CapturedView:
            def __init__(self, channel_id, user_query, bot_reply, button_specs, source_message=None, source_ctx=""):
                self.labels = [spec[0] for spec in (button_specs or [])]
                self.actions = [spec[3] for spec in (button_specs or [])]

        with patch.object(ui, "GeneralAssistantActionView", _CapturedView):
            view = ui.build_contextual_suggestion_view(
                channel_id=1,
                user_query="https://yanmaga.jp/comics/%E9%AD%94%E5%A5%B3%E3%81%A8JK",
                bot_reply="เรื่อง Majo to JK บน YanMaga Web ค่ะ",
                extracted_ctx="",
                decision_plan={"button_domain": "social_art", "domain_confidence": 0.94},
            )
        self.assertNotIn("__DEEP_IMAGE_INSPECT__", view.actions)
        self.assertNotIn("ดูรายละเอียดภาพเพิ่ม", view.labels)
        self.assertIn("เจาะลึกเนื้อเรื่อง & ตัวละคร", view.labels)

    def test_deep_image_click_returns_honest_notice_when_no_image_and_no_ocr_exist(self):
        delivered = []

        class _DummyResp:
            async def defer(self, thinking=True):
                pass

        class _DummyInteraction:
            response = _DummyResp()
            user = types.SimpleNamespace(id=111, display_name="Krint", name="krint")
            guild = None
            channel = None

        async def _fake_deliver(inter, text):
            delivered.append(text)

        view = object.__new__(ui.GeneralAssistantActionView)
        view.channel_id = 1
        view.user_query = "https://yanmaga.jp/comics/%E9%AD%94%E5%A5%B3%E3%81%A8JK"
        view.bot_reply = "สรุปเบื้องต้น"
        view.source_message = None
        view.source_ctx = ""
        view.followup_findings = []

        with (
            patch.object(ui, "query_ai_chat", side_effect=AssertionError("LLM must NOT be called blindly!")),
            patch.object(ui, "_deliver_button_followup_cleanly", side_effect=_fake_deliver),
            patch.object(ui, "get_cached_channel_attachments", return_value=""),
        ):
            asyncio.run(
                view._run_general_followup(
                    _DummyInteraction(),
                    "ดูรายละเอียดภาพเพิ่ม",
                    "__DEEP_IMAGE_INSPECT__",
                    use_search=False,
                )
            )

        self.assertEqual(len(delivered), 1)
        self.assertIn("ไม่พบไฟล์ภาพต้นฉบับ", delivered[0])

    def test_artist_hint_falls_back_to_manga_embed_title_when_no_author_line(self):
        hint = ui._extract_clean_artist_or_topic_hint(
            "=== Discord Link Embed Metadata & Caption ===\nEmbed Title: 『魔女とJK』 【無料公開中】 | ヤンマガWeb",
            bot_reply="",
            user_query="https://yanmaga.jp/comics/%E9%AD%94%E5%A5%B3%E3%81%A8JK",
        )
        self.assertIn("魔女とJK", hint)
        self.assertIn("author", hint.lower())


if __name__ == "__main__":
    unittest.main()
