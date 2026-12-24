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


    def test_dynamic_button_guardrails_block_news_impact_on_game_and_allow_on_news(self):
        import decision_orchestrator as do

        # 1) Decision-1 rubric check: btn_news_impact excludes game patches; btn_deep_dive_details covers patch/event details
        ni_inst = do._DYNAMIC_FOLLOWUP_BUTTON_QUESTIONS["btn_news_impact"]["instructions"].lower()
        self.assertIn("patch notes", ni_inst)
        dd_inst = do._DYNAMIC_FOLLOWUP_BUTTON_QUESTIONS["btn_deep_dive_details"]["instructions"].lower()
        self.assertIn("patch notes", dd_inst)

        # 2) On domain="game", high-scoring `news_impact` is blocked; relevant game/detail buttons remain
        game_specs = ui._select_dynamic_button_specs(
            domain="game",
            button_scores={
                "summary_3": 0.82,
                "news_impact": 0.95,
                "deep_dive_details": 0.68,
            },
            has_foreign_dialogue=False,
            has_artist_or_social=False,
            triage_type="",
        )
        self.assertIsNotNone(game_specs)
        game_labels = [s[0] for s in game_specs]
        self.assertNotIn("เช็คผลกระทบ & แนวโน้ม", game_labels)
        self.assertEqual(game_labels, ["สรุปสั้น 3 ข้อ", "เจาะลึกรายละเอียดสำคัญ"])

        # 3) On domain="game", if dropping `news_impact` leaves <2 dynamic buttons, cleanly returns None -> static game fallback
        fallback_specs = ui._select_dynamic_button_specs(
            domain="game",
            button_scores={"summary_3": 0.80, "news_impact": 0.90},
            has_foreign_dialogue=False,
            has_artist_or_social=False,
            triage_type="",
        )
        self.assertIsNone(fallback_specs)

        # 4) Also blocked on social_art, product, and document domains even at prob=0.95
        for blocked_dom in ("social_art", "product", "document"):
            sp = ui._select_dynamic_button_specs(
                domain=blocked_dom,
                button_scores={"summary_3": 0.80, "deep_dive_details": 0.75, "news_impact": 0.95},
                has_foreign_dialogue=False,
                has_artist_or_social=(blocked_dom == "social_art"),
                triage_type="",
            )
            self.assertIsNotNone(sp)
            self.assertNotIn("เช็คผลกระทบ & แนวโน้ม", [s[0] for s in sp], f"Should block news_impact on {blocked_dom}")

        # 5) Still allowed on domain="news" and high-confidence (>=0.80) domain="general"
        news_specs = ui._select_dynamic_button_specs(
            domain="news",
            button_scores={"summary_3": 0.80, "news_impact": 0.68},
            has_foreign_dialogue=False,
            has_artist_or_social=False,
            triage_type="",
        )
        self.assertIn("เช็คผลกระทบ & แนวโน้ม", [s[0] for s in (news_specs or [])])

        gen_low = ui._select_dynamic_button_specs(
            domain="general",
            button_scores={"summary_3": 0.80, "deep_dive_details": 0.70, "news_impact": 0.74},
            has_foreign_dialogue=False,
            has_artist_or_social=False,
            triage_type="",
        )
        self.assertNotIn("เช็คผลกระทบ & แนวโน้ม", [s[0] for s in (gen_low or [])])

        gen_high = ui._select_dynamic_button_specs(
            domain="general",
            button_scores={"summary_3": 0.80, "news_impact": 0.86},
            has_foreign_dialogue=False,
            has_artist_or_social=False,
            triage_type="",
        )
        self.assertIn("เช็คผลกระทบ & แนวโน้ม", [s[0] for s in (gen_high or [])])

        # 6) `compare_alternatives` ("เทียบสเกล / ตัวเลือกอื่น") is blocked on social_art/news/document, allowed on product
        art_cmp = ui._select_dynamic_button_specs(
            domain="social_art",
            button_scores={"summary_3": 0.80, "character_lore_jokes": 0.75, "compare_alternatives": 0.90},
            has_foreign_dialogue=False,
            has_artist_or_social=True,
            triage_type="",
        )
        self.assertNotIn("เทียบสเกล / ตัวเลือกอื่น", [s[0] for s in (art_cmp or [])])

        prod_cmp = ui._select_dynamic_button_specs(
            domain="product",
            button_scores={"thai_price_check": 0.85, "compare_alternatives": 0.72},
            has_foreign_dialogue=False,
            has_artist_or_social=False,
            triage_type="real_world_product",
        )
        self.assertIn("เทียบสเกล / ตัวเลือกอื่น", [s[0] for s in (prod_cmp or [])])


class ThreeTierSearchFreshnessAndTopicCleanTests(unittest.TestCase):
    def setUp(self):
        se._SEARCH_CACHE.clear()
        se.channel_active_topic.clear()

    def tearDown(self):
        se._SEARCH_CACHE.clear()
        se.channel_active_topic.clear()

    def test_topic_cleaner_strips_modifier_tail_and_preserves_followups_across_games_and_topics(self):
        # 1) Turn 1: "PSO2 NGS Update เดือนนี้มีอะไรใหม่บ้าง" -> active_topic cleanly drops "Update", keeps "เดือนนี้"
        q1 = se.build_contextual_search_query("PSO2 NGS Update เดือนนี้มีอะไรใหม่บ้าง", channel_id=777)
        self.assertEqual(se.channel_active_topic[777]["topic"], "PSO2 NGS")
        self.assertIn("PSO2 NGS", q1)
        self.assertIn("เดือนนี้", q1)
        self.assertNotIn("PSO2 NGS PSO2 NGS", q1)

        # 2) Follow-up: "เดือนนี้มี event อะไรเล่นบ้าง" -> preserves BOTH "event" AND "เดือนนี้"
        q2 = se.build_contextual_search_query("เดือนนี้มี event อะไรเล่นบ้าง", channel_id=777)
        self.assertIn("PSO2 NGS", q2)
        self.assertIn("event", q2.lower())
        self.assertIn("เดือนนี้", q2)

        # 3) Follow-up: "ช่วงนี้มีคลาสอะไรน่าเล่นบ้าง" -> meta/tier list query (NOT static all-classes-only!)
        q3 = se.build_contextual_search_query("ช่วงนี้มีคลาสอะไรน่าเล่นบ้าง", channel_id=777)
        self.assertIn("PSO2 NGS", q3)
        self.assertIn("meta", q3.lower())
        self.assertIn("tier list", q3.lower())
        self.assertIn("wiki", q3.lower())

        # 4) Follow-up: "ตอนนี้เล่นอาวุธอะไรดี" -> weapon meta query
        q4 = se.build_contextual_search_query("ตอนนี้เล่นอาวุธอะไรดี", channel_id=777)
        self.assertIn("PSO2 NGS", q4)
        self.assertIn("weapons", q4.lower())
        self.assertIn("meta", q4.lower())

        # 5) Evergreen follow-up: "มีคลาสอะไรบ้าง" -> static wiki list (no meta/year lock!)
        q5 = se.build_contextual_search_query("มีคลาสอะไรบ้าง", channel_id=777)
        self.assertIn("PSO2 NGS", q5)
        self.assertIn("all classes weapons list wiki", q5.lower())
        self.assertNotIn("meta", q5.lower())

        # 6) Other games / software topics work identically (zero hardcoded game names!)
        q_mh = se.build_contextual_search_query("Monster Hunter Wilds Patch สัปดาห์นี้มีอะไรบ้าง", channel_id=778)
        self.assertEqual(se.channel_active_topic[778]["topic"], "Monster Hunter Wilds")
        self.assertIn("สัปดาห์นี้", q_mh)

        q_sb = se.build_contextual_search_query("Spring Boot Release Notes เดือนนี้", channel_id=779)
        self.assertEqual(se.channel_active_topic[779]["topic"], "Spring Boot")
        self.assertIn("เดือนนี้", q_sb)

    def test_three_tier_freshness_classifier_protects_evergreen_wikis_and_filters_narrow_windows(self):
        # Tier 1 (Evergreen): static classes, story/lore, explicit past year, explicit named month -> NO time filter!
        for q, dom_flags in [
            ("PSO2 NGS all classes weapons list wiki", (False, True, False)),
            ("Elden Ring story plot episodes summary wiki", (False, True, False)),
            ("PSO2 NGS มีคลาสอะไรบ้างตอนนี้", (False, True, False)),
            ("Genshin Impact update เดือนเมษายน 2026", (False, True, False)),
            ("Final Fantasy XIV update 2024", (False, True, False)),
            ("Python list comprehension", (False, False, False)),
        ]:
            tier, tr, tl, add_yr = se._infer_search_freshness_tier(q, *dom_flags, current_year_ce="2026")
            self.assertEqual((tier, tr, tl), ("evergreen", None, None), f"Expected evergreen for: {q}")

        # Tier 2 (Meta / Soft Recency): current meta, recommendations, software latest version -> year filter, DDGS None
        for q, dom_flags in [
            ("PSO2 NGS best classes tier list meta 2026 wiki", (False, True, False)),
            ("ช่วงนี้มีคลาสอะไรน่าเล่นบ้าง", (False, True, False)),
            ("ตอนนี้เล่นอาวุธอะไรดี", (False, True, False)),
            ("มือถือรุ่นไหนน่าซื้อช่วงนี้", (False, False, False)),
            ("อนิเมะน่าดูช่วงนี้", (False, False, True)),
            ("Spring Boot เวอร์ชันล่าสุด", (False, False, False)),
        ]:
            tier, tr, tl, _ = se._infer_search_freshness_tier(q, *dom_flags, current_year_ce="2026")
            self.assertEqual((tier, tr, tl), ("meta", "year", None), f"Expected Tier 2 meta for: {q}")

        # Tier 3 (Explicit Narrow Calendar Window): works across games, anime, tech, and news!
        self.assertEqual(
            se._infer_search_freshness_tier("PSO2 NGS Update เดือนนี้มีอะไรใหม่บ้าง", False, True, False, "2026")[:3],
            ("narrow", "month", "m"),
        )
        self.assertEqual(
            se._infer_search_freshness_tier("PSO2 NGS event เดือนนี้", False, True, False, "2026")[:3],
            ("narrow", "month", "m"),
        )
        self.assertEqual(
            se._infer_search_freshness_tier("Valorant patch สัปดาห์นี้", False, True, False, "2026")[:3],
            ("narrow", "week", "w"),
        )
        self.assertEqual(
            se._infer_search_freshness_tier("ราคาทองวันนี้", True, False, False, "2026")[:3],
            ("narrow", "day", "d"),
        )
        self.assertEqual(
            se._infer_search_freshness_tier("อนิเมะใหม่เดือนนี้", False, False, True, "2026")[:3],
            ("narrow", "month", "m"),
        )

    def test_run_safe_web_search_wires_time_range_clean_wiki_and_date_honesty_note(self):
        tavily_calls = []
        ddgs_calls = []
        wiki_calls = []
        filter_dates = []

        async def _fake_tavily(q, max_results=5, time_range=None):
            tavily_calls.append((q, time_range))
            return [
                {
                    "title": "December 2026 Update Patch Notes",
                    "href": "https://example.com/update-2026-12",
                    "body": "December 2026 patch notes content.",
                    "skip_scrape": True,
                },
                {
                    "title": "December 2026 Event Schedule",
                    "href": "https://example.com/event-2026-12",
                    "body": "December 2026 event details.",
                    "skip_scrape": True,
                },
            ]

        def _fake_ddgs(q, region_code, timelimit, max_results=5):
            ddgs_calls.append((q, timelimit))
            return []

        async def _fake_wiki(q, is_thai=False, max_results=2):
            wiki_calls.append(q)
            return []

        async def _fake_filter(query, items, max_keep=5, purpose="SearchFilter", as_of_date=""):
            filter_dates.append(as_of_date)
            return list(items[:max_keep])

        import llm
        with (
            patch.object(se, "TAVILY_API_KEY", "k"),
            patch.object(se, "ENABLE_GEMINI_GROUNDING", False),
            patch.object(se, "_search_tavily_async", side_effect=_fake_tavily),
            patch.object(se, "_search_ddgs_sync", side_effect=_fake_ddgs),
            patch.object(se, "_search_wikipedia_full_extract_async", side_effect=_fake_wiki),
            patch.object(se, "_search_steam_games_async", return_value=[]),
            patch.object(llm, "filter_search_snippets_with_decision_1", side_effect=_fake_filter),
            patch.object(llm, "_has_any_decision_backend", return_value=True),
        ):
            # Case A: Narrow monthly game update -> passes time_range="month", ddgs tl="m", as_of_date to SearchFilter
            out_month = asyncio.run(
                se.run_safe_web_search_async("ExampleGame Update เดือนนี้มีอะไรใหม่บ้าง", search_domain="video_game")
            )
            self.assertEqual(tavily_calls[-1][1], "month")
            self.assertEqual(ddgs_calls[-1][1], "m")
            self.assertTrue(bool(filter_dates[-1]))
            self.assertIn("ตรวจสอบวันที่ของแหล่งข้อมูลเทียบกับวันที่ปัจจุบัน", out_month)

            # Case B: Evergreen game class wiki -> NO time filter & NO as_of_date recency bias!
            asyncio.run(
                se.run_safe_web_search_async("ExampleGame all classes weapons list wiki", search_domain="video_game")
            )
            self.assertIsNone(tavily_calls[-1][1])
            self.assertIsNone(ddgs_calls[-1][1])
            self.assertEqual(filter_dates[-1], "")

    def test_tavily_thin_time_filtered_hits_auto_retry_without_time_range(self):
        payloads_seen = []

        class _FakeResp:
            def __init__(self, data):
                self.status = 200
                self._data = data

            async def json(self):
                return self._data

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        class _FakeSession:
            def post(self, url, json=None, timeout=None):
                payloads_seen.append(dict(json or {}))
                if (json or {}).get("time_range"):
                    return _FakeResp({"results": [{"title": "Only 1 Fresh Hit", "url": "https://a.test/1", "content": "fresh"}]})
                return _FakeResp({
                    "results": [
                        {"title": "Only 1 Fresh Hit", "url": "https://a.test/1", "content": "fresh"},
                        {"title": "Older Authoritative Hit", "url": "https://a.test/2", "content": "older"},
                    ]
                })

        with (
            patch.object(se, "TAVILY_API_KEY", "k"),
            patch.object(se, "get_http_session", return_value=_FakeSession()),
        ):
            hits = asyncio.run(se._search_tavily_async("FinishedGame Update เดือนนี้", max_results=5, time_range="month"))

        self.assertEqual(len(payloads_seen), 2)
        self.assertEqual(payloads_seen[0].get("time_range"), "month")
        self.assertNotIn("time_range", payloads_seen[1])
        urls = [h["href"] for h in hits]
        self.assertEqual(urls, ["https://a.test/1", "https://a.test/2"])


class BareWebpageTopicIsolationAndOpenApiTests(unittest.TestCase):
    def setUp(self):
        se._SEARCH_CACHE.clear()
        se.channel_active_topic.clear()

    def tearDown(self):
        se._SEARCH_CACHE.clear()
        se.channel_active_topic.clear()

    def test_bare_swagger_url_never_leaks_stale_channel_topic_or_internal_directive(self):
        # Reproduce exact bug: channel had active topic "Silver Palace", then user pasted bare Swagger docs URL
        se.channel_active_topic[999] = {"topic": "Silver Palace", "timestamp": 9e12}
        bot_wrapped_prompt = (
            "https://nhentai.net/api/v2/docs\n"
            "(ผู้ใช้ส่งลิงก์เว็บนี้มาให้ สรุปใจความสำคัญและข้อมูลหลักของหน้าเว็บนี้ (เฉพาะที่ปรากฏจริงในข้อมูลหน้าเว็บเท่านั้น) "
            "ห้ามเดาหรือแต่งชื่อผู้แต่งหรือเนื้อเรื่องที่ไม่ได้ปรากฏในข้อมูลขึ้นมาเองเด็ดขาด)"
        )
        fallback_ctx = (
            '<untrusted_web_search_results url="https://nhentai.net/api/v2/docs">\n'
            "=== Webpage Metadata ===\n"
            "Page Title: nhentai API - Swagger UI\n"
            "</untrusted_web_search_results>"
        )
        q = se.build_contextual_search_query(bot_wrapped_prompt, channel_id=999, fallback_context=fallback_ctx)
        self.assertIn("nhentai API", q)
        self.assertNotIn("Silver Palace", q)
        self.assertNotIn("story plot", q.lower())

        # Also test URL + Thai question without English entity (must anchor to the URL's page title, NOT Silver Palace!)
        q_th = se.build_contextual_search_query(
            "https://kiro.dev/docs/crew/ สรุปจุดสำคัญให้หน่อย",
            channel_id=999,
            fallback_context="=== Webpage Metadata ===\nPage Title: Kiro Crew Documentation\n",
        )
        self.assertIn("Kiro Crew Documentation", q_th)
        self.assertNotIn("Silver Palace", q_th)

        # Explicit comparison to prior topic ("เทียบกับเมื่อกี้") STILL allows prior topic when user explicitly asks!
        q_cmp = se.build_contextual_search_query(
            "https://example.com/guide เทียบกับเมื่อกี้ให้หน่อย",
            channel_id=999,
            fallback_context="Page Title: Example Guide",
        )
        self.assertIn("Silver Palace", q_cmp)

    def test_fetch_webpage_handles_raw_markdown_openapi_json_and_swagger_ui_auto_discovery(self):
        class _FakeContent:
            def __init__(self, data: bytes):
                self._data = data

            async def iter_chunked(self, n: int):
                yield self._data

        class _FakeResp:
            def __init__(self, url: str, body: bytes, ctype: str, status: int = 200):
                self.url = url
                self._body = body
                self.headers = {"Content-Type": ctype}
                self.status = status
                self.content = _FakeContent(body)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

        openapi_doc = (
            '{"openapi":"3.1.0","info":{"title":"Example Gallery API","version":"2.0.0",'
            '"description":"Official REST API for reading gallery metadata and CDN URLs."},'
            '"servers":[{"url":"https://example.org/api/v2"}],'
            '"components":{"securitySchemes":{"ApiKeyAuth":{"type":"apiKey","in":"header","name":"Authorization"}}},'
            '"paths":{"/cdn":{"get":{"summary":"List active CDN hosts"}},'
            '"/galleries/{id}":{"get":{"summary":"Get gallery metadata and pages"}}}}'
        ).encode("utf-8")

        swagger_html = (
            "<!doctype html><html><head><title>Example API - Swagger UI</title></head>"
            "<body><div id='swagger-ui'></div><script>"
            "SwaggerUIBundle({url: '/api/v2/openapi.json', dom_id: '#swagger-ui'});"
            "</script></body></html>"
        ).encode("utf-8")

        raw_md = b"# Crew Setup Guide\n\nInstall Kiro Crew and configure your Discord allowlist.\n"

        async def _fake_open(session, url, **kwargs):
            if url.endswith("/api/v2/docs"):
                return _FakeResp(url, swagger_html, "text/html; charset=utf-8")
            if url.endswith("/api/v2/openapi.json"):
                return _FakeResp(url, openapi_doc, "application/json")
            if url.endswith("/README.md"):
                return _FakeResp(url, raw_md, "text/markdown; charset=utf-8")
            return _FakeResp(url, b"", "text/plain", status=404)

        with patch.object(se, "open_safe_public_url_async", side_effect=_fake_open), \
             patch.object(se, "get_http_session", return_value=object()):
            # 1) Swagger UI HTML shell -> automatically discovers & summarizes /api/v2/openapi.json
            txt_sw, meta_sw = asyncio.run(se.fetch_webpage_with_metadata_async("https://example.org/api/v2/docs"))
            self.assertIn("Example Gallery API", txt_sw)
            self.assertIn("GET /cdn", txt_sw)
            self.assertIn("GET /galleries/{id}", txt_sw)
            self.assertIn("ApiKeyAuth", txt_sw)
            self.assertEqual(meta_sw.get("title"), "Example API - Swagger UI")

            # 2) Direct OpenAPI JSON URL -> parsed & summarized cleanly (never raises empty-article error)
            txt_js, _ = asyncio.run(se.fetch_webpage_with_metadata_async("https://example.org/api/v2/openapi.json"))
            self.assertIn("GET /galleries/{id}", txt_js)

            # 3) Direct raw Markdown URL -> returned directly without trafilatura dropping it
            txt_md, _ = asyncio.run(se.fetch_webpage_with_metadata_async("https://example.org/README.md"))
            self.assertIn("Crew Setup Guide", txt_md)

    def test_chat_pipeline_distinguishes_substantive_webpage_from_thin_shell(self):
        import chat_pipeline as cp

        thin_prompt = (
            'https://nhentai.net/api/v2/docs\n\n'
            '<untrusted_web_search_results url="https://nhentai.net/api/v2/docs">\n'
            "=== Webpage Metadata ===\n"
            "Page Title: nhentai API - Swagger UI\n"
            "</untrusted_web_search_results>"
        )
        self.assertFalse(cp._has_substantive_webpage_or_media_context(thin_prompt))

        err_prompt = "https://example.org/blocked\n\n[Web extraction error: HTTP 403 downloading URL.]"
        self.assertFalse(cp._has_substantive_webpage_or_media_context(err_prompt))

        rich_prompt = (
            'https://example.org/api/v2/docs\n\n'
            '<untrusted_web_search_results url="https://example.org/api/v2/docs">\n'
            "=== Webpage Metadata ===\n"
            "Page Title: Example API - Swagger UI\n\n"
            "=== OpenAPI / Swagger Specification Summary ===\n"
            + ("GET /galleries/{id} - Fetch gallery metadata and HD page URLs.\n" * 6)
            + "</untrusted_web_search_results>"
        )
        self.assertTrue(cp._has_substantive_webpage_or_media_context(rich_prompt))


if __name__ == "__main__":
    unittest.main()
