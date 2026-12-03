import asyncio
import types
import unittest
from unittest.mock import patch

import _support  # noqa: F401

import config
import media_context as mc
import persona
import persona_rules as pr
import ui_interactions as ui


class DocumentTableOcrUpgradeTests(unittest.TestCase):
    def test_temp_cache_ttl_extended_to_15_minutes(self):
        self.assertGreaterEqual(config.TEMP_IMG_CACHE_TTL_SEC, 900)

    def test_document_table_prompt_enforces_row_numbered_independent_digits(self):
        prompt = mc._build_tailored_single_image_ocr_prompt("Column ทะเบียน", "document_table")
        self.assertIn("Row 1:", prompt)
        self.assertIn("independently", prompt.lower())
        self.assertIn("prefix", prompt.lower())

    def test_document_table_reencodes_high_sharpness_and_uses_low_thinking_strong_model(self):
        compress_calls = []
        vision_calls = []

        def _fake_compress(raw_b, max_dim=1280, quality=90, high_sharpness=False):
            compress_calls.append((max_dim, quality, high_sharpness))
            return "B64_HI", "image/jpeg", True

        async def _fake_triage(*args, **kwargs):
            return {
                "image_type": "document_table",
                "image_type_confidence": 0.97,
                "has_japanese_dialogue": False,
                "needs_source_lookup": False,
            }

        async def _fake_vision(ocr_prompt, mime_type, b64_img, purpose="", **kwargs):
            vision_calls.append((purpose, kwargs.get("thinking_level"), kwargs.get("preferred_models"), b64_img))
            return "Row 1: 0076778893\nRow 4: 0056774409"

        with (
            patch.object(mc, "GEMINI_API_KEY", "k"),
            patch.object(mc, "GEMINI_CODE_FLASH_MODEL", "gemini-3.8-flash"),
            patch.object(mc, "GEMINI_PREVIEW_MODEL", "gemini-3-flash-preview"),
            patch.object(mc, "GEMINI_SEARCH_MODEL", "gemini-3.5-flash-lite"),
            patch.object(mc, "_compress_image_for_vision_ocr_sync", side_effect=_fake_compress),
            patch.object(mc, "triage_image_with_decision_1", side_effect=_fake_triage),
            patch.object(mc, "_call_gemini_single_image_vision", side_effect=_fake_vision),
        ):
            out = asyncio.run(
                mc.extract_image_via_transient_ocr(
                    b"fake-wide-table-bytes",
                    "table.png",
                    run_source_lookup=False,
                    post_meta_hint="สกัดข้อความใน Column ทะเบียน",
                    preencoded_ocr=("B64_1280", "image/jpeg", True, 1280, 90),
                )
            )

        self.assertEqual(compress_calls, [(2048, 94, True)])
        self.assertEqual(len(vision_calls), 1)
        self.assertEqual(vision_calls[0][1], "LOW")
        self.assertEqual(
            vision_calls[0][2],
            ["gemini-3.8-flash", "gemini-3-flash-preview", "gemini-3.5-flash-lite"],
        )
        self.assertEqual(vision_calls[0][3], "B64_HI")
        self.assertIn("0056774409", out)

    def test_recheck_image_ocr_verification_audits_pixels_at_high_sharpness(self):
        compress_calls = []
        vision_calls = []

        def _fake_compress(raw_b, max_dim=1280, quality=90, high_sharpness=False):
            compress_calls.append((max_dim, quality, high_sharpness))
            return "B64_RECHECK", "image/jpeg", True

        async def _fake_vision(ocr_prompt, mime_type, b64_img, purpose="", **kwargs):
            vision_calls.append((purpose, kwargs.get("thinking_level"), ocr_prompt))
            return "Row 4 verified: 0056774409. All other rows verified accurate."

        with (
            patch.object(mc, "GEMINI_API_KEY", "k"),
            patch.object(mc, "GEMINI_CODE_FLASH_MODEL", "gemini-3.8-flash"),
            patch.object(mc, "GEMINI_PREVIEW_MODEL", "gemini-3-flash-preview"),
            patch.object(mc, "GEMINI_SEARCH_MODEL", "gemini-3.5-flash-lite"),
            patch.object(mc, "_compress_image_for_vision_ocr_sync", side_effect=_fake_compress),
            patch.object(mc, "_call_gemini_single_image_vision", side_effect=_fake_vision),
            patch.object(mc, "release_unused_memory", return_value=(100.0, 99.0)),
        ):
            res = asyncio.run(
                mc.recheck_image_ocr_verification_async(
                    [(b"raw-img", "table.png")],
                    user_query="ลองเช็คดูอีกทีหน่อยว่ามีทะเบียนไหนผิดอีกไหม",
                    prev_reply="'0076778893','0076674409'",
                )
            )

        self.assertEqual(compress_calls, [(2048, 94, True)])
        self.assertEqual(vision_calls[0][0], "Image OCR Re-Check Audit")
        self.assertEqual(vision_calls[0][1], "LOW")
        self.assertIn("0056774409", res)


class PersonaStiffnessAndOwnerPronounTests(unittest.TestCase):
    def test_stiff_apology_and_polite_owner_khun_are_sanitized(self):
        out_owner = persona._sanitize_prose_segment(
            "ขออภัยค่ะ — ตามที่คุณทักท้วงเมื่อครู่ ข้อมูลที่คุณส่งมาถูกต้องแล้วค่ะ",
            False,
            True,
            "",
        )
        self.assertIn("ขอโทษด้วยนะคะ", out_owner)
        self.assertNotIn("ขออภัยค่ะ", out_owner)
        self.assertIn("ตามที่นายทักท้วงเมื่อครู่", out_owner)
        self.assertIn("ที่นายส่งมา", out_owner)

        # Sarcastic standalone 'คุณ' and non-owner turns stay untouched
        sarc = persona._sanitize_prose_segment("คุณนี่มันจริงๆ เลยนะคะ", False, True, "")
        self.assertIn("คุณนี่มัน", sarc)

        out_member = persona._sanitize_prose_segment("ตามที่คุณทักท้วงเมื่อครู่ค่ะ", False, False, "Mint")
        self.assertIn("ตามที่คุณทักท้วงเมื่อครู่", out_member)

    def test_oss_persona_lock_bans_stiff_apology_word(self):
        self.assertIn("ขออภัย", pr.oss_persona_lock("code", False, False, False))
        self.assertIn("ขออภัย", pr.oss_persona_lock("general", False, False, False))
        self.assertIn("ขออภัย", pr.compact_style_rule(include_english=True))


class UiButtonRecheckAndDocumentDomainTests(unittest.TestCase):
    def test_should_attach_interactive_view_suppresses_buttons_on_image_recheck(self):
        self.assertFalse(
            ui.should_attach_interactive_view(
                "ลองเช็คดูอีกทีหน่อยว่ามีทะเบียนไหนผิดอีกไหม",
                "เช็คใหม่จากภาพต้นฉบับให้ครบทุกแถวแล้วค่ะ ไม่มีจุดผิดเพิ่มเติมแล้วนะคะ " * 2,
                use_coder=False,
                did_search=False,
                extracted_ctx="=== Fresh High-Res Image Re-Verification Audit (Ground Truth) ===\nRow 1..19 verified",
                decision_plan={"is_image_recheck": True, "attach_buttons": False, "buttons_confidence": 0.95},
            )
        )

    def test_document_table_routes_to_document_buttons_not_general_or_social_art(self):
        class _CapturedView:
            def __init__(self, channel_id, user_query, bot_reply, button_specs, source_message=None, source_ctx=""):
                self.labels = [spec[0] for spec in (button_specs or [])]

        ctx = (
            "=== Image #1 Inspection & Source Lookup (`table.png`) ===\n"
            "[ImageTriage: type=document_table | conf=0.97 | has_japanese_dialogue=False]\n"
            "=== Vision Analysis & OCR ===\nRow 1: 0076778893"
        )
        with patch.object(ui, "GeneralAssistantActionView", _CapturedView):
            view = ui.build_contextual_suggestion_view(
                channel_id=1,
                user_query="สกัดข้อความใน Column ทะเบียน",
                bot_reply="'0076778893'",
                extracted_ctx=ctx,
                decision_plan={"button_domain": "general", "domain_confidence": 0.50},
            )
        self.assertIn("สรุปประเด็นสำคัญ 3 ข้อ", view.labels)
        self.assertNotIn("เทียบข้อดี-ข้อเสีย", view.labels)
        self.assertNotIn("ดูรายละเอียดภาพเพิ่ม", view.labels)


class DynamicDecision1RecheckTests(unittest.TestCase):
    def test_decision_1_orchestrator_includes_wants_recheck_or_audit(self):
        import decision_orchestrator as do
        captured_q = []

        async def _fake_dec(shared_input, questions, timeout_sec=4.5, purpose='Route'):
            captured_q.append(questions)
            return {
                "route": {"choice": "chat", "confidence": 0.88},
                "needs_web_search": {"noul": 0.10, "confidence": 0.90},
                "search_domain": {"choice": "general_fact", "confidence": 0.70},
                "needs_tool_use": {"noul": 0.10, "confidence": 0.90},
                "complexity": {"score": 1.2, "confidence": 0.80},
                "is_prompt_injection": {"noul": 0.01},
                "is_user_correction": {"noul": 0.30, "confidence": 0.70},
                "wants_recheck_or_audit": {"noul": 0.91, "confidence": 0.91},
                "references_prior_conversation": {"noul": 0.94},
                "has_durable_user_fact": {"noul": 0.05},
                "has_interest_topic": {"noul": 0.05},
                "yukino_tone_cue": {"choice": "focused_support", "confidence": 0.85},
                "attach_buttons": {"noul": 0.20, "confidence": 0.80},
                "button_domain": {"choice": "document", "confidence": 0.85},
            }

        with patch.object(do, "call_gemini_decision_orchestrator", side_effect=_fake_dec):
            plan = asyncio.run(do.orchestrate_message_with_decision_1("แน่ใจนะว่าครบทุกแถว ไม่มีหลุดอีก"))
        self.assertIn("wants_recheck_or_audit", captured_q[0])
        self.assertTrue(plan["wants_recheck_or_audit"])
        self.assertAlmostEqual(plan["recheck_prob"], 0.91)

    def test_lexicon_recheck_or_verify_pattern_and_live_override(self):
        import intent_lexicon as lx
        self.assertTrue(config.RECHECK_REQUEST_PATTERN.search("ลองเช็คดูอีกทีหน่อยว่ามีผิดอีกไหม"))
        self.assertTrue(config.RECHECK_REQUEST_PATTERN.search("please double-check the output"))
        self.assertFalse(config.RECHECK_REQUEST_PATTERN.search("วันนี้อากาศเป็นยังไง"))
        ok, status = lx.add_term("recheck_or_verify", "ช่วยสแกนซ้ำที")
        self.assertEqual((ok, status), (True, "added"))
        try:
            self.assertTrue(config.RECHECK_REQUEST_PATTERN.search("ช่วยสแกนซ้ำทีนะ"))
        finally:
            lx.reset_overrides("recheck_or_verify")

    def test_artifact_resolver_is_decision_1_first_newest_artifact_aware_and_bot_has_no_hardcoded_regex(self):
        from pathlib import Path
        bot_src = (Path(__file__).resolve().parent.parent / "bot.py").read_text(encoding="utf-8")
        self.assertNotIn("_IMAGE_RECHECK_REQUEST_REGEX", bot_src)

        img_meta = {"filenames": ["table.png"], "is_code": False, "has_image": True, "msg_id": 100}
        code_meta = {"filenames": ["App.java"], "is_code": True, "has_image": False, "msg_id": 200}

        # 1) Decision-1 says NO -> never triggers even if text contains a recheck keyword
        with patch.object(mc, "get_latest_channel_attachment_meta", return_value=img_meta):
            kind, meta = mc.resolve_recent_artifact_recheck_target(
                "เช็คดูอีกที", {"wants_recheck_or_audit": False, "recheck_prob": 0.08, "is_user_correction": False, "correction_prob": 0.05}, 777
            )
        self.assertEqual((kind, meta), ("", None))

        # 2) Decision-1 says YES & newest artifact is an image -> 'image'
        with patch.object(mc, "get_latest_channel_attachment_meta", return_value=img_meta):
            kind, meta = mc.resolve_recent_artifact_recheck_target(
                "แน่ใจนะว่าครบทุกแถว", {"wants_recheck_or_audit": True, "recheck_prob": 0.91, "is_user_correction": False, "correction_prob": 0.20, "references_prior_conversation": True, "references_prior_prob": 0.90}, 777
            )
        self.assertEqual(kind, "image")
        self.assertEqual(meta["msg_id"], 100)

        # 3) Decision-1 says YES & newest artifact is a .java code file -> 'attachment' (no Vision OCR!)
        with patch.object(mc, "get_latest_channel_attachment_meta", return_value=code_meta):
            kind, meta = mc.resolve_recent_artifact_recheck_target(
                "แน่ใจนะว่าไม่มีบั๊กหลุดอีก", {"wants_recheck_or_audit": True, "recheck_prob": 0.92, "is_user_correction": False, "correction_prob": 0.15}, 777
            )
        self.assertEqual(kind, "attachment")
        self.assertTrue(meta["is_code"])

        # 4) Decision-1 outage (plan=None) -> falls back cleanly to shared RECHECK_REQUEST_PATTERN
        with patch.object(mc, "get_latest_channel_attachment_meta", return_value=code_meta):
            kind, _ = mc.resolve_recent_artifact_recheck_target("ลองเช็คดูอีกที", None, 777)
        self.assertEqual(kind, "attachment")


if __name__ == "__main__":
    unittest.main()
