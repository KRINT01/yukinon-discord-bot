import unittest
from unittest.mock import patch

import _support  # noqa: F401

import decision_orchestrator as do
import ui_interactions as ui
import media_context as mc
import chat_pipeline as cp
import manga_translator as mt


class _CapturedView:
    def __init__(self, channel_id, user_query, bot_reply, button_specs, source_message=None, source_ctx=""):
        self.button_specs = list(button_specs or [])
        self.labels = [spec[0] for spec in self.button_specs]


class ForeignComicInBubbleButtonTests(unittest.TestCase):
    def test_triage_question_includes_chinese_korean_and_english_comics(self):
        q_inst = do._IMAGE_TRIAGE_DECISION_QUESTIONS["has_japanese_dialogue"]["instructions"]
        self.assertIn("Chinese", q_inst)
        self.assertIn("Korean", q_inst)
        self.assertIn("foreign-language", q_inst.lower())

    def test_chinese_manga_comic_shows_in_bubble_button_even_when_triage_jp_false(self):
        extracted_ctx = (
            "=== Embedded X (Twitter) Post Metadata & Caption ===\n"
            "Author / Artist: SampleArtist (@sampleartist)\n"
            "Post Caption / Title Text: 繁體中文に訳しました\n\n"
            "=== Embedded Image #1 Inspection & Source Lookup (`p1.jpg` | `https://x.com/a/1`) ===\n"
            "[ImageTriage: type=manga_comic | conf=0.85 | has_japanese_dialogue=False]\n"
            "=== Vision Analysis & OCR ===\n"
            "1. [Identification & Visual Context]: Total Panels: 2.\n"
            "2. [Ordered Dialogue & Verbatim OCR Text]:\n"
            "- Character A: \"我是0期生\"\n"
            "- Character A: \"別杵在那邊 坐下吧\"\n"
            "- SFX: キラ"
        )
        decision_plan = {
            "button_domain": "social_art",
            "domain_confidence": 1.0,
            "button_scores": {
                "find_artist_works": 0.90,
                "character_lore_jokes": 0.85,
                "deep_image_inspect": 0.40,
            },
        }
        with patch.object(ui, "GeneralAssistantActionView", _CapturedView):
            view = ui.build_contextual_suggestion_view(
                channel_id=123,
                user_query="https://x.com/sampleartist/status/123456",
                bot_reply="สรุปการ์ตูนสองช่อง",
                extracted_ctx=extracted_ctx,
                decision_plan=decision_plan,
            )
        self.assertIn("แปลลงภาพ (In-Bubble)", view.labels)

    def test_silent_sfx_only_comic_does_not_show_in_bubble_button(self):
        extracted_ctx = (
            "=== Embedded Image #1 Inspection & Source Lookup (`p1.jpg` | `https://x.com/a/1`) ===\n"
            "[ImageTriage: type=manga_comic | conf=0.85 | has_japanese_dialogue=False]\n"
            "=== Vision Analysis & OCR ===\n"
            "1. [Identification & Visual Context]: Silent 2-panel gag.\n"
            "2. [Ordered Dialogue & Verbatim OCR Text]:\n"
            "- SFX: ゴゴゴ\n"
            "- Sound Effect: ドーン"
        )
        self.assertFalse(ui._has_foreign_comic_dialogue_in_ocr(extracted_ctx))

    def test_textless_anime_fanart_never_triggers_comic_ocr_override(self):
        extracted_ctx = (
            "=== Embedded X (Twitter) Post Metadata & Caption ===\n"
            "Post Caption / Title Text: 描きました！\n\n"
            "=== Embedded Image #1 Inspection & Source Lookup (`art.jpg` | `https://x.com/a/2`) ===\n"
            "[ImageTriage: type=anime_fanart | conf=0.92 | has_japanese_dialogue=False]\n"
            "=== Vision Analysis & OCR ===\n"
            "1. [Identification & Visual Context]: Solo illustration with watermark 署名.\n"
            "2. [Ordered Dialogue & Verbatim OCR Text]: None"
        )
        decision_plan = {
            "button_domain": "social_art",
            "domain_confidence": 1.0,
            "button_scores": {
                "find_artist_works": 0.90,
                "deep_image_inspect": 0.88,
            },
        }
        with patch.object(ui, "GeneralAssistantActionView", _CapturedView):
            view = ui.build_contextual_suggestion_view(
                channel_id=123,
                user_query="https://x.com/sampleartist/status/999",
                bot_reply="ภาพวาดตัวละคร",
                extracted_ctx=extracted_ctx,
                decision_plan=decision_plan,
            )
        self.assertNotIn("แปลลงภาพ (In-Bubble)", view.labels)


class JapaneseThaiPhoneticRuleTests(unittest.TestCase):
    def test_ocr_prompt_contains_aspirated_t_phonetic_rule(self):
        p_single = mc._build_tailored_single_image_ocr_prompt("", "manga_comic")
        self.assertIn("た・て・と", p_single)
        self.assertIn("ท", p_single)

        p_gemma = mc._build_gemma_feature_first_vision_prompt("", "anime_fanart")
        self.assertIn("た・て・と", p_gemma)

        p_esc = mc._build_visual_id_escalation_prompt("", "manga_comic")
        self.assertIn("た・て・と", p_esc)

    def test_manga_translator_version_bumped(self):
        ver = tuple(int(p) for p in mt.MANGA_TRANSLATOR_VERSION.lstrip("v").split("."))
        self.assertGreaterEqual(ver, (17, 22))


if __name__ == "__main__":
    unittest.main()