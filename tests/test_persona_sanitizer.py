import types
import unittest

import _support  # noqa: F401

import persona

OWNER = types.SimpleNamespace(id=111, display_name="Krint", name="krint")
MEMBER = types.SimpleNamespace(id=222, display_name="Mint", name="mint")


def clean(text, owner=False, name=""):
    return persona._sanitize_prose_segment(text, False, owner, name)


class ParticleRepair(unittest.TestCase):
    def test_statement_krub_becomes_kha(self):
        self.assertEqual(clean("เข้าใจแล้วครับ"), "เข้าใจแล้วค่ะ")

    def test_question_krub_becomes_kha_rising(self):
        self.assertEqual(clean("จริงเหรอครับ?"), "จริงเหรอคะ?")
        self.assertEqual(clean("ใช่ไหมครับ"), "ใช่ไหมคะ")

    def test_words_containing_particles_are_untouched(self):
        self.assertEqual(clean("ระบบบังคับ ให้ทำ"), "ระบบบังคับ ให้ทำ")
        self.assertEqual(clean("เจ้า แมวตัวนี้"), "เจ้า แมวตัวนี้")

    def test_casual_ja_becomes_kha(self):
        self.assertEqual(clean("ได้เลยจ้า"), "ได้เลยค่ะ")

    def test_okay_question_is_not_rewritten(self):
        self.assertEqual(clean("โอเคคะ?"), "โอเคคะ?")

    def test_krub_before_colon_comma_and_markdown_closers(self):
        self.assertEqual(clean("จะสรุปได้ดังนี้ครับ:"), "จะสรุปได้ดังนี้ค่ะ:")
        self.assertEqual(clean("ได้เลยนะครับ, ลองดูครับ…"), "ได้เลยนะคะ, ลองดูค่ะ…")
        self.assertEqual(clean("**เข้าใจแล้วครับ**"), "**เข้าใจแล้วค่ะ**")
        self.assertEqual(clean("**จริงเหรอครับ**?"), "**จริงเหรอคะ**?")
        self.assertEqual(clean("ใช่ไหมครับผม?"), "ใช่ไหมคะ?")
        self.assertEqual(clean("ลองดูครับนะ"), "ลองดูนะคะ")
        self.assertEqual(clean("ได้เลยจ้า:"), "ได้เลยค่ะ:")

    def test_thai_adjective_tight_is_not_corrupted(self):
        self.assertEqual(clean("ชุดนี้ค่อนข้างคับ มาก"), "ชุดนี้ค่อนข้างคับ มาก")
        self.assertEqual(clean("เสื้อตัวนี้คับ?"), "เสื้อตัวนี้คับ?")
        self.assertEqual(clean("ใช่ไหมคับ"), "ใช่ไหมคะ")
        self.assertEqual(clean("ได้เลยนะคับ"), "ได้เลยนะคะ")

    def test_inline_backticks_are_preserved_verbatim(self):
        self.assertEqual(clean("ตรวจคำว่า `ครับ` และ `อาร์ตเวิร์ก` ให้แล้วครับ:"), "ตรวจคำว่า `ครับ` และ `อาร์ตเวิร์ก` ให้แล้วค่ะ:")


class NameRules(unittest.TestCase):
    def test_owner_name_replaced_at_end_and_before_space(self):
        self.assertEqual(persona.sanitize_yukino_output("กรินทร์ ลองดูนะคะ", "", OWNER), "นาย ลองดูนะคะ")
        self.assertNotIn("กรินทร์", persona.sanitize_yukino_output("สวัสดีค่ะกรินทร์", "", OWNER))

    def test_khun_removed_before_member_name(self):
        out = persona.sanitize_yukino_output("คุณ Mint ลองดูนะคะ", "", MEMBER)
        self.assertNotIn("คุณ Mint", out)
        self.assertIn("Mint", out)


class ScriptAndFormat(unittest.TestCase):
    def test_code_fences_are_preserved_verbatim(self):
        text = "ลองแบบนี้ครับ\n```python\nprint('ครับ')\n```"
        out = persona.sanitize_yukino_output(text, "", OWNER)
        self.assertIn("print('ครับ')", out)
        self.assertTrue(out.startswith("ลองแบบนี้ค่ะ"))

    def test_glued_fence_is_split_onto_its_own_line(self):
        out = persona.normalize_markdown_code_fences("- **Fix** ```tsx\nconst a = 1;\n```")
        self.assertIn("\n```tsx\n", out)

    def test_transliteration_fix(self):
        self.assertEqual(clean("อาร์ตเวิร์กนี้สวย"), "งานวาดนี้สวย")

    def test_japanese_drift_detected_only_when_not_requested(self):
        jp = "これはとても長い日本語の文章です。" * 3
        self.assertTrue(persona.detect_unexpected_japanese_reply(jp, "ช่วยสรุปหน่อย", target_lang="th"))
        self.assertFalse(persona.detect_unexpected_japanese_reply(jp, "ตอบเป็นภาษาญี่ปุ่นหน่อย", target_lang="th"))
        self.assertFalse(persona.detect_unexpected_japanese_reply(jp, "say it in japanese", target_lang="en"))

    def test_mixed_script_corruption_detected(self):
        self.assertIn("โฮชิมachi", persona.detect_mixed_script_corruption("ตัวละคร โฮชิมachi น่ารัก"))
        self.assertEqual(persona.detect_mixed_script_corruption("เล่น hololive ทุกวัน"), [])


class InstantDatetime(unittest.TestCase):
    def test_pure_datetime_question_answered(self):
        self.assertIsNotNone(persona.try_instant_datetime_reply("ตอนนี้กี่โมง"))

    def test_datetime_with_other_topic_is_not_instant(self):
        self.assertIsNone(persona.try_instant_datetime_reply("ตอนนี้กี่โมงฝนจะตกไหม"))


if __name__ == "__main__":
    unittest.main()
