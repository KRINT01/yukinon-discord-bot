"""Drift guards: every prompt carries the shared rule blocks, and the sanitizer enforces what prompts promise."""
import re
import types
import unittest

import _support  # noqa: F401

import persona
import persona_rules as pr


class PromptsUseSharedRules(unittest.TestCase):
    def test_main_prompt_contains_full_rule_blocks(self):
        for block in (
            pr.stiff_words_rule_full(),
            pr.translit_rule_full(),
            pr.endings_rule_full(),
            pr.english_register_rule(),
            pr.ai_self_reference_rule(),
            pr.member_address_rule(),
        ):
            self.assertIn(block, persona.FAST_SYSTEM_PROMPT)

    def test_short_prompts_contain_compact_rule(self):
        self.assertIn(pr.compact_style_rule(), persona.YUKIPEDIA_SYSTEM_PROMPT)
        self.assertIn(pr.compact_style_rule(voice=True), persona.VOICE_SYSTEM_PROMPT)
        self.assertIn(pr.compact_style_rule(include_english=True), persona.CODE_SYSTEM_PROMPT)

    def test_every_prompt_states_the_member_address_rule(self):
        for prompt in (
            persona.FAST_SYSTEM_PROMPT,
            persona.YUKIPEDIA_SYSTEM_PROMPT,
            persona.VOICE_SYSTEM_PROMPT,
            persona.CODE_SYSTEM_PROMPT,
        ):
            self.assertIn(pr.member_address_rule(), prompt)

    def test_speaker_rules_come_from_shared_builders(self):
        owner = types.SimpleNamespace(id=111, display_name="Krint")
        member = types.SimpleNamespace(id=222, display_name="Mint")
        self.assertIn(pr.speaker_rules_owner(), persona.get_speaker_identity_context(owner, include_volatile_memory=False))
        self.assertIn(
            pr.speaker_rules_member("Mint"), persona.get_speaker_identity_context(member, include_volatile_memory=False)
        )

    def test_oss_lock_uses_member_rule(self):
        lock = pr.oss_persona_lock("general", is_english=False, is_member=True, strict_no_tables=False)
        self.assertIn(pr.member_address_rule(), lock)

    def test_no_unresolved_template_braces(self):
        for prompt in (
            persona.FAST_SYSTEM_PROMPT,
            persona.YUKIPEDIA_SYSTEM_PROMPT,
            persona.VOICE_SYSTEM_PROMPT,
            persona.CODE_SYSTEM_PROMPT,
        ):
            self.assertIsNone(re.search(r"\{[a-z_]+\(", prompt))


class SanitizerEnforcesPromptRules(unittest.TestCase):
    def _clean(self, text):
        return persona._sanitize_prose_segment(text, False, False, "")

    def test_banned_particles_are_rewritten(self):
        for particle in pr.BANNED_TH_PARTICLES:
            if particle in pr.SANITIZER_UNFIXABLE_PARTICLES:
                continue
            out = self._clean(f"ได้เลย{particle} ")
            self.assertNotIn(particle, out, f"sanitizer left banned particle {particle!r}")

    def test_prompt_transliteration_examples_are_auto_fixed(self):
        for awkward, natural in pr.PROMPT_TRANSLIT_EXAMPLES:
            if awkward in pr.PROMPT_ONLY_TRANSLIT:
                continue
            out = self._clean(f"ดู{awkward}นี้")
            self.assertNotIn(awkward, out)
            self.assertIn(natural, out)

    def test_prompt_only_words_are_not_auto_replaced(self):
        self.assertIn("โซลาร์พาเนล", self._clean("ติดตั้งโซลาร์พาเนลที่บ้าน"))

    def test_sanitizer_table_is_the_shared_table(self):
        self.assertEqual(
            [(p.pattern, r) for p, r in persona._AWKWARD_TRANSLIT_FIXES], list(pr.AUTO_TRANSLIT_FIXES)
        )


if __name__ == "__main__":
    unittest.main()
