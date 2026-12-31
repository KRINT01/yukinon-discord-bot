import asyncio
import unittest
from unittest.mock import patch

import _support  # noqa: F401

import chat_pipeline as cp
import llm_providers as lp
from persona_rules import character_name_rule


class VisionTokenLimit(unittest.TestCase):
    def _sent_limit(self, **kwargs) -> int:
        sent = []

        class Session:
            def post(self, url, **request):
                sent.append(request["json"]["generationConfig"]["maxOutputTokens"])
                raise RuntimeError("stop after capture")

        async def models(vision_required=False):
            return ["gemma-test"]

        with (
            patch.object(lp, "GEMINI_API_KEY", "k"),
            patch.object(lp, "discover_active_gemma_models", models),
            patch.object(lp, "get_http_session", lambda: Session()),
            patch.dict(lp._AI_STUDIO_MODEL_COOLDOWN_UNTIL, clear=True),
        ):
            asyncio.run(lp.call_gemma_ai_studio_vision("p", "image/png", "eA==", **kwargs))
        return sent[0]

    def test_default_and_override(self):
        self.assertEqual(self._sent_limit(), 2048)
        self.assertEqual(self._sent_limit(max_output_tokens=8192), 8192)


class CharacterNameRule(unittest.TestCase):
    def test_social_media_turn_uses_the_shared_rule(self):
        sent = []

        async def answer(messages, *args, **kwargs):
            sent.append(messages[-1]["content"])
            return "ok"

        with (
            patch.object(cp, "GEMINI_API_KEY", "k"),
            patch.object(cp, "call_gemini_chat_messages", answer),
        ):
            asyncio.run(cp.query_ai_chat("このキャラは誰", "SYS", allow_agentic_search=False))
        self.assertIn(character_name_rule(), sent[0])


if __name__ == "__main__":
    unittest.main()
