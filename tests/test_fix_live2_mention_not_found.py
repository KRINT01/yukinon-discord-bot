"""Live-test regression: the exact 06:06 not-found reply showed buttons on the @mention route."""
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import _support  # noqa: F401

try:
    import discord

    REAL_DISCORD = not isinstance(discord, MagicMock)
except ImportError:
    REAL_DISCORD = False

if REAL_DISCORD:
    import bot as botmod

# Word for word from the live reply on 1f8c04c
LIVE_REPLY = (
    "ดูเหมือนว่าข้อมูลเกี่ยวกับคลาสในเกม Qelvarion จะยังไม่มีบันทึกไว้ในแหล่งข้อมูลที่ฉันเข้าถึงได้ในตอนนี้เลยค่ะ\n\n"
    "ถ้าเป็นเกมหรือหัวข้ออื่นที่มีข้อมูลชัดเจน บอกฉันได้เสมอนะคะ แล้วฉันจะช่วยตรวจสอบให้อย่างละเอียดเลยล่ะ"
)
FACTS = "เกมนี้มีสามคลาสค่ะ ได้แก่ นักรบ นักเวท และนักธนู แต่ละคลาสใช้อาวุธต่างกันและเล่นคนละแบบเลยนะคะ "
PLAN = {"route": "web_search", "route_confidence": 0.93, "complexity_score": 1.28, "needs_web_search": True}


@unittest.skipUnless(REAL_DISCORD, "needs real discord.py")
class MentionRouteButtons(unittest.IsolatedAsyncioTestCase):
    async def _buttons_built(self, reply) -> bool:
        message = SimpleNamespace(
            content="<@100> เกมชื่อ Qelvarion มีคลาสอะไรบ้าง", guild=None, id=7, stickers=[],
            author=SimpleNamespace(id=5, bot=False, display_name="u", name="u"),
            channel=SimpleNamespace(id=42, send=AsyncMock(), typing=MagicMock()), mentions=[],
            role_mentions=[], reference=None, attachments=[], embeds=[],
        )
        build = MagicMock(return_value=None)
        send = AsyncMock()
        with patch.object(botmod.bot._connection, "user", SimpleNamespace(id=100)), \
                patch.object(botmod, "_refuse_request", AsyncMock(return_value=False)), \
                patch.object(botmod, "_wait_for_profile_restore", AsyncMock()), \
                patch.object(botmod, "resolve_user_mentions_and_build_dossier", side_effect=lambda t, *a, **k: (t, "")), \
                patch.object(botmod, "orchestrate_message_with_decision_1", AsyncMock(return_value=dict(PLAN))), \
                patch.object(botmod, "extract_all_context", AsyncMock(return_value=("", ""))), \
                patch.object(botmod, "query_ai_chat", AsyncMock(return_value=(reply, True))), \
                patch.object(botmod, "build_contextual_suggestion_view", build), \
                patch.object(botmod, "_send_response_with_interactive_view", send), \
                patch.object(botmod, "_dispatch_post_tool_side_effects", AsyncMock()):
            await botmod.on_message(message)
        self.assertEqual(send.await_count, 1)
        return build.called

    async def test_exact_live_reply_has_no_buttons(self):
        self.assertFalse(await self._buttons_built(LIVE_REPLY))

    async def test_replies_with_facts_keep_buttons(self):
        partial = "ข้อมูลวันวางขายยังไม่มีบันทึกไว้ในแหล่งข้อมูลค่ะ แต่" + FACTS
        for reply in (FACTS, partial):
            self.assertTrue(await self._buttons_built(reply), reply)


if __name__ == "__main__":
    unittest.main()
