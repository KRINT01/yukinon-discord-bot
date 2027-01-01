"""Live-test regression: the Optimize button's model answered that it had been given no code."""
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import _support  # noqa: F401

try:
    import discord

    REAL_DISCORD = not isinstance(discord, MagicMock)
except ImportError:
    REAL_DISCORD = False

if REAL_DISCORD:
    import chat_pipeline as cp
    import llm_providers as lp
    import ui_interactions as ui

CODE = "def add(a, b):\n    return a + b"
ANSWER = f"Here is the function.\n\n```python\n{CODE}\n```"


class _Reply:
    status = 200
    headers: dict = {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def json(self, **kwargs):
        return {"choices": [{"message": {"content": "Here is a tighter version of that function, ready to use."}}]}


@unittest.skipUnless(REAL_DISCORD, "needs real discord.py")
class OptimizeButtonMessages(unittest.IsolatedAsyncioTestCase):
    async def _groq_user_message(self, button: str) -> str:
        session = MagicMock()
        session.post.return_value = _Reply()
        view = ui.CodeReviewActionView(5, 42, "write a python function that adds two numbers", ANSWER)
        interaction = MagicMock()
        interaction.response.defer = AsyncMock()
        interaction.channel_id, interaction.user.id, interaction.user.display_name = 42, 5, "u"
        with patch.object(lp, "GROQ_API_KEY", "k"), patch.object(cp, "GROQ_API_KEY", "k"), \
                patch.object(lp, "get_http_session", return_value=session), \
                patch.object(lp, "discover_available_groq_models", AsyncMock(return_value=[])), \
                patch.object(cp, "get_groq_search_and_chat_candidates", AsyncMock(return_value=[])), \
                patch.object(ui, "_deliver_button_followup_cleanly", AsyncMock()), \
                patch.object(ui, "_send_tool_images", AsyncMock()):
            await getattr(view, button).callback(interaction)
        payload = session.post.call_args_list[0].kwargs["json"]
        return payload["messages"][-1]["content"]

    async def _first_request(self, answer: str) -> str:
        """The user message of the first model call Optimize makes, whichever provider it is."""
        model = AsyncMock(return_value="Here is a tighter version of those functions, ready to use.")
        view = ui.CodeReviewActionView(5, 42, "write the functions", answer)
        interaction = MagicMock()
        interaction.response.defer = AsyncMock()
        interaction.channel_id, interaction.user.id, interaction.user.display_name = 42, 5, "u"
        with patch.object(cp, "GROQ_API_KEY", "k"), patch.object(cp, "GEMINI_API_KEY", "k"), \
                patch.object(cp, "call_groq_chat", model), \
                patch.object(cp, "call_gemini_chat_messages", model), \
                patch.object(cp, "call_gemini_hydrogen_chat", model), \
                patch.object(cp, "get_groq_search_and_chat_candidates", AsyncMock(return_value=[])), \
                patch.object(ui, "_deliver_button_followup_cleanly", AsyncMock()), \
                patch.object(ui, "_send_tool_images", AsyncMock()):
            await view.btn_optimize.callback(interaction)
        return model.await_args_list[0].args[0][-1]["content"]
    async def test_long_code_and_code_after_long_prose_arrive_whole(self):
        functions = "\n".join(f"def f{i}(value):\n    return value + {i}\n" for i in range(120))
        for answer in (f"```python\n{functions}```", "Some explanation. " * 200 + f"\n```python\n{functions}```"):
            sent = await self._first_request(answer)
            self.assertIn("def f0(", sent)
            self.assertIn("return value + 119", sent)
            self.assertIn("do not ask for it", sent)

    async def test_no_code_is_not_told_to_stop_asking(self):
        self.assertNotIn("do not ask for it", await self._first_request("Please paste the function first."))

    async def test_optimize_puts_the_code_above_the_request(self):
        sent = await self._groq_user_message("btn_optimize")
        # The request says "the code above"
        self.assertLess(sent.index(CODE), sent.index("(Optimize)"), sent)
        self.assertIn("do not ask for it", sent)

    async def test_other_buttons_still_send_the_code(self):
        for button in ("btn_explain", "btn_code_map"):
            sent = await self._groq_user_message(button)
            self.assertIn(CODE, sent, button)
            self.assertNotIn("do not ask for it", sent, button)


if __name__ == "__main__":
    unittest.main()
