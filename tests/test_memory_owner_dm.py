"""Only the owner may receive a memory card by DM."""
import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import _support  # noqa: F401  (sys.path + stubs for missing packages)

import tools
import user_memory
import voice_engine

try:
    import discord.ext.commands  # noqa: F401
    import discord

    REAL_DISCORD = not isinstance(discord, MagicMock)
except ImportError:
    REAL_DISCORD = False

if REAL_DISCORD:
    import bot as botmod
    import ui_interactions as ui

CARD = "🧠 **[ลบรายการข้อมูลถาวรเรียบร้อยแล้วค่ะ]**\n- SECRET\n-# [MEM_RECORD: uid=5]"
OWNER = "99"


def _user(uid=5):
    user = MagicMock(id=uid)
    user.create_dm = AsyncMock()
    user.send = AsyncMock()
    return user


@patch("persona.OWNER_USER_ID", OWNER)
class MemoryNoticeTests(unittest.TestCase):
    def test_notice_keeps_the_outcome_and_drops_the_card(self):
        notice = user_memory.memory_notice_without_card(CARD)
        self.assertNotIn("SECRET", notice)
        self.assertIn("ลบรายการข้อมูลถาวรเรียบร้อยแล้วค่ะ", notice)
        self.assertIn("/memory", notice)

    def test_ai_tool_gives_a_non_owner_no_content(self):
        user = _user()
        results = (("view", CARD), ("pin_fact", "Pinned 'SECRET'.\n" + CARD), ("add_note", "Saved 'SECRET'."))
        for action, result in results:
            ctx = tools.ToolExecutionContext(speaker_user=user)
            with patch.object(user_memory, "apply_tool_memory_action", AsyncMock(return_value=(result, "5"))):
                out = asyncio.run(tools.execute_tool_call("manage_user_memory", {"action": action}, ctx))
            self.assertNotIn("SECRET", out, action)
            self.assertIn("/memory", out, action)
            self.assertEqual(ctx.memory_updated_uid, "" if action == "view" else "5")
        user.send.assert_not_awaited()

    def test_owner_card_stays_away_from_the_model_outside_a_dm(self):
        def call(action, value, guild):
            ctx = tools.ToolExecutionContext(speaker_user=_user(99), message=SimpleNamespace(guild=guild), guild=guild)
            args = {"action": action, "value": value}
            return asyncio.run(tools.execute_tool_call("manage_user_memory", args, ctx)), ctx

        profile = {"pinned_facts": ["SECRET tea", "SECRET coffee"], "custom_notes": ["SECRET note"]}
        server = SimpleNamespace(id=1)
        with patch.dict(user_memory.user_profiles, {OWNER: profile}), \
                patch.object(user_memory, "update_user_memory_fields", AsyncMock()):
            for action, value, outcome in (
                ("pin_fact", "likes espresso", "Pinned permanent fact"),
                ("delete_fact", "tea", "Updated pinned facts"),
                ("delete_note", "1", "Updated rolling notes"),
                ("delete_fact", "zzz", "No entry matches"),
                ("delete_fact", "ec", "too short and matches several"),
                ("delete_fact", "", "Nothing was changed"),
            ):
                out, ctx = call(action, value, server)
                self.assertNotIn("SECRET", out, (action, value))
                self.assertIn(outcome, out, (action, value))
            self.assertEqual(ctx.memory_updated_uid, "")
            # A direct message is unchanged
            self.assertIn("SECRET", call("delete_fact", "tea", None)[0])

    def test_voice_gives_a_non_owner_no_dm(self):
        user = _user()
        with patch.object(voice_engine, "speak_in_voice_channel", AsyncMock()), \
                patch.object(voice_engine, "_post_voice_text", AsyncMock()) as post:
            notice = asyncio.run(voice_engine._deliver_memory_reply(None, None, user, "A", CARD))
        user.create_dm.assert_not_awaited()
        self.assertNotIn("SECRET", notice + str(post.await_args))


@unittest.skipUnless(REAL_DISCORD, "needs real discord.py")
@patch("persona.OWNER_USER_ID", OWNER)
class MemoryDiscordTests(unittest.IsolatedAsyncioTestCase):
    async def test_typed_command_gives_a_non_owner_no_dm(self):
        for guild in (None, SimpleNamespace(id=1)):
            author = _user()
            with patch.object(botmod, "_send_or_reply", AsyncMock()) as send:
                await botmod._send_memory_response(None, SimpleNamespace(guild=guild), author, CARD, "5")
            author.create_dm.assert_not_awaited()
            self.assertNotIn("SECRET", send.await_args.kwargs["content"])

    async def test_buttons_in_a_dm_change_memory_without_showing_it(self):
        view = ui.MemoryActionView(5, "5")
        for button in (view.btn_clear_recent, view.btn_reset_memory):
            interaction = MagicMock(guild=None)
            interaction.user.id = 5
            interaction.response.defer = AsyncMock()
            interaction.followup.send = AsyncMock()
            interaction.edit_original_response = AsyncMock()
            with patch.object(ui, "update_user_memory_fields", AsyncMock()) as update, \
                    patch.object(ui, "format_user_memory_card", return_value=CARD):
                await button.callback(interaction)
            update.assert_awaited_once()
            interaction.edit_original_response.assert_not_awaited()
            self.assertNotIn("SECRET", str(interaction.followup.send.await_args))

    async def test_edit_form_does_not_open_in_a_non_owner_dm(self):
        interaction = MagicMock(guild=None)
        interaction.user.id = 5
        interaction.response.send_modal = AsyncMock()
        interaction.response.send_message = AsyncMock()
        await ui.MemoryActionView(5, "5").btn_edit_memory.callback(interaction)
        interaction.response.send_modal.assert_not_awaited()
        self.assertIn("/memory", str(interaction.response.send_message.await_args))


    async def test_slash_memory_in_a_dm_saves_but_shows_nothing_to_a_non_owner(self):
        commands = {}
        bot = MagicMock()
        bot.tree.command = lambda name, **kw: lambda fn: commands.setdefault(name, fn)
        ui.register_app_commands(bot)
        interaction = MagicMock(guild=None)
        interaction.user.id = 5
        interaction.response.defer = AsyncMock()
        interaction.followup.send = AsyncMock()
        with patch.object(ui, "ensure_user_profile_exists"), \
                patch.object(ui, "process_memory_request", AsyncMock(return_value=(CARD, "5"))) as save:
            await commands["memory"](interaction, action="add_note", value="tea")
        save.assert_awaited_once()
        self.assertNotIn("SECRET", str(interaction.followup.send.await_args_list))


if __name__ == "__main__":
    unittest.main()
