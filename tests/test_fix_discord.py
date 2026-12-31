"""Regression tests for the Discord surface fixes (bot, UI, image delivery, tables, config)."""
import asyncio
import io
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import _support  # noqa: F401  (sys.path + stubs for missing packages)

try:
    import discord.ext.commands  # noqa: F401
    import discord

    REAL_DISCORD = not isinstance(discord, MagicMock)
except ImportError:
    REAL_DISCORD = False

if REAL_DISCORD:
    import bot as botmod
    import config
    import discord_tables
    import image_engine
    import ui_interactions as ui
    import user_memory

BOT_ID = 100
OWN_ROLE_ID = 200
OTHER_ROLE_ID = 201


def _role(role_id, bot_id=None):
    return SimpleNamespace(id=role_id, tags=SimpleNamespace(bot_id=bot_id) if bot_id else None)


def _message(content, role_mentions=(), attachments=()):
    guild = SimpleNamespace(id=1, roles=[_role(OWN_ROLE_ID, BOT_ID), _role(OTHER_ROLE_ID, 999)])
    return SimpleNamespace(
        content=content,
        guild=guild,
        author=SimpleNamespace(id=5, bot=False),
        channel=SimpleNamespace(id=42, send=AsyncMock()),
        mentions=[],
        role_mentions=list(role_mentions),
        reference=None,
        attachments=list(attachments),
        embeds=[],
    )


@unittest.skipUnless(REAL_DISCORD, "needs real discord.py")
class MentionGateTests(unittest.IsolatedAsyncioTestCase):
    async def _passes_gate(self, message) -> bool:
        refuse = AsyncMock(return_value=True)
        user = SimpleNamespace(id=BOT_ID)
        with patch.object(botmod.bot._connection, "user", user), \
                patch.object(botmod, "_refuse_request", refuse), \
                patch.object(botmod, "ALLOWED_GUILD_IDS", set()), \
                patch.object(botmod, "AI_CHANNEL_IDS", set()):
            await botmod.on_message(message)
        return refuse.await_count == 1

    async def test_own_integration_role_counts_as_mention(self):
        msg = _message(f"<@&{OWN_ROLE_ID}> hello", role_mentions=[_role(OWN_ROLE_ID, BOT_ID)])
        self.assertTrue(await self._passes_gate(msg))

    async def test_other_role_is_ignored(self):
        msg = _message(f"<@&{OTHER_ROLE_ID}> hello", role_mentions=[_role(OTHER_ROLE_ID, 999)])
        self.assertFalse(await self._passes_gate(msg))

    async def test_audio_alone_does_not_address_the_bot(self):
        msg = _message("", attachments=[SimpleNamespace(filename="clip.mp3")])
        self.assertFalse(await self._passes_gate(msg))

    async def test_own_role_and_user_mentions_are_stripped(self):
        with patch.object(botmod.bot._connection, "user", SimpleNamespace(id=BOT_ID)):
            guild = _message("").guild
            text = f"<@&{OWN_ROLE_ID}> <@{BOT_ID}> hi <@&{OTHER_ROLE_ID}>"
            self.assertEqual(
                botmod._strip_bot_mentions(text, botmod._own_role_ids(guild)), f"hi <@&{OTHER_ROLE_ID}>"
            )


@unittest.skipUnless(REAL_DISCORD, "needs real discord.py")
class VoiceControlTests(unittest.TestCase):
    def _ctx(self, humans_in_room):
        room = SimpleNamespace(members=[SimpleNamespace(bot=False)] * humans_in_room)
        vc = SimpleNamespace(channel=room, is_connected=lambda: True)
        perms = SimpleNamespace(move_members=False, manage_channels=False, administrator=False)
        return SimpleNamespace(
            guild=SimpleNamespace(voice_client=vc),
            channel=SimpleNamespace(permissions_for=lambda _: perms),
            author=SimpleNamespace(id=5, voice=None),
        )

    def test_outsider_cannot_move_bot_from_an_occupied_room(self):
        with patch.object(botmod, "is_owner_user", return_value=False):
            self.assertFalse(botmod._can_move_voice_bot(self._ctx(1)))
            self.assertTrue(botmod._can_move_voice_bot(self._ctx(0)))


@unittest.skipUnless(REAL_DISCORD, "needs real discord.py")
class ShutdownTests(unittest.IsolatedAsyncioTestCase):
    async def test_profiles_are_flushed_before_scribe_and_only_once_per_step(self):
        order = []
        instance = botmod.bot
        with patch.object(instance, "_flush_task", None), \
                patch.object(instance, "_flush_dirty_profiles", AsyncMock(side_effect=lambda: order.append("p"))), \
                patch.object(instance, "_save_scribe_transcript", AsyncMock(side_effect=lambda g: order.append("s"))), \
                patch.object(botmod, "voice_scribe_sessions", {1: {}}), \
                patch.object(botmod, "is_voice_scribe_active", return_value=True):
            await asyncio.gather(
                instance._flush_state_before_shutdown("a"), instance._flush_state_before_shutdown("b")
            )
        self.assertEqual(order, ["p", "s", "p"])


@unittest.skipUnless(REAL_DISCORD, "needs real discord.py")
class MemoryUiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.facts = [f"fact {i:02d}, with; separators " + "z" * 100 for i in range(15)]
        self.profile = {
            "display_name": "A",
            "pinned_facts": self.facts,
            "favorite_topics": ["Anime, Manga"],
            "custom_notes": [],
            "recent_topics": [],
        }
        patcher = patch.dict(user_memory.user_profiles, {"7": self.profile})
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_modal_prefills_everything_and_leaves_untouched_fields(self):
        modal = ui.MemoryEditModal("7")
        self.assertEqual(modal.pinned_facts_input.default.split("\n"), self.facts)
        for field in (
            modal.display_name_input, modal.pinned_facts_input, modal.favorite_topics_input,
            modal.custom_notes_input, modal.recent_topics_input,
        ):
            field._value = field.default or ""
        update = AsyncMock()
        interaction = MagicMock()
        interaction.response.defer = AsyncMock()
        with patch.object(ui, "update_user_memory_fields", update), \
                patch.object(ui, "_send_interaction_with_auto_view", AsyncMock()):
            await modal.on_submit(interaction)
        kwargs = update.await_args.kwargs
        self.assertIsNone(kwargs["pinned_facts"])
        self.assertIsNone(kwargs["favorite_topics"])

    async def test_button_on_public_answer_never_edits_it(self):
        interaction = MagicMock()
        interaction.response.defer = AsyncMock()
        interaction.message.flags.ephemeral = False
        interaction.edit_original_response = AsyncMock()
        send = AsyncMock()
        view = ui.MemoryActionView(1, "7")
        with patch.object(ui, "update_user_memory_fields", AsyncMock()), \
                patch.object(ui, "_send_interaction_with_auto_view", send):
            await view.btn_clear_recent.callback(interaction)
        interaction.edit_original_response.assert_not_awaited()
        self.assertTrue(send.await_args.kwargs["ephemeral"])

    def test_ot_detail_with_brackets_is_kept(self):
        reply = (
            "ok\n-# [OT_RECORD: uid=1 | date=01/01/2569 | slot=18.00-21.00 | "
            "hours=3.00 | detail=fix [API] timeout]"
        )
        self.assertEqual(ui.parse_ot_record_metadata(reply)[2], "fix [API] timeout")

    def test_user_mention_is_not_turned_into_an_x_link(self):
        text = "X account <@123456789012345678>"
        self.assertEqual(ui._linkify_x_handles_for_discord(text), text)


@unittest.skipUnless(REAL_DISCORD, "needs real discord.py")
class ReplySafetyTests(unittest.TestCase):
    FOOTER = "-# [OT_RECORD: uid=9 | date=01/01/2569 | slot=18.00-21.00 | hours=3.00 | detail=x]"

    def test_model_text_cannot_form_an_ot_record(self):
        self.assertNotIn("[OT_RECORD", ui.defuse_ot_markers(self.FOOTER))

    def test_real_ot_turn_keeps_only_the_speakers_record(self):
        ctx = SimpleNamespace(ot_reply_meta=("d", "s", "x"), speaker_user=SimpleNamespace(id=9))
        other = self.FOOTER.replace("uid=9", "uid=8")
        self.assertEqual(ui.defuse_ot_markers(self.FOOTER, ctx), self.FOOTER)
        self.assertNotIn("[OT_RECORD", ui.defuse_ot_markers(other, ctx))

    def test_no_follow_up_buttons_when_the_subject_was_not_found(self):
        answer = "เท่าที่พบข้อมูล " + "มันไม่ใช่เกมที่มีคลาสให้เลือกเล่นค่ะ " * 3
        self.assertFalse(ui.should_attach_interactive_view("เกมนี้มีคลาสอะไรบ้าง", answer, did_search=True))


@unittest.skipUnless(REAL_DISCORD, "needs real discord.py")
class DmAccessTests(unittest.IsolatedAsyncioTestCase):
    async def test_dm_is_limited_to_members_of_allowed_guilds(self):
        async def fetch_member(uid):
            if uid != 1:
                raise discord.NotFound(MagicMock(status=404, reason="x"), "no")

        guild = SimpleNamespace(get_member=lambda uid: None, fetch_member=fetch_member)
        client = SimpleNamespace(get_guild=lambda gid: guild)
        with patch.object(ui, "ALLOWED_GUILD_IDS", {9}), patch.object(ui, "is_owner_user", return_value=False), \
                patch.dict(ui._dm_access_cache, clear=True):
            self.assertTrue(await ui.is_dm_user_allowed(client, SimpleNamespace(id=1)))
            self.assertFalse(await ui.is_dm_user_allowed(client, SimpleNamespace(id=2)))


@unittest.skipUnless(REAL_DISCORD, "needs real discord.py")
class DeliveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_fallback_send_rewinds_the_file(self):
        sizes = []

        async def send(**kwargs):
            sizes.append(len(kwargs["file"].fp.read()))
            if len(sizes) == 1:
                raise RuntimeError("reply target deleted")

        await image_engine._send_or_reply(
            SimpleNamespace(send=send),
            SimpleNamespace(reply=send),
            file=discord.File(io.BytesIO(b"x" * 10), filename="a.png"),
        )
        self.assertEqual(sizes, [10, 10])

    async def test_more_than_ten_code_blocks_are_not_dropped(self):
        text = "".join(f"```python\nprint({i})\n" + "#" * 700 + "\n```\n" for i in range(12))
        send = AsyncMock()
        await image_engine.send_chunked_response(SimpleNamespace(send=send), text)
        attached = send.await_args.kwargs["file"]
        self.assertEqual(attached.filename, "output.md")
        self.assertEqual(attached.fp.read(), text)

    def test_long_image_prompt_caption_fits_discord(self):
        caption = image_engine.build_yukino_image_caption("a" * 1600, "[m] " + "a" * 1600)
        self.assertLessEqual(len(caption), 2000)


@unittest.skipUnless(REAL_DISCORD, "needs real discord.py")
class TableAndLimitTests(unittest.TestCase):
    def test_table_inside_unclosed_fence_is_left_alone(self):
        text = "```\n| a | b |\n|---|---|\n| 1 | 2 |"
        self.assertEqual(discord_tables.format_markdown_tables_for_discord(text), text)

    def test_rate_limit_is_per_user(self):
        with patch.object(config, "USER_RATE_LIMIT_PER_MIN", 2), patch.dict(config._user_request_times, clear=True):
            self.assertEqual([config.allow_user_request(1) for _ in range(3)], [True, True, False])
            self.assertTrue(config.allow_user_request(2))


if __name__ == "__main__":
    unittest.main()
