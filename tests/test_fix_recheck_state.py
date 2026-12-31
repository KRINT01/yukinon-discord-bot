import asyncio
import types
import unittest
from unittest.mock import patch

import _support

import bot as botmod
import protect_watcher as pw
import reminders as rm
import ui_interactions as ui
import unifi_protect as up
import user_memory as um

UID = "111"


class ShutdownReminderRace(unittest.TestCase):
    """Real dispatch loop, shutdown flush and close(); only Discord and disk are faked."""

    def run_shutdown(self, stall_in: str) -> list:
        cloud: list = []

        async def scenario():
            started = asyncio.Event()
            saves = []

            async def save_local():
                saves.append(1)
                if stall_in == "persist" and len(saves) == 1:
                    started.set()
                    await asyncio.sleep(30)
                await asyncio.sleep(0.01)

            async def backup(force=False):
                um._DIRTY_SINCE_LAST_BACKUP = False
                await asyncio.sleep(0.01)
                cloud[:] = [r["id"] for r in um.user_profiles[UID]["reminders"]]

            async def deliver(*_a):
                started.set()
                await asyncio.sleep(30)

            async def noop(*_a, **_k):
                return None

            yb = botmod.YukinonBot(command_prefix="!", intents=botmod.intents)
            fake = types.SimpleNamespace(is_ready=lambda: True)
            with patch.object(um, "save_user_profiles_local_async", save_local), \
                    patch.object(um, "backup_user_profiles_to_discord", backup), \
                    patch.object(botmod, "backup_user_profiles_to_discord", backup), \
                    patch.object(um, "_DIRTY_SINCE_LAST_BACKUP", False), \
                    patch.object(botmod, "bot", fake), \
                    patch.object(botmod.state, "profiles_restored", True), \
                    patch.object(rm, "_deliver_reminder", deliver), \
                    patch.object(yb, "is_ready", lambda: True), \
                    patch.object(botmod, "close_http_session", noop), \
                    patch.object(botmod.commands.Bot, "close", noop):
                botmod.reminder_dispatch_task.start()
                await asyncio.wait_for(started.wait(), 5)
                await asyncio.wait_for(yb.close(), 10)

        um.user_profiles.clear()
        um.user_profiles[UID] = {"reminders": [{"id": "ab12", "due_ts": 1.0, "text": "x"}]}
        try:
            asyncio.run(scenario())
            self.assertEqual([r["id"] for r in um.user_profiles[UID]["reminders"]], ["ab12"])
        finally:
            um.user_profiles.clear()
        return cloud

    def test_shutdown_during_first_save_keeps_reminder(self):
        self.assertEqual(self.run_shutdown("persist"), ["ab12"])

    def test_shutdown_during_send_keeps_reminder(self):
        self.assertEqual(self.run_shutdown("send"), ["ab12"])


class OTEditBadDate(unittest.TestCase):
    def test_unreadable_date_saves_and_deletes_nothing(self):
        for bad in ("31/02/2569", "tomorrow", "17/11"):
            sent, calls = [], []

            async def process(*a):
                calls.append(a)
                return ""

            async def defer(**_k):
                return None

            async def error(_i, msg):
                sent.append(msg)

            inter = types.SimpleNamespace(response=types.SimpleNamespace(defer=defer))
            modal = types.SimpleNamespace(
                date_input=types.SimpleNamespace(value=bad), original_date="10/12/2569"
            )
            with patch.object(ui, "process_ot_request", process), \
                    patch.object(ui, "_safe_send_ephemeral_error", error):
                asyncio.run(ui.OTEditModal.on_submit(modal, inter))
            self.assertEqual((len(sent), calls), (1, []), bad)

    def test_delete_marks_dirty(self):
        prof = {"ot_logs": [{"date": "10/12/2569"}]}
        with patch.object(um, "_DIRTY_SINCE_LAST_BACKUP", False):
            self.assertTrue(ui._delete_ot_entries(prof, "10/12/2569"))
            self.assertTrue(um._DIRTY_SINCE_LAST_BACKUP)


class IdentityMerge(unittest.TestCase):
    def test_fresh_profile_keeps_saved_name_and_owner(self):
        saved = {"display_name": "Partner (Owner)", "username": "kay", "is_owner": True}
        live = {"display_name": "User_0111", "username": "", "is_owner": False}
        self.assertEqual(um._merge_live_profile(saved, None, live), saved)


class ProtectFixes(unittest.TestCase):
    def test_recovery_notice_is_sent_once(self):
        sent = []

        async def send(_c, text):
            sent.append(text)
            return True

        async def run():
            for active in (True, False, False):
                await pw._notice_once(None, "k_recheck", active, "down", recovery="up")

        with patch.object(pw, "_send_notice", send):
            asyncio.run(run())
        self.assertEqual(sent, ["down", "up"])

    def test_own_thread_membership_is_not_a_viewer(self):
        guild = types.SimpleNamespace(me=types.SimpleNamespace(id=9), default_role=None)
        thread = types.SimpleNamespace(members=[types.SimpleNamespace(id=9), types.SimpleNamespace(id=1)])
        self.assertFalse(up.is_channel_exposed(thread, guild, types.SimpleNamespace(id=1)))


class BotErrorText(unittest.TestCase):
    def test_bot_uses_brief_http_errors(self):
        self.assertTrue(hasattr(botmod, "format_discord_http_error_brief"))


if __name__ == "__main__":
    unittest.main()
