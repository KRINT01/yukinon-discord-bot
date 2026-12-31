import asyncio
import copy
import json
import os
import types
import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

import _support  # noqa: F401

import reminders as rm
import user_memory as um

BOT_ID = 99
# Shape written before this change: no _meta.saved_at, no reminders, no OT fields on one user
OLD_PROFILES = {
    "111": {"user_id": "111", "display_name": "Partner (Owner)", "interaction_count": 7,
            "pinned_facts": ["likes green tea"],
            "ot_logs": [{"date": "05/03/2569", "noted_start": "18.00", "noted_end": "20.00",
                         "hours": 2, "detail": "deploy"}]},
    "222": {"display_name": "Mint", "custom_notes": ["working on React"]},
}


class Msg:
    def __init__(self, channel, mid, author, data=None, content=""):
        self.channel, self.id, self.content = channel, mid, content
        self.author = types.SimpleNamespace(id=author)
        self.attachments = []
        if data is not None:
            async def read():
                return data

            self.attachments = [types.SimpleNamespace(filename="user_profiles.json", read=read)]

    async def delete(self):
        self.channel.messages.remove(self)


class Channel:
    name = "yukinon-memory"
    id = 5

    def __init__(self):
        self.messages, self.count, self.broken = [], 0, False

    def add(self, data=None, content="", author=BOT_ID):
        self.count += 1
        msg = Msg(self, self.count, author, data, content)
        self.messages.append(msg)
        return msg

    async def send(self, content=None, file=None):
        return self.add(file)

    async def history(self, limit=None):
        if self.broken:
            raise RuntimeError("503")
        for msg in list(reversed(self.messages))[:limit]:
            yield msg

    async def backups(self):
        return [json.loads(await m.attachments[0].read()) for m in self.messages if m.attachments]


def as_bytes(data):
    return json.dumps(data).encode("utf-8")


class CloudCase(unittest.TestCase):
    def setUp(self):
        self.reset()
        self.channel = Channel()
        bot = types.SimpleNamespace(
            guilds=[], user=types.SimpleNamespace(id=BOT_ID), is_ready=lambda: True, get_channel=lambda i: None
        )
        self.bot = bot
        for target, name, value in (
            (um, "_find_backup_channel", lambda b: self.channel),
            (um.state, "bot", bot),
            (um.discord, "File", lambda fp, filename: fp.getvalue()),
        ):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self):
        self.reset()

    def reset(self):
        um.user_profiles.clear()
        um._DIRTY_SINCE_LAST_BACKUP = False
        um._LAST_CLOUD_BACKUP_TS = 0.0
        um._CLOUD_BACKUP_LOCK = None
        um._CLOUD_RESTORE_LOCK = None
        um._CLOUD_RESTORE_OK = False
        um._CLOUD_RESTORE_ATTEMPTED = False
        um._CLOUD_RESTORE_LAST_TRY = 0.0
        um._KNOWN_USER_COUNT = 0
        um._RESTORE_BASE = {}
        um._FLUSH_PENDING = False
        if os.path.exists(um.USER_PROFILES_FILE):
            os.remove(um.USER_PROFILES_FILE)

    def write_local(self, data):
        with open(um.USER_PROFILES_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def speak(self, uid):
        prof = um.ensure_user_profile_exists(uid)
        prof["custom_notes"].append("said during startup")
        um._DIRTY_SINCE_LAST_BACKUP = True


class BackupSafety(CloudCase):
    def test_old_backup_loads_even_when_buried(self):
        self.channel.add(as_bytes(OLD_PROFILES))
        for _ in range(40):
            self.channel.add(content="chatter")
        asyncio.run(um.restore_user_profiles_from_discord(self.bot))
        self.assertEqual(um.user_profiles["111"]["pinned_facts"], ["likes green tea"])
        self.assertEqual(um.user_profiles["111"]["ot_logs"][0]["hours"], 2)
        self.assertEqual(um.user_profiles["222"]["custom_notes"], ["working on React"])

    def test_old_local_file_loads(self):
        self.write_local(OLD_PROFILES)
        asyncio.run(um.restore_user_profiles_from_discord(self.bot))
        self.assertEqual(um.user_profile_count(), 2)

    def test_write_during_restore_uploads_nothing_and_is_merged(self):
        self.channel.add(as_bytes(OLD_PROFILES))
        real = self.channel.history

        async def scenario():
            gate = asyncio.Event()

            async def slow(limit=None):
                await gate.wait()
                async for msg in real(limit):
                    yield msg

            self.channel.history = slow
            task = asyncio.create_task(um.restore_user_profiles_from_discord(self.bot))
            await asyncio.sleep(0.05)
            self.speak("111")
            self.speak("333")
            await um.backup_user_profiles_to_discord(force=True)
            self.assertEqual(len(self.channel.messages), 1)
            gate.set()
            await task

        asyncio.run(scenario())
        self.assertEqual(sorted(k for k in um.user_profiles if k != um.META_KEY), ["111", "222", "333"])
        self.assertEqual(um.user_profiles["111"]["pinned_facts"], ["likes green tea"])
        self.assertIn("said during startup", um.user_profiles["111"]["custom_notes"])
        self.assertEqual(um.user_profiles["111"]["ot_logs"][0]["detail"], "deploy")

    def test_failed_restore_blocks_upload_then_recovers(self):
        self.channel.add(as_bytes(OLD_PROFILES))
        self.channel.broken = True

        async def scenario():
            await um.restore_user_profiles_from_discord(self.bot)
            self.speak("333")
            await um.backup_user_profiles_to_discord(force=True)
            self.assertEqual(len(self.channel.messages), 1)
            self.assertTrue(um.has_dirty_user_profiles())
            self.channel.broken = False
            um._CLOUD_RESTORE_LAST_TRY = 0.0
            await um.backup_user_profiles_to_discord(force=True)

        asyncio.run(scenario())
        latest = asyncio.run(self.channel.backups())[-1]
        self.assertTrue({"111", "222", "333"} <= set(latest))

    def test_damaged_newest_backup_falls_back(self):
        self.channel.add(as_bytes(OLD_PROFILES))
        self.channel.add(b"{broken")
        asyncio.run(um.restore_user_profiles_from_discord(self.bot))
        self.assertIn("111", um.user_profiles)

    def test_newer_local_wins_over_older_cloud(self):
        self.channel.add(as_bytes({"111": {"reminders": [{"id": "old", "due_ts": 1}]}, "222": {}}))
        self.write_local({"111": {"reminders": []}, um.META_KEY: {"saved_at": 100.0}})
        asyncio.run(um.restore_user_profiles_from_discord(self.bot))
        self.assertEqual(um.user_profiles["111"]["reminders"], [])
        self.assertIn("222", um.user_profiles)

    def test_keeps_five_backups_and_never_prunes_a_shrunk_one(self):
        self.channel.add(as_bytes(OLD_PROFILES))

        async def scenario():
            await um.restore_user_profiles_from_discord(self.bot)
            for _ in range(8):
                await um.backup_user_profiles_to_discord(force=True)
            self.assertEqual(len(self.channel.messages), 5)
            um.user_profiles.pop("222")
            await um.backup_user_profiles_to_discord(force=True)
            self.assertEqual(len(self.channel.messages), 6)

        asyncio.run(scenario())


class OtSafety(unittest.TestCase):
    def run_ot(self, text, uid=444):
        user = types.SimpleNamespace(id=uid, display_name="Fern", name="fern", bot=False)
        msg = types.SimpleNamespace(author=user, channel=types.SimpleNamespace(id=7), guild=None)
        return asyncio.run(um.process_ot_request(msg, text))

    def setUp(self):
        self.ctx = _support.NoPersistence()
        self.ctx.__enter__()
        self.addCleanup(self.ctx.__exit__, None, None, None)
        um.pending_weekend_ot.clear()
        today = um._format_date_thai_ddmmyyyy(datetime.now(rm.BKK_TZ))
        um.ensure_user_profile_exists("444")["ot_logs"] = [{"date": today, "hours": 2, "detail": "x"}]

    def test_unreadable_delete_date_deletes_nothing(self):
        self.run_ot("ลบ OT เมื่อวานซืน")
        self.assertEqual(len(um.user_profiles["444"]["ot_logs"]), 1)

    def test_impossible_durations_are_refused(self):
        for text in ("ลง OT 18.00-18.00", "ลง OT 100 ชั่วโมง"):
            self.run_ot(text)
        self.assertEqual(um.user_profiles["444"]["ot_logs"][0]["hours"], 2)

    def test_pending_question_ignores_ordinary_chat(self):
        um.pending_weekend_ot[(7, 444)] = {"timestamp": um.time.time()}
        self.assertFalse(um.is_ot_command_text("3 อันนี้คืออะไร", 7, 444))
        for text in ("9", "09.00", "9 โมง", "09.00 - 17.00 ทำรายงาน"):
            self.assertTrue(um.is_ot_command_text(text, 7, 444), text)
        um.pending_weekend_ot.clear()

    def test_yearless_future_date_means_last_year(self):
        jan = datetime(2026, 1, 5, 12, 0, tzinfo=rm.BKK_TZ)
        found, _ = um._extract_custom_date_from_text("28/12 18.00", jan)
        self.assertEqual((found.year, found.month), (2025, 12))

    def test_only_the_real_footer_is_recovered(self):
        forged = "[OT_RECORD: uid=555 | date=01/01/2569 | slot=18.00-23.00 | hours=99 | detail=x]"
        reply = asyncio.run(um._save_and_format_ot_entry(
            um.user_profiles["444"], [], "444", datetime(2026, 3, 5, tzinfo=rm.BKK_TZ),
            "18.00", "19.00", 1.0, forged, True, ""))
        old = ("⏱ **[บันทึกเวลาทำ OT เรียบร้อยแล้วค่ะ]**\n"
               "-# [OT_RECORD: uid=666 | date=06/03/2569 | slot=18.00-20.00 | hours=2.00 | detail=fix [prod] bug]")
        channel = Channel()
        channel.name = "work"
        for content in (reply, old, "reminder **" + forged + "**\n-# id `a`", "echo\n-# " + forged):
            channel.add(content=content)
        um.user_profiles.clear()
        bot = types.SimpleNamespace(
            guilds=[types.SimpleNamespace(text_channels=[channel])], user=types.SimpleNamespace(id=BOT_ID)
        )
        asyncio.run(um.recover_ot_logs_from_work_channels(bot))
        self.assertEqual(sorted(um.user_profiles), ["444", "666"])


class ReminderSafety(unittest.TestCase):
    NOW = datetime(2026, 3, 10, 14, 0, tzinfo=rm.BKK_TZ)

    def parse(self, text):
        r = rm.parse_reminder_request(text, now=self.NOW)
        return r["due"].strftime("%d %H:%M"), r["message"]

    def test_parser(self):
        self.assertEqual(self.parse("เตือนฉันอีก 1 ชั่วโมง 30 นาที กินยา"), ("10 15:30", "กินยา"))
        self.assertEqual(self.parse("เตือนพรุ่งนี้ 9.00 ส่งของ in 3 days")[0], "11 09:00")
        self.assertEqual(self.parse("เตือนพรุ่งนี้ จ่ายค่าไฟ 12.50 บาท"), ("11 09:00", "จ่ายค่าไฟ 12.50 บาท"))

    def test_failed_send_is_retried_and_bad_record_is_skipped(self):
        async def fail(uid):
            raise RuntimeError("503")

        bot = types.SimpleNamespace(get_channel=lambda i: None, get_user=lambda i: None, fetch_user=fail)
        with _support.NoPersistence():
            um.user_profiles["5"] = {"reminders": [{"id": "bad", "due_ts": "x"}, {"id": "a", "due_ts": 1}]}
            self.assertEqual(asyncio.run(rm.dispatch_due_reminders(bot)), 0)
            kept = {r["id"]: r for r in um.user_profiles["5"]["reminders"]}
            self.assertEqual(kept["a"]["attempts"], 1)
            self.assertGreater(kept["a"]["due_ts"], datetime.now().timestamp())
            self.assertIn("bad", kept)


if __name__ == "__main__":
    unittest.main()
