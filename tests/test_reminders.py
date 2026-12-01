import asyncio
import types
import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

import _support  # noqa: F401

import reminders as rm
import user_memory as um

NOW = datetime(2026, 3, 10, 14, 0, tzinfo=rm.BKK_TZ)  # Tuesday 14:00 Bangkok
USER = types.SimpleNamespace(id=222, display_name="Mint", name="mint")


def parse(text):
    r = rm.parse_reminder_request(text, now=NOW)
    if not r.get("ok"):
        return r.get("error")
    return r["due"].strftime("%Y-%m-%d %H:%M"), r["message"]


class Parser(unittest.TestCase):
    CASES = [
        ("เตือนฉันอีก 30 นาทีให้โทรหาลูกค้า", ("2026-03-10 14:30", "โทรหาลูกค้า")),
        ("ช่วยเตือนพรุ่งนี้ 9.00 ส่งรายงาน", ("2026-03-11 09:00", "ส่งรายงาน")),
        ("ตั้งเตือนบ่ายสามประชุมทีม", ("2026-03-10 15:00", "ประชุมทีม")),
        ("เตือนฉันวันศุกร์ 18.30 ซื้อของ", ("2026-03-13 18:30", "ซื้อของ")),
        ("เตือนฉันศุกร์หน้า 9.00 จ่ายค่าเน็ต", ("2026-03-13 09:00", "จ่ายค่าเน็ต")),
        ("remind me in 2 hours to check the oven", ("2026-03-10 16:00", "check the oven")),
        ("remind me tomorrow at 6pm call mom", ("2026-03-11 18:00", "call mom")),
        ("เตือนฉันด้วย 25/12 ซื้อของขวัญ", ("2026-12-25 09:00", "ซื้อของขวัญ")),
        ("เตือนฉันคืนนี้ 8.00 กินยา", ("2026-03-10 20:00", "กินยา")),
        ("เตือนฉันเย็นนี้ ซื้อกับข้าว", ("2026-03-10 18:00", "ซื้อกับข้าว")),
        ("เตือนฉัน 10.00 ประชุม", ("2026-03-11 10:00", "ประชุม")),
        ("เตือนฉันอีกครึ่งชั่วโมง", ("2026-03-10 14:30", "")),
        ("เตือนฉันอีก 1 ชั่วโมงครึ่ง ออกไปรับลูก", ("2026-03-10 15:30", "ออกไปรับลูก")),
        ("เตือนฉัน 5 พ.ค. 2569 ต่อภาษีรถ", ("2026-05-05 09:00", "ต่อภาษีรถ")),
        ("เตือนฉันสองทุ่มโทรหาแม่", ("2026-03-10 20:00", "โทรหาแม่")),
        ("2026-05-05 09:00", ("2026-05-05 09:00", "")),
        ("เตือนฉันหน่อยนะ", "no_time"),
        ("เตือนฉันวันนี้ 13.00 ประชุม", "past"),
        ("อีก 400 วัน", "too_far"),
    ]

    def test_cases(self):
        for text, want in self.CASES:
            with self.subTest(text=text):
                self.assertEqual(parse(text), want)

    def test_command_detection(self):
        for text in ("เตือนฉันอีก 10 นาที", "ช่วยเตือนพรุ่งนี้", "ตั้งเตือน 18.00", "remind me in 5 min",
                     "ดูรายการเตือน", "ยกเลิกการเตือน a1b2"):
            self.assertTrue(rm.is_reminder_command_text(text), text)
        for text in ("เตือนภัยน้ำท่วม 18.00", "คำเตือนเรื่องยา"):
            self.assertFalse(rm.is_reminder_command_text(text), text)


class StorageAndDelivery(unittest.TestCase):
    def test_lifecycle(self):
        with _support.NoPersistence():
            asyncio.run(self._scenario())

    async def _scenario(self):
        now = datetime.now(rm.BKK_TZ)
        a = await rm.add_reminder(USER, now + timedelta(minutes=5), "first", channel_id=555, guild_id=1)
        await rm.add_reminder(USER, now - timedelta(minutes=10), "overdue", channel_id=555, guild_id=1)
        self.assertEqual([r["text"] for r in um.user_profiles["222"]["reminders"]], ["overdue", "first"])
        self.assertEqual([r["text"] for r in await rm.cancel_reminders("222", a["id"])], ["first"])

        sent = []

        class FakeChannel:
            id = 555
            guild = None

            async def send(self, content, allowed_mentions=None):
                sent.append(content)

        class FakeBot:
            def get_channel(self, cid):
                return FakeChannel() if cid == 555 else None

        with patch.object(rm.discord, "DMChannel", type("DMChannel", (), {})):
            self.assertEqual(await rm.dispatch_due_reminders(FakeBot()), 1)
            self.assertEqual(await rm.dispatch_due_reminders(FakeBot()), 0)
        self.assertEqual(um.user_profiles["222"]["reminders"], [])
        self.assertIn("<@222>", sent[0])
        self.assertIn("**overdue**", sent[0])
        self.assertIn("ช้ากว่ากำหนด", sent[0])

        for i in range(rm.MAX_ACTIVE_REMINDERS_PER_USER):
            await rm.add_reminder(USER, now + timedelta(days=1, minutes=i), f"r{i}", 555, 1)
        self.assertEqual(await rm.add_reminder(USER, now + timedelta(days=2), "x", 555, 1), {"error": "limit"})
        self.assertEqual(len(await rm.cancel_reminders("222", "all")), rm.MAX_ACTIVE_REMINDERS_PER_USER)


if __name__ == "__main__":
    unittest.main()
