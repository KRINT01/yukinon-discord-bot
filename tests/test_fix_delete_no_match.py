import asyncio
import types
import unittest
from unittest.mock import AsyncMock, patch

import _support  # noqa: F401

import user_memory as um

USER = types.SimpleNamespace(id=42, name="u", display_name="u")


class DeleteNoMatch(unittest.TestCase):
    def run_delete(self, call):
        prof = {"pinned_facts": ["likes tea"], "custom_notes": ["has a cat"], "favorite_topics": ["games"]}
        with patch.object(um, "ensure_user_profile_exists", return_value=prof), \
                patch.object(um, "update_user_memory_fields", new=AsyncMock()) as save, \
                patch.object(um, "format_user_memory_card", side_effect=lambda uid, header_title="": header_title):
            reply, _ = asyncio.run(call())
        return reply, save

    def command(self, text):
        msg = types.SimpleNamespace(author=USER, guild=None)
        return self.run_delete(lambda: um.process_memory_request(msg, text))

    def test_command_missing_item(self):
        for text in ("ลบข้อมูลถาวร zzz", "ลบข้อมูลถาวร 9", "ลบบันทึก zzz", "ลบหัวข้อที่ชอบ zzz"):
            with self.subTest(text=text):
                reply, save = self.command(text)
                self.assertEqual(reply, um._NO_MATCH_DELETE_HEADER)
                save.assert_not_awaited()

    def test_command_existing_item(self):
        reply, save = self.command("ลบข้อมูลถาวร tea")
        self.assertNotEqual(reply, um._NO_MATCH_DELETE_HEADER)
        save.assert_awaited_once_with("42", pinned_facts=[])

    def test_tool_missing_item(self):
        for action in ("delete_fact", "delete_note"):
            with self.subTest(action=action):
                reply, save = self.run_delete(lambda: um.apply_tool_memory_action(USER, action, "zzz"))
                self.assertEqual(reply, um._NO_MATCH_DELETE_NOTICE)
                save.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
