import asyncio
import json
import os
import types
import unittest

import _support  # noqa: F401

import user_memory as um

USER = types.SimpleNamespace(id=333, display_name="Fern", name="fern")


class RollingLists(unittest.TestCase):
    def test_rolling_lists_keep_newest(self):
        recents = [f"topic {i}" for i in range(1, 7)] + ["topic 7"]
        self.assertEqual(um._dedupe_clean_list(recents, 6, 80, keep_latest=True)[-1], "topic 7")

    def test_permanent_lists_keep_first(self):
        self.assertEqual(um._dedupe_clean_list([f"p{i}" for i in range(20)], 15, 150)[-1], "p14")

    def test_dedupe_keeps_latest_copy(self):
        self.assertEqual(um._dedupe_clean_list(["a", "b", "A"], 6, 80, keep_latest=True), ["b", "A"])

    def test_update_fields_keeps_newest_note(self):
        with _support.NoPersistence():
            notes = [f"note number {i}" for i in range(1, 16)]
            prof = asyncio.run(um.update_user_memory_fields("333", custom_notes=notes))
            self.assertEqual(prof["custom_notes"][-1], "note number 15")
            self.assertEqual(len(prof["custom_notes"]), 14)


class PinnedFacts(unittest.TestCase):
    def test_full_pinned_list_refuses_instead_of_dropping(self):
        with _support.NoPersistence():
            um.ensure_user_profile_exists("333")["pinned_facts"] = [f"fact number {i}" for i in range(15)]
            res, uid = asyncio.run(um.apply_tool_memory_action(USER, "pin_fact", "likes espresso"))
            self.assertIn("Pinned facts are full", res)
            self.assertEqual(uid, "")
            self.assertNotIn("likes espresso", um.user_profiles["333"]["pinned_facts"])

    def test_duplicate_pin_is_not_added_twice(self):
        with _support.NoPersistence():
            asyncio.run(um.apply_tool_memory_action(USER, "pin_fact", "uses a ThinkPad"))
            res, _ = asyncio.run(um.apply_tool_memory_action(USER, "pin_fact", "uses a thinkpad"))
            self.assertIn("already pinned", res)
            self.assertEqual(len(um.user_profiles["333"]["pinned_facts"]), 1)

    def test_code_noise_is_not_pinned(self):
        with _support.NoPersistence():
            res, _ = asyncio.run(um.apply_tool_memory_action(USER, "pin_fact", "TypeError: x is undefined"))
            self.assertIn("Skipped", res)


class OtTombstones(unittest.TestCase):
    def test_deleted_day_is_tombstoned_and_cleared_on_relog(self):
        prof = {"ot_logs": []}
        um.mark_ot_date_deleted(prof, "2026-03-05")
        self.assertEqual(prof["ot_deleted_dates"], ["05/03/2569"])
        um._clear_ot_date_tombstone(prof, "05/03/2569")
        self.assertEqual(prof["ot_deleted_dates"], [])


class SaveOrdering(unittest.TestCase):
    def test_stale_snapshot_never_overwrites_newer(self):
        newer = um._next_save_seq() + 1
        um._write_profiles_json_atomic_sync(json.dumps({"v": "newer"}), newer)
        um._write_profiles_json_atomic_sync(json.dumps({"v": "older"}), newer - 1)
        with open(um.USER_PROFILES_FILE, encoding="utf-8") as f:
            self.assertEqual(json.load(f), {"v": "newer"})
        os.remove(um.USER_PROFILES_FILE)


class LexiconPersistence(unittest.TestCase):
    def test_overrides_round_trip_through_meta(self):
        import intent_lexicon as lx

        with _support.NoPersistence():
            lx.add_term("game_query", "wuthering waves")
            asyncio.run(um.save_intent_lexicon_overrides())
            saved = um.user_profiles[um.META_KEY][um.INTENT_LEXICON_META_FIELD]
            lx.reset_overrides()
            self.assertEqual(lx.export_overrides(), {})
            um.user_profiles[um.META_KEY] = {um.INTENT_LEXICON_META_FIELD: saved}
            um._apply_saved_intent_lexicon()
            self.assertIn("wuthering waves", lx.list_terms("game_query"))
            lx.reset_overrides()


class OtWeekdayMidnight(unittest.TestCase):
    def test_weekday_until_24_logs_7_hours(self):
        from datetime import datetime
        from unittest.mock import patch
        from zoneinfo import ZoneInfo

        class _FixedDateTime(datetime):
            @classmethod
            def now(cls, tz=None):
                base = cls(2026, 3, 10, 21, 0, tzinfo=ZoneInfo("Asia/Bangkok"))  # Tuesday
                return base if tz is None else base.astimezone(tz)

        msg = types.SimpleNamespace(
            author=USER,
            channel=types.SimpleNamespace(id=777),
            guild=None,
            content="จด OT ถึง 24.00 deploy",
        )
        with _support.NoPersistence(), patch.object(um, "datetime", _FixedDateTime):
            reply = asyncio.run(um.process_ot_request(msg, "จด OT ถึง 24.00 deploy"))
            logs = um.user_profiles["333"]["ot_logs"]
            self.assertEqual(len(logs), 1)
            self.assertEqual(logs[0]["hours"], 7.0)
            self.assertEqual(logs[0]["noted_start"], "18.00")
            self.assertEqual(logs[0]["noted_end"], "01.00")
            self.assertIn("7 ชม.", reply)


if __name__ == "__main__":
    unittest.main()
