"""Regression tests for the voice, TTS and Thai text review fixes."""
import asyncio
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import _support  # noqa: F401  (must be first: sys.path and optional stubs)

import thai_text_utils
import tts_engine
import voice_engine


def _channel(cid):
    ch = AsyncMock()
    ch.id = cid
    return ch


def _guild(gid=4242):
    guild = MagicMock()
    guild.id = gid
    guild.voice_client = None
    return guild


def _sent_text(channel):
    return " ".join(str(c.args[0] if c.args else c.kwargs.get("content", "")) for c in channel.send.await_args_list)


class ScribeTests(unittest.TestCase):
    def setUp(self):
        voice_engine.voice_scribe_sessions.clear()

    def tearDown(self):
        voice_engine.voice_scribe_sessions.clear()

    def _start(self, guild, channel):
        async def run():
            await voice_engine.start_voice_scribe_session(guild, channel, speak_ack=False)
            voice_engine._append_scribe_entry(guild.id, MagicMock(id=5, display_name="A"), "A", "ประชุมเรื่องงบ")
        asyncio.run(run())
        channel.send.reset_mock()

    def test_speech_while_stopping_is_recorded_not_answered(self):
        guild, channel = _guild(), _channel(1)
        self._start(guild, channel)
        sess = voice_engine.voice_scribe_sessions[guild.id]
        sess["stopping"] = True
        with patch.object(voice_engine, "query_ai_chat", AsyncMock()) as llm:
            asyncio.run(voice_engine.handle_spoken_voice_command(
                guild, channel, MagicMock(id=6, display_name="B"), "B", "ประโยคสุดท้าย", scribe_session=sess))
        self.assertEqual(sess["entries"][-1]["text"], "ประโยคสุดท้าย")
        llm.assert_not_awaited()

    def test_late_speech_from_closed_session_is_dropped(self):
        guild, channel = _guild(), _channel(1)
        with patch.object(voice_engine, "query_ai_chat", AsyncMock()) as llm:
            asyncio.run(voice_engine.handle_spoken_voice_command(
                guild, channel, MagicMock(id=6), "B", "ยูกิโนะ จดต่อ", scribe_session={"old": True}))
        llm.assert_not_awaited()
        channel.send.assert_not_awaited()

    def test_transcript_survives_summary_failure_and_goes_to_session_channel(self):
        guild, home, other = _guild(), _channel(1), _channel(2)
        self._start(guild, home)
        with patch.object(voice_engine, "query_ai_chat", AsyncMock(side_effect=RuntimeError("down"))):
            done = asyncio.run(voice_engine.stop_voice_scribe_session(
                guild, fallback_text_channel=other, speak_ack=False))
        self.assertTrue(done)
        self.assertIn("ประชุมเรื่องงบ", _sent_text(home))
        self.assertNotIn("ประชุมเรื่องงบ", _sent_text(other))

    def test_stop_does_not_wipe_a_session_started_during_summary(self):
        guild, channel = _guild(), _channel(1)
        self._start(guild, channel)

        async def slow_summary(*args, **kwargs):
            await voice_engine.start_voice_scribe_session(guild, channel, speak_ack=False)
            raise RuntimeError("down")

        with patch.object(voice_engine, "query_ai_chat", slow_summary):
            asyncio.run(voice_engine.stop_voice_scribe_session(guild, speak_ack=False))
        self.assertTrue(voice_engine.is_voice_scribe_active(guild.id))

    def test_meeting_talk_does_not_stop_scribe(self):
        stop = voice_engine._is_voice_scribe_stop_command_deterministic
        for talk in ("เดี๋ยวส่งสรุปประชุมให้หัวหน้าพรุ่งนี้", "ยูกิโนะ สรุปข่าววันนี้ให้หน่อย"):
            self.assertFalse(stop(talk), talk)
        for command in ("สรุปการประชุม", "ยูกิโนะ สรุปให้หน่อย", "ยูกิโนะ หยุดจด", "stop scribe"):
            self.assertTrue(stop(command), command)


class MemoryPrivacyTests(unittest.TestCase):
    def test_voice_memory_card_goes_by_dm_only(self):
        # Plain objects: an AsyncMock has a `.channel` attribute, which the chunked sender would follow
        channel, dm = SimpleNamespace(id=1, send=AsyncMock()), SimpleNamespace(id=2, send=AsyncMock())
        user = MagicMock(id=5)
        user.create_dm = AsyncMock(return_value=dm)
        with patch.object(voice_engine, "speak_in_voice_channel", AsyncMock()) as speak, \
                patch("persona.OWNER_USER_ID", "5"):
            notice = asyncio.run(voice_engine._deliver_memory_reply(
                _guild(), channel, user, "A", "secret memory card"))
        self.assertIn("secret memory card", _sent_text(dm))
        self.assertNotIn("secret memory card", _sent_text(channel))
        self.assertNotIn("secret", notice)
        self.assertNotIn("secret", str(speak.await_args))


class TranscriptFilterTests(unittest.TestCase):
    def test_numbers_are_not_noise(self):
        for text in ("จด 1000 บาท", "5555 ตลกจัง"):
            self.assertFalse(voice_engine._is_noise_transcript(text), text)
        self.assertTrue(voice_engine._is_noise_transcript("อ้าาาาาาา"))

    def test_mic_test_needs_a_short_utterance(self):
        regex = voice_engine.VOICE_TEST_PHRASE_REGEX
        check = lambda t: voice_engine._is_essentially_command(t, regex, max_extra=12)
        self.assertTrue(check("ยูกิโนะ ได้ยินไหมครับ"))
        self.assertFalse(check("ถ้าได้ยินข่าวอะไรมาก็บอกด้วยนะ เดี๋ยวจะไปดูเอง"))


class SinkTests(unittest.TestCase):
    def test_old_sink_cannot_unregister_the_new_one(self):
        old, new = object(), object()
        voice_engine.register_voice_sink(9, new)
        voice_engine.unregister_voice_sink(9, old)
        self.assertIs(voice_engine._ACTIVE_VOICE_SINKS.get(9), new)
        voice_engine._ACTIVE_VOICE_SINKS.pop(9, None)


class SpeechTextTests(unittest.TestCase):
    def test_digits_next_to_thai_are_spoken(self):
        self.assertEqual(tts_engine._preprocess_thai_lightweight("มี5คน"), "มีห้าคน")
        self.assertIn("เปอร์เซ็นต์", tts_engine._preprocess_thai_lightweight("ลด50%"))
        self.assertIn("ล้าน", tts_engine._preprocess_thai_lightweight("1,000,001 บาท"))
        self.assertNotIn("18:00", tts_engine.clean_text_for_speech("เวลา18:00 น."))
        self.assertIn("25.5", tts_engine.clean_text_for_speech("อยู่ที่ 25.5 องศา"))

    def test_maiyamok_repeats_the_last_word_only(self):
        vocab = {w: "x" for w in ("วันนี้", "อากาศ", "ดี", "มาก")}
        self.assertEqual(
            tts_engine._preprocess_thai_lightweight("วันนี้อากาศดีมากๆ", vocab), "วันนี้อากาศดีมาก มาก")

    def test_long_speech_is_neither_cut_silently_nor_lost(self):
        capped = tts_engine.clean_text_for_speech("คำ " * 400)
        self.assertLessEqual(len(capped), tts_engine.SPEECH_MAX_CHARS)
        self.assertTrue(capped.endswith("ในแชทค่ะ"))
        chunks = tts_engine._split_tts_chunks("ก" * 300 + " จบ")
        self.assertEqual(sum(c.count("ก") for c in chunks), 300)
        self.assertTrue(all(len(c) <= 195 for c in chunks))

    def test_requested_japanese_is_kept(self):
        self.assertIn("こんにちは", tts_engine.clean_text_for_speech("ภาษาญี่ปุ่นคือ こんにちは ค่ะ"))


class UnloadTests(unittest.TestCase):
    def test_unload_does_not_wait_for_a_running_synthesis(self):
        with tts_engine._PARADEE_LOCK, patch.object(tts_engine, "_PARADEE_TTS_MODEL", object()), patch.object(
                tts_engine, "release_unused_memory", return_value=(0, 0)):
            started = time.monotonic()
            self.assertTrue(tts_engine.unload_paradee_tts("test"))
        self.assertLess(time.monotonic() - started, 1.0)


class ThaiSplitTests(unittest.TestCase):
    def test_ratio_split_keeps_spaces(self):
        parts = thai_text_utils.split_thai_text_ratio("ฉันชอบ Hello World มากเลยนะ")
        self.assertIsNotNone(parts)
        self.assertIn("Hello World", " ".join(parts))

    def test_oversize_token_is_sliced(self):
        with patch.object(thai_text_utils, "_get_word_tokenize", return_value=None):
            chunks = thai_text_utils.split_thai_text_for_chunks("ก" * 100, max_chars=40)
        self.assertEqual([len(c) for c in chunks], [40, 40, 20])


if __name__ == "__main__":
    unittest.main()
