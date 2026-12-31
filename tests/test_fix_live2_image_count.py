"""Live-test regression: a picture count reached the image prompt ('Cat gives 3 pictures')."""
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import _support  # noqa: F401

import image_engine as ie


class ImageCountPrompt(unittest.TestCase):
    def test_count_of_pictures_leaves_the_prompt(self):
        for raw, want in (
            ("วาดรูปแมวให้ 3 รูปหน่อย", "แมว"), ("วาดรูปแมว ขอ สามรูป", "แมว"),
            ("วาดรูปหมาให้ 3 รูปหน่อย", "หมา"),
            ("วาดรูป 3 รูป ของแมว", "แมว"), ("draw a picture of a cat, 3 pictures", "a cat"),
        ):
            self.assertEqual(ie._clean_conversational_image_prefix(raw), want, raw)

    def test_counts_of_the_subject_stay(self):
        for raw, want in (
            ("วาดรูปแมว 3 ตัว", "แมว 3 ตัว"), ("วาดรูปผนังที่มีกรอบ 3 รูปแขวนอยู่", "ผนังที่มีกรอบ 3 รูปแขวนอยู่"),
            ("วาดรูปแมว 3 ตัวให้ 2 รูปหน่อย", "แมว 3 ตัว"),
        ):
            self.assertEqual(ie._clean_conversational_image_prefix(raw), want, raw)

    def test_unsure_requests_are_left_as_they_were(self):
        for subject in ("หมา 1 รูป", "หมาสองรูป", "รอยสัก 2 รูป", "แกลเลอรีที่มี 5 ภาพที่แขวนอยู่",
                        "ผนังที่มีกรอบ 3 รูป", "สามเหลี่ยม 2 รูป", "a wall with three pictures"):
            self.assertEqual(ie._split_image_request("วาดรูป" + subject), (subject, False), subject)


class ImageCountNotice(unittest.IsolatedAsyncioTestCase):
    async def _caption(self, prompt) -> str:
        send = AsyncMock()
        with patch.object(ie, "generate_image_cloudflare_flux", AsyncMock(return_value=(b"x", "tag", "subj"))), \
                patch.object(ie, "build_yukino_image_caption", return_value="caption"), \
                patch.object(ie, "_send_or_reply", send), \
                patch.object(ie.discord, "File", MagicMock()):
            await ie.send_generated_image_to_channel(MagicMock(), prompt)
        return send.await_args.kwargs["content"]

    async def test_several_pictures_asked(self):
        self.assertIn("ทีละรูป", await self._caption("วาดรูปแมวให้ 3 รูปหน่อย"))

    async def test_one_picture_asked(self):
        for prompt in ("วาดรูปแมว", "วาดรูปแมว 3 ตัว", "วาดรูปแมว 1 รูป"):
            self.assertEqual(await self._caption(prompt), "caption", prompt)


if __name__ == "__main__":
    unittest.main()
