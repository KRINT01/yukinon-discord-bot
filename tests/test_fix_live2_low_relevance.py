"""Live-test regression: buttons under 'nothing found' replies, whatever the wording."""
import asyncio
import unittest
from unittest.mock import AsyncMock, patch

import _support  # noqa: F401

import chat_pipeline as cp
import decision_orchestrator as do
import llm
import search_engine as se
import ui_interactions as ui

# Word for word from the live runs (batch3, batch4, batch7)
MISSES = (
    "ดูเหมือนว่าผลการค้นหาจะไม่ปรากฏข้อมูลเกี่ยวกับคลาสในเกม Qelvarion ที่นายถามมาเลยค่ะ\n\n"
    "หากไม่ใช่ชื่อเกมที่เพิ่งเปิดตัวหรือค่อนข้างเฉพาะกลุ่มจนหาข้อมูลในฐานข้อมูลทั่วไปได้ยาก ถ้ามีรายละเอียดเพิ่มเติมเกี่ยวกับตัวเกมล่ะก็ บอกให้ฉันฟังหน่อยสิคะ เผื่อจะช่วยค้นหาให้ได้มากกว่านี้",
    "ดูเหมือนว่าข้อมูลเกี่ยวกับคลาสในเกม Qelvarion จะยังไม่มีบันทึกไว้ในแหล่งข้อมูลที่ฉันเข้าถึงได้ในตอนนี้เลยค่ะ\n\n"
    "ถ้าเป็นเกมหรือหัวข้ออื่นที่มีข้อมูลชัดเจน บอกฉันได้เสมอนะคะ แล้วฉันจะช่วยตรวจสอบให้อย่างละเอียดเลยล่ะ",
    "จากข้อมูลที่มีอยู่ ดูเหมือนว่าจะยังไม่มีข้อมูลเกี่ยวกับคลาสของเกมที่ชื่อ Qelvarion บันทึกเอาไว้ในแหล่งข้อมูลเลยนะคะ บางทีมันอาจจะเป็นเกมอินดี้ที่เพิ่งเปิดตัว หรือฉันอาจจะต้องรบกวนให้นายช่วยบอกรายละเอียดเพิ่มเติมเกี่ยวกับเกมนี้สักหน่อยแล้วล่ะค่ะ",
    "ขอโทษด้วยนะคะ ดูเหมือนว่าข้อมูลเกี่ยวกับคลาสในเกม Qelvarion จะยังไม่มีบันทึกไว้ในระบบของฉันเลยล่ะค่ะ ไว้ถ้ามีรายละเอียดเพิ่มเติมเมื่อไหร่ ค่อยมาลองดูกันใหม่อีกทีนะคะ",
    "ผลการค้นหาข้อมูลเกี่ยวกับเกม Mornquist Requiem ไม่ได้ระบุรายชื่อบอสเอาไว้โดยละเอียดหรอกนะคะ มีพูดถึงแค่พวกมอนสเตอร์ฝันร้าย (Nightmare) กับระบบการสิงของสัตว์ป่า รวมถึงบรรยากาศและการต่อสู้เท่านั้นเอง\n\n"
    "ถ้าเป็นเรื่องเกี่ยวกับบอสในเกมนี้ ดูเหมือนตอนนี้จะยังไม่มีข้อมูลที่ชัดเจนพอจะบอกได้สินะคะ ไว้ถ้ามีรายละเอียดเพิ่มเติมเมื่อไหร่ ค่อยมาดูกันอีกทีก็แล้วกันค่ะ",
)
ELDEN = "Elden Ring มีคลาสเริ่มต้นสิบคลาสค่ะ เช่น Vagabond, Warrior, Hero และ Astrologer แต่ละคลาสมีค่าสถานะกับอุปกรณ์ต่างกันนะคะ"
QUESTION = "เกมชื่อ Qelvarion มีคลาสอะไรบ้าง"
HITS = [
    {"title": f"Page {i}", "href": f"https://a.example/{i}", "body": "Some other game.", "skip_scrape": True}
    for i in range(3)
]


async def _none(*args, **kwargs):
    return []


def _run(reply, scores, cached=False):
    """Real search and chat pipeline; only the network, the scorer and the chat model are faked."""
    async def _wiki(q, **kwargs):
        return [dict(h) for h in HITS]

    scored = {f"rel_{i}": {"score": s} for i, s in enumerate(scores, 1)}
    model = AsyncMock(return_value=reply)
    plan = {"needs_web_search": True, "search_confidence": 0.99}
    if not cached:
        se._SEARCH_CACHE.clear()
    with patch.object(se, "_search_wikipedia_full_extract_async", _wiki), \
            patch.object(se, "_search_google_news_rss_async", _none), \
            patch.object(se, "_search_steam_games_async", _none), \
            patch.object(se, "_search_tavily_async", _none), \
            patch.object(se, "_search_google_ai_studio_grounded_async", _none), \
            patch.object(se, "_search_ddgs_sync", return_value=[]), \
            patch.object(llm, "_has_any_decision_backend", return_value=True), \
            patch.object(do, "_has_any_decision_backend", return_value=True), \
            patch.object(do, "call_gemini_decision_orchestrator", AsyncMock(return_value=scored)), \
            patch.object(cp, "_call_cf_gemma_hedged_with_groq", model), \
            patch.object(cp, "call_gemini_chat_messages", model), \
            patch.object(cp, "call_gemini_hydrogen_chat", model):
        text, did_search = asyncio.run(cp.query_ai_chat(QUESTION, "system", decision_plan=plan))
    sent = "\n".join(str(m) for c in model.await_args_list for m in c.args[0])
    buttons = ui.should_attach_interactive_view(QUESTION, text, did_search=did_search, decision_plan=plan)
    return buttons, sent


class LowRelevanceButtons(unittest.TestCase):
    def test_every_live_miss_loses_buttons_when_all_results_scored_off_topic(self):
        for reply in MISSES:
            buttons, sent = _run(reply, (0.46, 0.3, 0.1))
            self.assertFalse(buttons, reply[:40])
            self.assertIn("Some other game.", sent)

    def test_cached_search_keeps_the_signal(self):
        _run(MISSES[3], (0.46, 0.3, 0.1))
        self.assertFalse(_run(MISSES[3], (), cached=True)[0])

    def test_one_useful_result_keeps_buttons(self):
        for scores in ((2.8, 2.5, 2.0), (1.0, 0.3, 0.1), (2.0, 0.1, 0.1)):
            self.assertTrue(_run(ELDEN, scores)[0], scores)


if __name__ == "__main__":
    unittest.main()
