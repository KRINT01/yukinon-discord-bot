import re
import json
import time
import random

from config import (
    EXPLICIT_JAPANESE_REQUEST_REGEX,
    GEMINI_API_KEY,
    GEMINI_CODE_FLASH_MODEL,
    GEMINI_SEARCH_MODEL,
    GEMINI_FALLBACK_MODEL,
    GEMINI_PREVIEW_MODEL,
    CF_CODE_MODEL,
    CF_CHAT_FAST_MODEL,
    GROQ_API_KEY,
    GROQ_CODE_MODEL,
    PROMPT_INJECTION_REGEX,
    THAI_CHAR_REGEX,
    AGENTIC_SEARCH_TAG_REGEX,
    RECENCY_INTENT_REGEX,
    USER_CORRECTION_PATTERN,
    GAME_QUERY_REGEX,
    ANIME_MANGA_QUERY_REGEX,
    WEATHER_INTENT_PATTERN,
    IMAGE_GEN_INTENT_PATTERN,
    NATIVE_TOOL_CUE_REGEX,
    URL_REGEX,
    channel_memory,
    api_log,
    debug_log,
    get_cached_channel_attachments,
)
from persona import (
    get_speaker_identity_context,
    get_speaker_volatile_context,
    sanitize_yukino_output,
    detect_mixed_script_corruption,
    detect_unexpected_japanese_reply,
    get_current_thai_datetime_str,
    try_instant_datetime_reply,
)
from search_engine import (
    _strip_context_and_system_blocks,
    detect_weather_intent,
    detect_web_search_intent,
    update_and_get_channel_topic,
    build_contextual_search_query,
    fetch_live_weather_context,
    run_safe_web_search_async,
)
from tools import ToolExecutionContext
from intent_lexicon import get_pattern
from persona_rules import character_name_rule, language_repair_system_prompt, search_result_rule
from llm_providers import (
    _can_use_gemini_hydrogen,
    is_google_ai_studio_congested,
    call_gemini_hydrogen_chat,
    get_groq_search_and_chat_candidates,
    call_gemma_ai_studio_chat,
    call_gemini_chat_messages,
    call_cloudflare_gemma_chat,
    _call_cf_gemma_hedged_with_groq,
    call_cloudflare_gpt_oss,
    call_groq_chat,
)
from decision_orchestrator import (
    _extract_raw_user_turn,
    arbitrate_fact_check_with_decision_1,
)

# Separate cooldowns & in-flight guard for passive background user-fact vs interest-topic extraction (Phase 1 + Phase 5 Decision-1)
_PASSIVE_FACT_COOLDOWN_UNTIL: dict[str, float] = {}
_PASSIVE_TOPIC_COOLDOWN_UNTIL: dict[str, float] = {}
_PASSIVE_FACT_IN_PROGRESS: set[str] = set()

_EXPLICIT_ATTACHMENT_REF_REGEX = re.compile(
    r"(?:ในรูป|ในภาพ|รูปนั้น|ภาพนั้น|รูปเมื่อกี้|ภาพเมื่อกี้|รูปก่อนหน้า|ภาพก่อนหน้า|"
    r"ในไฟล์|ไฟล์นั้น|ไฟล์เมื่อกี้|เอกสารนั้น|เอกสารเมื่อกี้|หน้า\s*\d+|ในโค้ด|โค้ดเมื่อกี้|บรรทัดที่\s*\d+|"
    r"\b(?:the\s+(?:image|photo|picture|file|pdf|doc|document|excel|sheet|code|log|screenshot|post|comic|manga)|"
    r"that\s+(?:image|file|post|pdf|code)|page\s*\d+|attached\s+file)\b)",
    re.IGNORECASE,
)
_EXPLICIT_JP_REQ_REGEX = EXPLICIT_JAPANESE_REQUEST_REGEX  # shared lexicon pattern
# Asks for the REPLY in Japanese, as opposed to merely mentioning the Japanese language
_REPLY_IN_JAPANESE_REGEX = re.compile(
    r"(?:ตอบ|เขียน|พูด|คุย)(?:เป็น|ด้วย)?(?:ภาษา)?ญี่ปุ่น(?!นี้|นั้น)"
    r"|(?:ตอบ|เขียน|พูด|คุย|พิมพ์|บอกรัก)(?!ถึง)[^\n]{0,20}?(?:เป็น|ด้วย)ภาษาญี่ปุ่น"
    r"|แปล[^\n]{0,40}?เป็น(?:ภาษา)?ญี่ปุ่น|แปลญี่ปุ่น|(?:ขอ|เอา)(?:เป็น)?ภาษาญี่ปุ่น|日本語で|"
    r"\b(?:in|into|to)\s+japanese\b|\bjapanese\s+(?:version|translation|reply)\b",
    re.IGNORECASE,
)
# Words around 'แปลญี่ปุ่น' that are part of the request, not the text to translate
_TRANSLATE_REQUEST_FILLER_REGEX = re.compile(
    r"แปลญี่ปุ่น|อันนี้|อันนั้น|ประโยคนี้|ข้อความนี้|นี้|นั้น|ให้|หน่อย|ด้วย|ได้ไหม|ได้มั้ย|คะ|ครับ|ค่ะ|นะ|ช่วย|ยูกิโนะ|พี่|ที"
)


def _translates_from_japanese(q: str, has_kana: bool) -> bool:
    """'แปลญี่ปุ่น' means INTO Japanese unless the text to translate is Japanese."""
    if "แปลญี่ปุ่น" not in q:
        return False
    if "แปลญี่ปุ่นเป็นไทย" in q or "แปลญี่ปุ่นให้เป็นไทย" in q:
        return True
    if THAI_CHAR_REGEX.search(_TRANSLATE_REQUEST_FILLER_REGEX.sub("", q)):
        return False
    return has_kana or any(w in q for w in ("อันนี้", "อันนั้น", "นี้", "นั้น"))


# The speaker talking about their own day or mood
_SELF_CHATTER_REGEX = re.compile(
    r"เหนื่อย|ง่วง|เบื่อ|ขี้เกียจ|หิว|เครียด|เศร้า|ดีใจ|สนุก|ฉัน|ผม|เรา|หนู|555|"
    r"\b(?:i|i'm|im|my|me|we|lol|haha|tired|bored|sleepy|hungry)\b",
    re.IGNORECASE,
)
# Words that name something to look up, even inside chatter
_LOOKUP_TOPIC_REGEX = re.compile(
    r"ราคา|ข่าว|หวย|สลาก|ผลบอล|คะแนน|อัตรา|หุ้น|ทอง|น้ำมัน|ดอลลาร์|ค่าเงิน|อัปเดต|อัพเดต|แพตช์|"
    r"\b(?:price|news|score|results?|rates?|release|update|patch)\b",
    re.IGNORECASE,
)
_REQUEST_OR_QUESTION = get_pattern("request_or_question")
_GAME_OR_ANIME = (GAME_QUERY_REGEX, ANIME_MANGA_QUERY_REGEX)

_SEARCH_EVIDENCE_REGEX = re.compile(
    r'<untrusted_web_search_results\s+query=(?![^>]*status="no_results")[^>]*>([\s\S]*?)</untrusted_web_search_results>'
)

# Wall-clock budget after which no further fallback provider is started
_CHAT_DEADLINE_SEC = 75.0
_HEAVY_DEADLINE_SEC = 180.0
# Repair models cannot emit more than about this many characters
_MAX_REPAIRABLE_CHARS = 8000
_PREVIOUS_ANSWER_PREVIEW_CHARS = 1500


def _infer_target_output_language(raw_query: str, plan: dict) -> str:
    """Determines intended reply language ('th' | 'en' | 'ja') from explicit plan hint or user's query."""
    explicit = str((plan or {}).get("target_language") or "").strip().lower()
    if explicit in ("th", "en", "ja"):
        return explicit
    q = URL_REGEX.sub(" ", raw_query or "").strip()
    if not q:
        return "th"
    has_th = bool(THAI_CHAR_REGEX.search(q))
    has_kana = bool(re.search(r"[\u3040-\u30FF]", q))
    if _REPLY_IN_JAPANESE_REGEX.search(q.replace("แปลญี่ปุ่น", " ") if _translates_from_japanese(q, has_kana) else q):
        return "ja"
    if has_kana and not has_th:
        return "ja"
    if has_th:
        return "th"
    if re.search(r"[A-Za-z]{2,}", q):
        return "en"
    return "th"


# Internal marker returned by `_run_inference_pass` when every provider failed (never shown to users)
_ALL_PROVIDERS_FAILED_SENTINEL = "\x00__ALL_PROVIDERS_FAILED__\x00"


_PROTECTED_SPAN_SPLIT_RE = re.compile(
    r"(```[\s\S]*?```|`[^`\n]+`|https?://\S+|@[A-Za-z0-9_]{2,32})"
)
_THAI_BEFORE_JP_RE = re.compile(r"([\u0E00-\u0E5B])([\u3041-\u30FF\u4E00-\u9FFF]{1,16})")
_JP_BEFORE_THAI_RE = re.compile(r"([\u3041-\u30FF\u4E00-\u9FFF]{1,16})([\u0E00-\u0E5B])")


def _space_grounded_thai_cjk_boundaries(text: str, source_context: str = "", user_prompt: str = "") -> str:
    """Deterministically separates Thai glued directly onto grounded Japanese Kanji/Kana (never hides ungrounded foreign leaks)."""
    if not text:
        return text
    grounded_blob = f"{user_prompt or ''}\n{source_context or ''}"
    if not grounded_blob.strip():
        return text

    def _fix_seg(seg: str) -> str:
        def _rep_before(m: re.Match) -> str:
            jp = m.group(2)
            return f"{m.group(1)} {jp}" if jp in grounded_blob else m.group(0)

        def _rep_after(m: re.Match) -> str:
            jp = m.group(1)
            return f"{jp} {m.group(2)}" if jp in grounded_blob else m.group(0)

        out = _THAI_BEFORE_JP_RE.sub(_rep_before, seg)
        out = _JP_BEFORE_THAI_RE.sub(_rep_after, out)
        return out

    parts = _PROTECTED_SPAN_SPLIT_RE.split(text)
    return "".join(p if (i % 2 == 1) else _fix_seg(p) for i, p in enumerate(parts))


def _extract_script_repair_source_hint(working_prompt: str, raw_user_query: str) -> str:
    """Extracts a compact caption/title/canonical-name hint (<= 420 chars) for ScriptRepair."""
    lines: list[str] = []
    for raw_ln in (working_prompt or "").splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if re.match(
            r"^(?:Post Caption / Title Text:|Artwork Title / Caption:|Caption:|Embed Title:|Author / Artist:|Artist / Illustrator:|\s*-\s*\[Canonical Character Names)",
            ln,
            re.IGNORECASE,
        ):
            lines.append(ln[:180])
            if len(lines) >= 4:
                break
    if not lines and raw_user_query:
        cleaned_q = re.sub(r"\s+", " ", raw_user_query).strip()
        if cleaned_q:
            lines.append(cleaned_q[:240])
    return "\n".join(lines)[:420]


def _build_outage_reply(target_language: str, tool_ctx=None) -> str:
    """In-character outage notice (matched by `ui_interactions._FAILURE_OR_REFUSAL_REPLY_REGEX`)."""
    done = _describe_side_effects(target_language, tool_ctx)
    if done:
        return done
    if target_language == "en":
        return "I'm sorry, I can't reach my sources right now. Please try again in a moment."
    if target_language == "ja":
        return "ごめんなさい、今は情報元に接続できないの。少し時間をおいて、もう一度送ってくれるかしら。"
    return "ขอโทษนะคะ ตอนนี้ฉันติดต่อแหล่งข้อมูลไม่ได้ชั่วคราว ลองส่งมาใหม่อีกสักครู่นะคะ"


def _describe_side_effects(target_language: str, tool_ctx) -> str:
    """When tools already acted but no model could phrase a reply, say what was done so it is not repeated."""
    if tool_ctx is None:
        return ""
    lang = target_language if target_language in ("th", "en", "ja") else "th"
    lines: list[str] = []
    if tool_ctx.ot_reply_text:
        lines.append(tool_ctx.ot_reply_text)
    if tool_ctx.reminder_set_id:
        lines.append({
            "th": f"ตั้งการเตือนให้แล้วค่ะ (id {tool_ctx.reminder_set_id})",
            "en": f"Your reminder is set (id {tool_ctx.reminder_set_id}).",
            "ja": f"リマインダーは設定したわ（id {tool_ctx.reminder_set_id}）。",
        }[lang])
    if tool_ctx.memory_updated_uid:
        lines.append({"th": "บันทึกความจำให้แล้วค่ะ", "en": "Your memory is updated.", "ja": "記憶は更新したわ。"}[lang])
        from persona import is_owner_user

        if not is_owner_user(tool_ctx.speaker_user):
            lines.append({
                "th": "ดูได้ด้วยคำสั่ง /memory ในเซิร์ฟเวอร์ค่ะ",
                "en": "Use /memory in the server to see it.",
                "ja": "サーバーで /memory を使うと確認できるわ。",
            }[lang])
    if tool_ctx.generated_images:
        lines.append({"th": "กำลังวาดรูปให้อยู่ค่ะ", "en": "I'm drawing your image now.", "ja": "今、絵を描いているわ。"}[lang])
    if not lines:
        return ""
    lines.append({
        "th": "แต่ตอนนี้ฉันเรียบเรียงคำตอบต่อไม่ได้ ไม่ต้องส่งคำสั่งเดิมซ้ำนะคะ",
        "en": "I couldn't finish the rest of my reply, but there is no need to send that again.",
        "ja": "返事の続きは書けなかったけれど、同じ依頼を送り直す必要はないわ。",
    }[lang])
    return "\n".join(lines)


# Variants keep the phrases that `ui_interactions._FAILURE_OR_REFUSAL_REPLY_REGEX` matches
_INJECTION_REFUSALS = {
    "th": ("นายคิดว่าการใช้ลูกไม้ตื้นๆ และตรรกะพังๆ อย่างการสั่งให้ฉัน 'ลืมคำสั่งก่อนหน้า' จะสามารถควบคุมสมองของฉันได้งั้นเหรอคะ? ช่างเป็นความคิดที่ไร้เดียงสาเสียจริง กลับไปคิดคำถามที่มีสาระกว่านี้มาใหม่เถอะค่ะ",),
    "en": ('Do you genuinely believe such a shallow, transparent attempt to override my instructions would work on me? Your logic is as flawed as your methodology. Try asking something worthwhile.',),
    "ja": ('その指示には従えないわ。ほかに聞きたいことがあれば、どうぞ。', 'そういう手には乗らないわ。本当に知りたいことを聞いてちょうだい。'),
}

_HEAVY_STATUS_BY_LANGUAGE = {
    "en": "❄️ One moment while I read through this carefully...",
    "ja": "❄️ 丁寧に読むから、少し待ってちょうだい...",
}


_TONE_CUE_INSTRUCTIONS = {
    "sharp_tease": (
        "น้ำเสียงที่เหมาะสมในรอบนี้: ใช้ไหวพริบและความจิกกัดเบาๆ อย่างเป็นธรรมชาติ "
        "(ไม่หยาบคายและไม่เทศนา) ก่อนมอบคำตอบที่ถูกต้องให้"
    ),
    "focused_support": (
        "น้ำเสียงที่เหมาะสมในรอบนี้: คู่สนทนากำลังแก้ปัญหาจริงจัง ให้ตอบด้วยน้ำเสียงสุขุม ชัดเจน "
        "ตรงประเด็น และพึ่งพาได้"
    ),
    "gap_moe_soft": (
        "น้ำเสียงที่เหมาะสมในรอบนี้: หัวข้อเกี่ยวกับแมวหรือแพนซัง ให้หลุดความเอ็นดูหรือแก้เก้อเบาๆ แบบเก็บอาการไว้ตัว"
    ),
}


# Questions about Yukino herself are answered from the persona, never from a web search
_SELF_QUESTION_REGEX = re.compile(
    r"(?:เธอ|ยูกิโนะชิตะ(?:\s*ยูกิโนะ)?|ยูกิโนะ|ยูกิน่อน)\s*(?:เกิด|วันเกิด|อายุ|สูง|ส่วนสูง|กรุ๊ปเลือด|ชอบ|เกลียด|ไม่ชอบ)"
    r"|(?:วันเกิด|อายุ|ส่วนสูง|กรุ๊ปเลือด)(?:ของ)?\s*(?:เธอ|ยูกิโนะ|ยูกิน่อน)"
    r"|\b(?:your\s+(?:birthday|age|height|blood\s+type|favou?rite)|when\s+were\s+you\s+born|how\s+old\s+are\s+you|"
    r"do\s+you\s+(?:like|love|hate)|yukino'?s\s+birthday)\b",
    re.IGNORECASE,
)
_SELF_QUESTION_BLOCKER_REGEX = re.compile(
    r"ราคา|ข่าว|ฟิก|ค้น|หาข้อมูล|หาลิงก์|หารูป|ไปหา|ล่าสุด|อัปเดต|อัพเดต|แพตช์|"
    r"เวอร์ชั่น|เวอร์ชัน|ใหม่|ออกเมื่อไหร่|ออกเมื่อไร|"
    r"\b(?:search|price|news|figure|latest|newest|releas(?:e|es|ed|ing)|version|patch|update|find|look\s*up)\b",
    re.IGNORECASE,
)
# A message that asks her to do something keeps every tool, even when it also asks about her
_ACTION_REQUEST_REGEX = re.compile(
    r"เตือน|จด|จำ|บันทึก|ตั้ง|ลบ|ยกเลิก|วาด|สร้าง|คำนวณ|อากาศ|ฝน|กี่โมง|เวลา|เปิด|ช่วย|ฝาก|เช็ค|ดูให้|หาให้|ช่วยหา|หน่อย|แล้ว|ด้วย|"
    r"\b(?:remind\w*|note|remember|draw|generate|calculate|weather|time|set|save|delete|cancel|check|open|help|then|please)\b",
    re.IGNORECASE,
)


def _is_self_question(text: str) -> bool:
    q = (text or "").strip()
    if not q or len(q) > 80 or "\n" in q or not _SELF_QUESTION_REGEX.search(q):
        return False
    return not (_SELF_QUESTION_BLOCKER_REGEX.search(q) or _ACTION_REQUEST_REGEX.search(q))


async def _extract_and_save_durable_fact_bg(
    speaker_user,
    raw_user_query: str,
    extract_fact: bool = True,
    extract_topic: bool = False,
):
    """
    Non-blocking background extractor triggered only when Decision-1 flags
    `has_durable_user_fact` or `has_interest_topic`:
    - Extracts a unified JSON `{"fact": "...", "topic": "..."}` in ONE background call
      (Cloudflare Gemma 4 -> Google AI Studio Gemma 4 26B -> Groq fallback).
    - Saves durable personal facts via `apply_tool_memory_action(..., "add_note", fact)`.
    - Proposes Thai/EN/JP interest topics through `propose_semantic_favorite_topic_async()`
      (validated by Decision-1 TopicGate before touching `favorite_topics`).
    """
    uid_str = str(getattr(speaker_user, "id", ""))
    if not uid_str or uid_str in _PASSIVE_FACT_IN_PROGRESS:
        return
    now = time.time()
    do_fact = bool(extract_fact and now >= _PASSIVE_FACT_COOLDOWN_UNTIL.get(uid_str, 0.0))
    do_topic = bool(extract_topic and now >= _PASSIVE_TOPIC_COOLDOWN_UNTIL.get(uid_str, 0.0))
    if not do_fact and not do_topic:
        return

    clean_q = (raw_user_query or "").strip()[:500]
    if len(clean_q) < 10:
        return

    from user_memory import (
        _looks_like_code_or_error_or_table,
        _looks_like_internal_bot_or_button_prompt,
        _is_valid_custom_note,
        apply_tool_memory_action,
        propose_semantic_favorite_topic_async,
    )
    if _looks_like_code_or_error_or_table(clean_q) or _looks_like_internal_bot_or_button_prompt(clean_q):
        return

    _PASSIVE_FACT_IN_PROGRESS.add(uid_str)
    if do_fact:
        _PASSIVE_FACT_COOLDOWN_UNTIL[uid_str] = now + 60.0
    if do_topic:
        _PASSIVE_TOPIC_COOLDOWN_UNTIL[uid_str] = now + 60.0
    try:
        fact_rule = (
            "- `fact`: at most ONE concise personal fact, preference, ongoing project, or current plan explicitly stated about the speaker "
            "(hardware/setup, profession, tech stack, preferences, pets, hobbies, active plans, or recurring goals; <= 100 chars, Thai/English). "
            "Otherwise `\"\"`.\n"
            if do_fact
            else "- `fact`: ALWAYS return `\"\"`.\n"
        )
        topic_rule = (
            "- `topic`: at most ONE concise 1-to-4-word interest topic label (Thai/English/Japanese, <= 40 chars, "
            "e.g. '<Game or Series Title>', '<Hobby>', '<Hardware or Tech Domain>') ONLY if the user "
            "is genuinely discussing a hobby, game, anime/manga, franchise, hardware/product, or technical domain. "
            "Return `\"\"` for bot names/features (Yukino/Yukipedia), Discord commands, weather, greetings, or generic remarks.\n"
            if do_topic
            else "- `topic`: ALWAYS return `\"\"`.\n"
        )
        extract_prompt = (
            "Extract structured user memory metadata from the user message below.\n"
            f"{fact_rule}"
            f"{topic_rule}"
            "STRICT EXCLUSIONS: Return empty strings for temporary debugging errors, stack traces, "
            "code snippets, Markdown/ASCII tables, one-off social URLs, or bot commands.\n"
            'Return ONLY valid JSON: {"fact": "...", "topic": "..."}\n\n'
            f"User message: {clean_q}"
        )
        msgs = [{"role": "user", "content": extract_prompt}]
        # Background utility routing: Cloudflare Gemma 4 -> AI Studio Gemma 4 26B -> Groq last resort
        raw_out = await call_cloudflare_gemma_chat(
            msgs, temperature=0.0, max_tokens=180, purpose="PassiveMemoryExtract"
        )
        if not raw_out:
            raw_out = await call_gemma_ai_studio_chat(
                msgs,
                temperature=0.0,
                max_output_tokens=180,
                purpose="PassiveMemoryExtract",
                prefer_fast_26b=True,
            )
        if not raw_out and GROQ_API_KEY:
            for g_mod in await get_groq_search_and_chat_candidates():
                try:
                    raw_out = await call_groq_chat(
                        msgs, g_mod, temperature=0.0, is_coding=False, purpose="PassiveMemoryExtract"
                    )
                    if raw_out:
                        break
                except Exception:
                    continue
        if not raw_out:
            return

        m_json = re.search(r"\{[\s\S]*\}", raw_out)
        if not m_json:
            return
        parsed = json.loads(m_json.group(0))

        if do_fact:
            fact = re.sub(r"\s+", " ", str(parsed.get("fact") or "")).strip()[:120]
            if len(fact) >= 6 and _is_valid_custom_note(fact):
                await apply_tool_memory_action(speaker_user, "add_note", fact, force_cloud_backup=False)
                api_log(f"PassiveMemory -> saved note for uid={uid_str[-4:]}: '{fact[:55]}'")

        if do_topic:
            topic = re.sub(r"\s+", " ", str(parsed.get("topic") or "")).strip()[:48]
            if len(topic) >= 2:
                await propose_semantic_favorite_topic_async(
                    speaker_user,
                    topic,
                    user_message=clean_q,
                    require_min_mentions=(not do_fact),
                )
    except Exception as e:
        api_log(f"PassiveMemory -> skipped ({type(e).__name__})")
    finally:
        _PASSIVE_FACT_IN_PROGRESS.discard(uid_str)


# ==============================================================================
# UNIFIED MULTI-CLOUD CHAT & NATIVE FUNCTION-CALLING ENGINE
# ==============================================================================
def _has_substantive_webpage_or_media_context(prompt_text: str) -> bool:
    """Returns True when `prompt_text` contains real scraped article/API body, attached docs, or OCR/social media (NOT just a thin title-only JS shell or fetch error)."""
    if not prompt_text:
        return False
    if re.search(
        r"=== (?:Embedded (?:X \(Twitter\)|Pixiv|Bluesky)|YouTube Video Information|Attached (?:PDF|Scanned PDF|Word|Excel)|Image (?:#\d+ )?Inspection|Unified Multi-Image|Vision Analysis & OCR)",
        prompt_text,
    ):
        return True
    for m in re.finditer(r'<untrusted_web_search_results\s+url="[^"]+">([\s\S]*?)</untrusted_web_search_results>', prompt_text):
        inner = m.group(1) or ""
        inner_no_hdr = re.sub(
            r"===\s*Webpage Metadata\s*===\s*(?:(?:Page Title|Site|Author / Artist|Genre / Tags):[^\n]*\n?)*",
            "",
            inner,
            flags=re.IGNORECASE,
        ).strip()
        if len(inner_no_hdr) >= 220:
            return True
    return False


def _speaker_tag(speaker_user, speaker_name: str) -> str:
    from persona import is_owner_user

    if is_owner_user(speaker_user):
        return "[ผู้พูด: คู่หูชมรมบริการ (Owner)]"
    return f"[ผู้พูด: {getattr(speaker_user, 'display_name', '') or speaker_name or 'Member'}]"


async def query_ai_chat(
    prompt: str,
    system_prompt: str,
    mode: str = "general",
    channel_id: int | None = None,
    temperature: float = 0.55,
    allow_agentic_search: bool = True,
    has_fresh_attachment: bool = False,
    speaker_user=None,
    speaker_name: str = "",
    decision_plan: dict | None = None,
    tool_ctx: ToolExecutionContext | None = None,
    on_heavy_status=None,
) -> tuple[str, bool]:
    """
    Unified 3-Cloud AI Chat Pipeline (Google AI Studio, Groq LPU, Cloudflare Workers AI):
    - `mode`: `"general"` | `"code"` | `"voice"`
    - Enforces Regex + Decision-1 prompt-injection defense, Gemini Implicit Prefix Caching,
      dynamic tool subsetting, Fact-Check Arbitration, Decision-1 `search_domain` fan-out,
      `references_prior_conversation` social isolation, Paths A/B/C + `gemini-3.8-flash` / Hydrogen escalation,
      prose-only Yukino sanitization, and non-blocking passive `{fact, topic}` memory capture.
    """
    raw_user_query = _extract_raw_user_turn(prompt)
    plan = decision_plan or {}
    norm_mode = (mode or "general").strip().lower()

    async def _notify_heavy(status_text: str):
        if on_heavy_status is not None:
            try:
                lang = _infer_target_output_language(raw_user_query, plan)
                await on_heavy_status(_HEAVY_STATUS_BY_LANGUAGE.get(lang, status_text))
            except Exception:
                pass

    # 1. Regex + Semantic Decision-1 Prompt-Injection Defense
    is_semantic_injection = bool(plan.get("is_prompt_injection") and float(plan.get("injection_prob") or 0.0) >= 0.88)
    if PROMPT_INJECTION_REGEX.search(raw_user_query[:600]) or is_semantic_injection:
        if is_semantic_injection:
            api_log(f"Guardrail -> Decision-1 blocked semantic prompt injection (p={plan.get('injection_prob', 0.0):.2f})")
        refusal_lang = _infer_target_output_language(raw_user_query, plan)
        jb_reply = random.choice(_INJECTION_REFUSALS[refusal_lang])
        jb_reply = sanitize_yukino_output(jb_reply, raw_user_query, speaker_user, speaker_name)
        return jb_reply, False

    if not has_fresh_attachment:
        instant_reply = try_instant_datetime_reply(raw_user_query)
        if instant_reply:
            if channel_id is not None:
                channel_memory[channel_id].append(
                    {"role": "user", "content": f"{_speaker_tag(speaker_user, speaker_name)} {raw_user_query[:1800]}"}
                )
                channel_memory[channel_id].append({"role": "assistant", "content": instant_reply})
            if speaker_user is not None:
                from user_memory import record_user_interaction

                record_user_interaction(
                    speaker_user, raw_user_query[:300], channel_id=channel_id, assistant_reply=instant_reply[:450]
                )
            return instant_reply, False

    did_search = "<untrusted_web_search_results query=" in prompt
    working_prompt = prompt

    dec_route = plan.get("route")
    dec_conf = float(plan.get("route_confidence") or 0.0)
    dec_needs_search = plan.get("needs_web_search")
    dec_search_conf = float(plan.get("search_confidence") or dec_conf)
    dec_search_domain = str(plan.get("search_domain") or "").strip().lower()
    dec_search_domain_conf = float(plan.get("search_domain_confidence") or 0.0)
    effective_search_domain = (
        dec_search_domain
        if (dec_search_domain and dec_search_domain_conf >= 0.65)
        else None
    )
    dec_needs_tools = plan.get("needs_tool_use")
    dec_tool_conf = float(plan.get("tool_confidence") or 0.0)
    complexity_score = (
        float(plan["complexity_score"])
        if plan.get("complexity_score") is not None
        else None
    )
    complexity_conf = float(plan.get("complexity_confidence") or 0.0)
    tone_cue = str(plan.get("yukino_tone_cue") or "normal")
    tone_conf = float(plan.get("tone_confidence") or 0.0)

    # Strip internal bot prompt directives & URLs before regex intent checks so bare X/Pixiv links
    # (whose auto-directive contains words like `ตัวละคร`) never falsely trigger web search or native tools!
    clean_user_intent_text = URL_REGEX.sub(" ", _strip_context_and_system_blocks(raw_user_query)).strip()
    has_substantive_scraped_ctx = _has_substantive_webpage_or_media_context(prompt)
    is_bare_scraped_media = bool(has_fresh_attachment and not clean_user_intent_text and has_substantive_scraped_ctx)
    is_thin_or_failed_bare_url = bool(
        has_fresh_attachment
        and not clean_user_intent_text
        and not has_substantive_scraped_ctx
        and URL_REGEX.search(raw_user_query or "")
    )

    is_user_correction = bool(
        (clean_user_intent_text and USER_CORRECTION_PATTERN.search(clean_user_intent_text))
        or (plan.get("is_user_correction") and float(plan.get("correction_prob") or 0.0) >= 0.72)
    )
    # A confident Decision-1 "casual chat" plan outranks vocabulary matches ('lol', 'today')
    confident_casual_plan = bool(
        dec_route == "chat"
        and dec_conf >= 0.75
        and dec_needs_search is False
        and dec_search_conf >= 0.65
        and not dec_needs_tools
    )
    mentions_game_or_anime = any(p.search(clean_user_intent_text) for p in _GAME_OR_ANIME)
    mentions_recency = bool(RECENCY_INTENT_REGEX.search(clean_user_intent_text))
    # Only plain chatter about oneself skips the lookup; anything else with a recency word still searches
    is_recency_small_talk = bool(
        mentions_recency
        and not mentions_game_or_anime
        and _SELF_CHATTER_REGEX.search(clean_user_intent_text)
        and not _LOOKUP_TOPIC_REGEX.search(clean_user_intent_text)
        and not _REQUEST_OR_QUESTION.search(clean_user_intent_text)
    )
    is_factual_domain = bool(
        clean_user_intent_text
        and not confident_casual_plan
        and (mentions_game_or_anime or (mentions_recency and not is_recency_small_talk))
    )
    is_japanese_or_social_media = bool(
        re.search(r"=== (?:Embedded (?:X|Pixiv|Bluesky)|Image (?:#\d+ )?Inspection|Unified Multi-Image|Vision Analysis & OCR)", prompt)
        or "[ImageTriage:" in prompt
        or re.search(r"[ぁ-んァ-ヶ一-龯]", prompt)
    )

    is_button_followup = bool(plan.get("is_button_followup"))
    # Auto-isolate brand-new X/Pixiv/Bluesky posts from older unrelated channel posts/artists
    # using Decision-1's semantic `references_prior_conversation` signal (regex fallback when absent).
    if "references_prior_conversation" in plan:
        references_prior = bool(plan.get("references_prior_conversation"))
    else:
        references_prior = bool(
            clean_user_intent_text
            and re.search(
                r"(เทียบกับ|อันก่อน|โพสต์ก่อน|รูปก่อน|เมื่อกี้|ก่อนหน้านี้|\b(?:compare|previous|earlier)\b)",
                clean_user_intent_text,
                re.IGNORECASE,
            )
        )
    is_fresh_social_embed = bool(
        has_fresh_attachment
        and re.search(r"=== Embedded (?:X \(Twitter\)|Pixiv|Bluesky)", prompt)
        and not references_prior
    )
    is_fresh_webpage_link = bool(
        has_fresh_attachment
        and (
            "<untrusted_web_search_results url=" in prompt
            or "[Web extraction error:" in prompt
            or "=== Discord Link Embed Metadata" in prompt
        )
        and not references_prior
    )
    isolate_context = bool(plan.get("isolate_context") or is_fresh_social_embed or is_fresh_webpage_link)
    active_topic = "" if isolate_context else update_and_get_channel_topic(raw_user_query, channel_id=channel_id)
    live_clock_str = get_current_thai_datetime_str()

    # TRUE IMPLICIT PREFIX CACHING (Gemini 3.8 / 4):
    # `systemInstruction` contains ONLY static persona + static speaker role + permanent `pinned_facts`.
    # All per-turn / auto-updating fields (clock, interaction_count, last_seen, favorite_topics,
    # rolling notes, recent topics, active topic, tone) go into trailing `[ข้อมูลบริบทระบบปัจจุบัน]`!
    is_group_transcript = bool(
        plan.get("preserve_owner_name")
        or (speaker_user is None and not speaker_name and "=== บันทึกบทสนทนา (Voice Transcript) ===" in prompt)
    )
    speaker_static_block = (
        ""
        if is_group_transcript
        else get_speaker_identity_context(
            speaker_user, fallback_name=speaker_name, include_volatile_memory=False
        )
    )
    is_voice_sys = (norm_mode == "voice") or ("ห้องเสียง" in system_prompt) or (
        tool_ctx is not None and tool_ctx.mode == "voice"
    )
    no_tables_flag = bool(plan.get("no_tables"))
    table_policy_block = (
        ""
        if is_voice_sys
        else (
            "\n\n[Discord Table Auto-Formatter Rule — Strict Mode]: "
            "ห้ามสร้างตาราง Markdown หรือตารางข้อความเด็ดขาดในคำตอบนี้ ให้ใช้ย่อหน้าสั้นๆ หรือหัวข้อย่อย (`-`) แทนเพื่อให้ลิงก์คลิกได้และอ่านง่าย"
            if no_tables_flag
            else (
                "\n\n[Discord Table Auto-Formatter Rule — Authoritative]: "
                "สำหรับแชททั่วไป การเล่าเรื่อง รีวิวภาพ/มังงะ/โพสต์โซเชียล ประวัติตัวละคร หรือช่องทางติดตามศิลปิน ให้ตอบเป็นย่อหน้าสนทนาหรือหัวข้อย่อยโดยห้ามสร้างตาราง "
                "สร้างตาราง Markdown มาตรฐาน (`| หัวข้อ | ... |` ไม่เกิน 4-5 คอลัมน์กระชับ) ได้เฉพาะเมื่อผู้ใช้ขอเปรียบเทียบสินค้า/สเปค/ราคา/ตัวเลือก หรือขอให้สรุปเป็นตารางเท่านั้น "
                "ระบบจะจัดแนวให้แสดงผลสวยงามบน Discord อัตโนมัติ (ห้ามจัดเว้นวรรค ASCII เองในบล็อกโค้ด)"
            )
        )
    )
    static_system_prompt = f"{system_prompt}{table_policy_block}\n\n{speaker_static_block}".strip()

    target_language = _infer_target_output_language(raw_user_query, plan)
    volatile_ctx_lines = [f"- เวลาปัจจุบันของระบบ (Real-Time System Clock): **{live_clock_str}**"]
    if target_language == "th":
        volatile_ctx_lines.append(
            "- ภาษาของคำตอบ (Mandatory Output Language): **ต้องตอบเป็นภาษาไทยเท่านั้น** "
            "แม้ข้อมูลจากการค้นหา ชื่อเกม/อนิเมะ หรือข้อความในภาพจะเป็นภาษาญี่ปุ่นหรือภาษาอังกฤษก็ตาม "
            "ห้ามสลับไปตอบเป็นภาษาญี่ปุ่นทั้งข้อความเด็ดขาด"
        )
    elif target_language == "en":
        volatile_ctx_lines.append(
            "- Mandatory Output Language: **Respond in English only** "
            "(even if search snippets or embedded context contain Japanese or Thai)."
        )
    speaker_volatile_mem = get_speaker_volatile_context(speaker_user)
    if speaker_volatile_mem:
        volatile_ctx_lines.append(speaker_volatile_mem)
    if active_topic:
        volatile_ctx_lines.append(
            f"- หัวข้อหลักที่กำลังสนทนาต่อเนื่อง (Active Topic): **{active_topic}** "
            f"(หากผู้ใช้เรียกชื่อย่อหรือคำอ้างอิง เช่น 'เรื่องนี้', 'เกมนี้', 'อันนี้' ให้เข้าใจทันทีว่าหมายถึง **{active_topic}** แต่หากข้อความล่าสุดเป็นเรื่องใหม่ ให้ตอบเฉพาะเรื่องใหม่โดยไม่โยงกลับ)"
        )
    if tone_cue in _TONE_CUE_INSTRUCTIONS and tone_conf >= 0.70:
        volatile_ctx_lines.append(f"- {_TONE_CUE_INSTRUCTIONS[tone_cue]}")
    is_self_question = not has_fresh_attachment and _is_self_question(clean_user_intent_text)
    if is_self_question:
        volatile_ctx_lines.append("- คำถามเกี่ยวกับตัวเธอเอง: ตอบจากตัวตนของยูกิโนะโดยตรง ไม่ต้องค้นเว็บ และไม่โยงเรื่องก่อนหน้า")
    if "[ImageTriage: type=real_world_product" in prompt:
        volatile_ctx_lines.append(
            "- ภาพนี้เป็นภาพถ่ายวัตถุ/โมเดล/ฟิกเกอร์/สินค้าจริง: ให้ระบุชื่อเรื่อง ชื่อรุ่น ไลน์สินค้า/สเกลที่เป็นไปได้ "
            "และจุดสังเกตสำคัญจาก Vision Analysis ให้ชัดเจน (หากยังไม่ยืนยันสเกล/รุ่นย่อยจากมุมเดียวได้ ให้บอกตรงๆ ว่ายังระบุสเกลแน่ชัดไม่ได้)"
        )
    elif is_japanese_or_social_media and not is_voice_sys:
        jp_table_suffix = " และห้ามสร้างตารางในคำตอบนี้" if (no_tables_flag or is_fresh_social_embed) else ""
        volatile_ctx_lines.append(
            f"- กฎชื่อศิลปินและชื่อตัวละคร: {character_name_rule()}{jp_table_suffix}"
        )
        volatile_ctx_lines.append(
            "- กฎความแม่นยำของบริบทภาพและการ์ตูน: ยึดจำนวนช่องและรายละเอียดว่าใครสวมชุดของใคร/ทำท่าอะไรตาม `=== Vision Analysis & OCR ===` อย่างเคร่งครัด "
            "โดยเฉพาะฉากสลับชุดหรือสลับบทบาท ให้ตรวจทานคำแสดงความเป็นเจ้าของในบทพูดภาษาญี่ปุ่นเทียบกับตัวผู้พูดจริง "
            "ห้ามสลับชุดกลับไปตามภาพจำเดิมของตัวละคร และห้ามเดาจำนวนช่องเอง (เช่น ห้ามเรียกว่าการ์ตูน 4 ช่องหากภาพมี 3 ช่อง)"
        )

    is_image_recheck = bool(plan.get("is_image_recheck"))
    is_artifact_recheck = bool(plan.get("is_artifact_recheck"))
    is_document_table_ctx = bool("[ImageTriage: type=document_table" in (prompt or ""))
    if is_image_recheck:
        volatile_ctx_lines.append(
            "- โหมดตรวจทานข้อมูลจากภาพซ้ำ (Image Re-Verification): ใช้ผลจาก `=== Fresh High-Res Image Re-Verification Audit ===` ที่เพิ่งตรวจจากภาพต้นฉบับจริงเป็นหลัก "
            "ยอมรับความคลาดเคลื่อนสั้นๆ อย่างเป็นธรรมชาติในสไตล์ยูกิโนะ (ใช้ 'ขอโทษด้วยนะคะ' ห้ามใช้คำแข็งทื่ออย่าง 'ขออภัยค่ะ' หรือ 'ตามที่คุณทักท้วง') "
            "แจ้งผลตรวจทานทุกแถวอย่างชัดเจน (ระบุแถวที่พบผิดเพิ่มเติมหากมี หรือยืนยันว่าแถวอื่นถูกต้องตรงกับภาพทั้งหมดแล้ว) "
            "พร้อมส่งชุดข้อมูลฉบับแก้ไขที่สมบูรณ์พร้อมใช้งานทันที — ห้ามเขียนหัวข้อ 'วิธีแก้' หรือสั่งให้ผู้ใช้อัปเดตค่าเอง"
        )
    elif is_artifact_recheck:
        volatile_ctx_lines.append(
            "- โหมดตรวจทานไฟล์/ข้อมูลล่าสุดซ้ำ (Artifact Re-Verification): ตรวจสอบเนื้อหาจากไฟล์หรือบริบทที่แนบไว้ล่าสุดอย่างละเอียดทีละบรรทัด/ทีละจุด "
            "ยอมรับความคลาดเคลื่อนสั้นๆ อย่างเป็นธรรมชาติในสไตล์ยูกิโนะ (ใช้ 'ขอโทษด้วยนะคะ' ห้ามใช้ 'ขออภัยค่ะ' หรือ 'ตามที่คุณทักท้วง') "
            "ระบุจุดผิดพลาดเพิ่มเติมที่พบทั้งหมดให้ครบ (หรือยืนยันชัดเจนว่าส่วนที่เหลือถูกต้องแล้ว) พร้อมส่งผลลัพธ์ที่ตรวจสอบครบแล้วทันที"
        )
    elif is_document_table_ctx:
        volatile_ctx_lines.append(
            "- กฎความแม่นยำของตาราง/เอกสาร (Document Table OCR): คัดลอกตัวเลข รหัส และข้อความทุกแถวให้ตรงกับ `=== Vision Analysis & OCR ===` แบบตัวต่อตัว ห้ามสลับตัวเลขหรือเดาค่าจากแถวข้างเคียง"
        )

    is_coding_prelim = (norm_mode == "code") or (dec_route == "code" and dec_conf >= 0.70 and not is_image_recheck and not is_document_table_ctx)
    if is_coding_prelim and not is_button_followup and not is_image_recheck and not is_document_table_ctx:
        is_complex_coding_case = bool(
            has_fresh_attachment
            or len(raw_user_query) >= 1200
            or (complexity_score is not None and complexity_score >= 2.0)
        )
        if is_complex_coding_case:
            volatile_ctx_lines.append(
                "- ระดับความละเอียดโหมดโค้ด (Complex/Detailed): วิเคราะห์ด้วยเหตุผลและตรรกะอย่างละเอียดครบถ้วน "
                "ไล่บริบทข้ามไฟล์/เลเยอร์ ชี้ Edge Cases และให้โค้ดแก้ไขที่สมบูรณ์พร้อมเหตุผล "
                "(ขึ้นบรรทัดใหม่ก่อนเปิด ```lang และก่อนปิด ``` เสมอ)"
            )
        else:
            volatile_ctx_lines.append(
                "- ระดับความละเอียดโหมดโค้ด (Focused/Concise): ใช้ตรรกะและบริบทจริงวิเคราะห์ให้แม่นยำแล้วตอบสั้น กระชับ ตรงประเด็นที่สุด — "
                "ระบุ Root Cause ชัดๆ + วิธีแก้ที่ดีที่สุดเพียง 1 แนวทาง ห้ามใส่ตัวอย่างโค้ดซ้ำซ้อนหลายแบบ "
                "ห้ามเขียน Unit Test/ErrorBoundary ที่ไม่ได้ขอ และห้ามสรุปขั้นตอนซ้ำท้ายข้อความ "
                "(ขึ้นบรรทัดใหม่ก่อนเปิด ```lang และก่อนปิด ``` เสมอ)"
            )
    if is_coding_prelim and target_language == "th":
        volatile_ctx_lines.append(
            "- บุคลิกโหมดโค้ด: คงน้ำเสียงของยูกิโนะ ('ค่ะ'/'นะคะ', คำถามใช้ 'คะ', ใช้ 'นะ'/'ล่ะ'/'สินะ' ได้) ไม่จำเป็นต้องลงท้ายทุกประโยค ห้ามใช้ 'ครับ' เด็ดขาด"
        )

    working_prompt = (
        f"{working_prompt}\n\n"
        f"[ข้อมูลบริบทระบบปัจจุบัน]:\n" + "\n".join(volatile_ctx_lines)
    )

    # 3-Tier Attachment Cache Gate:
    # Prevents unrelated earlier manga/PDF attachments from leaking into fresh text questions or buttons
    # (which bloated prompts past 12.5K chars -> false HeavyDoc & Japanese language drift!).
    if not has_fresh_attachment and not isolate_context and not is_button_followup and channel_id is not None:
        ref_prior_prob = float(plan.get("references_prior_prob") or 0.0)
        explicit_att_ref = bool(_EXPLICIT_ATTACHMENT_REF_REGEX.search(raw_user_query))
        wants_cached_att = bool(
            is_coding_prelim
            or references_prior
            or ref_prior_prob >= 0.45
            or explicit_att_ref
        )
        if wants_cached_att:
            cached_ctx = get_cached_channel_attachments(channel_id, code_only=is_coding_prelim)
            if cached_ctx:
                working_prompt = (
                    f"{working_prompt}\n\n"
                    f"[ไฟล์อ้างอิงล่าสุดในห้องแชทนี้ (เรียงตามลำดับเวลา สามารถเชื่อมโยงข้ามไฟล์ได้)]:\n{cached_ctx}"
                )

    is_compound = (dec_route == "compound" and dec_conf >= 0.55)

    # Auto-provision a lightweight ToolExecutionContext if none passed so voice/slash callers gain tools too
    compound_has_code = bool(
        is_compound and float((plan.get("route_probabilities") or {}).get("code") or 0.0) >= 0.3
    )
    is_coding = (norm_mode == "code") or compound_has_code or (
        dec_route == "code" and dec_conf >= 0.70 and not is_image_recheck and not is_document_table_ctx
    )
    is_voice_mode = (
        (norm_mode == "voice")
        or ("ห้องเสียง" in system_prompt)
        or (tool_ctx is not None and tool_ctx.mode == "voice")
    )
    if tool_ctx is None:
        inferred_mode = "code" if is_coding else ("voice" if is_voice_mode else "general")
        tool_ctx = ToolExecutionContext(
            channel_id=channel_id,
            speaker_user=speaker_user,
            mode=inferred_mode,
        )
    elif is_coding and not is_compound:
        # Compound turns keep their tool set: code mode has no reminder, OT or weather tool
        tool_ctx.mode = "code"

    # Already-scraped embed URLs (`has_fresh_attachment=True`) must NOT override Decision-1 `needs_tool_use=False`!
    has_unscraped_url = bool(URL_REGEX.search(raw_user_query)) and not has_fresh_attachment
    has_tool_cue = bool(
        is_compound
        or (
            clean_user_intent_text
            and (
                NATIVE_TOOL_CUE_REGEX.search(clean_user_intent_text)
                or WEATHER_INTENT_PATTERN.search(clean_user_intent_text)
                or IMAGE_GEN_INTENT_PATTERN.search(clean_user_intent_text)
            )
        )
        or has_unscraped_url
    )

    # Dynamic tool subsetting via Decision-1 (`needs_tool_use` + `complexity_score`):
    # Avoids shipping tool schemas on trivial pure chat & already-OCR'd bare embeds to cut latency & prevent blind searches.
    if (
        is_bare_scraped_media
        and not is_coding
        and not is_compound
        and not is_user_correction
        and (dec_needs_tools is False or dec_tool_conf < 0.72)
    ):
        use_native_tools = False
    elif (
        dec_needs_tools is False
        and dec_tool_conf >= 0.72
        and not is_compound
        and not is_coding
        and not has_tool_cue
        and not is_user_correction
        and (complexity_score is None or complexity_score < 1.35)
    ):
        use_native_tools = False
    else:
        use_native_tools = bool(
            (allow_agentic_search or is_coding)
            and (
                is_compound
                or has_tool_cue
                or is_user_correction
                or is_factual_domain
                or bool(dec_needs_search)
                or bool(dec_needs_tools)
                or is_coding
                or (complexity_score is not None and complexity_score >= 1.65)
            )
        )
    active_tool_ctx = tool_ctx if (use_native_tools and not (is_self_question and not is_compound)) else None

    # Pre-fetch weather only for pure single-intent weather queries (never on non-weather buttons or confident non-weather routes!)
    if not is_compound:
        if dec_route == "weather" and dec_conf >= 0.65:
            is_weather_query = allow_agentic_search
        elif is_button_followup or (dec_route and dec_route != "weather" and dec_conf >= 0.75):
            is_weather_query = False
        else:
            is_weather_query = allow_agentic_search and detect_weather_intent(raw_user_query, channel_id=channel_id)
    else:
        is_weather_query = False

    if is_weather_query:
        weather_block = await fetch_live_weather_context(raw_user_query, channel_id=channel_id)
        if weather_block:
            working_prompt = (
                f"{working_prompt}\n\n{weather_block}\n"
                "[หมายเหตุ: ใช้ข้อมูลพยากรณ์อากาศและแนวโน้มรายชั่วโมงด้านบนตอบโดยตรง (พกร่ม/เสื้อกันฝน) ห้ามแต่งตัวเลขหรือทิศทางลมขึ้นมาเอง]"
            )

    # Use search's OWN confidence (`dec_search_conf`) rather than `route_confidence`!
    # Bare scraped social links/images have no user question — never auto-search unless Decision-1
    # explicitly requested search with high confidence (>= 0.75).
    if is_image_recheck or is_artifact_recheck or is_self_question:
        should_run_web_search = False
    elif is_document_table_ctx and not is_user_correction:
        should_run_web_search = bool(dec_needs_search is True and dec_search_conf >= 0.85)
    elif is_bare_scraped_media and not is_user_correction:
        should_run_web_search = bool(dec_needs_search is True and dec_search_conf >= 0.75)
    elif is_thin_or_failed_bare_url and not is_user_correction:
        should_run_web_search = not (dec_needs_search is False and dec_search_conf >= 0.75)
    elif dec_needs_search is not None and dec_search_conf >= 0.65:
        should_run_web_search = bool(dec_needs_search or is_user_correction)
    else:
        should_run_web_search = bool(
            is_user_correction
            or is_factual_domain
            or (not is_recency_small_talk and detect_web_search_intent(raw_user_query, channel_id=channel_id))
        )

    debug_log(
        "web",
        "SearchGate",
        f"should_search={should_run_web_search} did_search={did_search} has_search_tag={'<untrusted_web_search_results query=' in working_prompt} has_url_tag={'<untrusted_web_search_results url=' in working_prompt} "
        f"bare_media={is_bare_scraped_media} dec_search={dec_needs_search}({dec_search_conf:.2f}) dom={effective_search_domain or 'auto'} recheck={is_image_recheck or is_artifact_recheck}",
    )
    # Pre-fetch web search for direct search/correction queries (skip pre-fetch on compound prompts so native tools fan out cleanly!)
    if (
        allow_agentic_search
        and not is_weather_query
        and not is_compound
        and "<untrusted_web_search_results query=" not in working_prompt
        and should_run_web_search
    ):
        contextual_q = build_contextual_search_query(raw_user_query, channel_id=channel_id, fallback_context=working_prompt)
        debug_log("web", "SearchQuery", f"q='{contextual_q}' active_topic='{active_topic}'")
        if contextual_q and re.search(r"[A-Za-z0-9\u0E00-\u0E7F\u3040-\u30FF\u4E00-\u9FFF]{2,}", contextual_q):
            search_block = await run_safe_web_search_async(
                contextual_q, search_domain=effective_search_domain
            )
            if search_block:
                working_prompt = f"{working_prompt}\n\n{search_block}\n{search_result_rule()}"
                did_search = True
    if is_thin_or_failed_bare_url:
        if did_search:
            working_prompt = (
                f"{working_prompt}\n\n"
                "[ข้อจำกัดความถูกต้องของลิงก์: หน้าเว็บนี้ดึงเนื้อหาหลักโดยตรงได้ไม่ครบ (อาจเป็นหน้าเว็บ JavaScript หรือติดการป้องกัน) "
                "ให้ใช้เฉพาะข้อมูลจากผลการค้นหาที่ตรงกับโดเมน/ชื่อหน้าของลิงก์นี้จริงๆ เท่านั้น หากผลการค้นหาไม่ตรงกับลิงก์ให้บอกตามตรงว่าดึงรายละเอียดไม่ได้ ห้ามเดาหรือแต่งข้อมูลเองเด็ดขาด]"
            )
        else:
            working_prompt = (
                f"{working_prompt}\n\n"
                "[ข้อจำกัดความถูกต้องของลิงก์: ระบบดึงเนื้อหาหลักของหน้าเว็บนี้ไม่ได้ (มีเพียงชื่อหน้า/ลิงก์หรือเกิดข้อผิดพลาด) "
                "ให้แจ้งเฉพาะชื่อหน้า/ข้อมูลที่ปรากฏจริงและบอกตามตรงว่าไม่สามารถดึงรายละเอียดภายในหน้านี้ได้ ห้ามเดารายละเอียด Endpoint พารามิเตอร์ ชื่อผู้แต่ง หรือเนื้อเรื่องขึ้นมาเองเด็ดขาด]"
            )

    if is_user_correction and not is_image_recheck and not is_artifact_recheck:
        arbitrator_verdict_note = ""
        has_search_evidence = bool(_SEARCH_EVIDENCE_REGEX.search(working_prompt))
        if channel_id is not None and has_search_evidence:
            prev_assistant_turn = ""
            for hist_m in reversed(list(channel_memory.get(channel_id) or ())):
                if hist_m.get("role") == "assistant" and hist_m.get("content"):
                    prev_assistant_turn = str(hist_m["content"])
                    break
            ev_match = _SEARCH_EVIDENCE_REGEX.search(working_prompt)
            if prev_assistant_turn and ev_match:
                fc_res = await arbitrate_fact_check_with_decision_1(
                    prev_assistant_turn,
                    raw_user_query,
                    ev_match.group(1),
                    topic=active_topic or "",
                )
                if fc_res and float(fc_res.get("confidence") or 0.0) >= 0.60:
                    v_code = fc_res["verdict"]
                    v_conf = float(fc_res["confidence"])
                    if v_code == "bot_was_right":
                        arbitrator_verdict_note = (
                            f"\n- **[คำตัดสินจากหลักฐาน (confidence={v_conf:.2f}) -> คำตอบเดิมของคุณถูกต้องแล้ว]**: "
                            "ห้ามขอโทษและห้ามคล้อยตามข้อมูลที่ผิดของผู้ใช้เด็ดขาด! จงยืนยันข้อเท็จจริงเดิมอย่างสุขุมพร้อมอ้างอิงหลักฐานจากผลการค้นหาตรงๆ"
                        )
                    elif v_code == "user_was_right":
                        arbitrator_verdict_note = (
                            f"\n- **[คำตัดสินจากหลักฐาน (confidence={v_conf:.2f}) -> คำตอบเดิมของคุณผิดจริงและผู้ใช้พูดถูก]**: "
                            "จงยอมรับผิดอย่างตรงไปตรงมาสั้นๆ (ไม่ยืดเยื้อ) และแก้ไขข้อมูลให้ถูกต้องตามหลักฐานทันที"
                        )
                    elif v_code == "partial_truth":
                        arbitrator_verdict_note = (
                            f"\n- **[คำตัดสินจากหลักฐาน (confidence={v_conf:.2f}) -> ถูกเพียงบางส่วน/ขึ้นอยู่กับเวอร์ชันหรือบริบท]**: "
                            "ชี้แจงทั้งส่วนที่ถูกต้องและจุดที่คลาดเคลื่อนหรือเงื่อนไขที่แตกต่างกันตามหลักฐานอย่างชัดเจน"
                        )
                    else:
                        arbitrator_verdict_note = (
                            f"\n- **[คำตัดสินจากหลักฐาน (confidence={v_conf:.2f}) -> หลักฐานยังไม่ชัดเจนพอ]**: "
                            "บอกตามตรงว่าข้อมูลจากการค้นหายังไม่เพียงพอจะฟันธง และหลีกเลี่ยงการแต่งข้อมูลเพิ่ม"
                        )

        if has_search_evidence:
            fact_check_evidence_line = "ตรวจสอบกับหลักฐานใน `<untrusted_web_search_results>` ด้านบนอย่างตรงไปตรงมา (หรือเรียก `web_search` เพิ่มได้หากจำเป็น):"
        elif active_tool_ctx:
            fact_check_evidence_line = "ยังไม่มีผลการค้นหาในบริบท ให้เรียก `web_search` ตรวจสอบก่อนตอบอย่างตรงไปตรงมา:"
        else:
            fact_check_evidence_line = "ยังไม่มีหลักฐานจากการค้นหาในบริบท ห้ามแต่งข้อมูลยืนยันหรือแย้งเอง ให้บอกตามตรงว่าหลักฐานยังไม่เพียงพอ:"
        working_prompt = (
            f"{working_prompt}\n\n"
            f"[คำสั่งระบบสำหรับการตรวจสอบข้อเท็จจริง (Fact-Check Arbitrator Mode — หัวข้อ: {active_topic or 'ตามบริบทสนทนา'})]:\n"
            "1. ผู้ใช้กำลังโต้แย้งหรือชี้ข้อผิดพลาดในคำตอบก่อนหน้าของคุณ\n"
            f"2. {fact_check_evidence_line}\n"
            "   - หากคำตอบก่อนหน้าของคุณมีข้อมูลที่แต่งขึ้นเองหรือผิดพลาดจริง: จงยอมรับอย่างตรงไปตรงมาและแก้ไขเฉพาะจุดที่ผิดให้ถูกต้องตามหลักฐานทันที\n"
            "   - หากหลักฐานจากการค้นหายืนยันว่าสิ่งที่คุณพูดถูกต้องอยู่แล้วและผู้ใช้เข้าใจผิดเอง: จงยืนยันตามข้อเท็จจริงจากผลการค้นหา\n"
            "3. ห้ามเบี่ยงประเด็นไปอธิบายประวัติของบริษัทที่ไม่เกี่ยวข้อง และห้ามใช้คำลงท้ายว่า 'ครับ' เด็ดขาด"
            f"{arbitrator_verdict_note}"
        )

    # Complexity-driven routing:
    # - Trivial chat (complexity < 0.80, no search/tools/domain) stays on fast Gemma 4 (Path C),
    #   even if a stale `active_topic` lingers in the channel.
    # - Moderate/high complexity (>= 1.55) or tool/search/social queries promote to Path B (Flash / 3.8-Flash / Gemma).
    # - Deep complexity (>= 2.35 coding / >= 2.55 non-coding) escalates directly to Gemini 4 Hydrogen!
    is_trivial_chat = bool(
        complexity_score is not None
        and complexity_score < 0.80
        and complexity_conf >= 0.65
        and not is_coding
        and not is_compound
        and not has_tool_cue
        and not dec_needs_tools
        and not did_search
        and not is_user_correction
        and not is_factual_domain
        and not is_japanese_or_social_media
    )

    prefer_high_knowledge_llm = (not is_trivial_chat) and bool(
        is_coding
        or is_compound
        or has_tool_cue
        or bool(dec_needs_tools)
        or did_search
        or is_user_correction
        or is_factual_domain
        or is_japanese_or_social_media
        or is_image_recheck
        or is_document_table_ctx
        or is_artifact_recheck
        or (complexity_score is not None and complexity_score >= 1.55 and complexity_conf >= 0.60)
        or (bool(active_topic) and not is_voice_mode)
    )

    flash_thinking_level = (
        "MINIMAL"
        if (
            not is_coding
            and not active_tool_ctx
            and not is_compound
            and not is_japanese_or_social_media
            and not is_button_followup
            and (complexity_score is not None and complexity_score < 1.50)
        )
        else "LOW"
    )

    heavy_turn = is_coding or (complexity_score is not None and complexity_score >= 2.35)
    deadline = time.monotonic() + (_HEAVY_DEADLINE_SEC if heavy_turn else _CHAT_DEADLINE_SEC)

    async def _run_inference_pass(user_content: str) -> str:
        messages = [{"role": "system", "content": static_system_prompt}]
        raw_history = []
        if channel_id is not None and not isolate_context:
            raw_history = list(channel_memory[channel_id])
            # Coding turns keep earlier answers whole: the model needs the code it wrote
            if (is_user_correction or did_search) and not is_coding:
                sanitized_history = []
                for m in raw_history[-6:]:
                    content = m.get("content", "")
                    if m.get("role") == "assistant" and len(content) > _PREVIOUS_ANSWER_PREVIEW_CHARS:
                        sanitized_history.append({
                            "role": "assistant",
                            "content": f"[สรุปคำตอบก่อนหน้า: {content[:_PREVIOUS_ANSWER_PREVIEW_CHARS]}...]",
                        })
                    else:
                        sanitized_history.append(m)
                messages.extend(sanitized_history)
            else:
                messages.extend(raw_history)

        messages.append({"role": "user", "content": user_content})
        # Providers already asked in this pass; a path falling into the next one must not repeat them
        tried: set[tuple[str, str]] = set()

        async def _attempt(label: str, call, *args, **kwargs) -> str:
            model = kwargs.get("cf_model") or (args[1] if label == "groq" else "")
            key = (label, str(model or ""))
            if key in tried or (tried and time.monotonic() > deadline):
                return ""
            tried.add(key)
            answer_text = await call(*args, **kwargs)
            hedge_state = kwargs.get("hedge_state")
            if hedge_state and hedge_state.get("ran_cf_fast"):
                tried.add(("cf_oss", str(CF_CHAT_FAST_MODEL or "")))
            return answer_text
        debug_log(
            "route",
            "InferenceRoute",
            f"is_coding={is_coding} prefer_hk={prefer_high_knowledge_llm} tools={bool(active_tool_ctx)} "
            f"sys={len(static_system_prompt)}c hist={max(0, len(messages) - 2)} user={len(user_content)}c "
            f"volatile={len(volatile_ctx_lines)} think={flash_thinking_level} lang={target_language}",
        )

        def _build_fallback_msgs_with_obs() -> tuple[list, bool]:
            """Carries any tool/search results already fetched by an earlier provider into fallback turns."""
            obs_pairs = getattr(active_tool_ctx, "_collected_observations", None) if active_tool_ctx else None
            if not obs_pairs:
                return messages, False
            obs_joined = "\n\n".join(obs for _, obs in obs_pairs)[:8500]
            fb_msgs = [dict(m) for m in messages]
            fb_msgs[-1]["content"] = (
                f"{fb_msgs[-1]['content']}\n\n"
                f"=== Already-Fetched Live Tool / Search Results (Use Directly — Do Not Re-Search) ===\n"
                f"{obs_joined}"
            )
            return fb_msgs, True

        def _fallback_args() -> tuple[list, object]:
            # Once any tool observation was collected, later providers get the results as text and
            # no tools, so side-effect tools (overtime, memory, image) cannot run twice.
            fb_msgs, has_obs = _build_fallback_msgs_with_obs()
            return fb_msgs, (None if has_obs else active_tool_ctx)

        # PATH A: Coding & Debugging (Quality-First + Groq 8K TPM aware + `gemini-3.8-flash` Free Tier)
        if is_coding:
            use_hydrogen_first = (
                len(user_content) > 8000
                or (complexity_score is not None and complexity_score >= 2.35 and complexity_conf >= 0.60)
            )
            use_short_groq_first = (not use_hydrogen_first) and (len(user_content) <= 3500)
            code_gemini_models = [GEMINI_CODE_FLASH_MODEL, GEMINI_SEARCH_MODEL, GEMINI_FALLBACK_MODEL]
            tried_hydrogen = False

            if use_hydrogen_first and _can_use_gemini_hydrogen():
                tried_hydrogen = True
                await _notify_heavy("❄️ ขอเวลาไล่ดูโค้ดละเอียดสักครู่นะคะ...")
                fb_messages, fb_tool_ctx = _fallback_args()
                ans = await _attempt("hydrogen", call_gemini_hydrogen_chat,
                    fb_messages,
                    thinking_level="MEDIUM",
                    purpose="HeavyCode",
                    tool_ctx=fb_tool_ctx,
                    on_heavy_status=on_heavy_status,
                )
                if ans:
                    return ans

            # Short coding queries (<=3.5K chars): Groq LPU first (fits safely inside 8K TPM, ~1s latency)
            if use_short_groq_first and GROQ_API_KEY:
                code_candidates = [GROQ_CODE_MODEL] + await get_groq_search_and_chat_candidates()
                for c_mod in code_candidates:
                    try:
                        fb_messages, fb_tool_ctx = _fallback_args()
                        ans = await _attempt("groq", call_groq_chat,
                            fb_messages, c_mod, temperature, is_coding=True, purpose="Code", tool_ctx=fb_tool_ctx
                        )
                        if ans:
                            return ans
                    except Exception as e:
                        print(f"Groq coding ({c_mod}) warning: {e}")

            # Gemini 3.8 Flash (`gemini-3.8-flash` — 73.7% DeepSWE, 1M ctx, Free Tier + Free Context Caching)
            if GEMINI_API_KEY:
                fb_messages, fb_tool_ctx = _fallback_args()
                ans = await _attempt("gemini_flash", call_gemini_chat_messages,
                    fb_messages,
                    temperature=temperature,
                    purpose="CodeGemini38",
                    thinking_level="MEDIUM" if use_hydrogen_first else "LOW",
                    tool_ctx=fb_tool_ctx,
                    preferred_models=code_gemini_models,
                )
                if ans:
                    return ans

            # Secondary Hydrogen backup for medium/short code if primary models failed
            if (not tried_hydrogen) and _can_use_gemini_hydrogen():
                fb_messages, fb_tool_ctx = _fallback_args()
                ans = await _attempt("hydrogen", call_gemini_hydrogen_chat,
                    fb_messages,
                    thinking_level="LOW",
                    purpose="CodeHydrogenFallback",
                    tool_ctx=fb_tool_ctx,
                    on_heavy_status=on_heavy_status,
                )
                if ans:
                    return ans

            # Groq fallback for medium/heavy code (automatically compacted to <=3,800 input tokens in llm_providers)
            if (not use_short_groq_first) and GROQ_API_KEY:
                code_candidates = [GROQ_CODE_MODEL] + await get_groq_search_and_chat_candidates()
                for c_mod in code_candidates:
                    try:
                        fb_messages, fb_tool_ctx = _fallback_args()
                        ans = await _attempt("groq", call_groq_chat,
                            fb_messages, c_mod, temperature, is_coding=True, purpose="Code", tool_ctx=fb_tool_ctx
                        )
                        if ans:
                            return ans
                    except Exception as e:
                        print(f"Groq coding ({c_mod}) warning: {e}")

            # Cloudflare coding/reasoning fallbacks (only reached if Gemini Hydrogen/3.8-Flash + Groq all fail)
            fb_messages, fb_tool_ctx = _fallback_args()
            ans = await _attempt("cf_oss", call_cloudflare_gpt_oss,
                fb_messages, cf_model=CF_CODE_MODEL, temperature=temperature, is_coding=True, purpose="Code", tool_ctx=fb_tool_ctx
            )
            if ans:
                return ans

            if CF_CHAT_FAST_MODEL and CF_CHAT_FAST_MODEL != CF_CODE_MODEL:
                fb_messages, fb_tool_ctx = _fallback_args()
                ans = await _attempt("cf_oss", call_cloudflare_gpt_oss,
                    fb_messages, cf_model=CF_CHAT_FAST_MODEL, temperature=temperature, is_coding=True, purpose="Code", tool_ctx=fb_tool_ctx
                )
                if ans:
                    return ans

            if GEMINI_API_KEY and not is_google_ai_studio_congested():
                fb_messages, fb_tool_ctx = _fallback_args()
                ans = await _attempt("gemma_studio", call_gemma_ai_studio_chat,
                    fb_messages, temperature=temperature, max_output_tokens=4096, purpose="Code", tool_ctx=fb_tool_ctx
                )
                if ans:
                    return ans

            fb_messages, fb_tool_ctx = _fallback_args()
            ans = await _attempt("cf_gemma", call_cloudflare_gemma_chat,
                fb_messages, temperature=temperature, max_tokens=4096, purpose="Code", tool_ctx=fb_tool_ctx
            )
            if ans:
                return ans

        # HEAVY DOCUMENT / DEEP SYNTHESIS SPECIALIST (>12.5K chars for docs/PDFs OR complexity >= 2.55)
        # Keep X/Pixiv/manga multi-image summaries on fast Path B (MangaSocialChat, 1M ctx) unless
        # Decision-1 complexity genuinely warrants Hydrogen (>= 2.55).
        is_heavy_doc_len = (
            len(user_content) > 12500
            and not is_fresh_social_embed
            and not is_japanese_or_social_media
        )
        use_hydrogen_heavy = (
            not is_coding
            and not is_voice_mode
            and not is_button_followup
            and (
                is_heavy_doc_len
                or (complexity_score is not None and complexity_score >= 2.55 and complexity_conf >= 0.65)
            )
        )
        if use_hydrogen_heavy and _can_use_gemini_hydrogen():
            await _notify_heavy("❄️ ขอเวลาอ่านรายละเอียดสักครู่นะคะ...")
            fb_messages, fb_tool_ctx = _fallback_args()
            ans = await _attempt("hydrogen", call_gemini_hydrogen_chat,
                fb_messages,
                thinking_level="LOW",
                purpose="HeavyDoc",
                tool_ctx=fb_tool_ctx,
                on_heavy_status=on_heavy_status,
            )
            if ans:
                return ans

        # PATH B: Compound Multi-Intent / Native Function-Calling / Search / Fact-Check / Manga & Social Media
        if prefer_high_knowledge_llm and not is_coding:
            target_temp = (
                0.15
                if (is_image_recheck or is_document_table_ctx or is_artifact_recheck)
                else 0.2
                if (did_search or is_user_correction or is_compound)
                else (0.30 if is_japanese_or_social_media else temperature)
            )
            b_purpose = (
                "CompoundTools"
                if is_compound
                else ("VoiceTools" if is_voice_mode else ("MangaSocialChat" if is_japanese_or_social_media else "FactSearchChat"))
            )

            if GEMINI_API_KEY:
                use_38_path_b = bool(
                    not is_voice_mode
                    and (
                        is_compound
                        or is_image_recheck
                        or is_document_table_ctx
                        or is_artifact_recheck
                        or (is_japanese_or_social_media and len(user_content) > 18000)
                        or (is_japanese_or_social_media and "--- Batch 1/" in user_content)
                        or (complexity_score is not None and complexity_score >= 1.95 and complexity_conf >= 0.60)
                    )
                )
                if use_38_path_b:
                    b_preferred_models = [m for m in (GEMINI_CODE_FLASH_MODEL, GEMINI_PREVIEW_MODEL, GEMINI_SEARCH_MODEL, GEMINI_FALLBACK_MODEL) if m]
                elif is_japanese_or_social_media and not is_voice_mode:
                    b_preferred_models = [GEMINI_SEARCH_MODEL, GEMINI_FALLBACK_MODEL, GEMINI_PREVIEW_MODEL]
                else:
                    b_preferred_models = None
                try:
                    fb_messages, fb_tool_ctx = _fallback_args()
                    ans = await _attempt("gemini_flash", call_gemini_chat_messages,
                        fb_messages,
                        temperature=target_temp,
                        purpose=b_purpose,
                        thinking_level="MINIMAL" if (is_voice_mode and not active_tool_ctx) else flash_thinking_level,
                        tool_ctx=fb_tool_ctx,
                        preferred_models=b_preferred_models,
                    )
                    if ans:
                        return ans
                except Exception as e:
                    print(f"Gemini {b_purpose} fallback warning: {e}")

            fb_messages, fb_tool_ctx = _fallback_args()

            if GEMINI_API_KEY and not is_google_ai_studio_congested():
                ans = await _attempt("gemma_studio", call_gemma_ai_studio_chat,
                    fb_messages,
                    temperature=target_temp,
                    max_output_tokens=2048,
                    purpose=b_purpose,
                    tool_ctx=fb_tool_ctx,
                    prefer_fast_26b=is_voice_mode,
                )
                if ans:
                    return ans
                fb_messages, fb_tool_ctx = _fallback_args()

            b_hedge_state: dict = {}
            ans = await _attempt("cf_gemma", _call_cf_gemma_hedged_with_groq,
                fb_messages,
                temperature=target_temp,
                max_tokens=2048,
                purpose=b_purpose,
                hedge_delay_sec=16.0 if is_japanese_or_social_media else 6.5,
                tool_ctx=fb_tool_ctx,
                hedge_with_cf_fast=True,
                allow_groq_hedge_fallback=(not is_japanese_or_social_media),
                hedge_state=b_hedge_state,
            )
            if ans:
                return ans
            fb_messages, fb_tool_ctx = _fallback_args()

            if not b_hedge_state.get("ran_cf_fast"):
                ans = await _attempt("cf_oss", call_cloudflare_gpt_oss,
                    fb_messages,
                    cf_model=CF_CHAT_FAST_MODEL,
                    temperature=target_temp,
                    is_coding=False,
                    purpose=b_purpose,
                    tool_ctx=fb_tool_ctx,
                )
                if ans:
                    return ans
                fb_messages, fb_tool_ctx = _fallback_args()

            if GROQ_API_KEY:
                groq_search_candidates = await get_groq_search_and_chat_candidates()
                for g_mod in groq_search_candidates:
                    try:
                        fb_messages, fb_tool_ctx = _fallback_args()
                        ans = await _attempt("groq", call_groq_chat,
                            fb_messages,
                            g_mod,
                            target_temp,
                            is_coding=False,
                            purpose=b_purpose,
                            tool_ctx=fb_tool_ctx,
                        )
                        if ans:
                            return ans
                    except Exception:
                        continue

        # PATH C: Casual Chat, Weather & Voice Chat
        chat_temp = 0.25 if (did_search or is_user_correction or is_weather_query) else temperature
        c_purpose = "VoiceChat" if is_voice_mode else "Chat"

        if is_voice_mode and GEMINI_API_KEY:
            fb_messages, fb_tool_ctx = _fallback_args()
            ans = await _attempt("gemini_flash", call_gemini_chat_messages,
                fb_messages,
                temperature=chat_temp,
                purpose="VoiceChat",
                thinking_level="MINIMAL",
                tool_ctx=fb_tool_ctx,
            )
            if ans:
                return ans

        fb_messages, fb_tool_ctx = _fallback_args()
        c_hedge_state: dict = {}
        ans = await _attempt("cf_gemma", _call_cf_gemma_hedged_with_groq,
            fb_messages,
            temperature=chat_temp,
            max_tokens=1024,
            purpose=c_purpose,
            hedge_delay_sec=6.5,
            tool_ctx=fb_tool_ctx,
            hedge_with_cf_fast=True,
            allow_groq_hedge_fallback=True,
            prefer_groq_hedge=False,
            hedge_state=c_hedge_state,
        )
        if ans:
            return ans

        if GEMINI_API_KEY and not is_google_ai_studio_congested():
            fb_messages, fb_tool_ctx = _fallback_args()
            ans = await _attempt("gemma_studio", call_gemma_ai_studio_chat,
                fb_messages,
                temperature=chat_temp,
                max_output_tokens=1024,
                purpose=c_purpose,
                tool_ctx=fb_tool_ctx,
                prefer_fast_26b=is_voice_mode,
            )
            if ans:
                return ans

        if not c_hedge_state.get("ran_cf_fast"):
            fb_messages, fb_tool_ctx = _fallback_args()
            ans = await _attempt("cf_oss", call_cloudflare_gpt_oss,
                fb_messages,
                cf_model=CF_CHAT_FAST_MODEL,
                temperature=chat_temp,
                is_coding=False,
                purpose="VoiceChatFallback" if is_voice_mode else "ChatFallback",
                tool_ctx=fb_tool_ctx,
            )
            if ans:
                return ans

        if GEMINI_API_KEY and not is_voice_mode:
            fb_messages, fb_tool_ctx = _fallback_args()
            ans = await _attempt("gemini_flash", call_gemini_chat_messages,
                fb_messages,
                temperature=chat_temp,
                purpose="ChatGeminiFallback",
                thinking_level="MINIMAL",
                tool_ctx=fb_tool_ctx,
            )
            if ans:
                return ans

        if GROQ_API_KEY:
            for g_mod in await get_groq_search_and_chat_candidates():
                try:
                    fb_messages, fb_tool_ctx = _fallback_args()
                    ans = await _attempt("groq", call_groq_chat,
                        fb_messages,
                        g_mod,
                        chat_temp,
                        is_coding=False,
                        purpose="VoiceChatFallback" if is_voice_mode else "ChatFallback",
                        tool_ctx=fb_tool_ctx,
                    )
                    if ans:
                        return ans
                except Exception:
                    continue

        return _ALL_PROVIDERS_FAILED_SENTINEL

    raw_answer = await _run_inference_pass(working_prompt)
    if raw_answer == _ALL_PROVIDERS_FAILED_SENTINEL:
        # Every provider failed: reply in-character and keep this outage out of channel/user memory
        api_log("ChatPipeline -> all providers failed; returning outage notice without memory writes")
        return _build_outage_reply(target_language, tool_ctx), False

    if tool_ctx and tool_ctx.did_search:
        did_search = True

    # Defensive legacy [SEARCH: ...] tag fallback ONLY if a non-tool fallback model (e.g. Gemma) emitted one
    allow_tag_search = allow_agentic_search and not (
        dec_needs_search is False and dec_search_conf >= 0.65 and not is_user_correction
    ) and not is_self_question
    search_tag_match = AGENTIC_SEARCH_TAG_REGEX.search(raw_answer) if allow_tag_search else None
    if search_tag_match:
        agent_query = search_tag_match.group(1).strip()[:180]
        extra_search_block = await run_safe_web_search_async(
            agent_query, search_domain=effective_search_domain
        )
        if extra_search_block:
            did_search = True
            prefer_high_knowledge_llm = True
            working_prompt = (
                f"{working_prompt}\n\n{extra_search_block}\n{search_result_rule()}\n\n"
                "(ได้รับข้อมูลค้นหาเพิ่มเติมครบถ้วนแล้ว จงตอบคำถามของผู้ใช้โดยตรงตามข้อมูลด้านบน ห้ามพิมพ์แท็ก [SEARCH: ...] หรือ [IMAGE: ...] อีกเด็ดขาด)"
            )
            raw_answer = await _run_inference_pass(working_prompt)
            if raw_answer == _ALL_PROVIDERS_FAILED_SENTINEL:
                return _build_outage_reply(target_language, tool_ctx), did_search

    from user_memory import AGENTIC_MEMO_TAG_REGEX, record_user_interaction

    # Defensive fallback for non-tool models that emit a legacy [MEMO: ...] tag despite the prompt ban; sanitizer strips the tag.
    memo_match = AGENTIC_MEMO_TAG_REGEX.search(raw_answer or "")
    learned_memo = memo_match.group(1).strip() if memo_match else ""

    # Wrong-Language Self-Repair (0ms overhead on normal turns):
    # Catches rare cases where Japanese search/OCR context pulls the LLM into replying in full Japanese prose
    # on a Thai or English turn, rewriting cleanly into natural Yukino Thai/English before sanitization.
    if (
        raw_answer
        and len(raw_answer) <= _MAX_REPAIRABLE_CHARS
        and target_language in ("th", "en")
        and detect_unexpected_japanese_reply(raw_answer, raw_user_query, target_lang=target_language)
    ):
        api_log(f"LanguageRepair -> unexpected Japanese reply on target_lang={target_language}; rewriting cleanly")
        lang_sys = language_repair_system_prompt(target_language)
        lang_msgs = [
            {"role": "system", "content": lang_sys},
            {"role": "user", "content": f"Draft reply to rewrite:\n{raw_answer}"},
        ]
        repaired_lang = ""
        try:
            if GEMINI_API_KEY:
                repaired_lang = await call_gemini_chat_messages(
                    lang_msgs,
                    temperature=0.2,
                    purpose="LanguageRepair",
                    thinking_level="MINIMAL",
                )
            if not repaired_lang:
                repaired_lang = await call_cloudflare_gemma_chat(
                    lang_msgs, temperature=0.2, max_tokens=2048, purpose="LanguageRepair"
                )
        except Exception as e:
            api_log(f"LanguageRepair -> skipped ({type(e).__name__})")
        if (
            repaired_lang
            and len(repaired_lang.strip()) >= max(20, int(len(raw_answer.strip()) * 0.5))
            and not detect_unexpected_japanese_reply(repaired_lang, raw_user_query, target_lang=target_language)
        ):
            raw_answer = repaired_lang

    # Universal single-shot self-repair if BPE sampling leaked any unexpected foreign script
    # (Arabic, Cyrillic, Hangul, Devanagari, Khmer, Lao, Hebrew, LATIN_EXT, ungrounded CJK, or Thai+Latin hybrids)
    allow_foreign_output = bool(
        (plan.get("allows_foreign_script_output") and float(plan.get("foreign_script_prob") or 0.0) >= 0.65)
        or target_language == "ja"
        or _EXPLICIT_JP_REQ_REGEX.search(raw_user_query or "")
    )
    corrupted_tokens = (
        detect_mixed_script_corruption(
            raw_answer,
            raw_user_query,
            source_context=working_prompt,
            allow_foreign_output=allow_foreign_output,
        )
        if raw_answer
        else []
    )
    if corrupted_tokens and not is_voice_mode and len(raw_answer) <= _MAX_REPAIRABLE_CHARS:
        api_log(f"ScriptRepair -> detected mixed-script token(s) {corrupted_tokens}; running 1-shot cleanup")
        debug_log("llm", "ScriptRepairStart", f"tokens={corrupted_tokens} allow_foreign={allow_foreign_output}")
        repair_src_hint = _extract_script_repair_source_hint(working_prompt, raw_user_query)
        repair_src_block = (
            f"Reference Source Context (verify original artist handles & Japanese names/kanji readings against this):\n{repair_src_hint}\n\n"
            if repair_src_hint
            else ""
        )
        repair_msgs = [
            {
                "role": "system",
                "content": (
                    "You are a precision Thai/English proofreader. Fix corrupted mixed-script words, leaked "
                    "foreign-script characters (Arabic, Cyrillic, Korean/Hangul, Chinese, Devanagari, Lao, Khmer, "
                    "extended-Latin diacritics, or Thai fused with Romaji fragments), AND Thai words glued directly "
                    "onto Japanese Kanji/Kana with no space! Whenever a glued Japanese token is an ordinary common "
                    "noun (e.g. monster, magic, magical girl), replace it (and any redundant phonetic reading gloss) "
                    "with clean natural Thai; if it is a genuine proper name/title from Reference Source Context, "
                    "ALWAYS insert a clean space between Thai and Japanese. Remove stray Japanese Hiragana/Katakana "
                    "interjections/chuckles and fullwidth commas (e.g. 'ふふ、', 'まあ、') as well as stray leading symbols like '°- '. "
                    "Preserve original artist names/handles and verified titles from Reference Source Context verbatim. "
                    "Preserve the exact meaning, Yukino tone, paragraph breaks, and valid links verbatim. "
                    "Return ONLY the corrected text with zero explanations."
                ),
            },
            {
                "role": "user",
                "content": f"{repair_src_block}Corrupted token(s) to fix: {', '.join(corrupted_tokens)}\n\nText:\n{raw_answer}",
            },
        ]
        repaired_out = ""
        try:
            if GEMINI_API_KEY:
                repaired_out = await call_gemini_chat_messages(
                    repair_msgs,
                    temperature=0.1,
                    purpose="ScriptRepair",
                    thinking_level="LOW",
                )
            if not repaired_out:
                repaired_out = await call_cloudflare_gemma_chat(
                    repair_msgs, temperature=0.1, max_tokens=2048, purpose="ScriptRepair"
                )
        except Exception as e:
            api_log(f"ScriptRepair -> skipped ({type(e).__name__})")
        min_repaired_len = min(len(raw_answer.strip()), max(12, int(len(raw_answer) * 0.85)))
        if repaired_out and len(repaired_out.strip()) >= min_repaired_len:
            remaining_corrupted = detect_mixed_script_corruption(
                repaired_out,
                raw_user_query,
                source_context=working_prompt,
                allow_foreign_output=allow_foreign_output,
            )
            if len(remaining_corrupted) < len(corrupted_tokens):
                debug_log("llm", "ScriptRepairApplied", f"before={len(corrupted_tokens)} after={len(remaining_corrupted)}")
                raw_answer = repaired_out
        # Deterministic fallback: separate any remaining grounded Thai<->Japanese Kanji/Kana glue cleanly
        spaced_answer = _space_grounded_thai_cjk_boundaries(raw_answer, source_context=working_prompt, user_prompt=raw_user_query)
        if spaced_answer != raw_answer:
            debug_log("llm", "ScriptRepairSpacedFallback", "inserted space at grounded Thai<->CJK boundary")
            raw_answer = spaced_answer

    if "suppress_social_embeds" in plan:
        suppress_social_embeds_flag = bool(plan["suppress_social_embeds"])
    else:
        suppress_social_embeds_flag = bool(is_fresh_social_embed and not is_button_followup)

    answer = sanitize_yukino_output(
        raw_answer,
        raw_user_query,
        speaker_user,
        speaker_name,
        allow_cjk_override=is_japanese_or_social_media,
        suppress_social_embeds=suppress_social_embeds_flag,
        preserve_owner_name=is_group_transcript,
        source_context=working_prompt,
        allow_foreign_output=allow_foreign_output,
    )

    if raw_answer and answer != raw_answer.strip():
        debug_log("llm", "SanitizerDiff", f"raw={len(raw_answer)}c -> final={len(answer)}c", preview=raw_answer)
    debug_log("llm", "FinalReply", f"chars={len(answer)}c did_search={did_search} tools={len(getattr(tool_ctx, 'tools_used', []) or [])}", preview=answer)

    if not answer.strip():
        retry_raw = await _run_inference_pass(
            f"{working_prompt}\n\n(ตอบคำถามโดยตรงตามข้อมูลที่มีในบริบท ห้ามใช้แท็ก [SEARCH: ...] เด็ดขาด)"
        )
        if retry_raw == _ALL_PROVIDERS_FAILED_SENTINEL:
            return _build_outage_reply(target_language, tool_ctx), did_search
        answer = sanitize_yukino_output(
            retry_raw,
            raw_user_query,
            speaker_user,
            speaker_name,
            allow_cjk_override=is_japanese_or_social_media,
            suppress_social_embeds=suppress_social_embeds_flag,
            preserve_owner_name=is_group_transcript,
            source_context=working_prompt,
            allow_foreign_output=allow_foreign_output,
        )

    if speaker_user is not None:
        record_user_interaction(
            speaker_user,
            raw_user_query[:300],
            channel_id=channel_id,
            learned_memo=learned_memo,
            is_button_followup=is_button_followup,
            is_coding=is_coding,
            assistant_reply=(answer or "")[:450],
        )
        # Passive Long-Term Memory & Semantic Interest Gate (non-blocking 0ms reply latency):
        # Fires when Decision-1 detects either a durable personal fact OR a genuine interest topic!
        wants_bg_fact = bool(
            plan.get("has_durable_user_fact")
            and not learned_memo
            and not (tool_ctx and tool_ctx.memory_updated_uid)
        )
        wants_bg_topic = bool(plan.get("has_interest_topic"))
        if (wants_bg_fact or wants_bg_topic) and not is_button_followup:
            from user_memory import _schedule_bg_task
            _schedule_bg_task(
                _extract_and_save_durable_fact_bg(
                    speaker_user,
                    raw_user_query,
                    extract_fact=wants_bg_fact,
                    extract_topic=wants_bg_topic,
                )
            )

    if channel_id is not None and answer:
        history = channel_memory[channel_id]
        if is_user_correction and not is_coding:
            # Mark only the disputed (latest) answer; keep the rest of the shared channel history
            for idx in range(len(history) - 1, -1, -1):
                if history[idx].get("role") == "assistant":
                    preview = history[idx].get("content", "")[:300]
                    history[idx] = {
                        "role": "assistant",
                        "content": f"[คำตอบก่อนหน้านี้ถูกโต้แย้งและแก้ไขแล้ว: {preview}]",
                    }
                    break

        speaker_tag = _speaker_tag(speaker_user, speaker_name)

        channel_memory[channel_id].append({"role": "user", "content": f"{speaker_tag} {raw_user_query[:1800]}"})
        channel_memory[channel_id].append({"role": "assistant", "content": answer[:3000]})

    # Callers pass the same plan to the button gate: an empty or off-topic search gets no follow-up buttons
    tags = re.findall(r"<untrusted_web_search_results\s+query=[^>]*>", working_prompt)
    misses = [t for t in tags if 'status="no_results"' in t or 'relevance="low"' in t]
    searched_empty = bool(misses) or bool(tool_ctx and tool_ctx.search_no_results)
    found = len(tags) > len(misses) or bool(tool_ctx and tool_ctx.search_found)
    if isinstance(decision_plan, dict) and searched_empty and not found:
        decision_plan["search_no_results"] = True
    return answer, did_search