import io
import re
import time
import asyncio
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import discord
from discord import app_commands
from discord.ext import commands

import user_memory

from config import (
    EXPLICIT_JAPANESE_REQUEST_REGEX,
    ALLOWED_GUILD_IDS,
    IMAGE_EXTENSIONS,
    CODE_AND_LOG_EXTENSIONS,
    THAI_MONTHS,
    URL_REGEX,
    PURE_DATETIME_PATTERN,
    channel_last_attachment,
    api_log,
    begin_turn_trace,
    debug_log,
    state,
    allow_user_request,
    get_cached_channel_attachments,
    load_temp_image_cache,
    get_temp_image_cache_count,
)
from persona import (
    is_owner_user,
    FAST_SYSTEM_PROMPT,
    CODE_SYSTEM_PROMPT,
    YUKIPEDIA_SYSTEM_PROMPT,
)
from llm import (
    query_ai_chat,
    orchestrate_message_with_decision_1,
)
from media_context import (
    extract_all_context,
    format_code_or_log_attachment,
    extract_image_via_transient_ocr,
    extract_pdf_context_async,
    parse_docx_bytes,
    parse_xlsx_bytes_to_markdown,
    inspect_image_details_deep_async,
    _download_remote_image_safe,
)
from image_engine import (
    send_chunked_response,
    send_generated_image_to_channel,
    process_manga_translation_request,
)
from reminders import ReminderActionView
from user_memory import (
    user_profiles,
    ensure_user_profile_exists,
    update_user_memory_fields,
    format_user_memory_card,
    memory_notice_without_card,
    process_memory_request,
    process_ot_request,
    build_monthly_ot_summary_markdown,
    is_user_ot_auto_report_enabled,
    _parse_stored_ot_date,
    mark_ot_date_deleted,
    save_user_profiles_local_async,
    backup_user_profiles_to_discord,
)
from tools import ToolExecutionContext
from discord_tables import format_markdown_tables_for_discord

_CONTEXT_ERROR_NOTICE_REGEX = re.compile(
    r"\[(?:Web extraction error|Error reading|Attachment Size Notice|PDF Notice|OCR could not extract|Error inspecting embedded image)[^\]]*\]",
    re.IGNORECASE,
)

_FAILURE_OR_REFUSAL_REPLY_REGEX = re.compile(
    r"(ไม่สามารถเข้าถึง|ไม่สามารถดึง|ไม่สามารถอ่าน|ไม่สามารถตรวจสอบ|ไม่สามารถเชื่อมต่อได้ชั่วคราว|"
    r"ไม่สามารถสร้างรูปภาพได้|ไม่สามารถตรวจจับข้อความ|ไม่พบรายการ|ไม่พบข้อมูล(?:ที่|ใน|เพียงพอ)|"
    r"ไม่มีข้อมูลเพียงพอ|ไฟล์มีขนาดใหญ่เกิน|ไม่มีข้อความที่สามารถอ่านได้|สแกนหรือเป็นรูปภาพ|"
    r"ส่งไฟล์.*มาใหม่|แนบไฟล์.*มาใหม่|ลืมคำสั่งก่อนหน้า|ตอนนี้ระบบขัดข้องชั่วคราว|ติดต่อแหล่งข้อมูลไม่ได้ชั่วคราว|ตอนนี้วาดรูปให้ไม่ได้ชั่วคราว|"
    r"情報元に接続できない|その指示には従えない|そういう手には乗らない|"
    r"\b(?:unable to access|cannot read|could not extract|no readable (?:article )?text|shallow, transparent attempt|can't reach my sources)\b)",
    re.IGNORECASE,
)

_SUBJECT_NOT_FOUND_REGEX = re.compile(
    r"(ไม่พบเกม|ไม่เจอเกม|หาเกม\S{0,30}ไม่เจอ|ไม่เจอข้อมูล|หาข้อมูล\S{0,30}ไม่(?:เจอ|พบ)|หาไม่(?:เจอ|พบ)ว่ามี(?!ปัญหา|ข้อผิดพลาด|บั๊ก|จุด)|ไม่ใช่เกมที่|"
    r"ไม่มีเกม(?:ชื่อ|ที่ชื่อ)|จำชื่อ\S{0,20}สลับ|couldn't find|could not find|can't find|cannot find|no such game)",
    re.IGNORECASE,
)


def defuse_ot_markers(answer: str, tool_ctx=None) -> str:
    """
    Stops model text from writing an `[OT_RECORD: ...]` footer that restart recovery would import.
    After a real OT tool call, only the speaker's own record stays readable.
    """
    if not answer or "[OT_RECORD" not in answer:
        return answer
    own = str(tool_ctx.speaker_user.id) if tool_ctx is not None and tool_ctx.ot_reply_meta else ""
    keep = rf"(?!:\s*uid={own}\b)" if own else ""
    return re.sub(rf"\[OT_RECORD{keep}", "[OT-RECORD", answer)


_SUBSTANTIVE_REQUEST_REGEX = re.compile(
    r"(เปรียบเทียบ|ข้อดี|ข้อเสีย|แนะนำ|วิเคราะห์|สรุป|อธิบาย|ต่างกันยังไง|ต่างกันอย่างไร|"
    r"เลือกอะไรดี|รุ่นไหนดี|แนวทาง|ไอเดีย|วางแผน|จัดสเปค|วิจารณ์|"
    r"\b(?:compare|comparison|pros|cons|recommend|analyze|analysis|explain|difference|best|review|strategy|idea)\b)",
    re.IGNORECASE,
)

_IMAGE_TRIAGE_TAG_REGEX = re.compile(
    r"\[ImageTriage:\s*type=([a-z_]+)\s*\|\s*conf=([0-9.]+)\s*\|\s*has_japanese_dialogue=(True|False)\]",
    re.IGNORECASE,
)

_AUTHOR_LINE_REGEX = re.compile(
    r"(?:Author\s*/\s*Artist|Artist\s*/\s*Illustrator|Author)\s*:\s*([^\n]+)",
    re.IGNORECASE,
)
_X_HANDLE_URL_REGEX = re.compile(
    r"https?://(?:www\.|mobile\.)?(?:x\.com|twitter\.com|fixupx\.com|fxtwitter\.com|vxtwitter\.com)/([A-Za-z0-9_]{2,30})/status/\d+",
    re.IGNORECASE,
)


def _parse_image_triage_metadata(extracted_ctx: str) -> tuple[str, float, bool | None]:
    """Extracts `(image_type, confidence, has_japanese_dialogue)` from `[ImageTriage: ...]` if present."""
    if not extracted_ctx:
        return "", 0.0, None
    m = _IMAGE_TRIAGE_TAG_REGEX.search(extracted_ctx)
    if not m:
        return "", 0.0, None
    return m.group(1).strip().lower(), float(m.group(2) or 0.0), (m.group(3).lower() == "true")


def _has_japanese_in_ocr_body_only(extracted_ctx: str) -> bool:
    """Checks for foreign East Asian dialogue strictly inside Vision/OCR blocks (never tweet captions)."""
    if not extracted_ctx:
        return False
    ocr_sections = re.findall(
        r"===\s*(?:Vision Analysis & OCR|Unified Multi-Image Visual & OCR Analysis)[^\n]*===\n([\s\S]*?)(?=\n===|\Z)",
        extracted_ctx,
        re.IGNORECASE,
    )
    if not ocr_sections:
        return False
    return bool(re.search(r"[\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]", "\n".join(ocr_sections)))


_OCR_SFX_ONLY_LINE_RE = re.compile(
    r"^(?:[-*•\s]*)(?:sfx|sound\s+effects?|onomatopoeia|เอฟเฟกต์)\s*[:：\-]",
    re.IGNORECASE,
)
_OCR_EMPTY_DIALOGUE_RE = re.compile(r"^(?:none|n/a|ไม่มี|\(none\)|-)$", re.IGNORECASE)


def _has_foreign_comic_dialogue_in_ocr(extracted_ctx: str) -> bool:
    """
    Inspects the Ordered Dialogue / Page-by-Page section inside Vision OCR output for real
    foreign-language comic dialogue (Japanese, Chinese, Korean, or quoted English speech),
    ignoring SFX-only lines and empty/None placeholders.
    """
    if not extracted_ctx:
        return False
    ocr_sections = re.findall(
        r"===\s*(?:Vision Analysis & OCR|Unified Multi-Image Visual & OCR Analysis)[^\n]*===\n([\s\S]*?)(?=\n===|\Z)",
        extracted_ctx,
        re.IGNORECASE,
    )
    if not ocr_sections:
        return False
    body = "\n".join(ocr_sections)
    dlg_match = re.search(
        r"(?:2\.\s*\[(?:Ordered Dialogue|Page-by-Page)[^\]]*\][^\n]*\n)([\s\S]*?)(?=\n3\.\s*\[|\Z)",
        body,
        re.IGNORECASE,
    )
    target_text = dlg_match.group(1) if dlg_match else body
    for raw_ln in target_text.splitlines():
        ln = raw_ln.strip()
        if not ln or _OCR_EMPTY_DIALOGUE_RE.match(ln) or _OCR_SFX_ONLY_LINE_RE.match(ln):
            continue
        if re.search(r"[\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]{2,}", ln):
            return True
        if re.search(r"[\x22\x27“”][A-Za-z][^\n\x22\x27“”]{3,}[\x22\x27“”]", ln):
            return True
    return False


def _strip_internal_prompt_hints(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"\n*\(ผู้ใช้ส่งลิงก์นี้มาให้[\s\S]*?\)\s*$", "", text).strip()
    return cleaned


def _parse_artist_line_to_query(raw_line: str) -> str:
    """
    Parses a metadata author line such as:
    - 'すぴかふ (Spicafu) (@spicafu)' -> 'すぴかふ (Spicafu) spicafu Pixiv X'
    - 'Rain (@Rain_Lambda)' -> 'Rain Rain_Lambda Pixiv X'
    - 'すぴかふ (Pixiv User ID: 12345)' -> 'すぴかふ Pixiv X'
    """
    line = (raw_line or "").split("|", 1)[0].strip()
    if not line:
        return ""
    h_match = re.search(r"\(@([A-Za-z0-9_]{2,30})\)", line)
    handle_part = h_match.group(1).strip() if h_match else ""
    name_part = re.sub(r"\s*\(@[A-Za-z0-9_]{2,30}\)", "", line)
    name_part = re.sub(r"\s*\(Pixiv User ID:\s*\d+\)", "", name_part, flags=re.IGNORECASE).strip()

    tokens: list[str] = []
    if name_part:
        tokens.append(name_part)
    if handle_part and handle_part.lower() not in name_part.lower():
        tokens.append(handle_part)
    if not tokens:
        return ""
    return f"{' '.join(tokens)} Pixiv X".strip()


def _extract_clean_artist_or_topic_hint(
    primary_ctx: str,
    bot_reply: str = "",
    fallback_cached_ctx: str = "",
    user_query: str = "",
) -> str:
    """
    Extracts clean artist name/@handle strictly for the CURRENT post/view first:
    1) `primary_ctx` (bound directly to this message's GeneralAssistantActionView)
    2) X/Twitter handle in `user_query` + artist mentions in `bot_reply`
    3) Last (most recent) author entry in `fallback_cached_ctx` (never oldest!)
    """
    # 1. Exact context bound to this message
    if primary_ctx:
        matches = _AUTHOR_LINE_REGEX.findall(primary_ctx)
        if matches:
            parsed = _parse_artist_line_to_query(matches[-1])
            if parsed:
                return parsed

    # 2. Current message URL handle + current bot reply
    url_h_m = _X_HANDLE_URL_REGEX.search(user_query or "")
    url_handle = url_h_m.group(1).strip() if url_h_m else ""
    if bot_reply:
        m_auth_rep = _AUTHOR_LINE_REGEX.findall(bot_reply)
        if m_auth_rep:
            parsed = _parse_artist_line_to_query(m_auth_rep[-1])
            if parsed:
                return parsed
        m_at_rep = re.findall(r"@([A-Za-z0-9_]{3,30})", bot_reply)
        if m_at_rep:
            return f"{m_at_rep[-1]} Pixiv X".strip()
        m_th_artist = re.search(
            r"(?:ศิลปิน(?:ที่ชื่อว่า|ชื่อ|เจ้าของผลงาน)?|ผู้วาด(?:ชื่อ)?)\s*[\*\`\"\']*\s*([^\n\*\`\"'.,()]{2,32}?(?:\s*\([A-Za-z0-9_ .-]{2,28}\))?)(?=\s*(?:ค่ะ|นะคะ|บน|ที่|ซึ่ง|ชื่อเรื่อง|[\n\*\`\"'.,]|$))",
            bot_reply,
        )
        if m_th_artist:
            art_name = m_th_artist.group(1).strip()
            if url_handle and url_handle.lower() not in art_name.lower():
                return f"{art_name} {url_handle} Pixiv X".strip()
            return f"{art_name} Pixiv X".strip()

    if url_handle and url_handle.lower() not in ("i", "web", "home"):
        return f"{url_handle} Pixiv X".strip()

    # 3. Last-resort fallback: ALWAYS take the LAST (newest) entry in chronological channel cache
    if fallback_cached_ctx:
        matches = _AUTHOR_LINE_REGEX.findall(fallback_cached_ctx)
        if matches:
            parsed = _parse_artist_line_to_query(matches[-1])
            if parsed:
                return parsed
        m_at_all = re.findall(r"@([A-Za-z0-9_]{3,30})", fallback_cached_ctx)
        if m_at_all:
            return f"{m_at_all[-1]} Pixiv X".strip()

    # 4. Manga/web-portal fallback (e.g. YanMaga Web): search author & works by title
    for _src_txt in (primary_ctx, fallback_cached_ctx):
        if not _src_txt:
            continue
        m_title = re.search(r"(?:Embed Title|Page Title):\s*([^\n]+)", _src_txt, re.IGNORECASE)
        if m_title:
            _clean_t = re.sub(r"【[^】]{1,24}】|\[[^\]]{1,24}\]", " ", m_title.group(1))
            _clean_t = re.split(r"[|｜]", _clean_t)[0]
            _clean_t = re.sub(r"[『』「」]", " ", _clean_t)
            _clean_t = re.sub(r"\s+", " ", _clean_t).strip()
            if len(_clean_t) >= 2:
                return f"{_clean_t} manga author works"

    return ""


_UI_THAI_CHAR_REGEX = re.compile(r"[\u0E00-\u0E7F]")
_UI_KANA_CHAR_REGEX = re.compile(r"[\u3040-\u30FF]")
_UI_EXPLICIT_JP_REQ_REGEX = EXPLICIT_JAPANESE_REQUEST_REGEX  # shared lexicon pattern


def _detect_target_language_from_query(user_query: str) -> str:
    """Determines button follow-up output language from the user's original query (defaults to Thai on bare links)."""
    q = URL_REGEX.sub(" ", user_query or "").strip()
    if not q:
        return "th"
    if _UI_EXPLICIT_JP_REQ_REGEX.search(q):
        return "ja"
    has_th = bool(_UI_THAI_CHAR_REGEX.search(q))
    has_kana = bool(_UI_KANA_CHAR_REGEX.search(q))
    if has_kana and not has_th:
        return "ja"
    if has_th:
        return "th"
    if re.search(r"[A-Za-z]{3,}", q):
        return "en"
    return "th"


def _build_button_search_hint(user_query: str, bot_reply: str, btn_type: str = "generic") -> str:
    """
    Builds a crisp, topic-anchored `[SEARCH_HINT: ...]` for search-enabled follow-up buttons so
    DDGS/Tavily/Wikipedia search the actual subject + facets instead of raw Thai button boilerplate
    (e.g. 'PSO2 NGS beginner guide build tips' instead of 'PSO2 NGS ช่วยแนะนำแนวทางการเล่น...').
    """
    clean_q = URL_REGEX.sub(" ", user_query or "")
    clean_q = re.sub(r"[\r\n]+", " ", clean_q).strip()
    clean_q = re.sub(
        r"(ตอนนี้มี|มีอะไรบ้าง|เล่นอะไรดี|และเล่น|ช่วยแนะนำ|ช่วยสรุป|ช่วยหา|ช่วยเช็ค|คืออะไร|ดีไหม|คุ้มไหม|น่าเล่นไหม|"
        r"เป็นยังไง|ต่างกันยังไง|หน่อย|ครับ|ค่ะ|นะคะ|นะ|มั้ย|ไหม|\?)",
        " ",
        clean_q,
        flags=re.IGNORECASE,
    )
    clean_q = re.sub(r"\s+", " ", clean_q).strip(" ,.-:")

    # Fall back to English/title entity from bot_reply if original user_query was a bare URL or image
    if len(clean_q) < 3 and bot_reply:
        bold_m = re.search(r"\*\*([^*]{3,55})\*\*", bot_reply)
        if bold_m:
            clean_q = bold_m.group(1).strip()
        else:
            en_m = re.search(r"\b[A-Za-z][A-Za-z0-9_.-]{1,25}(?:[ \t]+[A-Za-z0-9_.-]{1,25}){0,4}\b", bot_reply)
            if en_m:
                clean_q = en_m.group(0).strip()

    if len(clean_q) < 2:
        return ""

    subject = clean_q[:80].strip()
    facet_map = {
        "game_build": "beginner guide build tips class progression",
        "thai_price": "price Thailand model kit scale review",
        "compare_alt": "comparison vs alternatives specs review",
        "news_impact": "latest update news impact analysis",
        "pros_cons": "pros cons review worth it",
        "generic": "overview details guide",
    }
    facet = facet_map.get(btn_type, facet_map["generic"])
    return f"{subject} {facet}".strip()[:135]


_MD_LINK_OR_URL_SPLIT_REGEX = re.compile(r"(\[[^\]]*\]\([^)]+\)|https?://\S+)")
_UI_CODE_FENCE_SPLIT_REGEX = re.compile(r"(```[\s\S]*?```)")
_X_LINE_CUE_REGEX = re.compile(r"(?:\bX\b|twitter|x\.com|บัญชี|แอค|ทวิตเตอร์)", re.IGNORECASE)
_DISALLOWED_X_HANDLES = frozenset({"everyone", "here", "channel", "username", "handle", "twitter", "x"})


def _extract_verified_x_handles(*texts: str) -> list[str]:
    """Extracts verified X (Twitter) screen names from bound source context, URLs, and author headers."""
    found: list[str] = []
    seen_low: set[str] = set()

    def _add(h: str):
        clean_h = (h or "").strip().lstrip("@")
        low = clean_h.lower()
        if not (2 <= len(clean_h) <= 30) or low in _DISALLOWED_X_HANDLES or low in seen_low:
            return
        if low in ("i", "web", "home", "search", "explore", "intent"):
            return
        seen_low.add(low)
        found.append(clean_h)

    for txt in texts:
        if not txt:
            continue
        for m in _X_HANDLE_URL_REGEX.finditer(txt):
            _add(m.group(1))
        for m in re.finditer(
            r"https?://(?:www\.|mobile\.)?(?:x\.com|twitter\.com)/([A-Za-z0-9_]{2,30})(?=[/?#\s)\]}'>]|$)",
            txt,
            re.IGNORECASE,
        ):
            _add(m.group(1))
        for raw_auth in _AUTHOR_LINE_REGEX.findall(txt):
            m_at = re.search(r"\(@([A-Za-z0-9_]{2,30})\)", raw_auth)
            if m_at:
                _add(m_at.group(1))
    return found


def _linkify_x_handles_for_discord(text: str, known_handles: list[str] | None = None) -> str:
    """
    Turns unlinked X (Twitter) handles (plain `@hibikamin` or backticked `` `@hibikamin` ``)
    into clickable Discord Markdown links `[@hibikamin](https://x.com/hibikamin)` outside
    fenced code blocks, existing Markdown links, and bare URLs.
    """
    if not text or "@" not in text:
        return text

    known_low = {h.strip().lstrip("@").lower() for h in (known_handles or []) if h and h.strip()}

    def _linkify_line(line: str) -> str:
        is_x_context_line = bool(_X_LINE_CUE_REGEX.search(line))
        segments = _MD_LINK_OR_URL_SPLIT_REGEX.split(line)
        for idx in range(0, len(segments), 2):
            seg = segments[idx]
            if "@" not in seg:
                continue

            def _repl(m: re.Match) -> str:
                handle = m.group(1)
                low = handle.lower()
                if low in _DISALLOWED_X_HANDLES:
                    return m.group(0)
                if low in known_low or is_x_context_line:
                    return f"[@{handle}](https://x.com/{handle})"
                return m.group(0)

            seg = re.sub(
                r"(?<![A-Za-z0-9_/.<])`?@([A-Za-z0-9_]{2,30})`?(?![A-Za-z0-9_])",
                _repl,
                seg,
            )
            segments[idx] = seg
        return "".join(segments)

    parts = _UI_CODE_FENCE_SPLIT_REGEX.split(text)
    for p_idx in range(0, len(parts), 2):
        parts[p_idx] = "\n".join(_linkify_line(ln) for ln in parts[p_idx].split("\n"))
    return "".join(parts)


def has_valid_extracted_context(extracted_ctx: str) -> bool:
    if not extracted_ctx or not extracted_ctx.strip():
        return False
    cleaned = _CONTEXT_ERROR_NOTICE_REGEX.sub("", extracted_ctx)
    cleaned = re.sub(r"===[^=\n]+===", "", cleaned).strip()
    return len(cleaned) >= 25


def is_failure_or_refusal_reply(answer: str) -> bool:
    if not answer or not answer.strip():
        return True
    return bool(_FAILURE_OR_REFUSAL_REPLY_REGEX.search(answer[:1200]))


def should_attach_interactive_view(
    user_request: str,
    answer: str,
    use_coder: bool = False,
    did_search: bool = False,
    extracted_ctx: str = "",
    is_instant_dt: bool = False,
    decision_plan: dict | None = None,
) -> bool:
    if is_instant_dt or PURE_DATETIME_PATTERN.search(user_request or ""):
        return False
    if not answer or len(answer.strip()) < 60:
        return False
    if is_failure_or_refusal_reply(answer):
        return False

    valid_ctx = has_valid_extracted_context(extracted_ctx)
    if not valid_ctx and not use_coder and (decision_plan or {}).get("search_no_results"):
        return False
    # Nothing to follow up on when the reply says the subject could not be found
    # A bare "ไม่พบ" counts only near the opening, where it describes the subject itself
    if not valid_ctx and not use_coder and (
        _SUBJECT_NOT_FOUND_REGEX.search(answer[:1200]) or re.search(r"ไม่พบ(?!ปัญหา|ข้อผิดพลาด)", answer[:300])
        # Only a short reply that opens this way is a miss; a long one has other content
        or (len(answer) < 600 and "แต่" not in answer and re.search(
            r"ผลการค้นหา\S{0,20}ไม่ปรากฏข้อมูล|ข้อมูล[^\n]{0,60}?ยังไม่มีบันทึกไว้ในแหล่งข้อมูล", answer[:160]
        ))
    ):
        return False
    if extracted_ctx and extracted_ctx.strip() and not valid_ctx and not did_search:
        return False

    if decision_plan and (decision_plan.get("is_image_recheck") or (decision_plan.get("is_artifact_recheck") and not use_coder)):
        return False
    if (
        decision_plan
        and decision_plan.get("is_user_correction")
        and float(decision_plan.get("correction_prob") or 0.0) >= 0.72
        and not valid_ctx
        and not use_coder
    ):
        return False

    if use_coder:
        return True
    if valid_ctx:
        return True

    # Gate on attach_buttons' OWN confidence (`buttons_confidence`) only when `attach_buttons` is actually present
    if decision_plan and "attach_buttons" in decision_plan:
        btn_conf = float(
            decision_plan.get("buttons_confidence")
            if decision_plan.get("buttons_confidence") is not None
            else (decision_plan.get("route_confidence") or 0.0)
        )
        if btn_conf >= 0.65:
            return bool(decision_plan.get("attach_buttons"))

    if did_search or _SUBSTANTIVE_REQUEST_REGEX.search(user_request or ""):
        return True
    return False


def get_previous_month_info(now_th: datetime) -> tuple[int, int, str]:
    first_of_this_month = now_th.replace(day=1)
    last_day_prev_month = first_of_this_month - timedelta(days=1)
    y_ce = last_day_prev_month.year
    m_num = last_day_prev_month.month
    return y_ce, m_num, f"{THAI_MONTHS[m_num]} พ.ศ. {y_ce + 543}"


_dm_access_cache: dict[int, tuple[bool, float]] = {}
_DM_ACCESS_TTL_SEC = 600.0


async def is_dm_user_allowed(bot, user) -> bool:
    """With a guild allowlist set, DMs are open only to the owner and members of those guilds."""
    if not ALLOWED_GUILD_IDS or is_owner_user(user):
        return True
    now = time.monotonic()
    hit = _dm_access_cache.get(user.id)
    if hit and now - hit[1] < _DM_ACCESS_TTL_SEC:
        return hit[0]
    allowed = False
    certain = True
    for gid in ALLOWED_GUILD_IDS:
        guild = bot.get_guild(gid)
        if guild is None:
            continue
        if guild.get_member(user.id) is not None:
            allowed = True
            break
        try:
            # REST lookup works without the privileged members intent
            await guild.fetch_member(user.id)
            allowed = True
            break
        except discord.NotFound:
            pass
        except discord.HTTPException:
            certain = False
    if allowed or certain:
        if len(_dm_access_cache) > 1024:
            _dm_access_cache.clear()
        _dm_access_cache[user.id] = (allowed, now)
    return allowed


async def _send_tool_images(interaction: discord.Interaction, tool_ctx) -> None:
    """Sends images queued by the `generate_image` tool during a slash, menu, or button turn."""
    if interaction.channel is None:
        return
    for img_prompt in tool_ctx.generated_images[:2]:
        await send_generated_image_to_channel(interaction.channel, img_prompt, speaker_user=interaction.user)


def _with_reminder_view(tool_ctx, user_id: int, view):
    """A reminder set during the turn gets its cancel button instead of the suggestion buttons."""
    return ReminderActionView(user_id, tool_ctx.reminder_set_id) if tool_ctx.reminder_set_id else view


def _delete_ot_entries(prof: dict, date_str: str) -> bool:
    """Removes the OT entry for `date_str` and records the deletion so recovery skips it."""
    target_key = _parse_stored_ot_date(date_str)
    ot_logs = list(prof.get("ot_logs") or [])
    new_logs = [e for e in ot_logs if _parse_stored_ot_date(e.get("date", "")) != target_key]
    if target_key is None or len(new_logs) == len(ot_logs):
        return False
    prof["ot_logs"] = new_logs
    mark_ot_date_deleted(prof, date_str)
    # Stays dirty until uploaded, so a failed or skipped backup is retried
    user_memory._DIRTY_SINCE_LAST_BACKUP = True
    return True


async def _safe_send_ephemeral_error(interaction: discord.Interaction, err_msg: str) -> None:
    """Safely delivers an ephemeral Thai error notice regardless of whether the interaction was deferred."""
    try:
        if interaction.response.is_done():
            await interaction.followup.send(err_msg, ephemeral=True)
        else:
            await interaction.response.send_message(err_msg, ephemeral=True)
    except Exception:
        pass


def _estimate_manga_page_count_for_ack(
    source_message=None,
    source_ctx: str = "",
    attachments=None,
) -> int:
    """
    Instantly estimates the actual manga page count (<1ms, zero network/image I/O)
    using explicit attachments, `/tmp` cache `meta.json`, message attachments, or OCR headers.
    """
    if attachments:
        att_imgs = [a for a in attachments if getattr(a, "filename", "").lower().endswith(IMAGE_EXTENSIONS)]
        if att_imgs:
            return len(att_imgs)
    if source_message is not None:
        ref_obj = getattr(source_message, "reference", None)
        ref_id = int(getattr(ref_obj, "message_id", 0) or 0) if ref_obj is not None else 0
        for cand_id in (int(getattr(source_message, "id", 0) or 0), ref_id):
            if cand_id:
                cached_n = get_temp_image_cache_count(cand_id)
                if cached_n > 0:
                    return cached_n
        msg_atts = [a for a in (getattr(source_message, "attachments", None) or []) if getattr(a, "filename", "").lower().endswith(IMAGE_EXTENSIONS)]
        if msg_atts:
            return len(msg_atts)
        ref_resolved = getattr(ref_obj, "resolved", None) if ref_obj is not None else None
        if ref_resolved is not None:
            ref_atts = [a for a in (getattr(ref_resolved, "attachments", None) or []) if getattr(a, "filename", "").lower().endswith(IMAGE_EXTENSIONS)]
            if ref_atts:
                return len(ref_atts)
    if source_ctx:
        m_multi = re.search(r"Unified Multi-Image Visual & OCR Analysis \((\d+) Images", source_ctx, re.IGNORECASE)
        if m_multi:
            return max(1, int(m_multi.group(1)))
        m_thread = re.search(r"Total Collected Images Across Thread:\s*(\d+)", source_ctx, re.IGNORECASE)
        if m_thread:
            return max(1, int(m_thread.group(1)))
        m_pixiv = re.search(r"Total Pages:\s*(\d+)", source_ctx, re.IGNORECASE)
        if m_pixiv:
            return max(1, min(24, int(m_pixiv.group(1))))
        img_headers = re.findall(r"=== (?:Embedded )?Image #\d+ Inspection", source_ctx, re.IGNORECASE)
        if img_headers:
            return len(img_headers)
    if source_message is not None:
        emb_imgs = [e for e in (getattr(source_message, "embeds", None) or []) if getattr(getattr(e, "image", None), "url", None)]
        if emb_imgs:
            return len(emb_imgs)
    return 0


def _format_manga_ack_message(page_count: int, lang_label: str, has_link: bool = False) -> str:
    if page_count > 1:
        return f"เดี๋ยวฉันแปลทั้ง {page_count} หน้านี้เป็น{lang_label}ให้ รอสักครู่นะคะ"
    if page_count == 1:
        return f"เดี๋ยวฉันแปลหน้านี้เป็น{lang_label}ให้ รอสักครู่นะคะ"
    if has_link:
        return f"เดี๋ยวฉันดึงภาพจากลิงก์แล้วแปลเป็น{lang_label}ให้ รอสักครู่นะคะ"
    return f"เดี๋ยวฉันแปลหน้านี้เป็น{lang_label}ให้ รอสักครู่นะคะ"


class AutoDisappearingView(discord.ui.View):
    """
    Base View that automatically removes its buttons from the Discord message
    (or deletes the standalone button footer message) when `timeout` expires,
    handles unexpected button callback exceptions cleanly, and releases its
    message references to keep Render 512MB RAM clean.
    """

    def __init__(self, timeout: float = 300.0):
        super().__init__(timeout=timeout)
        self.message: discord.Message | discord.InteractionMessage | None = None
        self.delete_message_on_timeout: bool = False
        self._busy: bool = False

    async def _run_exclusive(self, interaction: discord.Interaction, make_coro) -> None:
        """Runs one button job at a time so a double click does not pay for two LLM calls."""
        if getattr(self, "_busy", False):
            await interaction.response.send_message("กำลังทำรายการก่อนหน้าอยู่ค่ะ รอสักครู่นะคะ", ephemeral=True)
            return
        self._busy = True
        try:
            await make_coro()
        finally:
            self._busy = False

    async def on_timeout(self) -> None:
        msg = self.message
        self.message = None
        if hasattr(self, "source_message"):
            self.source_message = None
        if hasattr(self, "source_ctx"):
            self.source_ctx = ""
        if hasattr(self, "followup_findings"):
            self.followup_findings.clear()
        if msg is None:
            return
        try:
            if self.delete_message_on_timeout:
                await msg.delete()
            else:
                await msg.edit(view=None)
        except Exception:
            pass

    async def on_error(
        self, interaction: discord.Interaction, error: Exception, item: discord.ui.Item
    ) -> None:
        api_log(
            f"UI View Error ({type(self).__name__} / {getattr(item, 'label', type(item).__name__)}) -> "
            f"{type(error).__name__}: {str(error)[:160]}"
        )
        await _safe_send_ephemeral_error(
            interaction,
            f"ติดขัดนิดหน่อยค่ะ (`{type(error).__name__}`) ลองใหม่อีกทีนะคะ",
        )


async def _deliver_button_followup_cleanly(interaction: discord.Interaction, answer: str) -> None:
    """
    Delivers a button follow-up answer cleanly WITHOUT any extra filler confirmation message:
    - Short answers (<=1900 chars): resolve the deferred interaction directly via `interaction.followup.send(answer)`.
    - Long/chunked answers (>1900 chars): delete the deferred thinking placeholder silently and post via `send_chunked_response`
      (or attach as `.md` file if `interaction.channel` is unavailable).
    """
    if not answer or not answer.strip():
        try:
            await interaction.delete_original_response()
        except Exception:
            pass
        return

    display_answer = format_markdown_tables_for_discord(answer) if len(answer) <= 7500 else answer
    if len(display_answer) <= 1900:
        try:
            await interaction.followup.send(display_answer)
            return
        except Exception:
            pass

    if interaction.channel is not None:
        try:
            await interaction.delete_original_response()
        except Exception:
            pass
        chunk_payload = display_answer if len(display_answer) <= 7500 else answer
        await send_chunked_response(interaction.channel, chunk_payload)
        return

    try:
        await interaction.followup.send(
            content="**คำตอบยาวเกินไป ฉันแนบเป็นไฟล์ไว้ให้ด้านล่างนะคะ:**",
            file=discord.File(io.StringIO(answer), filename="output.md"),
        )
    except Exception:
        pass


async def _send_interaction_with_auto_view(
    interaction: discord.Interaction,
    answer: str,
    view: AutoDisappearingView | None,
    chunked_header: str = "❄️ เรียบร้อยแล้วค่ะ:",
    allow_view_on_error: bool = False,
    ephemeral: bool = False,
):
    """
    Delivers a deferred slash/modal response with an auto-expiring View.
    Includes a `discord.NotFound` fallback to `interaction.channel.send(...)` for non-ephemeral
    responses; when `ephemeral=True`, content is never leaked into a public channel.
    """
    if not answer or not answer.strip():
        # Clear the deferred "thinking..." placeholder instead of leaving it forever
        try:
            await interaction.delete_original_response()
        except Exception:
            pass
        return
    effective_view = view if (allow_view_on_error or not is_failure_or_refusal_reply(answer)) else None
    display_answer = format_markdown_tables_for_discord(answer) if len(answer) <= 7500 else answer

    if len(display_answer) <= 1900:
        try:
            if effective_view is not None:
                sent_msg = await interaction.followup.send(display_answer, view=effective_view, wait=True, ephemeral=ephemeral)
                effective_view.message = sent_msg
                effective_view.delete_message_on_timeout = False
            else:
                await interaction.followup.send(display_answer, ephemeral=ephemeral)
            return
        except discord.NotFound:
            if not ephemeral and interaction.channel is not None:
                sent_msg = await interaction.channel.send(display_answer, view=effective_view)
                if effective_view is not None:
                    effective_view.message = sent_msg
                    effective_view.delete_message_on_timeout = False
                return
            raise

    if not ephemeral and interaction.channel is not None:
        try:
            await interaction.followup.send(chunked_header)
        except discord.NotFound:
            pass
        chunk_payload = display_answer if len(display_answer) <= 7500 else answer
        await send_chunked_response(interaction.channel, chunk_payload)
        if effective_view is not None:
            footer_msg = await interaction.channel.send("-# ตัวเลือกเพิ่มเติม:", view=effective_view)
            effective_view.message = footer_msg
            effective_view.delete_message_on_timeout = True
    else:
        kwargs = {
            "content": chunked_header,
            "file": discord.File(io.StringIO(answer), filename="output.md"),
            "ephemeral": ephemeral,
        }
        if effective_view is not None:
            sent_msg = await interaction.followup.send(**kwargs, view=effective_view, wait=True)
            effective_view.message = sent_msg
            effective_view.delete_message_on_timeout = False
        else:
            await interaction.followup.send(**kwargs)

async def _safe_edit_or_followup_after_defer(
    interaction: discord.Interaction,
    content: str,
    view: AutoDisappearingView | None,
    ephemeral: bool = False,
) -> None:
    """
    Safely updates the original message after `interaction.response.defer()`.
    Handles >1950-char cards cleanly and falls back to `followup.send` / `channel.send`
    if the original message was deleted (`404 Unknown Message`).
    """
    if len(content) <= 1950:
        try:
            edited = await interaction.edit_original_response(content=content, view=view)
            if view is not None and hasattr(view, "message"):
                view.message = edited
                view.delete_message_on_timeout = False
            return
        except Exception:
            pass
    await _send_interaction_with_auto_view(interaction, content, view, allow_view_on_error=True, ephemeral=ephemeral)


# ==============================================================================
# 1. INTERACTIVE CODE REVIEW & STACK TRACE VIEW (Code Map / Explain / Optimize)
# ==============================================================================
class CodeReviewActionView(AutoDisappearingView):
    """Interactive follow-up buttons (Code Map, Explain, Optimize) attached to coding & stack trace responses."""

    def __init__(self, author_id: int, channel_id: int, original_prompt: str, original_answer: str):
        super().__init__(timeout=300.0)
        self.author_id = author_id
        self.channel_id = channel_id
        self.original_prompt = original_prompt[:2500]
        self.original_answer = original_answer[:3500]
        # Taken from the whole reply, so code that is long or follows long prose is not cut off
        # shortcut: capped at 30k characters, enough for any reply seen; raise it if code arrives cut
        self.answer_code = "\n\n".join(re.findall(r"```[\s\S]*?(?:```|\Z)", original_answer))[:30000]

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if interaction.user.id != self.author_id and not is_owner_user(interaction.user):
            await interaction.response.send_message(
                "ปุ่มวิเคราะห์โค้ดนี้ให้เฉพาะคนที่ส่งคำถามหรือเจ้าของบอทกดเท่านั้นนะคะ", ephemeral=True
            )
            return False
        return True

    async def _run_followup(
        self, interaction: discord.Interaction, followup_instruction: str, context_first: bool = False
    ):
        await self._run_exclusive(
            interaction, lambda: self._do_followup(interaction, followup_instruction, context_first)
        )

    async def _do_followup(
        self, interaction: discord.Interaction, followup_instruction: str, context_first: bool = False
    ):
        await interaction.response.defer(thinking=True)
        cached_files = get_cached_channel_attachments(self.channel_id, max_total_chars=45000, code_only=True)
        context = (
            f"### [บริบทคำถามและการวิเคราะห์ก่อนหน้า]:\n"
            f"คำถามเดิม: {self.original_prompt}\n"
            f"คำตอบที่วิเคราะห์ไว้: {self.original_answer[:2500]}\n"
        )
        if cached_files:
            context += f"\n### [ไฟล์โค้ด/Log ที่แนบไว้ในห้องแชท]:\n{cached_files[-35000:]}"
        if context_first:
            # The live model answered "no code given" when the request said "above" and the code came after it
            if self.answer_code:
                context += f"\n### [โค้ดทั้งหมดจากคำตอบ]:\n{self.answer_code}\n"
            composed = f"{context}\n\n{followup_instruction}"
            if self.answer_code or cached_files:
                composed += "\nThe code to work on is above, in this same message. Work on it and do not ask for it."
        else:
            composed = f"{followup_instruction}\n\n{context}"

        tool_ctx = ToolExecutionContext(
            channel_id=self.channel_id,
            guild=interaction.guild,
            channel=interaction.channel,
            speaker_user=interaction.user,
            mode="code",
        )
        answer, _ = await query_ai_chat(
            composed,
            system_prompt=CODE_SYSTEM_PROMPT,
            mode="code",
            channel_id=self.channel_id,
            temperature=0.2,
            allow_agentic_search=False,
            has_fresh_attachment=True,
            speaker_user=interaction.user,
            decision_plan={
                "route": "code",
                "route_confidence": 0.99,
                "needs_web_search": False,
                "search_confidence": 0.99,
                "needs_tool_use": False,
                "tool_confidence": 0.90,
                "complexity_score": 2.0,
                "complexity_confidence": 0.90,
                "is_button_followup": True,
                "isolate_context": True,
                "target_language": _detect_target_language_from_query(self.original_prompt),
            },
            tool_ctx=tool_ctx,
        )
        answer = defuse_ot_markers(answer, tool_ctx)
        await _deliver_button_followup_cleanly(interaction, answer)
        await _send_tool_images(interaction, tool_ctx)

    @discord.ui.button(label="Code Map", style=discord.ButtonStyle.primary, emoji="🗺️")
    async def btn_code_map(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._run_followup(
            interaction,
            "ช่วยสร้าง **Code Map (ไล่ลำดับการทำงานทีละขั้นตอน)** จากโค้ดหรือ Stack Trace ข้างต้น:\n"
            "- หากเป็นซอร์สโค้ด (หรือหลายไฟล์ที่เชื่อมโยงกัน): ให้ไล่ Flow การทำงานตั้งแต่จุดเริ่มต้นไปจนจบเป็นลำดับขั้น (`1. -> 2. -> 3.`) "
            "ข้ามเลเยอร์ต่างๆ (เช่น Component/Controller -> Service -> `@Transactional` -> Oracle SQL / Message Queue) "
            "โดยระบุชื่อคลาส/เมธอด/ฟังก์ชัน จุดที่ข้อมูลถูกแปลงค่า และจุดที่ State เปลี่ยนแปลงอย่างชัดเจน\n"
            "- หากเป็น Stack Trace / Error Log: ให้ตัดเฟรมของ Framework ที่ไม่จำเป็นออก แล้วไล่ลำดับ Call Path จากจุดเริ่มต้นลงไปจนถึงบรรทัดต้นตอใน `Caused by:` ชั้นในสุด",
        )

    @discord.ui.button(label="Explain", style=discord.ButtonStyle.secondary, emoji="💡")
    async def btn_explain(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._run_followup(
            interaction,
            "ช่วย **อธิบายการทำงานและสาเหตุ (Explain)** ให้เข้าใจง่ายและตรงประเด็น:\n"
            "- หากเป็นบล็อกโค้ดหรือคิวรี SQL/PL/SQL: อธิบายตรรกะทีละส่วนแบบเข้าใจง่าย (รับ Input อะไร ประมวลผลเงื่อนไขอย่างไร คืนค่า Output อะไร และมี Edge Case ตรงไหนที่ต้องระวัง)\n"
            "- หากเป็น Stack Trace / Error Log: อธิบายกลไกเบื้องหลังของ Root Cause (เช่น ทำไมถึงเกิด Exception, รหัส `ORA-`, Spring Bean error, หรือ K8s `OOMKilled`/`CrashLoopBackOff`) ให้เห็นภาพชัดเจนโดยไม่ใช้ศัพท์อ้อมค้อม",
        )

    @discord.ui.button(label="Optimize", style=discord.ButtonStyle.secondary, emoji="⚡")
    async def btn_optimize(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._run_followup(
            interaction,
            "ช่วย **ปรับปรุงประสิทธิภาพและโครงสร้าง (Optimize)** ของโค้ด คิวรี SQL หรือคอนฟิกข้างต้น:\n"
            "- วิเคราะห์จุดคอขวด (เช่น Oracle SQL Execution Plan, Missing Foreign Key/Composite Index, Implicit Type Conversion, JPA/Hibernate N+1, ลูปซ้ำซ้อน, Blocking Async I/O, React Re-render หรือ Resource Limits)\n"
            "- มอบโค้ด/SQL/คอนฟิกที่ Refactor และ Optimize แล้วให้พร้อมนำไปใช้งานจริง โดยระบุชื่อไฟล์ไว้ในบรรทัดแรกของบล็อกโค้ดด้วย",
            context_first=True,
        )


# ==============================================================================
# 2. DYNAMIC DOMAIN-TAILORED SUGGESTION VIEW (PHASE 4-5: DECISION-1 TOP-K RANKING)
# ==============================================================================
# Each entry: key -> (label, emoji, instruction, use_search)
FOLLOWUP_ACTION_REGISTRY: dict[str, tuple[str, str, str, bool]] = {
    "pros_cons": (
        "เทียบข้อดี-ข้อเสีย",
        "⚖️",
        "ช่วยวิเคราะห์ข้อดี ข้อเสีย ความคุ้มค่า และข้อควรระวังของเรื่องนี้แบบตรงไปตรงมา ไม่อ้อมค้อมให้หน่อย",
        True,
    ),
    "summary_3": (
        "สรุปสั้น 3 ข้อ",
        "📌",
        "ช่วยสรุปใจความสำคัญและข้อสรุปหลักจากคำตอบ/เนื้อหาเมื่อครู่ให้กระชับที่สุดเพียง 3 ข้อ (Bullet points)",
        False,
    ),
    "action_checklist": (
        "สรุปสิ่งที่ต้องทำ",
        "📋",
        "ช่วยสรุปขั้นตอนที่ต้องทำ เงื่อนไขสำคัญ หรือรายการเช็กลิสต์ที่เอาไปใช้ต่อได้ทันทีจากเนื้อหาข้างต้น",
        False,
    ),
    "deep_dive_details": (
        "เจาะลึกรายละเอียดสำคัญ",
        "🔍",
        "ช่วยขยายความรายละเอียดเชิงลึก ตัวเลข เงื่อนไข หรือจุดที่มักถูกมองข้ามจากเนื้อหาข้างต้นให้ชัดเจนขึ้น",
        False,
    ),
    "thai_price_check": (
        "เช็ครุ่น & ราคาในไทย",
        "🏷️",
        "จากสินค้า โมเดล หรือฟิกเกอร์ที่ระบุไว้ในคำตอบก่อนหน้า ช่วยค้นหาข้อมูลรุ่นที่วางจำหน่ายจริง "
        "ไลน์สินค้า/สเกลที่เป็นไปได้ และราคาตลาดโดยประมาณในไทย (เช่น Shopee / ร้านโมเดล / ราคาเปิดตัว) ให้หน่อย",
        True,
    ),
    "compare_alternatives": (
        "เทียบสเกล / ตัวเลือกอื่น",
        "💡",
        "ช่วยเปรียบเทียบความแตกต่างระหว่างสเกล รุ่นย่อย หรือตัวเลือกอื่นที่ใกล้เคียงกัน "
        "(เช่น รายละเอียด สเปค ความคุ้มค่า และข้อควรระวัง) แบบตรงไปตรงมา ไม่อ้อมค้อม",
        True,
    ),
    "game_build_tips": (
        "แนะนำแนวทางเล่น / Build",
        "🎮",
        "ช่วยแนะนำแนวทางการเล่น การจัดสาย/อุปกรณ์ หรือเคล็ดลับสำคัญสำหรับผู้เล่นในเรื่องนี้พร้อมเช็คข้อมูลล่าสุดให้หน่อย",
        True,
    ),
    "news_impact": (
        "เช็คผลกระทบ & แนวโน้ม",
        "📈",
        "ช่วยค้นหาอัปเดตล่าสุดและวิเคราะห์ผลกระทบ แนวโน้ม หรือข้อมูลเบื้องหลังเพิ่มเติมของประเด็นนี้ให้หน่อย",
        True,
    ),
    "character_lore_jokes": (
        "เจาะลึกตัวละคร & มุก",
        "📖",
        "ช่วยอธิบายเจาะลึกเฉพาะความสัมพันธ์ของตัวละครในเรื่อง (Canon lore/นิสัยตัวละคร) และเกร็ดคำศัพท์หรือมุกภาษาญี่ปุ่นในฉากนี้เพิ่มเติม "
        "โดยไม่ต้องแปลบทสนทนาซ้ำทั้งหมด คงการสะกดชื่อตัวละครและศัพท์เฉพาะให้สอดคล้องกับบริบทก่อนหน้า (ห้ามแปลชื่อเฉพาะตรงตัว และห้ามสร้างตาราง) ",
        False,
    ),
    "find_artist_works": (
        "หาผลงานอื่นของศิลปิน",
        "🔎",
        "ช่วยค้นหาข้อมูลเพิ่มเติมเกี่ยวกับศิลปิน ผู้วาด (บัญชี X / Pixiv) แนวผลงาน และซีรีส์ที่เกี่ยวข้องกับโพสต์นี้ให้หน่อย "
        "นำเสนอเป็นย่อหน้าสั้นๆ หรือหัวข้อย่อย (`-`) เท่านั้น ห้ามสร้างตารางเด็ดขาด "
        "หากมีบัญชี X (Twitter) ให้ใส่เป็นลิงก์คลิกได้ในรูปแบบ `[@username](https://x.com/username)` "
        "คงชื่อศิลปิน/ผู้วาดตามต้นฉบับทุกตัวอักษรโดยไม่แปลหรือทับศัพท์เป็นไทย และคงชื่อตัวละครให้สอดคล้องกับบริบทก่อนหน้า",
        True,
    ),
    "deep_image_inspect": (
        "ดูรายละเอียดภาพเพิ่ม",
        "🖼️",
        "__DEEP_IMAGE_INSPECT__",
        False,
    ),
}


def _select_dynamic_button_specs(
    domain: str,
    button_scores: dict[str, float] | None,
    has_foreign_dialogue: bool,
    has_artist_or_social: bool,
    triage_type: str,
    has_visual_image: bool = False,
) -> list[tuple[str, str, discord.ButtonStyle, str, bool]] | None:
    """
    Phase 4-5 Dynamic Button Ranker:
    Selects the top 2-3 follow-up buttons using Decision-1's calibrated `button_scores`
    (11 atomic actions scored at 0 extra latency during the main orchestration pass,
    including `deep_image_inspect` for fanart/photos without speech bubbles), while preserving
    the structural pin (`🎨 แปลลงภาพ (In-Bubble)`) for visual Japanese comic dialogue and
    context-aware eligibility guardrails. Returns `None` to fall back to static domain
    defaults if Decision-1 scores are absent or fewer than 2 strong actions qualify.
    """
    if not isinstance(button_scores, dict) or not button_scores:
        return None

    specs: list[tuple[str, str, discord.ButtonStyle, str, bool]] = []
    used_keys: set[str] = set()

    # Structural pin: Japanese comic/manga dialogue ALWAYS gets In-Bubble as primary Button #1
    if domain == "social_art" and has_foreign_dialogue:
        specs.append((
            "แปลลงภาพ (In-Bubble)",
            "🎨",
            discord.ButtonStyle.primary,
            "__IN_BUBBLE_MANGA_TH__",
            False,
        ))
        used_keys.add("__in_bubble__")

    scored_candidates: list[tuple[float, str]] = []
    for key, raw_p in button_scores.items():
        if key not in FOLLOWUP_ACTION_REGISTRY or key in used_keys:
            continue
        try:
            prob = float(raw_p)
        except Exception:
            continue

        # Context-aware eligibility guardrails to keep buttons sharp and relevant
        if key == "deep_image_inspect":
            if not has_visual_image or has_foreign_dialogue:
                continue
        if key == "find_artist_works":
            if not has_artist_or_social or domain == "product" or triage_type == "real_world_product":
                continue
        if key == "character_lore_jokes":
            if domain not in ("social_art", "game") and prob < 0.75:
                continue
            if triage_type == "real_world_product" and prob < 0.78:
                continue
        if key == "game_build_tips" and domain != "game" and prob < 0.75:
            continue
        if key == "thai_price_check" and domain not in ("product", "general") and prob < 0.75:
            continue
        if key == "compare_alternatives":
            if domain in ("news", "social_art", "document"):
                continue
            if domain not in ("product", "general") and prob < 0.78:
                continue
        if key == "news_impact":
            if domain in ("game", "social_art", "product", "document"):
                continue
            if domain != "news" and prob < 0.80:
                continue

        if prob >= 0.55:
            scored_candidates.append((prob, key))

    scored_candidates.sort(key=lambda x: x[0], reverse=True)

    for _, key in scored_candidates:
        if len(specs) >= 3:
            break
        label, emoji, instruction, use_search = FOLLOWUP_ACTION_REGISTRY[key]
        style = discord.ButtonStyle.primary if len(specs) == 0 else discord.ButtonStyle.secondary
        specs.append((label, emoji, style, instruction, use_search))
        used_keys.add(key)

    if len(specs) < 2:
        return None
    return specs


class GeneralAssistantActionView(AutoDisappearingView):
    def __init__(
        self,
        channel_id: int,
        user_query: str,
        bot_reply: str,
        button_specs: list[tuple[str, str, discord.ButtonStyle, str, bool]],
        source_message: discord.Message | None = None,
        source_ctx: str = "",
    ):
        super().__init__(timeout=300.0)
        self.channel_id = channel_id
        self.user_query = _strip_internal_prompt_hints(user_query)[:1200]
        self.bot_reply = bot_reply[:2500]
        self.source_message = source_message
        # Bind this message's exact extracted context (metadata + OCR) directly to the View
        # so multi-post channels never mix up Artist #1 with Artist #2, while `followup_findings`
        # carries discoveries (e.g. character ID from Deep Visual Inspect) across buttons on THIS post!
        self.source_ctx = (source_ctx or "")[:12000]
        self.followup_findings: list[str] = []

        for label, emoji, style, action_spec, use_search in button_specs[:3]:
            btn = discord.ui.Button(label=label[:34], emoji=emoji, style=style)
            if action_spec == "__IN_BUBBLE_MANGA_TH__":
                btn.callback = self._make_in_bubble_manga_callback()
            else:
                btn.callback = self._make_followup_callback(label, action_spec, use_search)
            self.add_item(btn)

    def _make_in_bubble_manga_callback(self):
        async def _callback(interaction: discord.Interaction):
            await self._run_exclusive(interaction, lambda: _translate(interaction))

        async def _translate(interaction: discord.Interaction):
            est_pages = _estimate_manga_page_count_for_ack(source_message=self.source_message, source_ctx=self.source_ctx)
            ack_text = _format_manga_ack_message(est_pages, "ภาษาไทย", has_link=bool(URL_REGEX.search(self.user_query or "")))
            await interaction.response.send_message(ack_text)
            target_msg = self.source_message
            if target_msg is None:
                class _FallbackLinkMsg:
                    def __init__(self, q_txt: str, ch, usr):
                        self.id = 0
                        self.content = q_txt
                        self.attachments = []
                        self.embeds = []
                        self.stickers = []
                        self.reference = None
                        self.channel = ch
                        self.author = usr

                    async def reply(self, **kwargs):
                        return await self.channel.send(**kwargs)

                target_msg = _FallbackLinkMsg(self.user_query, interaction.channel, interaction.user)

            try:
                await process_manga_translation_request(target_msg, "แปลมังงะเป็นภาษาไทย")
            finally:
                try:
                    await interaction.delete_original_response()
                except Exception:
                    pass

        return _callback

    def _make_followup_callback(self, btn_label: str, instruction: str, use_search: bool):
        async def _callback(interaction: discord.Interaction):
            await self._run_exclusive(
                interaction,
                lambda: self._run_general_followup(interaction, btn_label, instruction, use_search=use_search),
            )
        return _callback

    async def _run_general_followup(
        self,
        interaction: discord.Interaction,
        btn_label: str,
        instruction: str,
        use_search: bool = True,
    ):
        await interaction.response.defer(thinking=True)
        begin_turn_trace(self.channel_id, f"[Button:{btn_label}] {self.user_query}", kind="button")

        is_deep_img = (instruction == "__DEEP_IMAGE_INSPECT__")
        is_artist_btn = ("ศิลปิน" in btn_label) or ("ผลงาน" in btn_label)
        is_lore_btn = ("ตัวละคร" in btn_label) or ("มุก" in btn_label)
        is_product_btn = ("ราคา" in btn_label) or ("สเกล" in btn_label)
        is_compare_btn = ("ตัวเลือก" in btn_label) or ("รุ่นใกล้เคียง" in btn_label) or ("สเกล" in btn_label)
        is_pros_cons_btn = ("ข้อดี" in btn_label)
        is_game_btn = ("Build" in btn_label) or ("แนวทางเล่น" in btn_label)
        is_news_btn = ("ผลกระทบ" in btn_label) or ("แนวโน้ม" in btn_label)

        # Prefer THIS message's bound `source_ctx`; ONLY fall back to channel attachment cache for
        # art/visual/lore buttons (never leak stale manga/PDF OCR into game/news/product/general buttons!).
        fallback_cached_ctx = ""
        if not self.source_ctx and (is_artist_btn or is_deep_img or is_lore_btn):
            fallback_cached_ctx = get_cached_channel_attachments(self.channel_id, max_total_chars=12000)

        deep_visual_block = ""
        if is_deep_img:
            instruction = (
                "ช่วยเจาะลึกองค์ประกอบภาพ มุมกล้อง แสงเงา ลายเส้น รายละเอียดเครื่องแต่งกาย/อุปกรณ์ "
                "และจุดน่าสนใจที่ปรากฏจริงในภาพนี้เพิ่มเติมจากคำตอบก่อนหน้า "
                "(หากผลวิเคราะห์ภาพด้านล่างสามารถระบุตัวละคร ซีรีส์ หรือชุดคอสตูมที่คำตอบก่อนหน้ายังไม่ได้พูดถึงได้ชัดเจน ให้ระบุไว้ด้วย "
                "แต่กล่าวถึงเฉพาะสิ่งที่เห็นจริงในกรอบภาพเท่านั้น ห้ามแต่งเติมใบหน้า สีหน้า ดวงตา หรือส่วนที่ถูกครอปออกนอกเฟรมเด็ดขาด)"
            )
            candidate_msg_ids: list[int] = []
            if self.source_message is not None:
                sm_id = int(getattr(self.source_message, "id", 0) or 0)
                if sm_id:
                    candidate_msg_ids.append(sm_id)
                ref_obj = getattr(self.source_message, "reference", None)
                ref_id = int(getattr(ref_obj, "message_id", 0) or 0) if ref_obj is not None else 0
                if ref_id and ref_id not in candidate_msg_ids:
                    candidate_msg_ids.append(ref_id)

            for cid_msg in candidate_msg_ids:
                cached_imgs = await asyncio.to_thread(load_temp_image_cache, cid_msg)
                if cached_imgs and cached_imgs[0]:
                    imgs_list, meta_secs = cached_imgs
                    deep_vis = await inspect_image_details_deep_async(
                        imgs_list,
                        prev_reply=self.bot_reply,
                        post_meta_hint="\n".join(meta_secs),
                    )
                    if deep_vis:
                        deep_visual_block = f"\n\n=== Fresh Deep Visual Inspection (Ground Truth) ===\n{deep_vis}"
                        # Persist deep visual ground truth onto THIS View so subsequent buttons (e.g. artist search)
                        # on the same post retain character/outfit identifications discovered here!
                        if "=== Fresh Deep Visual Inspection" not in self.source_ctx:
                            self.source_ctx = (
                                f"{self.source_ctx}{deep_visual_block}"
                                if self.source_ctx
                                else deep_visual_block.strip()
                            )[:14000]
                        # Save fresh deep visual ground truth into channel attachment cache for subsequent chat questions!
                        if self.channel_id is not None:
                            channel_last_attachment[self.channel_id].append({
                                "filenames": [imgs_list[0][1] or "deep_visual_inspect"],
                                "content": deep_visual_block.strip()[:12000],
                                "is_code": False,
                                "timestamp": time.time(),
                            })
                    break
            # On-the-fly image recovery if /tmp cache missed (e.g. cold embed or TTL expired)
            if not deep_visual_block and self.source_message is not None:
                recovered_imgs: list[tuple[bytes, str]] = []
                for att in (getattr(self.source_message, "attachments", None) or []):
                    if getattr(att, "filename", "").lower().endswith(IMAGE_EXTENSIONS) and getattr(att, "size", 0) <= 10 * 1024 * 1024:
                        try:
                            raw_b = await att.read()
                            if raw_b:
                                recovered_imgs.append((raw_b, att.filename))
                                break
                        except Exception:
                            pass
                if not recovered_imgs:
                    for emb in (getattr(self.source_message, "embeds", None) or []):
                        img_u = getattr(getattr(emb, "image", None), "url", None) or getattr(getattr(emb, "thumbnail", None), "url", None)
                        if img_u and isinstance(img_u, str):
                            dl_res = await _download_remote_image_safe(img_u)
                            if dl_res:
                                recovered_imgs.append(dl_res)
                                break
                if recovered_imgs:
                    deep_vis = await inspect_image_details_deep_async(recovered_imgs, prev_reply=self.bot_reply, post_meta_hint=self.source_ctx[:600])
                    if deep_vis:
                        deep_visual_block = f"\n\n=== Fresh Deep Visual Inspection (Ground Truth) ===\n{deep_vis}"
            # Guard: NEVER run a blind visual-critique LLM call when no image pixels AND no Vision OCR exist!
            if not deep_visual_block and "=== Vision Analysis & OCR ===" not in (self.source_ctx or "") and "=== Unified Multi-Image" not in (self.source_ctx or ""):
                debug_log("ui", "ButtonClickBlocked", f"label='{btn_label}' reason=no_visual_image_or_ocr")
                await _deliver_button_followup_cleanly(
                    interaction,
                    "ฉันไม่พบไฟล์ภาพต้นฉบับสำหรับข้อความนี้ในแคชแล้วค่ะ ถ้าอยากให้ช่วยเจาะลึกรายละเอียดภาพ ลองส่งภาพหรือลิงก์นั้นมาใหม่อีกครั้งนะคะ",
                )
                return

        search_hint_tag = ""
        verified_x_handles: list[str] = []
        if is_artist_btn:
            verified_x_handles = _extract_verified_x_handles(
                self.source_ctx,
                self.user_query,
                self.bot_reply,
                fallback_cached_ctx,
            )
        if use_search:
            if is_artist_btn:
                artist_hint = _extract_clean_artist_or_topic_hint(
                    self.source_ctx,
                    self.bot_reply,
                    fallback_cached_ctx=fallback_cached_ctx,
                    user_query=self.user_query,
                )
                if artist_hint:
                    search_hint_tag = f"\n[SEARCH_HINT: {artist_hint}]"
            else:
                hint_type = (
                    "game_build" if is_game_btn
                    else ("thai_price" if ("ราคา" in btn_label)
                    else ("compare_alt" if is_compare_btn
                    else ("news_impact" if is_news_btn
                    else ("pros_cons" if is_pros_cons_btn else "generic"))))
                )
                topic_hint = _build_button_search_hint(self.user_query, self.bot_reply, btn_type=hint_type)
                if topic_hint:
                    search_hint_tag = f"\n[SEARCH_HINT: {topic_hint}]"

        debug_log(
            "ui",
            "ButtonClick",
            f"label='{btn_label}' deep_img={is_deep_img} use_search={use_search} src_ctx={len(self.source_ctx)}c deep_vis={len(deep_visual_block)}c cache_hit={bool(deep_visual_block)} hint='{search_hint_tag.strip()}'",
        )
        forbid_tables_here = bool(is_artist_btn or is_lore_btn or is_deep_img)

        btn_search_domain = (
            "artist_social" if is_artist_btn
            else ("product_tech" if is_product_btn
            else ("video_game" if is_game_btn
            else ("news_realtime" if is_news_btn else "")))
        )

        # Deterministic button plan:
        # - `complexity_score=1.6` keeps Gemini thinking at `LOW` (prevents Thai prose glitches at MINIMAL)
        # - `is_button_followup=True` prevents slow 32s `HeavyDoc` Hydrogen escalation on 8p manga follow-ups
        # - `isolate_context=True` strictly anchors every button to THIS message (never earlier unrelated posts)
        # - `target_language` locks reply language to the user's original query (Thai/English)
        # - `no_tables=True` blocks pipe tables on artist profiles, character lore, and deep image inspections
        dec_plan = {
            "route": "web_search" if use_search else "chat",
            "route_confidence": 0.95,
            "needs_web_search": use_search,
            "search_confidence": 0.95,
            "needs_tool_use": use_search,
            "tool_confidence": 0.95,
            "complexity_score": 1.6,
            "complexity_confidence": 0.90,
            "is_button_followup": True,
            "isolate_context": True,
            "target_language": _detect_target_language_from_query(self.user_query),
            "no_tables": forbid_tables_here,
        }
        if btn_search_domain:
            dec_plan["search_domain"] = btn_search_domain
            dec_plan["search_domain_confidence"] = 0.95

        extra_grounding_rule = (
            " และห้ามแต่งเติมรายละเอียดของภาพ (เช่น ใบหน้า สีหน้า ดวงตา หรือส่วนที่ถูกครอปออกนอกเฟรม) "
            "ที่ไม่ได้ปรากฏจริงในข้อมูลภาพด้านล่างเด็ดขาด"
            if is_deep_img
            else ""
        )
        artist_format_rule = ""
        if is_artist_btn:
            handle_hint = (
                f" (บัญชี X ที่ยืนยันแล้วของโพสต์นี้คือ [@{verified_x_handles[0]}](https://x.com/{verified_x_handles[0]}))"
                if verified_x_handles
                else ""
            )
            artist_format_rule = (
                " ห้ามสร้างตารางเด็ดขาด ให้ใช้ย่อหน้าสั้นๆ หรือหัวข้อย่อย (`-`) เท่านั้น ห้ามขึ้นต้นบรรทัดด้วย `°- ` "
                "คงชื่อศิลปิน/ผู้วาดตามต้นฉบับทุกตัวอักษรโดยห้ามแปลหรือทับศัพท์เป็นไทย "
                "และทำชื่อบัญชี X (Twitter) เป็นลิงก์คลิกได้โดยใส่เฉพาะ `@username` ในวงเล็บเหลี่ยมรูปแบบ `[@username](https://x.com/username)` เสมอ "
                f"(ห้ามใส่ชื่อแสดงผลหรือลิงก์ `/status/...` ในลิงก์){handle_hint}"
            )
        table_rule_clause = (
            " ห้ามสร้างตาราง Markdown เด็ดขาด"
            if forbid_tables_here
            else " (สร้างตาราง Markdown ได้เฉพาะเมื่อเปรียบเทียบข้อมูล)"
        )
        composed = (
            f"{instruction}{search_hint_tag}\n\n"
            f"[กฎสำคัญ]: ห้ามคัดลอกหรือเขียนคำตอบเดิมซ้ำ ห้ามเขียนหัวข้อเมตาของตัวละคร คงชื่อศิลปิน/ผู้วาดตามต้นฉบับโดยไม่แปลหรือทับศัพท์เป็นไทย และคงชื่อตัวละครให้สอดคล้องกับบริบทก่อนหน้า{table_rule_clause}"
            f"{artist_format_rule}{extra_grounding_rule}\n\n"
            f"[บริบทหัวข้อก่อนหน้า]: {self.user_query}\n"
            f"[สรุปคำตอบก่อนหน้า (ห้ามเขียนซ้ำ)]: {self.bot_reply[:1500]}"
        )
        if self.followup_findings:
            composed += (
                "\n\n[ข้อมูลเพิ่มเติมที่วิเคราะห์พบแล้วจากปุ่มก่อนหน้าของโพสต์นี้ (ใช้อ้างอิงให้สอดคล้องกัน ห้ามขัดแย้ง)]:\n"
                + "\n".join(self.followup_findings[-2:])
            )
        if deep_visual_block:
            composed += deep_visual_block

        # Keep composed prompt cleanly bounded (<12K chars) and strictly anchored to THIS post
        ctx_limit = 5500 if use_search else 9500
        if self.source_ctx:
            # Bound `source_ctx` starts with THIS post's exact metadata header (`Author / Artist: ...`),
            # and if a Deep Visual block was appended near the end, preserve both metadata head & deep tail!
            if len(self.source_ctx) > ctx_limit and "=== Fresh Deep Visual Inspection" in self.source_ctx:
                head_cap = min(2200, ctx_limit // 2)
                tail_cap = max(1200, ctx_limit - head_cap - 40)
                ref_ctx_slice = f"{self.source_ctx[:head_cap]}\n...\n{self.source_ctx[-tail_cap:]}"
            else:
                ref_ctx_slice = self.source_ctx[:ctx_limit]
        elif fallback_cached_ctx:
            # Chronological fallback cache has newest post at the tail, so slice tail!
            ref_ctx_slice = fallback_cached_ctx[-ctx_limit:]
        else:
            ref_ctx_slice = ""

        if ref_ctx_slice:
            composed += f"\n\n[เนื้อหาอ้างอิงจากไฟล์/ลิงก์ของโพสต์นี้]:\n{ref_ctx_slice}"

        tool_ctx = ToolExecutionContext(
            channel_id=self.channel_id,
            guild=interaction.guild,
            channel=interaction.channel,
            speaker_user=interaction.user,
            mode="general",
        )
        answer, _ = await query_ai_chat(
            composed,
            system_prompt=YUKIPEDIA_SYSTEM_PROMPT if use_search else FAST_SYSTEM_PROMPT,
            mode="general",
            channel_id=self.channel_id,
            temperature=0.25 if is_deep_img else 0.45,
            allow_agentic_search=use_search,
            has_fresh_attachment=bool(ref_ctx_slice or deep_visual_block),
            speaker_user=interaction.user,
            decision_plan=dec_plan,
            tool_ctx=tool_ctx,
        )
        answer = defuse_ot_markers(answer, tool_ctx)
        if answer and is_artist_btn:
            answer = _linkify_x_handles_for_discord(answer, verified_x_handles)
        if answer and not is_failure_or_refusal_reply(answer):
            compact_note = re.sub(r"\s+", " ", answer).strip()[:750]
            self.followup_findings.append(f"- [{btn_label}]: {compact_note}")
            self.followup_findings = self.followup_findings[-2:]
        await _deliver_button_followup_cleanly(interaction, answer)
        await _send_tool_images(interaction, tool_ctx)


def build_contextual_suggestion_view(
    channel_id: int,
    user_query: str,
    bot_reply: str,
    extracted_ctx: str = "",
    source_message: discord.Message | None = None,
    decision_plan: dict | None = None,
) -> GeneralAssistantActionView:
    ctx_lower = (extracted_ctx or "").lower()
    combined = f"{user_query} {bot_reply}".lower()
    triage_type, triage_conf, triage_has_jp = _parse_image_triage_metadata(extracted_ctx)

    # Gate on button_domain's OWN confidence (`domain_confidence`) rather than `route_confidence`
    dec_domain = ""
    if decision_plan:
        dom_conf = float(
            decision_plan.get("domain_confidence")
            if decision_plan.get("domain_confidence") is not None
            else (decision_plan.get("route_confidence") or 0.0)
        )
        if dom_conf >= 0.65:
            dec_domain = str(decision_plan.get("button_domain") or "").strip().lower()

    # Physical product / scale model kit / collectible photo -> dedicated product domain (never manga buttons!)
    if triage_type == "real_world_product" and triage_conf >= 0.65:
        domain = "product"
    elif triage_type == "document_table" and triage_conf >= 0.65:
        domain = "document"
    elif dec_domain in ("document", "social_art", "game", "news"):
        domain = dec_domain
    elif any(
        tag in ctx_lower
        for tag in (
            "=== attached pdf",
            "=== attached scanned pdf",
            "=== attached word",
            "=== attached excel",
            "=== youtube video information",
            "<untrusted_web_search_results url=",
        )
    ):
        domain = "document"
    elif any(
        tag in ctx_lower
        for tag in ("=== embedded x", "=== embedded pixiv", "=== embedded bluesky", "=== image", "=== unified multi-image")
    ) or any(k in combined for k in ("pixiv", "twitter", "x.com", "ศิลปิน", "ผู้วาด", "อนิเมะ", "มังงะ", "anime", "manga")):
        domain = "social_art"
    elif any(k in combined for k in ("เกม", "game", "steam", "pso2", "ngs", "build", "คลาส", "class", "เมต้า", "meta")):
        domain = "game"
    elif any(k in combined for k in ("ข่าว", "news", "ราคา", "หุ้น", "ทอง", "บิตคอยน์", "อัปเดต")):
        domain = "news"
    else:
        domain = "general"

    # Trust ImageTriage's visual dialogue flag first; for high-confidence manga_comic pages where
    # ImageTriage returned False (e.g. Chinese/Korean fan-TL comics), verify the OCR dialogue section.
    if triage_has_jp is True:
        has_foreign_dialogue = True
    elif triage_has_jp is False:
        has_foreign_dialogue = bool(
            triage_type == "manga_comic"
            and triage_conf >= 0.75
            and _has_foreign_comic_dialogue_in_ocr(extracted_ctx)
        )
    else:
        has_foreign_dialogue = _has_japanese_in_ocr_body_only(extracted_ctx)

    has_artist_or_social = bool(
        any(
            tag in ctx_lower
            for tag in ("=== embedded x", "=== embedded pixiv", "=== embedded bluesky", "author / artist:", "artist / illustrator:")
        )
        or domain == "social_art"
    )
    has_visual_image = bool(
        triage_type in ("anime_fanart", "real_world_product", "manga_comic", "meme_casual")
        or any(
            tag in ctx_lower
            for tag in (
                "=== embedded image",
                "=== image",
                "=== unified multi-image",
                "=== vision analysis & ocr",
            )
        )
        or (
            source_message is not None
            and any(
                a.filename.lower().endswith(IMAGE_EXTENSIONS)
                for a in (getattr(source_message, "attachments", None) or [])
            )
        )
    )
    if triage_type in ("document_table", "code_or_error"):
        has_visual_image = False

    # Phase 4-5: Prefer Decision-1 dynamic top-K button ranking when calibrated `button_scores` are available
    dynamic_specs = _select_dynamic_button_specs(
        domain=domain,
        button_scores=(decision_plan or {}).get("button_scores"),
        has_foreign_dialogue=has_foreign_dialogue,
        has_artist_or_social=has_artist_or_social,
        triage_type=triage_type,
        has_visual_image=has_visual_image,
    )
    debug_log(
        "ui",
        "BuildButtons",
        f"domain={domain} dec_dom={dec_domain or 'none'} triage={triage_type or 'none'} has_img={has_visual_image} foreign_dlg={has_foreign_dialogue} mode={'dynamic' if dynamic_specs else 'static'} dyn_labels={[s[0] for s in (dynamic_specs or [])]}",
    )
    if dynamic_specs:
        return GeneralAssistantActionView(
            channel_id,
            user_query,
            bot_reply,
            dynamic_specs,
            source_message=source_message,
            source_ctx=extracted_ctx,
        )

    # Fallback static domain-tailored specs (when Decision-1 was unavailable or on cooldown)
    if domain == "product":
        specs = [
            (
                "เช็ครุ่น & ราคาในไทย",
                "🏷️",
                discord.ButtonStyle.primary,
                "จากสินค้า โมเดล หรือฟิกเกอร์ที่ระบุไว้ในคำตอบก่อนหน้า ช่วยค้นหาข้อมูลรุ่นที่วางจำหน่ายจริง "
                "ไลน์สินค้า/สเกลที่เป็นไปได้ และราคาตลาดโดยประมาณในไทย (เช่น Shopee / ร้านโมเดล / ราคาเปิดตัว) ให้หน่อย",
                True,
            ),
            (
                "เทียบสเกล / รุ่นใกล้เคียง",
                "⚖️",
                discord.ButtonStyle.secondary,
                "ช่วยเปรียบเทียบความแตกต่างระหว่างสเกล รุ่นย่อย หรือไลน์สินค้าที่ใกล้เคียงกันของสิ่งนี้ "
                "(เช่น รายละเอียดงาน ข้อต่อ ขนาด และความคุ้มค่า) แบบตรงไปตรงมา ไม่อ้อมค้อม",
                True,
            ),
            (
                "สรุปจุดเด่น & รายละเอียด",
                "📌",
                discord.ButtonStyle.secondary,
                "ช่วยสรุปจุดเด่นทางกายภาพ สเปค หรือดีเทลที่น่าสนใจของสิ่งนี้จากภาพออกมาเป็น 3 ข้อสั้นๆ กระชับๆ ",
                False,
            ),
        ]
        return GeneralAssistantActionView(
            channel_id, user_query, bot_reply, specs, source_message=source_message, source_ctx=extracted_ctx
        )

    if domain == "document":
        specs = [
            (
                "สรุปประเด็นสำคัญ 3 ข้อ",
                "📌",
                discord.ButtonStyle.primary,
                "ช่วยสรุปใจความสำคัญและข้อสรุปหลักจากเอกสาร/เนื้อหานี้ให้กระชับที่สุดเพียง 3 ข้อ",
                False,
            ),
            (
                "สรุปสิ่งที่ต้องทำ",
                "📋",
                discord.ButtonStyle.secondary,
                "ช่วยสรุปขั้นตอนที่ต้องทำ เงื่อนไขสำคัญ หรือรายการเช็กลิสต์ที่เอาไปใช้ต่อได้ทันทีจากเอกสาร/เนื้อหานี้",
                False,
            ),
            (
                "เจาะลึกรายละเอียดสำคัญ",
                "🔍",
                discord.ButtonStyle.secondary,
                "ช่วยขยายความรายละเอียดเชิงลึก ตัวเลข เงื่อนไข หรือจุดที่มักถูกมองข้ามในเอกสาร/เนื้อหานี้ให้ชัดเจนขึ้น",
                False,
            ),
        ]
        return GeneralAssistantActionView(
            channel_id, user_query, bot_reply, specs, source_message=source_message, source_ctx=extracted_ctx
        )

    if domain == "social_art":
        specs = []
        if has_foreign_dialogue:
            specs.append(
                (
                    "แปลลงภาพ (In-Bubble)",
                    "🎨",
                    discord.ButtonStyle.primary,
                    "__IN_BUBBLE_MANGA_TH__",
                    False,
                )
            )
            specs.append(
                (
                    "เจาะลึกตัวละคร & มุก",
                    "📖",
                    discord.ButtonStyle.secondary,
                    "ช่วยอธิบายเจาะลึกเฉพาะความสัมพันธ์ของตัวละครในเรื่อง (Canon lore/นิสัยตัวละคร) และเกร็ดคำศัพท์หรือมุกภาษาญี่ปุ่นในฉากนี้เพิ่มเติม "
                    "โดยไม่ต้องแปลบทสนทนาซ้ำทั้งหมด คงการสะกดชื่อตัวละครและศัพท์เฉพาะให้สอดคล้องกับบริบทก่อนหน้า (ห้ามแปลชื่อเฉพาะตรงตัว และห้ามสร้างตาราง) ",
                    False,
                )
            )
        elif has_visual_image:
            specs.append(
                (
                    "ดูรายละเอียดภาพเพิ่ม",
                    "📌",
                    discord.ButtonStyle.primary,
                    "__DEEP_IMAGE_INSPECT__",
                    False,
                )
            )
        else:
            specs.append(
                (
                    "เจาะลึกเนื้อเรื่อง & ตัวละคร",
                    "📖",
                    discord.ButtonStyle.primary,
                    "ช่วยค้นหาข้อมูลและอธิบายเจาะลึกเรื่องย่อ ตัวละครหลัก และข้อมูลผู้แต่งของเรื่องนี้เพิ่มเติม โดยอ้างอิงเฉพาะข้อเท็จจริงที่มีหลักฐานยืนยัน (ห้ามแต่งข้อมูลเองและห้ามสร้างตาราง) ",
                    True,
                )
            )

        specs.append(
            (
                "หาผลงานอื่นของศิลปิน",
                "🔍",
                discord.ButtonStyle.secondary,
                "ช่วยค้นหาข้อมูลเพิ่มเติมเกี่ยวกับศิลปิน ผู้วาด (บัญชี X / Pixiv) แนวผลงาน และซีรีส์ที่เกี่ยวข้องกับโพสต์นี้ให้หน่อย "
                "นำเสนอเป็นย่อหน้าสั้นๆ หรือหัวข้อย่อย (`-`) เท่านั้น ห้ามสร้างตารางเด็ดขาด "
                "หากมีบัญชี X (Twitter) ให้ใส่เป็นลิงก์คลิกได้ในรูปแบบ `[@username](https://x.com/username)` "
                "คงชื่อศิลปิน/ผู้วาดตามต้นฉบับทุกตัวอักษรโดยไม่แปลหรือทับศัพท์เป็นไทย และคงชื่อตัวละครให้สอดคล้องกับบริบทก่อนหน้า",
                True,
            )
        )
        return GeneralAssistantActionView(
            channel_id, user_query, bot_reply, specs, source_message=source_message, source_ctx=extracted_ctx
        )

    if domain == "game":
        specs = [
            (
                "แนะนำแนวทางเล่น / Build",
                "🎮",
                discord.ButtonStyle.primary,
                "ช่วยแนะนำแนวทางการเล่น การจัดสาย/อุปกรณ์ หรือเคล็ดลับสำคัญสำหรับผู้เล่นในเรื่องนี้พร้อมเช็คข้อมูลล่าสุดให้หน่อย",
                True,
            ),
            (
                "เทียบข้อดี-ข้อเสีย",
                "⚖️",
                discord.ButtonStyle.secondary,
                "ช่วยวิเคราะห์จุดเด่น ข้อด้อย และความคุ้มค่าของเกม/สายการเล่นนี้แบบตรงไปตรงมา ไม่อ้อมค้อมให้หน่อย",
                True,
            ),
            (
                "สรุปสั้น 3 ข้อ",
                "📌",
                discord.ButtonStyle.secondary,
                "ช่วยสรุปใจความสำคัญจากคำตอบเมื่อครู่ให้กระชับที่สุดเพียง 3 ข้อ",
                False,
            ),
        ]
        return GeneralAssistantActionView(
            channel_id, user_query, bot_reply, specs, source_message=source_message, source_ctx=extracted_ctx
        )

    if domain == "news":
        specs = [
            (
                "เช็คผลกระทบ & แนวโน้ม",
                "📈",
                discord.ButtonStyle.primary,
                "ช่วยค้นหาอัปเดตล่าสุดและวิเคราะห์ผลกระทบหรือแนวโน้มที่อาจจะเกิดขึ้นต่อจากข่าวนี้ให้หน่อย",
                True,
            ),
            (
                "สรุปสั้น 3 ข้อ",
                "📌",
                discord.ButtonStyle.secondary,
                "ช่วยสรุปข้อเท็จจริงสำคัญจากข่าวนี้ออกมาเป็น 3 ข้อสั้นๆ อ่านจบใน 10 วินาที",
                False,
            ),
            (
                "เช็คข้อมูลเพิ่มเติม",
                "🔍",
                discord.ButtonStyle.secondary,
                "ช่วยค้นหาข้อมูลเบื้องหลังและเช็คข้อเท็จจริงเพิ่มเติมของประเด็นนี้ให้หน่อย",
                True,
            ),
        ]
        return GeneralAssistantActionView(
            channel_id, user_query, bot_reply, specs, source_message=source_message, source_ctx=extracted_ctx
        )

    specs = [
        (
            "เทียบข้อดี-ข้อเสีย",
            "⚖️",
            discord.ButtonStyle.primary,
            "ช่วยวิเคราะห์ข้อดี ข้อเสีย ความคุ้มค่า และข้อควรระวังของเรื่องนี้แบบตรงไปตรงมา ไม่อ้อมค้อมให้หน่อย",
            True,
        ),
        (
            "เสนอตัวเลือก / มุมมองเพิ่ม",
            "💡",
            discord.ButtonStyle.secondary,
            "จากเรื่องที่คุยกันเมื่อครู่ ช่วยเสนอทางเลือกอื่นที่น่าสนใจกว่า หรือมุมมองและข้อควรระวังที่ควรรู้เพิ่มเติมให้หน่อย",
            True,
        ),
        (
            "สรุปสั้น 3 ข้อ",
            "📌",
            discord.ButtonStyle.secondary,
            "ช่วยสรุปใจความสำคัญจากคำตอบเมื่อครู่ให้กระชับที่สุดเพียง 3 ข้อ (Bullet points)",
            False,
        ),
    ]
    return GeneralAssistantActionView(
        channel_id, user_query, bot_reply, specs, source_message=source_message, source_ctx=extracted_ctx
    )


# ==============================================================================
# 3. INTERACTIVE PERSISTENT USER MEMORY MODAL & ACTION BUTTONS (5-Field Structured)
# ==============================================================================
def _withholds_memory_card(interaction: discord.Interaction) -> bool:
    """Outside a server a reply cannot be hidden, and only the owner may get a memory card by DM."""
    return interaction.guild is None and not is_owner_user(interaction.user)


class MemoryEditModal(discord.ui.Modal, title="แก้ไขความจำถาวร (User Memory)"):
    # All modal TextInput labels strictly <= 45 chars (Discord Form Body limit!)
    display_name_input = discord.ui.TextInput(
        label="ชื่อที่แสดงในความจำ (Display Name)",
        placeholder="เช่น Partner (Owner) หรือชื่อเล่น",
        required=True,
        max_length=36,
    )
    pinned_facts_input = discord.ui.TextInput(
        label="ข้อมูลถาวรที่ปักหมุด (แยกบรรทัดหรือ ;)",
        style=discord.TextStyle.paragraph,
        placeholder="ข้อมูลถาวรที่ไม่ให้ถูกลบอัตโนมัติ (เช่น สเปคคอม, กาแฟที่ชอบ, งานที่ทำ)",
        required=False,
        max_length=2400,
    )
    favorite_topics_input = discord.ui.TextInput(
        label="หัวข้อที่ชอบ (แยกบรรทัดหรือ ,)",
        style=discord.TextStyle.paragraph,
        placeholder="เช่น PSO2 NGS, Anime & Manga, Software & Coding",
        required=False,
        max_length=1200,
    )
    custom_notes_input = discord.ui.TextInput(
        label="บันทึกระยะสั้น (แยกบรรทัดหรือ ;)",
        style=discord.TextStyle.paragraph,
        placeholder="พิมพ์บันทึกระยะสั้นทีละบรรทัด หรือคั่นด้วย ;",
        required=False,
        max_length=2300,
    )
    recent_topics_input = discord.ui.TextInput(
        label="เรื่องที่คุยล่าสุด (แยกบรรทัดหรือ ;)",
        style=discord.TextStyle.paragraph,
        placeholder="พิมพ์หัวข้อที่คุยล่าสุดทีละบรรทัด หรือคั่นด้วย ;",
        required=False,
        max_length=1100,
    )

    def __init__(self, target_uid: str):
        super().__init__()
        self.target_uid = str(target_uid)
        prof = ensure_user_profile_exists(self.target_uid)
        # Clamp every default strictly to its TextInput max_length to prevent HTTP 400
        self.display_name_input.default = str(prof.get("display_name") or "")[:36]
        # One item per line, so items containing "," or ";" survive a save
        self.pinned_facts_input.default = "\n".join(prof.get("pinned_facts") or [])[:2400]
        self.favorite_topics_input.default = "\n".join(prof.get("favorite_topics") or [])[:1200]
        self.custom_notes_input.default = "\n".join(prof.get("custom_notes") or [])[:2300]
        self.recent_topics_input.default = "\n".join(prof.get("recent_topics") or [])[:1100]

    async def on_submit(self, interaction: discord.Interaction):
        # Defer immediately BEFORE Discord cloud backup so slow network never hits the 3-second limit!
        is_guild = interaction.guild is not None
        await interaction.response.defer(thinking=True, ephemeral=is_guild)
        new_disp = self.display_name_input.value.strip()
        raw_pinned = self.pinned_facts_input.value.strip()
        raw_favs = self.favorite_topics_input.value.strip()
        raw_notes = self.custom_notes_input.value.strip()
        raw_recents = self.recent_topics_input.value.strip()

        def _items(raw: str, default: str | None, separators: str) -> list[str] | None:
            # None leaves an untouched field exactly as stored
            if raw == str(default or "").strip():
                return None
            pattern = r"\n+" if "\n" in raw else separators
            return [x.strip() for x in re.split(pattern, raw) if x.strip()]

        new_pinned = _items(raw_pinned, self.pinned_facts_input.default, r"[;\n]+")
        new_favs = _items(raw_favs, self.favorite_topics_input.default, r"[,;،\n]+")
        new_notes = _items(raw_notes, self.custom_notes_input.default, r"[;\n]+")
        new_recents = _items(raw_recents, self.recent_topics_input.default, r"[;\n]+")

        await update_user_memory_fields(
            self.target_uid,
            display_name=new_disp or None,
            pinned_facts=new_pinned,
            favorite_topics=new_favs,
            custom_notes=new_notes,
            recent_topics=new_recents,
        )

        card_text = format_user_memory_card(
            self.target_uid,
            header_title="บันทึกการแก้ไขความจำถาวร (#yukinon-memory) เรียบร้อยแล้วค่ะ",
        )
        if _withholds_memory_card(interaction):
            await interaction.followup.send(memory_notice_without_card(card_text))
            return
        view = MemoryActionView(requester_id=interaction.user.id, target_uid=self.target_uid)
        await _send_interaction_with_auto_view(
            interaction,
            card_text,
            view,
            chunked_header="❄️ บันทึกการแก้ไขความจำเรียบร้อยแล้วค่ะ:",
            allow_view_on_error=True,
            ephemeral=is_guild,
        )

    async def on_error(self, interaction: discord.Interaction, error: Exception) -> None:
        api_log(f"MemoryEditModal Error -> {type(error).__name__}: {str(error)[:160]}")
        await _safe_send_ephemeral_error(
            interaction,
            f"บันทึกความจำติดขัดนิดหน่อยค่ะ (`{type(error).__name__}`) ลองใหม่อีกทีนะคะ",
        )


class MemoryActionView(AutoDisappearingView):
    def __init__(self, requester_id: int, target_uid: str):
        super().__init__(timeout=300.0)
        self.requester_id = int(requester_id)
        self.target_uid = str(target_uid)

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if interaction.user.id != self.requester_id and not is_owner_user(interaction.user):
            await interaction.response.send_message(
                "ปุ่มนี้ให้เฉพาะเจ้าของข้อมูลกดเท่านั้นนะคะ", ephemeral=True
            )
            return False
        return True

    @discord.ui.button(label="แก้ไขความจำ (Edit)", style=discord.ButtonStyle.primary, emoji="✏️")
    async def btn_edit_memory(self, interaction: discord.Interaction, button: discord.ui.Button):
        if _withholds_memory_card(interaction):
            # The edit form is pre-filled with the stored memory
            await interaction.response.send_message(memory_notice_without_card(""))
            return
        await interaction.response.send_modal(MemoryEditModal(target_uid=self.target_uid))

    @discord.ui.button(label="ล้างเรื่องล่าสุด", style=discord.ButtonStyle.secondary, emoji="🧹")
    async def btn_clear_recent(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.defer()
        await update_user_memory_fields(self.target_uid, recent_topics=[])
        card_text = format_user_memory_card(
            self.target_uid, header_title="ล้างรายการเรื่องที่คุยล่าสุดเรียบร้อยแล้วค่ะ"
        )
        await self._send_card_privately(interaction, card_text)

    async def _send_card_privately(self, interaction: discord.Interaction, card_text: str) -> None:
        """Edits in place only where the message is already private; a public answer is never replaced."""
        if _withholds_memory_card(interaction):
            await interaction.followup.send(memory_notice_without_card(card_text))
            return
        if interaction.guild is None or interaction.message.flags.ephemeral:
            await _safe_edit_or_followup_after_defer(
                interaction, card_text, self, ephemeral=(interaction.guild is not None)
            )
            return
        await _send_interaction_with_auto_view(
            interaction,
            card_text,
            MemoryActionView(requester_id=interaction.user.id, target_uid=self.target_uid),
            allow_view_on_error=True,
            ephemeral=True,
        )

    @discord.ui.button(label="รีเซ็ตความจำ", style=discord.ButtonStyle.danger, emoji="🗑️")
    async def btn_reset_memory(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.defer()
        await update_user_memory_fields(
            self.target_uid,
            pinned_facts=[],
            favorite_topics=[],
            custom_notes=[],
            recent_topics=[],
        )
        card_text = format_user_memory_card(
            self.target_uid, header_title="รีเซ็ตความจำถาวรเรียบร้อยแล้วค่ะ (คงข้อมูล OT ไว้ให้ครบ)"
        )
        await self._send_card_privately(interaction, card_text)


def parse_memory_record_metadata(mem_reply_text: str) -> str:
    m = re.search(r"\[MEM_RECORD:\s*uid=(\d+)\s*\]", mem_reply_text or "")
    return m.group(1).strip() if m else ""


# ==============================================================================
# 4. INTERACTIVE OVERTIME (OT) MODAL & ACTION BUTTONS
# ==============================================================================
class OTEditModal(discord.ui.Modal, title="แก้ไขรายการบันทึก OT"):
    date_input = discord.ui.TextInput(
        label="วันที่ (DD/MM/YYYY พ.ศ. หรือ ค.ศ.)",
        placeholder="เช่น 17/11/2569",
        required=True,
        max_length=16,
    )
    time_input = discord.ui.TextInput(
        label="ช่วงเวลา OT (HH.MM - HH.MM)",
        placeholder="เช่น 18.00 - 21.00",
        required=True,
        max_length=20,
    )
    detail_input = discord.ui.TextInput(
        label="รายละเอียดงาน",
        style=discord.TextStyle.paragraph,
        placeholder="ระบุรายละเอียดงานที่ทำล่วงเวลา...",
        required=True,
        max_length=300,
    )

    def __init__(self, default_date: str = "", default_slot: str = "", default_detail: str = ""):
        super().__init__()
        self.original_date = str(default_date or "")
        if default_date:
            self.date_input.default = str(default_date)[:16]
        if default_slot:
            self.time_input.default = str(default_slot)[:20]
        if default_detail:
            self.detail_input.default = str(default_detail)[:300]

    async def on_submit(self, interaction: discord.Interaction):
        await interaction.response.defer(thinking=True)
        # An unreadable date would be saved as today and then replace the original record
        new_key = _parse_stored_ot_date(self.date_input.value.strip())
        try:
            datetime(*(new_key or (0, 0, 0)))
        except ValueError:
            await _safe_send_ephemeral_error(
                interaction,
                "อ่านวันที่ไม่ได้ค่ะ กรุณาใส่เป็น DD/MM/YYYY (เช่น 17/11/2569) รายการเดิมยังอยู่นะคะ",
            )
            return
        cmd_str = f"จด OT {self.date_input.value.strip()} {self.time_input.value.strip()} {self.detail_input.value.strip()}"

        class _ProxyMsg:
            def __init__(self, inter: discord.Interaction):
                self.author = inter.user
                self.channel = inter.channel
                self.guild = inter.guild

        reply = await process_ot_request(_ProxyMsg(interaction), cmd_str)
        rec_date, rec_slot, rec_detail = parse_ot_record_metadata(reply)
        # The user moved the record to another date: drop the old one only after the new one saved
        old_key = _parse_stored_ot_date(self.original_date) if self.original_date else None
        prof = user_profiles.get(str(interaction.user.id))
        if rec_date and prof and old_key and new_key != old_key and _parse_stored_ot_date(rec_date) == new_key:
            if _delete_ot_entries(prof, self.original_date):
                await save_user_profiles_local_async()
                await backup_user_profiles_to_discord(force=True)
        view = (
            OTActionView(
                owner_id=interaction.user.id,
                record_date=rec_date,
                record_slot=rec_slot,
                record_detail=rec_detail,
            )
            if rec_date and not is_failure_or_refusal_reply(reply)
            else None
        )
        await _send_interaction_with_auto_view(
            interaction,
            reply,
            view,
            chunked_header="❄️ อัปเดตเวลา OT เรียบร้อยแล้วค่ะ:",
        )

    async def on_error(self, interaction: discord.Interaction, error: Exception) -> None:
        api_log(f"OTEditModal Error -> {type(error).__name__}: {str(error)[:160]}")
        await _safe_send_ephemeral_error(
            interaction,
            f"บันทึกรายการ OT ติดขัดนิดหน่อยค่ะ (`{type(error).__name__}`) ลองใหม่อีกทีนะคะ",
        )


class OTActionView(AutoDisappearingView):
    def __init__(self, owner_id: int, record_date: str = "", record_slot: str = "", record_detail: str = ""):
        super().__init__(timeout=300.0)
        self.owner_id = owner_id
        self.record_date = record_date
        self.record_slot = record_slot
        self.record_detail = record_detail

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if interaction.user.id != self.owner_id:
            await interaction.response.send_message("ปุ่มนี้ให้เฉพาะเจ้าของรายการ OT กดเท่านั้นนะคะ", ephemeral=True)
            return False
        return True

    @discord.ui.button(label="ดูตาราง OT เดือนนี้", style=discord.ButtonStyle.primary, emoji="📊")
    async def btn_monthly_table(self, interaction: discord.Interaction, button: discord.ui.Button):
        uid_str = str(interaction.user.id)
        ot_logs = (user_profiles.get(uid_str) or {}).get("ot_logs") or []
        now_th = datetime.now(ZoneInfo("Asia/Bangkok"))
        target_y, target_m = now_th.year, now_th.month
        if self.record_date:
            pk = _parse_stored_ot_date(self.record_date)
            if pk:
                target_y, target_m = pk[0], pk[1]
        summary_md = build_monthly_ot_summary_markdown(
            ot_logs, target_y, target_m, auto_report_enabled=is_user_ot_auto_report_enabled(user_profiles.get(uid_str))
        )
        display_summary = format_markdown_tables_for_discord(summary_md)
        if len(display_summary) <= 1950:
            await interaction.response.send_message(display_summary, ephemeral=True)
        else:
            await interaction.response.send_message(
                content=f"📊 ตาราง OT เดือน `{target_m:02d}/{target_y + 543}` ยาวเกิน 2,000 ตัวอักษร ฉันแนบเป็นไฟล์ไว้ให้นะคะ:",
                file=discord.File(
                    io.StringIO(summary_md),
                    filename=f"ot_summary_{target_m:02d}_{target_y + 543}.md",
                ),
                ephemeral=True,
            )

    @discord.ui.button(label="แก้ไขรายการนี้", style=discord.ButtonStyle.secondary, emoji="✏️")
    async def btn_edit_ot(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.send_modal(
            OTEditModal(
                default_date=self.record_date,
                default_slot=self.record_slot,
                default_detail=self.record_detail,
            )
        )

    @discord.ui.button(label="ลบรายการนี้", style=discord.ButtonStyle.danger, emoji="🗑️")
    async def btn_delete_ot(self, interaction: discord.Interaction, button: discord.ui.Button):
        uid_str = str(interaction.user.id)
        prof = user_profiles.get(uid_str)
        if not prof or not self.record_date:
            await interaction.response.send_message("ไม่พบข้อมูลรายการที่จะลบค่ะ", ephemeral=True)
            return
        await interaction.response.defer()
        if _delete_ot_entries(prof, self.record_date):
            await save_user_profiles_local_async()
            await backup_user_profiles_to_discord(force=True)
            self.stop()
            self.message = None
            await _safe_edit_or_followup_after_defer(
                interaction,
                f"🗑️ ลบรายการบันทึก OT ของวันที่ **`{self.record_date}`** เรียบร้อยแล้วค่ะ",
                None,
            )
        else:
            await interaction.followup.send(
                f"ไม่พบรายการวันที่ `{self.record_date}` ในระบบแล้วค่ะ", ephemeral=True
            )


def parse_ot_record_metadata(ot_reply_text: str) -> tuple[str, str, str]:
    m = re.search(
        r"\[OT_RECORD:\s*uid=\d+\s*\|\s*date=([0-9/\-]+)\s*\|\s*slot=([0-9:.]+-[0-9:.]+)\s*\|\s*hours=[0-9.]+\s*\|\s*detail=(.+)\]\s*$",
        ot_reply_text or "",
        re.MULTILINE,
    )
    if not m:
        return "", "", ""
    return m.group(1).strip(), m.group(2).strip(), m.group(3).strip()


# ==============================================================================
# 5. NATIVE SLASH COMMANDS & RIGHT-CLICK CONTEXT MENUS
# ==============================================================================
def register_app_commands(bot: commands.Bot):
    async def _refusal_reason(interaction: discord.Interaction) -> str:
        if ALLOWED_GUILD_IDS and interaction.guild is not None and interaction.guild.id not in ALLOWED_GUILD_IDS:
            return "เซิร์ฟเวอร์นี้ยังไม่ได้เปิดสิทธิ์ให้ฉันใช้งานนะคะ"
        if interaction.guild is None and not await is_dm_user_allowed(bot, interaction.user):
            return "ข้อความส่วนตัวเปิดให้เฉพาะสมาชิกของเซิร์ฟเวอร์ที่ได้รับสิทธิ์ค่ะ"
        # An interaction must be answered within 3s, so refuse instead of waiting for the restore
        restore_done = getattr(bot, "_restore_done", None)
        if not state.profiles_restored and getattr(bot, "ws", None) is not None and restore_done is not None:
            if not restore_done.is_set():
                return "ระบบกำลังเริ่มทำงานค่ะ ลองใหม่อีกครู่หนึ่งนะคะ"
        if not is_owner_user(interaction.user) and not allow_user_request(interaction.user.id):
            return "ส่งมาถี่เกินไปแล้วค่ะ เว้นสักครู่แล้วค่อยลองใหม่นะคะ"
        return ""

    async def _verify_allowed_guild_interaction(interaction: discord.Interaction) -> bool:
        reason = await _refusal_reason(interaction)
        if not reason:
            return True
        await _safe_send_ephemeral_error(interaction, reason)
        return False

    bot.tree.interaction_check = _verify_allowed_guild_interaction

    @bot.tree.error
    async def on_app_command_error(interaction: discord.Interaction, error: app_commands.AppCommandError):
        orig = getattr(error, "original", error)
        if isinstance(error, app_commands.CheckFailure):
            return
        cmd_name = getattr(interaction.command, "name", "unknown")
        api_log(f"AppCommand Error (/{cmd_name}) -> {type(orig).__name__}: {str(orig)[:180]}")
        await _safe_send_ephemeral_error(
            interaction,
            f"คำสั่ง `/{cmd_name}` ติดขัดนิดหน่อยค่ะ (`{type(orig).__name__}`) ลองใหม่อีกทีนะคะ",
        )

    @bot.tree.command(name="memory", description="ดู แก้ไข ปักหมุด หรือรีเซ็ตข้อมูลความจำถาวร (user_profiles.json)")
    @app_commands.describe(
        action="เลือกการทำงานกับความจำถาวร",
        value="ข้อความสำหรับปักหมุดข้อมูลถาวร เพิ่มบันทึก หรือเพิ่มหัวข้อที่ชอบ",
        member="เลือกสมาชิกที่ต้องการดู/แก้ไข (เฉพาะเจ้าของบอท เว้นว่างเพื่อดูของตัวเอง)",
    )
    @app_commands.choices(
        action=[
            app_commands.Choice(name="ดูข้อมูลความจำ (View & Buttons)", value="view"),
            app_commands.Choice(name="เปิดหน้าต่างแก้ไข (Edit Modal)", value="edit_modal"),
            app_commands.Choice(name="ปักหมุดข้อมูลถาวร (Pin Fact)", value="pin_fact"),
            app_commands.Choice(name="เพิ่มบันทึกระยะสั้น (Add Note)", value="add_note"),
            app_commands.Choice(name="เพิ่มหัวข้อที่ชอบ (Add Topic)", value="add_topic"),
            app_commands.Choice(name="ล้างเรื่องล่าสุด (Clear Recent)", value="clear_recent"),
        ]
    )
    async def slash_memory(
        interaction: discord.Interaction,
        action: str = "view",
        value: str = "",
        member: discord.User | None = None,
    ):
        target_user = member if (member is not None and is_owner_user(interaction.user)) else interaction.user
        target_uid = str(target_user.id)
        owner_flag = is_owner_user(target_user)
        raw_disp = getattr(target_user, "display_name", "") or getattr(target_user, "name", "")
        ensure_user_profile_exists(
            target_uid,
            display_name="Partner (Owner)" if owner_flag else raw_disp,
            username=getattr(target_user, "name", ""),
            is_owner=owner_flag,
        )

        # Modals MUST be sent as the immediate initial response (never deferred beforehand)
        if action == "edit_modal":
            if _withholds_memory_card(interaction):
                await interaction.response.send_message(memory_notice_without_card(""))
                return
            await interaction.response.send_modal(MemoryEditModal(target_uid=target_uid))
            return

        is_guild = interaction.guild is not None
        await interaction.response.defer(thinking=True, ephemeral=is_guild)

        class _ProxyMemMsg:
            def __init__(self):
                self.author = interaction.user
                self.channel = interaction.channel
                self.guild = interaction.guild

        mention_prefix = f"<@{target_uid}> " if target_uid != str(interaction.user.id) else ""
        if action == "pin_fact" and value.strip():
            cmd_str = f"{mention_prefix}ปักหมุดความจำ {value.strip()}"
        elif action == "add_note" and value.strip():
            cmd_str = f"{mention_prefix}เพิ่มบันทึก {value.strip()}"
        elif action == "add_topic" and value.strip():
            cmd_str = f"{mention_prefix}เพิ่มหัวข้อที่ชอบ {value.strip()}"
        elif action == "clear_recent":
            cmd_str = f"{mention_prefix}ล้างเรื่องล่าสุด"
        else:
            cmd_str = f"{mention_prefix}ดูความจำ"

        reply, resolved_uid = await process_memory_request(_ProxyMemMsg(), cmd_str)
        if _withholds_memory_card(interaction):
            await interaction.followup.send(memory_notice_without_card(reply))
            return
        view = MemoryActionView(requester_id=interaction.user.id, target_uid=resolved_uid)
        await _send_interaction_with_auto_view(
            interaction,
            reply,
            view,
            chunked_header="❄️ ข้อมูลความจำพร้อมแล้วค่ะ:",
            allow_view_on_error=True,
            ephemeral=is_guild,
        )

    @bot.tree.command(name="code", description="วิเคราะห์โค้ด, Stack Trace, SQL หรือ Manifest ตามมาตรฐาน Enterprise")
    @app_commands.describe(
        focus="เลือกความเชี่ยวชาญเฉพาะทางที่ต้องการเน้น",
        prompt="คำถามหรือวางโค้ด / Stack Trace ที่ต้องการให้ตรวจสอบ",
        attachment="แนบไฟล์ซอร์สโค้ด, Log, SQL, YAML หรือภาพหน้าจอ Error (ถ้ามี)",
    )
    @app_commands.choices(
        focus=[
            app_commands.Choice(name="Auto-Detect (Full-Stack & Stack Trace)", value="auto"),
            app_commands.Choice(name="Java / Maven / Spring Boot / JPA", value="java_spring"),
            app_commands.Choice(name="Oracle SQL / PL/SQL / Explain Plan", value="oracle_sql"),
            app_commands.Choice(name="Node.js / React / Bootstrap", value="node_react"),
            app_commands.Choice(name="Docker / Kubernetes / Microservices", value="docker_k8s"),
        ]
    )
    async def slash_code(
        interaction: discord.Interaction,
        prompt: str,
        focus: str = "auto",
        attachment: discord.Attachment | None = None,
    ):
        # Refused before the public defer, so the notice stays private. Text is capped lower than
        # binary formats because it is decoded whole on a 512 MB host.
        if attachment is not None:
            binary = attachment.filename.lower().endswith(IMAGE_EXTENSIONS + (".pdf", ".docx", ".xlsx"))
            limit_mb = 25 if binary else 2
            if attachment.size > limit_mb * 1024 * 1024:
                size_mb = round(attachment.size / (1024 * 1024), 2)
                await interaction.response.send_message(
                    f"ไฟล์ `{attachment.filename}` ใหญ่เกิน {limit_mb} MB ค่ะ (`{size_mb} MB`) ลองตัดแบ่งไฟล์หรือส่งเฉพาะส่วนที่เกี่ยวข้องมานะคะ",
                    ephemeral=True,
                )
                return
        await interaction.response.defer(thinking=True)
        focus_notes = {
            "java_spring": "[Focus: Java 17/21, Maven pom.xml, Spring Boot, @Transactional, JPA/Hibernate N+1, and Exception Handling]",
            "oracle_sql": "[Focus: Oracle SQL, ORA- errors, Execution Plan, Foreign Key Indexes, Bind Variables, and PL/SQL Packages]",
            "node_react": "[Focus: Node.js Async/Event Loop, React Hooks/State, TypeScript, and Bootstrap 5 Grid/Utility best practices]",
            "docker_k8s": "[Focus: Multi-stage Dockerfile security, Kubernetes Probes/Resources, OOMKilled/CrashLoopBackOff, and Microservices/RabbitMQ]",
        }
        prefix = f"{focus_notes[focus]}\n" if focus in focus_notes else ""

        att_block = ""
        if attachment is not None:
            raw_b = await attachment.read()
            fname = attachment.filename.lower()
            if fname.endswith(IMAGE_EXTENSIONS):
                ocr_out = await extract_image_via_transient_ocr(raw_b, attachment.filename, run_source_lookup=False)
                att_block = f"\n\n=== Attached Screenshot OCR (`{attachment.filename}`) ===\n{ocr_out}"
            elif fname.endswith(".pdf"):
                pdf_block, _ = await extract_pdf_context_async(raw_b, attachment.filename)
                att_block = f"\n\n{pdf_block}"
            elif fname.endswith(".docx"):
                doc_txt = await asyncio.to_thread(parse_docx_bytes, raw_b)
                att_block = f"\n\n=== Attached Word Document: `{attachment.filename}` ===\n{doc_txt}"
            elif fname.endswith(".xlsx"):
                xls_txt = await asyncio.to_thread(parse_xlsx_bytes_to_markdown, raw_b)
                att_block = f"\n\n=== Attached Excel: `{attachment.filename}` ===\n{xls_txt}"
            else:
                decoded = raw_b.decode("utf-8", errors="replace")
                formatted = format_code_or_log_attachment(
                    decoded,
                    is_log=fname.endswith(".log"),
                    is_source=fname.endswith(CODE_AND_LOG_EXTENSIONS) and not fname.endswith(".log"),
                )
                att_block = f"\n\n=== Attached File: `{attachment.filename}` ===\n```\n{formatted}\n```"

        full_prompt = f"{prefix}{prompt}{att_block}"
        tool_ctx = ToolExecutionContext(
            channel_id=interaction.channel_id,
            guild=interaction.guild,
            channel=interaction.channel,
            speaker_user=interaction.user,
            mode="code",
        )
        answer, _ = await query_ai_chat(
            full_prompt,
            system_prompt=CODE_SYSTEM_PROMPT,
            mode="code",
            channel_id=interaction.channel_id,
            temperature=0.2,
            allow_agentic_search=False,
            has_fresh_attachment=bool(att_block),
            speaker_user=interaction.user,
            decision_plan={"route": "code", "route_confidence": 0.99, "needs_web_search": False, "search_confidence": 0.99},
            tool_ctx=tool_ctx,
        )
        answer = defuse_ot_markers(answer, tool_ctx)
        view = (
            CodeReviewActionView(interaction.user.id, interaction.channel_id, prompt, answer)
            if should_attach_interactive_view(prompt, answer, use_coder=True, extracted_ctx=att_block)
            else None
        )
        await _send_interaction_with_auto_view(
            interaction, answer, _with_reminder_view(tool_ctx, interaction.user.id, view),
            chunked_header="❄️ ดูให้เรียบร้อยแล้วค่ะ:"
        )
        await _send_tool_images(interaction, tool_ctx)

    @bot.tree.command(name="ot", description="บันทึกเวลาทำ OT, แก้ไข, ลบ หรือดูตารางสรุปรายเดือน")
    @app_commands.describe(
        action="เลือกการทำงาน (จด OT / สรุปตาราง / แก้ไข / ลบ)",
        detail="รายละเอียดงาน (เช่น แก้ระบบ e-Tax PDF)",
        date="วันที่ (เช่น วันนี้, เมื่อวาน, 15/11/2569 — เว้นว่างได้)",
        time_range="ช่วงเวลา (เช่น 18.00 - 21.00 — เว้นว่างได้สำหรับวันทำงานปกติ)",
    )
    @app_commands.choices(
        action=[
            app_commands.Choice(name="จด / บันทึก OT", value="log"),
            app_commands.Choice(name="ดูตารางสรุป OT เดือนนี้", value="summary"),
            app_commands.Choice(name="ดูตารางสรุป OT เดือนที่แล้ว", value="prev_summary"),
            app_commands.Choice(name="แก้รายละเอียดงาน OT", value="edit"),
            app_commands.Choice(name="ลบรายการ OT", value="delete"),
            app_commands.Choice(name="เปิด/ปิด สรุป OT อัตโนมัติทาง DM", value="auto_toggle"),
        ]
    )
    async def slash_ot(
        interaction: discord.Interaction,
        action: str = "log",
        detail: str = "",
        date: str = "",
        time_range: str = "",
    ):
        await interaction.response.defer(thinking=True)
        now_th = datetime.now(ZoneInfo("Asia/Bangkok"))
        if action == "summary":
            cmd_text = f"สรุป OT {date}".strip()
        elif action == "prev_summary":
            py, pm, _ = get_previous_month_info(now_th)
            cmd_text = f"สรุป OT {pm:02d}/{py + 543}"
        elif action == "delete":
            cmd_text = f"ลบ OT {date}".strip()
        elif action == "edit":
            cmd_text = f"แก้ OT {date} {detail}".strip()
        elif action == "auto_toggle":
            cmd_text = "สลับสรุป OT อัตโนมัติ"
        else:
            parts = ["จด OT", date.strip(), time_range.strip(), detail.strip()]
            cmd_text = " ".join(p for p in parts if p)

        class _ProxyMsg:
            def __init__(self, inter: discord.Interaction):
                self.author = inter.user
                self.channel = inter.channel
                self.guild = inter.guild

        reply = await process_ot_request(_ProxyMsg(interaction), cmd_text)
        rec_date, rec_slot, rec_detail = parse_ot_record_metadata(reply)
        view = (
            OTActionView(interaction.user.id, rec_date, rec_slot, rec_detail)
            if rec_date and not is_failure_or_refusal_reply(reply)
            else None
        )
        await _send_interaction_with_auto_view(
            interaction, reply, view, chunked_header="❄️ สรุปเวลา OT พร้อมแล้วค่ะ:"
        )

    @bot.tree.command(name="yukipedia", description="ค้นหาข้อมูลเรียลไทม์ วิเคราะห์ข่าว เกม อนิเมะ หรือสรุปหัวข้อพร้อมปุ่มแนะนำ")
    @app_commands.describe(query="หัวข้อหรือคำถามที่ต้องการให้ Yukipedia ค้นหาและวิเคราะห์")
    async def slash_yukipedia(interaction: discord.Interaction, query: str):
        await interaction.response.defer(thinking=True)
        dec_plan = await orchestrate_message_with_decision_1(
            query,
            purpose="SlashYukipedia",
            channel_id=interaction.channel_id,
        )
        tool_ctx = ToolExecutionContext(
            channel_id=interaction.channel_id,
            guild=interaction.guild,
            channel=interaction.channel,
            speaker_user=interaction.user,
            mode="general",
        )
        answer, did_search = await query_ai_chat(
            query,
            system_prompt=YUKIPEDIA_SYSTEM_PROMPT,
            mode="general",
            channel_id=interaction.channel_id,
            temperature=0.3,
            allow_agentic_search=True,
            has_fresh_attachment=False,
            speaker_user=interaction.user,
            decision_plan=dec_plan,
            tool_ctx=tool_ctx,
        )
        answer = defuse_ot_markers(answer, tool_ctx)
        view = (
            build_contextual_suggestion_view(interaction.channel_id, query, answer, decision_plan=dec_plan)
            if should_attach_interactive_view(query, answer, did_search=did_search, decision_plan=dec_plan)
            else None
        )
        await _send_interaction_with_auto_view(
            interaction, answer, _with_reminder_view(tool_ctx, interaction.user.id, view),
            chunked_header="❄️ ข้อมูลจาก Yukipedia พร้อมแล้วค่ะ:"
        )
        await _send_tool_images(interaction, tool_ctx)

    @bot.tree.command(name="source", description="หาที่มาของรูปภาพ, งานวาด, อนิเมะ หรือโพสต์จากไฟล์แนบหรือลิงก์ (X/Pixiv/Embed)")
    @app_commands.describe(
        link="วางลิงก์ X (Twitter), Pixiv, phixiv, Bluesky หรือลิงก์รูปภาพ (ถ้าไม่ได้แนบไฟล์)",
        attachment="แนบไฟล์รูปภาพที่ต้องการหาที่มา (ถ้าไม่ได้วางลิงก์)",
        question="คำถามเพิ่มเติม (เช่น ใครวาด, ตอนที่เท่าไหร่, รุ่นอะไร)",
    )
    async def slash_source(
        interaction: discord.Interaction,
        link: str = "",
        attachment: discord.Attachment | None = None,
        question: str = "",
    ):
        if not link.strip() and attachment is None:
            await interaction.response.send_message(
                "แนบรูปหรือวางลิงก์ (X/Twitter, Pixiv/phixiv หรือลิงก์รูปภาพ) มาด้วยนะคะ ไม่อย่างนั้นฉันเช็คที่มาให้ไม่ได้ค่ะ",
                ephemeral=True,
            )
            return

        await interaction.response.defer(thinking=True)

        class _FakeSourceMsg:
            def __init__(self):
                # Use interaction.id so /tmp image cache works for Deep Visual & In-Bubble follow-ups too
                self.id = int(interaction.id)
                self.content = link.strip()
                self.attachments = [attachment] if attachment is not None else []
                self.embeds = []
                self.stickers = []
                self.reference = None
                self.channel = interaction.channel
                self.author = interaction.user

            async def reply(self, **kwargs):
                return await interaction.channel.send(**kwargs)

        fake_msg = _FakeSourceMsg()
        extracted_ctx, _ = await extract_all_context(fake_msg)
        dec_plan = await orchestrate_message_with_decision_1(
            question.strip() or link.strip(),
            extracted_ctx=extracted_ctx,
            purpose="SlashSource",
            channel_id=interaction.channel_id,
        ) or {}
        dec_plan = dict(dec_plan)
        dec_plan["suppress_social_embeds"] = False
        user_q = question.strip() or (
            "ช่วยระบุที่มาของภาพและลิงก์นี้อย่างละเอียด: "
            "หากเป็นภาพวาด/อนิเมะ/มังงะ ให้บอกชื่อเรื่อง ชื่อตัวละคร ตอนที่/Chapter ชื่อผู้วาด และแนบลิงก์ที่มา (เช่น Pixiv/X/MyAnimeList) ถ้ามี "
            "หากเป็นภาพถ่ายสิ่งของหรืออุปกรณ์ ให้ระบุยี่ห้อ รุ่น และรายละเอียดสำคัญของสิ่งนั้น"
        )
        tool_ctx = ToolExecutionContext(
            channel_id=interaction.channel_id,
            guild=interaction.guild,
            channel=interaction.channel,
            speaker_user=interaction.user,
            mode="general",
        )
        answer, did_search = await query_ai_chat(
            f"{user_q}\n\n{extracted_ctx}",
            system_prompt=FAST_SYSTEM_PROMPT,
            mode="general",
            channel_id=interaction.channel_id,
            temperature=0.2,
            allow_agentic_search=True,
            has_fresh_attachment=True,
            speaker_user=interaction.user,
            decision_plan=dec_plan,
            tool_ctx=tool_ctx,
        )
        answer = defuse_ot_markers(answer, tool_ctx)
        view = (
            build_contextual_suggestion_view(
                interaction.channel_id,
                link.strip() or user_q,
                answer,
                extracted_ctx=extracted_ctx,
                source_message=fake_msg,
                decision_plan=dec_plan,
            )
            if should_attach_interactive_view(
                user_q, answer, did_search=did_search, extracted_ctx=extracted_ctx, decision_plan=dec_plan
            )
            else None
        )
        await _send_interaction_with_auto_view(
            interaction, answer, _with_reminder_view(tool_ctx, interaction.user.id, view),
            chunked_header="❄️ เช็คที่มาให้แล้วค่ะ:"
        )
        await _send_tool_images(interaction, tool_ctx)

    @bot.tree.command(name="manga", description="แปลหน้ามังงะในช่องคำพูดพร้อมใส่คำแปลลงในภาพ (รองรับสูงสุด 12 ไฟล์แนบ หรือสูงสุด 24 หน้าจากลิงก์ X/Pixiv)")
    @app_commands.describe(
        language="ภาษาปลายทางที่ต้องการแปล",
        link="วางลิงก์ X (Twitter), Pixiv/phixiv หรือลิงก์รูปมังงะ (รองรับหลายหน้าในโพสต์เดียว)",
        page1="รูปหน้ามังงะหน้าที่ 1 (ถ้าไม่ได้วางลิงก์)",
        page2="รูปหน้ามังงะหน้าที่ 2 (ไม่บังคับ)",
        page3="รูปหน้ามังงะหน้าที่ 3 (ไม่บังคับ)",
        page4="รูปหน้ามังงะหน้าที่ 4 (ไม่บังคับ)",
        page5="รูปหน้ามังงะหน้าที่ 5 (ไม่บังคับ)",
        page6="รูปหน้ามังงะหน้าที่ 6 (ไม่บังคับ)",
        page7="รูปหน้ามังงะหน้าที่ 7 (ไม่บังคับ)",
        page8="รูปหน้ามังงะหน้าที่ 8 (ไม่บังคับ)",
        page9="รูปหน้ามังงะหน้าที่ 9 (ไม่บังคับ)",
        page10="รูปหน้ามังงะหน้าที่ 10 (ไม่บังคับ)",
        page11="รูปหน้ามังงะหน้าที่ 11 (ไม่บังคับ)",
        page12="รูปหน้ามังงะหน้าที่ 12 (ไม่บังคับ)",
    )
    @app_commands.choices(
        language=[
            app_commands.Choice(name="ภาษาไทย (Thai)", value="Thai"),
            app_commands.Choice(name="ภาษาอังกฤษ (English)", value="English"),
        ]
    )
    async def slash_manga(
        interaction: discord.Interaction,
        language: str = "Thai",
        link: str = "",
        page1: discord.Attachment | None = None,
        page2: discord.Attachment | None = None,
        page3: discord.Attachment | None = None,
        page4: discord.Attachment | None = None,
        page5: discord.Attachment | None = None,
        page6: discord.Attachment | None = None,
        page7: discord.Attachment | None = None,
        page8: discord.Attachment | None = None,
        page9: discord.Attachment | None = None,
        page10: discord.Attachment | None = None,
        page11: discord.Attachment | None = None,
        page12: discord.Attachment | None = None,
    ):
        collected_attachments = [
            att for att in (page1, page2, page3, page4, page5, page6, page7, page8, page9, page10, page11, page12)
            if att is not None
        ]
        if not link.strip() and not collected_attachments:
            await interaction.response.send_message(
                "แนบรูปมังงะ (รองรับสูงสุด 12 หน้า) หรือวางลิงก์ X (Twitter) / Pixiv / phixiv มาด้วยนะคะ ไม่อย่างนั้นฉันแปลให้ไม่ได้ค่ะ",
                ephemeral=True,
            )
            return

        lang_label = "ภาษาไทย" if language.lower() == "thai" else "ภาษาอังกฤษ"
        est_pages = _estimate_manga_page_count_for_ack(attachments=collected_attachments)
        ack_text = _format_manga_ack_message(est_pages, lang_label, has_link=bool(link.strip()))
        await interaction.response.send_message(ack_text)

        class _FakeMangaMsg:
            def __init__(self):
                self.id = 0
                self.content = link.strip()
                self.attachments = collected_attachments
                self.embeds = []
                self.stickers = []
                self.reference = None
                self.channel = interaction.channel
                self.author = interaction.user

            async def reply(self, **kwargs):
                return await interaction.channel.send(**kwargs)

        class _FakeCtx:
            def __init__(self):
                self.message = _FakeMangaMsg()
                self.channel = interaction.channel

        try:
            await process_manga_translation_request(_FakeCtx(), f"translate manga to {language}")
        finally:
            try:
                await interaction.delete_original_response()
            except Exception:
                pass

    # --- Right-Click Message Context Menus (5 max per Discord app) ---
    @bot.tree.context_menu(name="Analyze Code / Stack Trace")
    async def ctx_analyze_code(interaction: discord.Interaction, message: discord.Message):
        await interaction.response.defer(thinking=True)
        extracted_ctx, _ = await extract_all_context(message)
        base_text = message.content.strip() or "ช่วยตรวจสอบโค้ดหรือ Stack Trace ในข้อความนี้และระบุ Root Cause พร้อมวิธีแก้ไข"
        full_prompt = f"{base_text}\n\n{extracted_ctx}" if extracted_ctx else base_text

        tool_ctx = ToolExecutionContext(
            channel_id=interaction.channel_id,
            guild=interaction.guild,
            channel=interaction.channel,
            speaker_user=interaction.user,
            message=message,
            mode="code",
        )
        answer, _ = await query_ai_chat(
            full_prompt,
            system_prompt=CODE_SYSTEM_PROMPT,
            mode="code",
            channel_id=interaction.channel_id,
            temperature=0.2,
            allow_agentic_search=False,
            has_fresh_attachment=bool(extracted_ctx),
            speaker_user=interaction.user,
            decision_plan={"route": "code", "route_confidence": 0.99, "needs_web_search": False, "search_confidence": 0.99},
            tool_ctx=tool_ctx,
        )
        answer = defuse_ot_markers(answer, tool_ctx)
        view = (
            CodeReviewActionView(interaction.user.id, interaction.channel_id, base_text, answer)
            if should_attach_interactive_view(base_text, answer, use_coder=True, extracted_ctx=extracted_ctx)
            else None
        )
        await _send_interaction_with_auto_view(
            interaction, answer, _with_reminder_view(tool_ctx, interaction.user.id, view),
            chunked_header="❄️ ดูโค้ดให้เรียบร้อยแล้วค่ะ:"
        )
        await _send_tool_images(interaction, tool_ctx)

    @bot.tree.context_menu(name="Yukipedia Fact-Check / Summary")
    async def ctx_yukipedia_summary(interaction: discord.Interaction, message: discord.Message):
        await interaction.response.defer(thinking=True)
        extracted_ctx, _ = await extract_all_context(message)
        base_text = message.content.strip() or "ช่วยตรวจสอบข้อเท็จจริงและสรุปเนื้อหาในข้อความนี้ให้หน่อย"
        dec_plan = await orchestrate_message_with_decision_1(
            base_text,
            extracted_ctx=extracted_ctx,
            purpose="CtxYukipedia",
            channel_id=interaction.channel_id,
        )
        full_prompt = f"{base_text}\n\n{extracted_ctx}" if extracted_ctx else base_text

        tool_ctx = ToolExecutionContext(
            channel_id=interaction.channel_id,
            guild=interaction.guild,
            channel=interaction.channel,
            speaker_user=interaction.user,
            message=message,
            mode="general",
        )
        answer, did_search = await query_ai_chat(
            full_prompt,
            system_prompt=YUKIPEDIA_SYSTEM_PROMPT,
            mode="general",
            channel_id=interaction.channel_id,
            temperature=0.3,
            allow_agentic_search=True,
            has_fresh_attachment=bool(extracted_ctx),
            speaker_user=interaction.user,
            decision_plan=dec_plan,
            tool_ctx=tool_ctx,
        )
        answer = defuse_ot_markers(answer, tool_ctx)
        view = (
            build_contextual_suggestion_view(
                interaction.channel_id,
                base_text,
                answer,
                extracted_ctx=extracted_ctx,
                source_message=message,
                decision_plan=dec_plan,
            )
            if should_attach_interactive_view(
                base_text, answer, did_search=did_search, extracted_ctx=extracted_ctx, decision_plan=dec_plan
            )
            else None
        )
        await _send_interaction_with_auto_view(
            interaction, answer, _with_reminder_view(tool_ctx, interaction.user.id, view),
            chunked_header="❄️ สรุปข้อมูลให้เรียบร้อยแล้วค่ะ:"
        )
        await _send_tool_images(interaction, tool_ctx)

    @bot.tree.context_menu(name="Find Image / Link Source")
    async def ctx_find_source(interaction: discord.Interaction, message: discord.Message):
        await interaction.response.defer(thinking=True)
        extracted_ctx, _ = await extract_all_context(message)
        if not has_valid_extracted_context(extracted_ctx):
            await interaction.followup.send(
                "ข้อความนี้ไม่มีรูปหรือลิงก์ให้เช็คที่มาเลยค่ะ",
                ephemeral=True,
            )
            return
        dec_plan = await orchestrate_message_with_decision_1(
            message.content or "",
            extracted_ctx=extracted_ctx,
            purpose="CtxFindSource",
            channel_id=interaction.channel_id,
        ) or {}
        dec_plan = dict(dec_plan)
        dec_plan["suppress_social_embeds"] = False
        user_q = (
            "ช่วยระบุที่มาของภาพและลิงก์นี้อย่างละเอียด: "
            "หากเป็นภาพวาด/อนิเมะ/มังงะ ให้บอกชื่อเรื่อง ชื่อตัวละคร ตอนที่/Chapter ชื่อผู้วาด และแนบลิงก์ที่มา (เช่น Pixiv/X/MyAnimeList) ถ้ามี "
            "หากเป็นภาพถ่ายสิ่งของหรืออุปกรณ์ ให้ระบุยี่ห้อ รุ่น และรายละเอียดสำคัญของสิ่งนั้น"
        )
        tool_ctx = ToolExecutionContext(
            channel_id=interaction.channel_id,
            guild=interaction.guild,
            channel=interaction.channel,
            speaker_user=interaction.user,
            message=message,
            mode="general",
        )
        answer, did_search = await query_ai_chat(
            f"{user_q}\n\n{extracted_ctx}",
            system_prompt=FAST_SYSTEM_PROMPT,
            mode="general",
            channel_id=interaction.channel_id,
            temperature=0.2,
            allow_agentic_search=True,
            has_fresh_attachment=True,
            speaker_user=interaction.user,
            decision_plan=dec_plan,
            tool_ctx=tool_ctx,
        )
        answer = defuse_ot_markers(answer, tool_ctx)
        view = (
            build_contextual_suggestion_view(
                interaction.channel_id,
                message.content or user_q,
                answer,
                extracted_ctx=extracted_ctx,
                source_message=message,
                decision_plan=dec_plan,
            )
            if should_attach_interactive_view(
                user_q, answer, did_search=did_search, extracted_ctx=extracted_ctx, decision_plan=dec_plan
            )
            else None
        )
        await _send_interaction_with_auto_view(
            interaction, answer, _with_reminder_view(tool_ctx, interaction.user.id, view),
            chunked_header="❄️ เช็คที่มาให้แล้วค่ะ:"
        )
        await _send_tool_images(interaction, tool_ctx)

    @bot.tree.context_menu(name="Translate Manga Page (TH)")
    async def ctx_translate_manga_th(interaction: discord.Interaction, message: discord.Message):
        has_imgs = any(a.filename.lower().endswith(IMAGE_EXTENSIONS) for a in message.attachments)
        has_embeds_or_links = bool(message.embeds) or bool(URL_REGEX.search(message.content or ""))
        if not has_imgs and not has_embeds_or_links:
            await interaction.response.send_message(
                "ข้อความนี้ไม่มีรูปหรือลิงก์ภาพแนบอยู่ค่ะ คลิกขวาที่ข้อความที่มีรูปมังงะหรือลิงก์ X/Pixiv นะคะ",
                ephemeral=True,
            )
            return
        est_pages = _estimate_manga_page_count_for_ack(source_message=message)
        ack_text = _format_manga_ack_message(est_pages, "ภาษาไทย", has_link=has_embeds_or_links)
        await interaction.response.send_message(ack_text)
        try:
            await process_manga_translation_request(message, "แปลมังงะเป็นภาษาไทย")
        finally:
            try:
                await interaction.delete_original_response()
            except Exception:
                pass

    @bot.tree.context_menu(name="Translate Manga Page (EN)")
    async def ctx_translate_manga_en(interaction: discord.Interaction, message: discord.Message):
        has_imgs = any(a.filename.lower().endswith(IMAGE_EXTENSIONS) for a in message.attachments)
        has_embeds_or_links = bool(message.embeds) or bool(URL_REGEX.search(message.content or ""))
        if not has_imgs and not has_embeds_or_links:
            await interaction.response.send_message(
                "ข้อความนี้ไม่มีรูปหรือลิงก์ภาพแนบอยู่ค่ะ คลิกขวาที่ข้อความที่มีรูปมังงะหรือลิงก์ X/Pixiv นะคะ",
                ephemeral=True,
            )
            return
        est_pages = _estimate_manga_page_count_for_ack(source_message=message)
        ack_text = _format_manga_ack_message(est_pages, "ภาษาอังกฤษ", has_link=has_embeds_or_links)
        await interaction.response.send_message(ack_text)
        try:
            await process_manga_translation_request(message, "แปลมังงะเป็นภาษาอังกฤษ")
        finally:
            try:
                await interaction.delete_original_response()
            except Exception:
                pass