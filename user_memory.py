import os
import re
import io
import json
import time
import copy
import asyncio
import threading
import discord

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from config import (
    THAI_WEEKDAYS,
    THAI_MONTHS,
    GAME_QUERY_REGEX,
    ANIME_MANGA_QUERY_REGEX,
    CODE_INTENT_PATTERN,
    STACK_TRACE_SIGNATURE_REGEX,
    CAT_TOPIC_REGEX,
    WEATHER_INTENT_PATTERN,
    OWNER_NAME_STRIP_REGEX,
    URL_REGEX,
    channel_active_topic,
    state,
    api_log,
)
from persona import is_owner_user, get_current_thai_datetime_str

USER_PROFILES_FILE = os.path.join(os.path.dirname(__file__), "user_profiles.json")
MEMORY_BACKUP_CHANNEL_ID = int(os.getenv("MEMORY_BACKUP_CHANNEL_ID", "0") or "0")

# In-memory store: { "<user_id_str>": { ...profile_data... } }
user_profiles: dict[str, dict] = {}
_DIRTY_SINCE_LAST_BACKUP = False
_LAST_CLOUD_BACKUP_TS = 0.0
_CLOUD_BACKUP_LOCK: asyncio.Lock | None = None
_LOCAL_SAVE_THREAD_LOCK = threading.Lock()
# Nothing is uploaded or deleted in the backup channel until the existing backup has been read.
_CLOUD_RESTORE_OK = False
_CLOUD_RESTORE_ATTEMPTED = False
_CLOUD_RESTORE_LOCK: asyncio.Lock | None = None
_CLOUD_RESTORE_LAST_TRY = 0.0
_CLOUD_RESTORE_RETRY_SEC = 60.0
_CLOUD_RESTORE_SCAN_LIMIT = 2000
_RESTORE_BASE: dict = {}
_KNOWN_USER_COUNT = 0
_BLOCKED_NOTICE_SENT = False
_CLOUD_BACKUPS_KEPT = 5
_UPLOAD_IN_FLIGHT = False
_FLUSH_PENDING = False
_CONSOLIDATION_COOLDOWN: dict[str, float] = {}
_CONSOLIDATION_IN_PROGRESS: set[str] = set()
_TOPIC_SUMMARIZE_COOLDOWN: dict[str, float] = {}
_TOPIC_SUMMARIZE_IN_PROGRESS: set[str] = set()

# Auto-extracted `channel_active_topic` entities require >= 2 genuine user mentions within 24h
# before being promoted into persistent `favorite_topics` (prevents 1-shot noise/phantom transcripts).
FAVORITE_TOPIC_MIN_MENTIONS = 2
_FAV_TOPIC_CANDIDATE_TTL_SEC = 86400.0
_FAV_TOPIC_CANDIDATE_COUNTS: dict[str, dict[str, dict]] = {}
_TOPIC_GLUE_WORDS = frozenset({
    "the", "and", "for", "with", "from", "this", "that", "into", "about", "what", "how", "why",
})

USER_MENTION_REGEX = re.compile(r"<@!?(\d+)>")
AGENTIC_MEMO_TAG_REGEX = re.compile(r"\[MEMO:\s*([^\]]+?)\s*\]", re.IGNORECASE)

TOPIC_KEYWORDS_MAP = {
    "PSO2 NGS": re.compile(r"\b(pso2|ngs|halpha|arks)\b", re.IGNORECASE),
    "Gaming / Steam": GAME_QUERY_REGEX,
    "Anime & Manga": ANIME_MANGA_QUERY_REGEX,
    "Software & Coding": CODE_INTENT_PATTERN,
    "Cats & Pan-san": CAT_TOPIC_REGEX,
}

# In-flight & cooldown guards for background Decision-1 favorite-topic gatekeeper
_TOPIC_VALIDATE_IN_PROGRESS: set[tuple[str, str]] = set()
_TOPIC_VALIDATE_COOLDOWN: dict[tuple[str, str], float] = {}

_USER_TAG_REGEX = re.compile(r"^user_\d+$", re.IGNORECASE)
_FAV_TOPIC_NOISE_TOKENS = frozenset({
    "partner", "owner", "partner (owner)", "member", "yukino", "yukinon", "yuki", "yukipedia",
    "bot", "discord", "ot", "unknown", "user",
    "ping", "ram", "status", "memory", "profile", "scribe", "stopscribe", "voice",
    "imagine", "manga", "wakeword", "vstatus", "join", "leave", "sync", "ask", "source", "clear", "calc", "help", "menu",
    "remind", "reminder", "reminders",
    "row", "col", "column", "header", "cell", "table", "error", "undefined", "null", "test",
})

# ==============================================================================
# MEMORY HYGIENE FILTERS (BLOCKS CODE/LOGS/TABLES/INTERNAL PROMPTS FROM POLLUTING MEMORY)
# ==============================================================================
_TABLE_OR_BOX_ART_REGEX = re.compile(
    r"(?:\+[-=]{3,}\+|\|\s*[-:]{2,}\s*\||[┏━┿┃│]{3,}|"
    r"\|\s*Header\s*\d|\bRow\s*\d+\s*Col\s*\d+|\bHeader\s*1\b.*\bHeader\s*2\b)",
    re.IGNORECASE,
)
_CODE_SYNTAX_OR_ERROR_REGEX = re.compile(
    r"(?:```|\b(?:TypeError|ReferenceError|SyntaxError|RangeError|NullPointerException|"
    r"IllegalArgumentException|IndexError|KeyError|ValueError|AttributeError|ImportError|"
    r"ORA-\d{4,5}|TNS-\d{4,5}|Traceback\s*\(most recent|CrashLoopBackOff|OOMKilled)\b|"
    r"can't\s+access\s+property|cannot\s+read\s+propert|\bis\s+undefined\b|\bis\s+not\s+a\s+function\b|"
    r"\.(?:tsx?|jsx?|py|java|sql|log|json|ya?ml|xml|css|html|sh|ps1|min\.js):\d+|"
    r"\b(?:const|let|var|function|return|import|export|async|await|interface|class)\s+[A-Za-z_$]|"
    r"=>|===|!==|\bscheduler\.production\.min\.js\b|\bwebpack\s+\d+\b)",
    re.IGNORECASE,
)
_DOTTED_CODE_IDENT_REGEX = re.compile(r"\b[a-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*\b")
_FILE_EXT_OR_LINE_REF_REGEX = re.compile(
    r"(?:\.(?:tsx?|jsx?|py|java|class|kt|go|rs|cpp|cs|php|rb|sql|pls|pkb|pks|log|json|ya?ml|xml|css|scss|html|sh|ps1|bat)\b|:\d+\b)",
    re.IGNORECASE,
)
_PLACEHOLDER_TABLE_TOKEN_REGEX = re.compile(
    r"^(?:(?:row|col|column|header|cell|field|item|test|sample|example)\s*\d+(?:\s+(?:row|col|column|header|cell|field|item)\s*\d+)*)$",
    re.IGNORECASE,
)
_INTERNAL_BOT_OR_BUTTON_PROMPT_REGEX = re.compile(
    r"(?:\(ผู้ใช้ส่งลิงก์นี้มาให้|ช่วยเจาะลึกองค์ประกอบภาพ|ช่วยค้นหาข้อมูลเพิ่มเติมเกี่ยวกับศิลปิน|"
    r"ช่วยอธิบายเจาะลึกเฉพาะความสัมพันธ์ของตัวละคร|ช่วยสร้าง\s*\*\*Code\s+Map|"
    r"ช่วย\s*\*\*อธิบายการทำงานและสาเหตุ|ช่วย\s*\*\*ปรับปรุงประสิทธิภาพและโครงสร้าง|"
    r"ช่วยวิเคราะห์ข้อดี\s+ข้อเสีย\s+ความคุ้มค่า|ช่วยสรุปใจความสำคัญและข้อสรุปหลัก|"
    r"ช่วยสรุปขั้นตอนที่ต้องทำ|จากสินค้า\s+โมเดล\s+หรือฟิกเกอร์ที่ระบุไว้|"
    r"ช่วยเล่าเหตุการณ์และบทสนทนาที่เห็นในภาพ|ช่วยตรวจสอบ\s+วิเคราะห์จุดบกพร่องหรือหา\s+Root\s+Cause|"
    r"ช่วยระบุที่มาของภาพและลิงก์นี้อย่างละเอียด|\[กฎสำคัญ\]|\[บริบทหัวข้อก่อนหน้า\]|\[SEARCH_HINT:|\[สรุปคำตอบก่อนหน้า)",
    re.IGNORECASE,
)
_BARE_X_URL_EXTRACT_REGEX = re.compile(
    r"https?://(?:www\.|mobile\.)?(?:x\.com|twitter\.com|fixupx\.com|fxtwitter\.com|vxtwitter\.com)/([A-Za-z0-9_]{2,30})/status/\d+",
    re.IGNORECASE,
)
_BARE_PIXIV_URL_EXTRACT_REGEX = re.compile(
    r"https?://(?:www\.)?(?:pixiv\.net|phixiv\.net|ppxiv\.net)/(?:[a-z]{2}/)?(?:artworks/|i/)(\d+)",
    re.IGNORECASE,
)
_BARE_BSKY_URL_EXTRACT_REGEX = re.compile(
    r"https?://(?:www\.)?(?:bsky\.app|fxbsky\.app)/profile/([^/\s]+)/post/[a-zA-Z0-9]+",
    re.IGNORECASE,
)
_BARE_YT_URL_EXTRACT_REGEX = re.compile(
    r"https?://(?:www\.|m\.)?(?:youtube\.com|youtu\.be)/\S+",
    re.IGNORECASE,
)
_ERROR_TYPE_EXTRACT_REGEX = re.compile(
    r"\b(TypeError|ReferenceError|SyntaxError|RangeError|NullPointerException|"
    r"IllegalArgumentException|KeyError|ValueError|AttributeError|ImportError|IndexError|"
    r"ORA-\d{4,5}|TNS-\d{4,5}|HTTP\s*[45]\d{2}|CrashLoopBackOff|OOMKilled)\b",
    re.IGNORECASE,
)
_FILENAME_EXTRACT_REGEX = re.compile(
    r"\b([A-Za-z0-9_.-]+\.(?:tsx?|jsx?|py|java|sql|ya?ml|xml|json|log|sh|ps1|css|html))\b",
    re.IGNORECASE,
)


def _looks_like_code_or_error_or_table(text: str) -> bool:
    """True when text contains raw stack traces, error logs, code syntax, or ASCII/Markdown tables."""
    if not text:
        return False
    s = str(text)
    if _TABLE_OR_BOX_ART_REGEX.search(s):
        return True
    if _CODE_SYNTAX_OR_ERROR_REGEX.search(s):
        return True
    if STACK_TRACE_SIGNATURE_REGEX.search(s):
        return True
    if s.count("|") >= 3 and (re.search(r"\|\s*[-:]{2,}\s*\|", s) or s.count("\n") >= 1 or "+---" in s):
        return True
    # High programming punctuation density (`{ } ; ( )` combined with `=` or `.`)
    if len(s) >= 20 and sum(s.count(ch) for ch in ("{", "}", ";")) >= 2:
        return True
    return False


def _looks_like_internal_bot_or_button_prompt(text: str) -> bool:
    """True when text is an internal bot wrapper prompt or UI follow-up button instruction."""
    if not text:
        return False
    return bool(_INTERNAL_BOT_OR_BUTTON_PROMPT_REGEX.search(str(text)))


def _is_blocked_favorite_topic(topic: str, user=None, profile: dict | None = None) -> bool:
    """
    Blocks Discord usernames, display names, owner names, @handles, URLs, bot command/feature words
    (e.g. `Yukipedia`, `Yukino`), code/stack-trace snippets, filenames/line refs, table placeholders
    (`Row 1 Col 1`), and internal bot prompts from polluting `favorite_topics`.
    """
    raw = str(topic or "")
    if "\n" in raw or "\r" in raw:
        return True
    t = re.sub(r"\s+", " ", raw).strip()
    if len(t) < 2 or len(t) > 50:
        return True
    tl = t.lower()
    if tl in _FAV_TOPIC_NOISE_TOKENS or tl.startswith(("@", "http://", "https://", "<@", "```", "|", "+-")):
        return True
    if _USER_TAG_REGEX.match(tl):
        return True
    if OWNER_NAME_STRIP_REGEX.search(t):
        return True
    if _PLACEHOLDER_TABLE_TOKEN_REGEX.match(t):
        return True
    if _FILE_EXT_OR_LINE_REF_REGEX.search(t):
        return True
    if _DOTTED_CODE_IDENT_REGEX.search(t):
        return True
    if _looks_like_code_or_error_or_table(t) or _looks_like_internal_bot_or_button_prompt(t):
        return True
    if any(ch in t for ch in ("`", "|", "{", "}", "[", "]", ";", "=")):
        return True

    identity_names: set[str] = set()
    if user is not None:
        for attr in ("name", "display_name", "global_name"):
            val = str(getattr(user, attr, "") or "").strip().lower()
            if len(val) >= 3:
                identity_names.add(val)
    if isinstance(profile, dict):
        for key in ("username", "display_name"):
            val = str(profile.get(key) or "").strip().lower()
            if len(val) >= 3 and val != "partner (owner)":
                identity_names.add(val)

    for id_n in identity_names:
        if tl == id_n or re.search(rf"(?<!\w){re.escape(id_n)}(?!\w)", tl):
            return True
    return False


def _should_promote_auto_favorite_topic(uid_str: str, act_t: str, memo_prompt: str) -> bool:
    """
    Requires an auto-extracted `channel_active_topic` to be genuinely mentioned by `uid_str`
    across `FAVORITE_TOPIC_MIN_MENTIONS` (2) turns within 24h before promoting it into
    `favorite_topics`. Checks significant token overlap with `memo_prompt` so a stale channel
    topic lingering for 30 minutes never self-promotes on unrelated turns.
    """
    if not uid_str or not act_t or not memo_prompt:
        return False
    t_low = act_t.strip().lower()
    p_low = memo_prompt.strip().lower()
    if not t_low or not p_low:
        return False

    sig_tokens = [
        tok for tok in re.split(r"[^a-z0-9\u0E00-\u0E7F]+", t_low)
        if len(tok) >= 3 and tok not in _FAV_TOPIC_NOISE_TOKENS and tok not in _TOPIC_GLUE_WORDS
    ]
    mentioned_in_turn = (t_low in p_low) or any(tok in p_low for tok in sig_tokens)
    if not mentioned_in_turn:
        return False

    now = time.time()
    bucket = _FAV_TOPIC_CANDIDATE_COUNTS.setdefault(uid_str, {})
    for old_k in [k for k, v in bucket.items() if (now - float(v.get("ts") or 0.0)) > _FAV_TOPIC_CANDIDATE_TTL_SEC]:
        bucket.pop(old_k, None)

    entry = bucket.get(t_low)
    new_cnt = (int(entry.get("count") or 0) + 1) if isinstance(entry, dict) else 1
    bucket[t_low] = {"count": new_cnt, "ts": now}

    if len(bucket) > 24:
        for old_k, _ in sorted(bucket.items(), key=lambda kv: float(kv[1].get("ts") or 0.0))[:-24]:
            bucket.pop(old_k, None)

    if new_cnt >= FAVORITE_TOPIC_MIN_MENTIONS:
        bucket.pop(t_low, None)
        return True
    return False


def _bump_topic_candidate_count(uid_str: str, topic_key: str) -> bool:
    """Generic 2-mention counter (24h TTL) shared by keyword-bucket fallback topics."""
    if not uid_str or not topic_key:
        return False
    now = time.time()
    t_low = topic_key.strip().lower()
    bucket = _FAV_TOPIC_CANDIDATE_COUNTS.setdefault(uid_str, {})
    for old_k in [k for k, v in bucket.items() if (now - float(v.get("ts") or 0.0)) > _FAV_TOPIC_CANDIDATE_TTL_SEC]:
        bucket.pop(old_k, None)
    entry = bucket.get(t_low)
    new_cnt = (int(entry.get("count") or 0) + 1) if isinstance(entry, dict) else 1
    bucket[t_low] = {"count": new_cnt, "ts": now}
    if len(bucket) > 24:
        for old_k, _ in sorted(bucket.items(), key=lambda kv: float(kv[1].get("ts") or 0.0))[:-24]:
            bucket.pop(old_k, None)
    if new_cnt >= FAVORITE_TOPIC_MIN_MENTIONS:
        bucket.pop(t_low, None)
        return True
    return False


async def _validate_and_promote_favorite_topic_bg(
    uid_str: str,
    candidate: str,
    user_message: str = "",
    user=None,
) -> bool:
    """
    Phase 5 Background Decision-1 Topic Gatekeeper (0ms user reply latency):
    Validates a candidate interest topic semantically via `validate_favorite_topic_with_decision_1()`
    (with automatic Cloudflare Clef-Flash fallback) before saving into `favorite_topics`.
    Fails closed when no decision backend is available so transient outages never write junk.
    """
    global _DIRTY_SINCE_LAST_BACKUP
    clean_c = re.sub(r"\s+", " ", str(candidate or "")).strip()[:50]
    if not uid_str or not clean_c:
        return False

    key = (uid_str, clean_c.lower())
    now = time.time()
    if key in _TOPIC_VALIDATE_IN_PROGRESS or now < _TOPIC_VALIDATE_COOLDOWN.get(key, 0.0):
        return False

    prof = user_profiles.get(uid_str)
    if not isinstance(prof, dict):
        return False
    if _is_blocked_favorite_topic(clean_c, user=user, profile=prof):
        return False
    if _mentioned_name_regex(uid_str).search(clean_c):
        return False

    existing_favs = list(prof.get("favorite_topics") or [])
    if clean_c.lower() in {f.lower() for f in existing_favs}:
        return False

    _TOPIC_VALIDATE_IN_PROGRESS.add(key)
    _TOPIC_VALIDATE_COOLDOWN[key] = now + 120.0
    try:
        from llm import validate_favorite_topic_with_decision_1

        verdict = await validate_favorite_topic_with_decision_1(
            clean_c,
            user_message=user_message,
            existing_topics=existing_favs,
        )
        if not verdict or not verdict.get("approved"):
            return False

        # Re-read live profile in case user edited memory while Decision-1 was running
        live_prof = user_profiles.get(uid_str)
        if not isinstance(live_prof, dict):
            return False
        live_favs = list(live_prof.get("favorite_topics") or [])
        if clean_c.lower() in {f.lower() for f in live_favs}:
            return False
        live_favs.append(clean_c)
        live_prof["favorite_topics"] = live_favs[-12:]
        _DIRTY_SINCE_LAST_BACKUP = True
        await save_user_profiles_local_async()
        api_log(f"TopicGate APPROVED -> uid={uid_str[-4:]} added favorite_topic '{clean_c}'")
        return True
    except Exception as e:
        api_log(f"TopicGate -> skipped ({type(e).__name__})")
        return False
    finally:
        _TOPIC_VALIDATE_IN_PROGRESS.discard(key)


async def propose_semantic_favorite_topic_async(
    speaker_user,
    topic: str,
    user_message: str = "",
    require_min_mentions: bool = False,
) -> bool:
    """
    Public entry point for background semantic extraction (Thai/EN/JP interests):
    runs structural hygiene + optional 2-mention gate (for casual 1-off topic discussions)
    + Decision-1 gatekeeper validation before promoting to `favorite_topics`.
    """
    uid_str = str(getattr(speaker_user, "id", ""))
    clean_t = re.sub(r"\s+", " ", str(topic or "")).strip()[:50]
    if not uid_str or not clean_t:
        return False
    prof = user_profiles.get(uid_str)
    if not isinstance(prof, dict):
        return False
    if _is_blocked_favorite_topic(clean_t, user=speaker_user, profile=prof):
        return False
    if clean_t.lower() in {f.lower() for f in (prof.get("favorite_topics") or [])}:
        return False
    if require_min_mentions and not _bump_topic_candidate_count(uid_str, f"sem:{clean_t.lower()}"):
        return False
    return await _validate_and_promote_favorite_topic_bg(
        uid_str, clean_t, user_message=user_message, user=speaker_user
    )


# Lowercased names of members each speaker recently @mentioned, with a 15-minute TTL so short Thai
# display names (e.g. "เกม", "งาน") never permanently block the speaker's own future memories until restart.
_MENTIONED_NAME_TTL_SEC = 900.0
_MENTIONED_NAMES_BY_SPEAKER: dict[str, dict[str, float]] = {}


def _get_active_mentioned_names(uid_str: str) -> list[str]:
    bucket = _MENTIONED_NAMES_BY_SPEAKER.get(uid_str)
    if not bucket:
        return []
    now = time.time()
    expired = [n for n, ts in bucket.items() if (now - ts) > _MENTIONED_NAME_TTL_SEC]
    for n in expired:
        bucket.pop(n, None)
    if not bucket:
        _MENTIONED_NAMES_BY_SPEAKER.pop(uid_str, None)
        return []
    return list(bucket.keys())


def _record_mentioned_names_for_speaker(speaker_id: str, candidates: list[str]) -> None:
    if not speaker_id or not candidates:
        return
    now = time.time()
    bucket = _MENTIONED_NAMES_BY_SPEAKER.setdefault(speaker_id, {})
    for n in list(bucket.keys()):
        if (now - bucket[n]) > _MENTIONED_NAME_TTL_SEC:
            bucket.pop(n, None)
    for raw_n in candidates:
        nl = str(raw_n or "").strip().lower()
        if len(nl) >= 3 and nl != "partner (owner)":
            bucket[nl] = now
    if len(bucket) > 20:
        for old_k, _ in sorted(bucket.items(), key=lambda kv: kv[1])[:-20]:
            bucket.pop(old_k, None)


def _mentioned_name_regex(uid_str: str) -> re.Pattern:
    """Matches raw `<@id>` tags and any name the speaker @mentioned within the last 15 minutes."""
    names = sorted(_get_active_mentioned_names(uid_str), key=len, reverse=True)
    # ASCII-only boundaries so a Latin name glued to Thai text still matches; short TTL limits Thai over-filtering.
    alts = [r"<@!?\d+>"] + [rf"(?<![A-Za-z0-9_])@?{re.escape(n)}(?![A-Za-z0-9_])" for n in names]
    return re.compile("|".join(alts), re.IGNORECASE)


def _is_valid_custom_note(note: str) -> bool:
    """
    Validates rolling `custom_notes` and auto-saved facts:
    Blocks raw code/stack traces/tables, URLs, internal bot/button prompts, and empty/trivial noise.
    """
    s = re.sub(r"\s+", " ", str(note or "")).strip()
    if len(s) < 5 or len(s) > 150:
        return False
    if _looks_like_code_or_error_or_table(s) or _looks_like_internal_bot_or_button_prompt(s):
        return False
    if _PLACEHOLDER_TABLE_TOKEN_REGEX.match(s):
        return False
    # Reject bare URLs or strings that are mostly a link
    if URL_REGEX.search(s) and len(URL_REGEX.sub("", s).strip()) < 10:
        return False
    return True


def _is_valid_recent_topic(topic: str) -> bool:
    """
    Validates entries in `recent_topics` (both newly recorded and during startup scrubbing):
    Rejects raw code blocks, ASCII/Markdown tables, raw error traces, raw social URLs,
    internal `(ผู้ใช้ส่งลิงก์นี้มาให้...)` wrappers, and internal UI button instructions.
    """
    s = re.sub(r"\s+", " ", str(topic or "")).strip()
    if len(s) < 4 or len(s) > 120:
        return False
    if _looks_like_internal_bot_or_button_prompt(s):
        return False
    if _TABLE_OR_BOX_ART_REGEX.search(s) or "```" in s:
        return False
    if _PLACEHOLDER_TABLE_TOKEN_REGEX.match(s):
        return False
    # Reject raw un-summarized URLs (e.g. `https://x.com/hibikamin/status/...`)
    if re.search(r"https?://\S+", s):
        return False
    # Reject raw un-summarized stack traces / property access errors
    if re.search(
        r"(?:can't\s+access\s+property|cannot\s+read\s+propert|Error\s+fetc?hing|Traceback\s*\(|"
        r"scheduler\.production\.min\.js|webpack\s+\d+|:\d+:\d+|e\.[a-zA-Z_]+\s+is\s+undefined)",
        s,
        re.IGNORECASE,
    ):
        return False
    # Reject raw code lines with braces/semicolons/arrows
    if sum(s.count(ch) for ch in ("{", "}", ";")) >= 2 or "=>" in s:
        return False
    return True


def _condense_recent_topic_sync(
    user_prompt: str,
    is_coding: bool = False,
    is_button_followup: bool = False,
) -> tuple[str, bool]:
    """
    Deterministically cleans and summarizes a user turn into a crisp `recent_topics` label
    (zero API latency). Returns `(condensed_topic, wants_bg_llm_summary)`.
    - Returns `("", False)` to skip noise (UI button clicks, pure test tables, empty/tiny text).
    - Summarizes raw stack traces/code dumps into crisp labels like `"ดีบัก TypeError (FormSearch.tsx)"`.
    - Summarizes bare X/Pixiv/Bluesky/YouTube links into clean labels like `"ดูโพสต์ X ของ @hibikamin"`.
    """
    if is_button_followup or not user_prompt:
        return "", False

    raw = str(user_prompt).strip()
    if not raw:
        return "", False

    # Strip internal bot prompt wrapper `(ผู้ใช้ส่งลิงก์นี้มาให้...)` BEFORE checking button prompts
    had_bare_link_wrapper = bool(re.search(r"\(ผู้ใช้ส่งลิงก์นี้มาให้[\s\S]*$", raw))
    stripped_wrapper = re.sub(r"\n*\(ผู้ใช้ส่งลิงก์นี้มาให้[\s\S]*$", "", raw).strip()
    stripped_wrapper = re.sub(r"^\[ผู้พูด:[^\]]+\]\s*", "", stripped_wrapper).strip()
    stripped_wrapper = re.sub(r"<@!?\d+>", "", stripped_wrapper).strip()

    if _looks_like_internal_bot_or_button_prompt(stripped_wrapper):
        return "", False

    # 1. Pure ASCII/Markdown test table -> skip completely (unrelated noise!)
    if _TABLE_OR_BOX_ART_REGEX.search(stripped_wrapper):
        no_table_text = re.sub(r"```[\s\S]*?```", " ", stripped_wrapper)
        no_table_text = "\n".join(
            ln for ln in no_table_text.splitlines()
            if not re.match(r"^\s*(?:[+|┃┏┗┠]|[|\s:-]{4,}|Row\s*\d+|Header\s*\d+)", ln, re.IGNORECASE)
        )
        no_table_text = re.sub(r"\s+", " ", no_table_text).strip()
        if len(no_table_text) < 12 or _PLACEHOLDER_TABLE_TOKEN_REGEX.match(no_table_text):
            return "", False
        stripped_wrapper = no_table_text

    # 2. Bare social/media link (X, Pixiv, Bluesky, YouTube) -> clean readable label + optional BG refine
    text_no_urls = URL_REGEX.sub(" ", stripped_wrapper).strip()
    if URL_REGEX.search(stripped_wrapper) and (had_bare_link_wrapper or len(text_no_urls) < 8):
        m_x = _BARE_X_URL_EXTRACT_REGEX.search(stripped_wrapper)
        if m_x:
            return f"ดูโพสต์ X ของ @{m_x.group(1)}", True
        m_px = _BARE_PIXIV_URL_EXTRACT_REGEX.search(stripped_wrapper)
        if m_px:
            return f"ดูภาพ Pixiv #{m_px.group(1)}", True
        m_bsky = _BARE_BSKY_URL_EXTRACT_REGEX.search(stripped_wrapper)
        if m_bsky:
            return f"ดูโพสต์ Bluesky ของ @{m_bsky.group(1)}", True
        if _BARE_YT_URL_EXTRACT_REGEX.search(stripped_wrapper):
            return "ดูวิดีโอ YouTube", True
        return "", False

    # 3. Raw stack trace / error log / code dump -> clean concise debug label (never raw trace!)
    if _looks_like_code_or_error_or_table(stripped_wrapper):
        err_m = _ERROR_TYPE_EXTRACT_REGEX.search(stripped_wrapper)
        fn_m = _FILENAME_EXTRACT_REGEX.search(stripped_wrapper)
        err_tok = err_m.group(1) if err_m else ""
        fn_tok = fn_m.group(1) if fn_m else ""
        # Check if there is also a short natural Thai/English question line outside code fences
        prose_only = re.sub(r"```[\s\S]*?```", " ", stripped_wrapper)
        prose_lines = [
            ln.strip() for ln in prose_only.splitlines()
            if ln.strip() and not _looks_like_code_or_error_or_table(ln) and not _FILE_EXT_OR_LINE_REF_REGEX.search(ln)
        ]
        prose_q = re.sub(r"\s+", " ", " ".join(prose_lines)).strip()
        if err_tok and fn_tok:
            return f"ดีบัก {err_tok} ({fn_tok})", True
        if err_tok:
            return f"ดีบัก {err_tok}", True
        if fn_tok:
            return f"ตรวจโค้ด ({fn_tok})", True
        if len(prose_q) >= 10:
            clean_p = prose_q[:72].rsplit(" ", 1)[0] if len(prose_q) > 72 and " " in prose_q[:72] else prose_q[:72]
            return clean_p.strip(), len(prose_q) > 65
        return "สอบถาม/ดีบักโค้ด", True

    # 4. Normal conversational query -> strip URLs, collapse whitespace, cut cleanly without chopping words
    clean_q = re.sub(r"\s+", " ", text_no_urls).strip()
    if len(clean_q) <= 6 or _PLACEHOLDER_TABLE_TOKEN_REGEX.match(clean_q):
        return "", False

    if len(clean_q) <= 75:
        return clean_q, (is_coding and len(clean_q) > 55)

    # Trim at a clean whitespace boundary if available
    cut = clean_q[:75]
    if " " in cut[35:]:
        cut = cut.rsplit(" ", 1)[0]
    return cut.strip(" ,.-:"), True


def _scrub_profile_favorite_topics(profile: dict, user=None) -> bool:
    """Removes polluted Discord names, bot feature words, code/error traces, and table noise from favorite_topics in-place."""
    raw_favs = list(profile.get("favorite_topics") or [])
    cleaned = [t for t in raw_favs if not _is_blocked_favorite_topic(t, user=user, profile=profile)]
    if cleaned != raw_favs:
        profile["favorite_topics"] = cleaned
        return True
    return False


def _scrub_profile_memory(profile: dict, user=None) -> bool:
    """
    Scrubs polluted entries across `favorite_topics`, `recent_topics`, AND `custom_notes`
    in-place so legacy or accidental code/error/table/button-prompt/bot-name noise is automatically removed.
    Returns True if any field was modified.
    """
    changed = _scrub_profile_favorite_topics(profile, user=user)

    raw_recents = list(profile.get("recent_topics") or [])
    clean_recents: list[str] = []
    seen_r: set[str] = set()
    for r in raw_recents:
        rs = re.sub(r"\s+", " ", str(r or "")).strip()
        if rs and _is_valid_recent_topic(rs) and rs.lower() not in seen_r:
            seen_r.add(rs.lower())
            clean_recents.append(rs)
    if clean_recents != raw_recents:
        profile["recent_topics"] = clean_recents[-6:]
        changed = True

    raw_notes = list(profile.get("custom_notes") or [])
    clean_notes: list[str] = []
    seen_n: set[str] = set()
    for n in raw_notes:
        ns = re.sub(r"\s+", " ", str(n or "")).strip()
        if ns and _is_valid_custom_note(ns) and ns.lower() not in seen_n:
            seen_n.add(ns.lower())
            clean_notes.append(ns)
    if clean_notes != raw_notes:
        profile["custom_notes"] = clean_notes[-14:]
        changed = True

    return changed


# Reserved top-level key in user_profiles.json for bot-wide state. Real keys are numeric Discord ids,
# so "_meta" cannot collide. Everything that iterates or counts user_profiles must skip it.
META_KEY = "_meta"


def user_profile_count() -> int:
    return len(user_profiles) - (META_KEY in user_profiles)


def get_last_ot_report_ym() -> str:
    return str((user_profiles.get(META_KEY) or {}).get("last_ot_report_ym", ""))


async def set_last_ot_report_ym(pa_ym: str) -> None:
    """Legacy bot-wide helper kept for backward compatibility; prefer per-user `mark_user_ot_report_sent`."""
    global _DIRTY_SINCE_LAST_BACKUP
    user_profiles.setdefault(META_KEY, {})["last_ot_report_ym"] = pa_ym
    _DIRTY_SINCE_LAST_BACKUP = True
    await save_user_profiles_local_async()
    await backup_user_profiles_to_discord(force=True)


def is_user_ot_auto_report_enabled(prof: dict | None) -> bool:
    """Per-user monthly DM OT auto-report preference (defaults to ON once a user logs OT data)."""
    if not isinstance(prof, dict):
        return False
    if "ot_auto_report" in prof:
        return bool(prof["ot_auto_report"])
    # Existing/new OT users default to ON; users who never logged OT do nothing
    return bool(prof.get("ot_logs"))


def get_user_last_ot_report_ym(prof: dict | None) -> str:
    if not isinstance(prof, dict):
        return ""
    return str(prof.get("last_ot_report_ym") or "")


async def set_user_ot_auto_report(uid_str: str, enabled: bool) -> bool:
    """Updates and persists a user's per-person monthly DM OT auto-report preference."""
    global _DIRTY_SINCE_LAST_BACKUP
    prof = ensure_user_profile_exists(str(uid_str))
    prof["ot_auto_report"] = bool(enabled)
    _DIRTY_SINCE_LAST_BACKUP = True
    await save_user_profiles_local_async()
    await backup_user_profiles_to_discord(force=True)
    return bool(enabled)


async def mark_user_ot_report_sent(uid_str: str, ym_key: str) -> None:
    """Persists per-user monthly OT report completion so restarts never send duplicate DMs."""
    global _DIRTY_SINCE_LAST_BACKUP
    prof = user_profiles.get(str(uid_str))
    if not isinstance(prof, dict):
        return
    prof["last_ot_report_ym"] = str(ym_key)
    _DIRTY_SINCE_LAST_BACKUP = True
    await save_user_profiles_local_async()
    await backup_user_profiles_to_discord(force=True)


def is_ot_work_channel_name(pa_name: str) -> bool:
    """
    Matches `work`/`ot` as whole ASCII word tokens (handles emoji-prefixed channels like `#💼work` / `#⏱️ot`
    while rejecting `#bot`, `#photos`, `#robot`) or the Thai substring `งาน`.
    """
    n = (pa_name or "").lower()
    return "งาน" in n or any(t in ("work", "ot") for t in re.split(r"[^a-z0-9]+", n))


def has_dirty_user_profiles() -> bool:
    """Returns True if local in-RAM user_profiles has changes not yet flushed to Discord cloud backup."""
    return bool(_DIRTY_SINCE_LAST_BACKUP or _UPLOAD_IN_FLIGHT)


def _get_cloud_backup_lock() -> asyncio.Lock:
    global _CLOUD_BACKUP_LOCK
    if _CLOUD_BACKUP_LOCK is None:
        _CLOUD_BACKUP_LOCK = asyncio.Lock()
    return _CLOUD_BACKUP_LOCK


def _read_user_profiles_local_sync() -> dict | None:
    """Reads user_profiles.json from local disk (safe to run in a worker thread; does not touch shared state)."""
    if not os.path.exists(USER_PROFILES_FILE):
        return None
    try:
        with open(USER_PROFILES_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
        raise ValueError("top level is not an object")
    except ValueError as e:
        # Keep the unreadable file for hand repair instead of letting the next save overwrite it
        print(f"[User Memory] Local file is corrupt, moved to .corrupt: {e}", flush=True)
        try:
            os.replace(USER_PROFILES_FILE, f"{USER_PROFILES_FILE}.corrupt")
        except OSError:
            pass
        return None
    except Exception as e:
        print(f"[User Memory] Local load warning: {e}", flush=True)
        return None


INTENT_LEXICON_META_FIELD = "intent_lexicon"


def _apply_saved_intent_lexicon() -> None:
    """Re-applies owner `!lexicon` overrides stored in `_meta` (survives Render redeploys via the Discord backup)."""
    from intent_lexicon import apply_overrides

    saved = (user_profiles.get(META_KEY) or {}).get(INTENT_LEXICON_META_FIELD)
    warnings = apply_overrides(saved if isinstance(saved, dict) else {})
    if saved:
        api_log(f"IntentLexicon -> applied saved overrides for {len(saved)} intent(s)"
                + (f" ({'; '.join(warnings)[:120]})" if warnings else ""))


async def save_intent_lexicon_overrides() -> None:
    """Persists the current lexicon overrides into `_meta` and force-backs-up to Discord."""
    global _DIRTY_SINCE_LAST_BACKUP
    from intent_lexicon import export_overrides

    user_profiles.setdefault(META_KEY, {})[INTENT_LEXICON_META_FIELD] = export_overrides()
    _DIRTY_SINCE_LAST_BACKUP = True
    await save_user_profiles_local_async()
    await backup_user_profiles_to_discord(force=True)


PROTECT_CONFIG_META_FIELD = "unifi_protect"


def get_protect_config() -> dict:
    """Returns persisted UniFi Protect camera groups/aliases/watch settings from `_meta`."""
    raw = (user_profiles.get(META_KEY) or {}).get(PROTECT_CONFIG_META_FIELD)
    if not isinstance(raw, dict):
        return {"groups": {}, "aliases": {}, "watch": {}}
    groups = dict(raw.get("groups") or {}) if isinstance(raw.get("groups"), dict) else {}
    aliases = dict(raw.get("aliases") or {}) if isinstance(raw.get("aliases"), dict) else {}
    watch = dict(raw.get("watch") or {}) if isinstance(raw.get("watch"), dict) else {}
    return {"groups": groups, "aliases": aliases, "watch": watch}


async def save_protect_config(cfg: dict) -> None:
    """Persists UniFi Protect groups/aliases/watch settings into `_meta` without clobbering sibling keys."""
    global _DIRTY_SINCE_LAST_BACKUP
    existing = (user_profiles.get(META_KEY) or {}).get(PROTECT_CONFIG_META_FIELD)
    existing = existing if isinstance(existing, dict) else {}
    cfg_d = cfg if isinstance(cfg, dict) else {}
    clean_cfg = {
        "groups": dict(cfg_d["groups"]) if isinstance(cfg_d.get("groups"), dict) else dict(existing.get("groups") or {}),
        "aliases": dict(cfg_d["aliases"]) if isinstance(cfg_d.get("aliases"), dict) else dict(existing.get("aliases") or {}),
        "watch": dict(cfg_d["watch"]) if isinstance(cfg_d.get("watch"), dict) else dict(existing.get("watch") or {}),
    }
    user_profiles.setdefault(META_KEY, {})[PROTECT_CONFIG_META_FIELD] = clean_cfg
    _DIRTY_SINCE_LAST_BACKUP = True
    await save_user_profiles_local_async()
    await backup_user_profiles_to_discord(force=True)


def _apply_loaded_user_profiles(data: dict | None) -> None:
    """Mutates `user_profiles` in place so bot.py / ui_interactions.py references stay on the same dict object."""
    if data is None:
        return
    user_profiles.clear()
    user_profiles.update(data)
    print(f"[User Memory] Loaded {user_profile_count()} user profile(s) from local disk.", flush=True)
    _apply_saved_intent_lexicon()


def load_user_profiles_local():
    """Loads user_profiles.json from local disk if present."""
    _apply_loaded_user_profiles(_read_user_profiles_local_sync())


# Snapshot sequence numbers: worker threads can finish out of order, so a write is skipped
# when a newer snapshot already reached disk (an older snapshot must never overwrite it).
_SAVE_SNAPSHOT_SEQ = 0
_LAST_WRITTEN_SEQ = 0


def _next_save_seq() -> int:
    global _SAVE_SNAPSHOT_SEQ
    _SAVE_SNAPSHOT_SEQ += 1
    return _SAVE_SNAPSHOT_SEQ


def _write_profiles_json_atomic_sync(serialized_json: str, snapshot_seq: int | None = None) -> None:
    """Thread-safe atomic disk flush via temp-file + os.replace so restarts never corrupt JSON."""
    global _LAST_WRITTEN_SEQ
    tmp_path = f"{USER_PROFILES_FILE}.tmp"
    with _LOCAL_SAVE_THREAD_LOCK:
        if snapshot_seq is not None:
            if snapshot_seq <= _LAST_WRITTEN_SEQ:
                return
            _LAST_WRITTEN_SEQ = snapshot_seq
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write(serialized_json)
            os.replace(tmp_path, USER_PROFILES_FILE)
        except Exception as e:
            print(f"[User Memory] Local save warning: {e}", flush=True)
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass


def save_user_profiles_local():
    """Synchronous backward-compatible atomic save of user_profiles.json."""
    _stamp_saved_at()
    try:
        payload_str = json.dumps(user_profiles, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[User Memory] Local serialize warning: {e}", flush=True)
        return
    _write_profiles_json_atomic_sync(payload_str, _next_save_seq())


async def save_user_profiles_local_async():
    """
    Non-blocking atomic save of user_profiles.json:
    serializes an immutable JSON snapshot on the event loop (zero dict-mutation races),
    then offloads file write + `os.replace` to a worker thread so active voice streams never stall.
    """
    _stamp_saved_at()
    try:
        payload_str = json.dumps(user_profiles, ensure_ascii=False, indent=2)
        snapshot_seq = _next_save_seq()
    except Exception as e:
        print(f"[User Memory] Local serialize warning: {e}", flush=True)
        return
    await asyncio.to_thread(_write_profiles_json_atomic_sync, payload_str, snapshot_seq)


def _find_backup_channel(bot: discord.Client):
    if MEMORY_BACKUP_CHANNEL_ID:
        ch = bot.get_channel(MEMORY_BACKUP_CHANNEL_ID)
        if ch:
            return ch
    import config as _cfg
    owner_id = int(getattr(_cfg, "OWNER_USER_ID", 0) or 0)
    allowed = getattr(_cfg, "ALLOWED_GUILD_IDS", None)
    for guild in bot.guilds:
        if owner_id:
            if getattr(guild, "owner_id", None) != owner_id:
                continue
        elif len(bot.guilds) > 1 and not (isinstance(allowed, (set, list, tuple)) and guild.id in allowed):
            # Without an owner id, a channel name alone must not pick a stranger's server
            continue
        for ch in guild.text_channels:
            if ch.name.lower() in ("yukinon-memory", "bot-memory", "ai-memory"):
                return ch
    return None


async def restore_user_profiles_from_discord(bot: discord.Client):
    """
    Restores user_profiles.json from a private Discord channel (#yukinon-memory or MEMORY_BACKUP_CHANNEL_ID)
    on startup, auto-scrubs polluted entries from favorite_topics, recent_topics, and custom_notes,
    and scans #work channels to recover any OT logs so records survive Render redeploys.
    """
    global _RESTORE_BASE, _CLOUD_RESTORE_ATTEMPTED, _CLOUD_RESTORE_LAST_TRY
    # Read in a worker thread, mutate the shared dict on the event loop (no cross-thread dict mutation)
    local = await asyncio.to_thread(_read_user_profiles_local_sync)
    if local is not None:
        # Anything already written in RAM during startup stays on top of the local file
        live = dict(user_profiles)
        _replace_profiles_in_place(_overlay_live_changes(copy.deepcopy(local), {}, live))
        print(f"[User Memory] Loaded {user_profile_count()} user profile(s) from local disk.", flush=True)
        _apply_saved_intent_lexicon()
    _RESTORE_BASE = local or {}

    ok = await _load_cloud_backup(bot)
    _CLOUD_RESTORE_ATTEMPTED = True
    _CLOUD_RESTORE_LAST_TRY = time.time()
    if not ok:
        print(
            "[User Memory] Cloud backup not read yet. Uploads and deletes are blocked; will retry.",
            flush=True,
        )
        # A missing channel cannot be overwritten, so local OT recovery is still safe to run
        if not _find_backup_channel(bot):
            await recover_ot_logs_from_work_channels(bot)
        return
    await _post_restore(bot)


def _saved_at(data: dict) -> float:
    meta = data.get(META_KEY) if isinstance(data, dict) else None
    try:
        return float((meta or {}).get("saved_at") or 0.0)
    except (AttributeError, TypeError, ValueError):
        return 0.0


def _stamp_saved_at() -> None:
    """Marks when the data was last written, only once it is known to include the cloud backup."""
    if _CLOUD_RESTORE_OK:
        user_profiles.setdefault(META_KEY, {})["saved_at"] = time.time()


def _merge_live_profile(restored, base, live):
    """Applies what changed between `base` and `live` on top of the `restored` profile."""
    if not isinstance(restored, dict) or not isinstance(live, dict):
        return copy.deepcopy(live)
    base = base if isinstance(base, dict) else {}
    out = copy.deepcopy(restored)
    for key, val in live.items():
        old = base.get(key)
        if key in base and val == old:
            continue
        if key == "interaction_count" and key in out:
            out[key] = int(out.get(key) or 0) + max(0, int(val or 0) - int(old or 0))
        elif key in ("first_seen", "display_name", "username", "is_owner") and key not in base and out.get(key):
            # Placeholders of a profile created before the restore must not replace saved identity
            continue
        elif key == "ot_auto_report" and key in out and key not in base and val is True:
            # The default-on flag of a fresh profile must not undo a saved opt-out
            continue
        elif isinstance(val, list):
            old_list = old if isinstance(old, list) else []
            removed = [x for x in old_list if x not in val]
            added = [x for x in val if x not in old_list]
            kept = [x for x in (out.get(key) or []) if x not in removed]
            if key == "ot_logs":
                new_days = {_parse_stored_ot_date(x.get("date", "")) for x in added}
                kept = [x for x in kept if _parse_stored_ot_date(x.get("date", "")) not in new_days]
            elif key == "reminders":
                new_ids = {x.get("id") for x in added}
                kept = [x for x in kept if x.get("id") not in new_ids]
            out[key] = kept + [copy.deepcopy(x) for x in added if x not in kept]
        elif isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = {**out[key], **copy.deepcopy(val)}
        else:
            out[key] = copy.deepcopy(val)
    return out


def _overlay_live_changes(target: dict, base: dict, live: dict) -> dict:
    for uid_key, prof in live.items():
        old = base.get(uid_key)
        if uid_key in base and prof == old:
            continue
        if uid_key in target:
            target[uid_key] = _merge_live_profile(target[uid_key], old, prof)
        else:
            target[uid_key] = copy.deepcopy(prof)
    return target


def _combine_backups(local: dict, cloud: dict) -> dict:
    """The newer of local/cloud wins per profile; nobody present in either copy is dropped."""
    older, newer = (cloud, local) if _saved_at(local) > _saved_at(cloud) else (local, cloud)
    merged = copy.deepcopy({**older, **newer})
    meta = {**(older.get(META_KEY) or {}), **(newer.get(META_KEY) or {})}
    if meta:
        merged[META_KEY] = copy.deepcopy(meta)
    return merged


def _replace_profiles_in_place(data: dict) -> None:
    """Keeps the shared dict and each live profile dict, because other code holds references to them."""
    for uid_key in [k for k in user_profiles if k not in data]:
        user_profiles.pop(uid_key)
    for uid_key, prof in data.items():
        cur = user_profiles.get(uid_key)
        if isinstance(cur, dict) and isinstance(prof, dict):
            if cur is not prof:
                cur.clear()
                cur.update(prof)
        else:
            user_profiles[uid_key] = prof


async def _notify_backup_blocked(channel) -> None:
    """Tells the owner once, in the backup channel, that cloud backup needs a manual fix."""
    global _BLOCKED_NOTICE_SENT
    if _BLOCKED_NOTICE_SENT:
        return
    try:
        await channel.send(
            content="⚠️ อ่านไฟล์สำรอง `user_profiles.json` ไม่ได้ จึงหยุดสำรองขึ้นคลาวด์ไว้ก่อนค่ะ "
            "กรุณาตรวจห้องนี้ แล้วลบไฟล์ที่เสียออกนะคะ"
        )
        _BLOCKED_NOTICE_SENT = True
    except Exception as e:
        print(f"[User Memory] Backup-blocked notice failed: {type(e).__name__}", flush=True)


async def _load_cloud_backup(bot) -> bool:
    """
    Merges the newest readable backup into RAM. Returns False when it could not be established
    what the channel holds, in which case nothing may be uploaded or deleted.
    """
    global _CLOUD_RESTORE_OK, _CLOUD_RESTORE_LOCK, _KNOWN_USER_COUNT, _DIRTY_SINCE_LAST_BACKUP
    if _CLOUD_RESTORE_LOCK is None:
        _CLOUD_RESTORE_LOCK = asyncio.Lock()
    async with _CLOUD_RESTORE_LOCK:
        if _CLOUD_RESTORE_OK:
            return True
        ch = _find_backup_channel(bot)
        if not ch:
            return False
        cloud = None
        unreadable = 0
        scanned = 0
        try:
            async for msg in ch.history(limit=_CLOUD_RESTORE_SCAN_LIMIT):
                scanned += 1
                if msg.author.id != bot.user.id or not msg.attachments:
                    continue
                for att in msg.attachments:
                    if att.filename != "user_profiles.json":
                        continue
                    # A failed download aborts (retry later); only a damaged file falls back to an older one
                    raw = await att.read()
                    try:
                        data = json.loads(raw.decode("utf-8"))
                    except ValueError:
                        data = None
                    if isinstance(data, dict) and data:
                        cloud = data
                    else:
                        unreadable += 1
                if cloud is not None:
                    break
        except Exception as e:
            print(f"[User Memory] Cloud restore note: {e}", flush=True)
            return False
        if cloud is None and (unreadable or scanned >= _CLOUD_RESTORE_SCAN_LIMIT):
            print(
                f"[User Memory] No readable backup in #{ch.name} "
                f"({unreadable} damaged, {scanned} messages scanned).",
                flush=True,
            )
            await _notify_backup_blocked(ch)
            return False

        # Merge synchronously from here so no other coroutine can write in between
        live = dict(user_profiles)
        merged = _combine_backups(_RESTORE_BASE, cloud or {})
        changed_live = any(k not in _RESTORE_BASE or v != _RESTORE_BASE[k] for k, v in live.items())
        _replace_profiles_in_place(_overlay_live_changes(merged, _RESTORE_BASE, live))
        _apply_saved_intent_lexicon()
        _CLOUD_RESTORE_OK = True
        _KNOWN_USER_COUNT = user_profile_count()
        if changed_live:
            _DIRTY_SINCE_LAST_BACKUP = True
        if cloud is not None:
            print(
                f"[User Memory] Restored {user_profile_count()} user profile(s) from Discord channel #{ch.name}",
                flush=True,
            )
        await save_user_profiles_local_async()
        return True


async def _post_restore(bot) -> None:
    global _DIRTY_SINCE_LAST_BACKUP
    await recover_ot_logs_from_work_channels(bot)

    scrubbed_any = False
    for uid_key, prof in user_profiles.items():
        if uid_key != META_KEY and isinstance(prof, dict) and _scrub_profile_memory(prof):
            scrubbed_any = True

    # Phase 5: Dynamic Decision-1 batch audit on startup (concurrency- & time-bounded so on_ready stays fast)
    try:
        from llm import audit_favorite_topics_with_decision_1, _has_any_decision_backend
        if _has_any_decision_backend(allow_cf=True):
            audit_targets = [
                (uid_key, prof, list(prof.get("favorite_topics") or []))
                for uid_key, prof in list(user_profiles.items())
                if uid_key != META_KEY and isinstance(prof, dict) and prof.get("favorite_topics")
            ]
            if audit_targets:
                sem = asyncio.Semaphore(3)

                async def _audit_one(prof_obj: dict, cur_favs: list[str]) -> bool:
                    async with sem:
                        audited = await audit_favorite_topics_with_decision_1(cur_favs, purpose="StartupTopicAudit")
                        if audited is not None and audited != cur_favs:
                            dropped = {f for f in cur_favs if f not in audited}
                            live_favs = list(prof_obj.get("favorite_topics") or [])
                            prof_obj["favorite_topics"] = [f for f in live_favs if f not in dropped][-12:]
                            return True
                        return False

                audit_results = await asyncio.wait_for(
                    asyncio.gather(*[_audit_one(p, cf) for _, p, cf in audit_targets], return_exceptions=True),
                    timeout=12.0,
                )
                if any(r is True for r in audit_results):
                    scrubbed_any = True
    except Exception as e:
        api_log(f"StartupTopicAudit -> skipped ({type(e).__name__})")

    if scrubbed_any:
        _DIRTY_SINCE_LAST_BACKUP = True
        await save_user_profiles_local_async()
        print("[User Memory] Auto-scrubbed polluted code/error/table/prompt/topic noise from user profiles.", flush=True)
        await backup_user_profiles_to_discord(force=True)
    elif _DIRTY_SINCE_LAST_BACKUP:
        await backup_user_profiles_to_discord(force=True)


def _arm_trailing_flush(delay: float) -> None:
    """A throttled change must still reach the cloud even if nobody talks again."""
    global _FLUSH_PENDING
    if _FLUSH_PENDING:
        return

    async def _flush():
        global _FLUSH_PENDING
        try:
            await asyncio.sleep(delay)
        finally:
            _FLUSH_PENDING = False
        await backup_user_profiles_to_discord(force=False)

    _FLUSH_PENDING = _schedule_bg_task(_flush())


async def backup_user_profiles_to_discord(force: bool = False):
    """
    Serialized cloud backup of user_profiles.json to #yukinon-memory (throttled to every 3 mins unless force=True).
    Protected by `_CLOUD_BACKUP_LOCK` so concurrent edits never delete each other's latest backup!
    Only deletes previous `user_profiles.json` backup messages — NEVER normal bot replies,
    `/memory` cards, or deferred thinking placeholders in `#yukinon-memory`.
    """
    global _DIRTY_SINCE_LAST_BACKUP, _LAST_CLOUD_BACKUP_TS, _CLOUD_RESTORE_LAST_TRY
    global _UPLOAD_IN_FLIGHT, _KNOWN_USER_COUNT
    if not _DIRTY_SINCE_LAST_BACKUP and not force:
        return
    now = time.time()
    if not force and (now - _LAST_CLOUD_BACKUP_TS < 180.0):
        _arm_trailing_flush(180.0 - (now - _LAST_CLOUD_BACKUP_TS))
        return
    bot = state.bot
    if not bot or not bot.is_ready():
        return
    if not _CLOUD_RESTORE_OK:
        # Changes stay dirty. Retry only after the startup restore has finished and failed.
        if not _CLOUD_RESTORE_ATTEMPTED or now - _CLOUD_RESTORE_LAST_TRY < _CLOUD_RESTORE_RETRY_SEC:
            return
        _CLOUD_RESTORE_LAST_TRY = now
        if not await _load_cloud_backup(bot):
            return
        _schedule_bg_task(_post_restore(bot))
    ch = _find_backup_channel(bot)
    if not ch:
        return

    async with _get_cloud_backup_lock():
        now = time.time()
        if not force and (not _DIRTY_SINCE_LAST_BACKUP or (now - _LAST_CLOUD_BACKUP_TS < 180.0)):
            return
        try:
            _LAST_CLOUD_BACKUP_TS = now
            _DIRTY_SINCE_LAST_BACKUP = False
            _UPLOAD_IN_FLIGHT = True
            _stamp_saved_at()
            users_now = user_profile_count()
            payload_bytes = json.dumps(user_profiles, ensure_ascii=False, indent=2).encode("utf-8")

            # Upload new backup FIRST, then delete older `user_profiles.json` backup messages ONLY
            new_msg = await ch.send(
                content=f"💾 **[Yukinon Persistent User Memory Backup]** (`{user_profile_count()}` users | `{get_current_thai_datetime_str()}`)",
                file=discord.File(io.BytesIO(payload_bytes), filename="user_profiles.json"),
            )

            # Profiles are never removed, so fewer users than before means something is wrong
            if users_now < _KNOWN_USER_COUNT:
                print(
                    f"[User Memory] Backup has {users_now} users, expected {_KNOWN_USER_COUNT}; "
                    "keeping every older backup.",
                    flush=True,
                )
                return
            _KNOWN_USER_COUNT = users_now

            older_kept = 0
            async for old_msg in ch.history(limit=100):
                is_backup_msg = any(a.filename == "user_profiles.json" for a in (old_msg.attachments or []))
                if old_msg.author.id == bot.user.id and old_msg.id != new_msg.id and is_backup_msg:
                    if older_kept < _CLOUD_BACKUPS_KEPT - 1:
                        older_kept += 1
                        continue
                    try:
                        await old_msg.delete()
                    except Exception:
                        pass
        except Exception as e:
            _DIRTY_SINCE_LAST_BACKUP = True
            print(f"[User Memory] Cloud backup note: {e}", flush=True)
        except asyncio.CancelledError:
            _DIRTY_SINCE_LAST_BACKUP = True
            raise
        finally:
            _UPLOAD_IN_FLIGHT = False


def ensure_user_profile_exists(
    uid_str: str,
    display_name: str = "",
    username: str = "",
    is_owner: bool = False,
) -> dict:
    """Returns an existing or newly initialized user profile dict with normalized structured fields."""
    now_str = get_current_thai_datetime_str()
    clean_disp = re.sub(r"[^\w\u0E00-\u0E7F\s().-]", "", display_name or "").strip()[:36]
    default_disp = "Partner (Owner)" if is_owner else (clean_disp or f"User_{uid_str[-4:]}")

    prof = user_profiles.get(uid_str)
    if not isinstance(prof, dict):
        prof = {
            "user_id": uid_str,
            "display_name": default_disp,
            "username": username,
            "is_owner": is_owner,
            "interaction_count": 1,
            "first_seen": now_str,
            "last_seen": now_str,
            "pinned_facts": [],
            "favorite_topics": [],
            "custom_notes": [],
            "recent_topics": [],
        }
        user_profiles[uid_str] = prof

    prof.setdefault("user_id", uid_str)
    if not prof.get("display_name"):
        prof["display_name"] = default_disp
    if username and not prof.get("username"):
        prof["username"] = username
    if is_owner:
        prof["is_owner"] = True
    prof.setdefault("interaction_count", 1)
    prof.setdefault("first_seen", now_str)
    prof.setdefault("last_seen", now_str)
    if not isinstance(prof.get("pinned_facts"), list):
        prof["pinned_facts"] = []
    if not isinstance(prof.get("favorite_topics"), list):
        prof["favorite_topics"] = []
    if not isinstance(prof.get("custom_notes"), list):
        prof["custom_notes"] = []
    if not isinstance(prof.get("recent_topics"), list):
        prof["recent_topics"] = []
    return prof


def _dedupe_clean_list(
    items: list[str], max_items: int = 12, max_item_len: int = 140, keep_latest: bool = False
) -> list[str]:
    """
    Normalizes, dedupes (case-insensitive), and caps a memory list.
    `keep_latest=False` keeps the first `max_items` (permanent lists such as `pinned_facts`).
    `keep_latest=True` keeps the newest `max_items` in original order (rolling lists such as
    `recent_topics`, `custom_notes`, `favorite_topics`), so a full list never drops the new entry.
    """
    seq = reversed(list(items)) if keep_latest else items
    out: list[str] = []
    seen_lower: set[str] = set()
    for raw in seq:
        s = re.sub(r"\s+", " ", str(raw or "")).strip()[:max_item_len]
        if s and s.lower() not in seen_lower:
            seen_lower.add(s.lower())
            out.append(s)
            if len(out) >= max_items:
                break
    return out[::-1] if keep_latest else out


MAX_PINNED_FACTS = 15
_PINNED_FULL_NOTICE = (
    "[Memory Notice: Pinned facts are full ({n}/15). Nothing was saved. "
    "Ask the user which pinned fact to delete first.]"
)
_PINNED_FULL_REPLY_TH = (
    "ข้อมูลถาวรที่ปักหมุดไว้เต็มแล้วค่ะ (`15/15`) ฉันเลยยังไม่ได้บันทึกเรื่องนี้นะคะ "
    "ลบรายการเก่าออกก่อนสักข้อ เช่น `ลบปักหมุด P1` แล้วค่อยสั่งใหม่ค่ะ"
)


async def _summarize_recent_topic_bg(
    uid_str: str,
    placeholder_topic: str,
    user_prompt: str,
    assistant_reply: str = "",
):
    """
    Non-blocking background topic summarizer (0ms user reply latency):
    Replaces a condensed `recent_topics` placeholder in-place with a crisp 1-phrase
    topic summary (<= 65 chars, no raw URLs, stack traces, or code syntax).
    """
    global _DIRTY_SINCE_LAST_BACKUP
    if not uid_str or not placeholder_topic or uid_str in _TOPIC_SUMMARIZE_IN_PROGRESS:
        return
    now = time.time()
    if now < _TOPIC_SUMMARIZE_COOLDOWN.get(uid_str, 0.0):
        return

    _TOPIC_SUMMARIZE_IN_PROGRESS.add(uid_str)
    _TOPIC_SUMMARIZE_COOLDOWN[uid_str] = now + 20.0
    try:
        from config import GROQ_API_KEY
        from llm import (
            call_groq_chat,
            get_groq_search_and_chat_candidates,
            call_gemma_ai_studio_chat,
            call_cloudflare_gemma_chat,
        )

        clean_u = re.sub(r"\(ผู้ใช้ส่งลิงก์นี้มาให้[\s\S]*$", "", str(user_prompt or "")).strip()[:350]
        clean_a = re.sub(r"\s+", " ", str(assistant_reply or "")).strip()[:350]
        sum_prompt = (
            "Summarize this chat exchange into ONE ultra-concise topic phrase (<= 55 characters, "
            "natural Thai or English matching the conversation) suitable for a `recent_topics` list.\n"
            "STRICT RULES:\n"
            "- NEVER include raw URLs, stack traces, raw code syntax, table borders, or internal prompt text.\n"
            '- If the message is just a test table, formatting test, or trivial filler, return {"topic": ""}.\n'
            '- Examples: "ดีบัก <ErrorType> ใน <Filename>", "ดูงานวาด <Subject> ของ @<handle>", '
            '"ถามเรื่อง <Topic / Product>".\n'
            'Return ONLY valid JSON: {"topic": "..."}\n\n'
            f"User input: {clean_u}\n"
            + (f"Bot reply snippet: {clean_a}" if clean_a else "")
        )
        msgs = [{"role": "user", "content": sum_prompt}]
        # Background utility routing: Cloudflare Gemma 4 first (300 RPM, ~4 Neurons/call, zero reasoning waste),
        # then Google AI Studio Gemma 4 26B, keeping Groq's tight 8K TPM bucket as last-resort fallback.
        raw_out = await call_cloudflare_gemma_chat(
            msgs, temperature=0.0, max_tokens=120, purpose="TopicSummarize"
        )
        if not raw_out:
            raw_out = await call_gemma_ai_studio_chat(
                msgs,
                temperature=0.0,
                max_output_tokens=120,
                purpose="TopicSummarize",
                prefer_fast_26b=True,
            )
        if not raw_out and GROQ_API_KEY:
            for g_mod in await get_groq_search_and_chat_candidates():
                try:
                    raw_out = await call_groq_chat(
                        msgs, g_mod, temperature=0.0, is_coding=False, purpose="TopicSummarize"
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
        summary = re.sub(r"\s+", " ", str(parsed.get("topic") or "")).strip()[:70]
        if _mentioned_name_regex(uid_str).search(summary):
            # The bot reply can still carry a mentioned member's name; keep the name-free placeholder
            return

        prof = user_profiles.get(uid_str)
        if not isinstance(prof, dict):
            return
        recents = list(prof.get("recent_topics") or [])
        if placeholder_topic not in recents:
            return
        idx = len(recents) - 1 - recents[::-1].index(placeholder_topic)
        if not summary:
            # Summarizer determined it was trivial/test noise -> remove placeholder cleanly
            recents.pop(idx)
        elif _is_valid_recent_topic(summary):
            recents[idx] = summary
            # Deduplicate consecutive/duplicate entries
            recents = _dedupe_clean_list(recents, max_items=6, max_item_len=80, keep_latest=True)
        else:
            return

        prof["recent_topics"] = recents[-6:]
        _DIRTY_SINCE_LAST_BACKUP = True
        await save_user_profiles_local_async()
    except Exception as e:
        api_log(f"TopicSummarize -> skipped ({type(e).__name__})")
    finally:
        _TOPIC_SUMMARIZE_IN_PROGRESS.discard(uid_str)


async def consolidate_user_memory_async(uid_str: str):
    """
    Background LLM memory consolidator: triggered automatically when rolling `custom_notes`
    exceeds 10 entries. Merges duplicates, promotes durable personal facts to `pinned_facts`,
    drops transient code/error/table/URL noise, and prunes outdated ephemeral notes without blocking replies.
    """
    global _DIRTY_SINCE_LAST_BACKUP
    now = time.time()
    if uid_str in _CONSOLIDATION_IN_PROGRESS:
        return
    if now < _CONSOLIDATION_COOLDOWN.get(uid_str, 0.0):
        return

    prof = user_profiles.get(uid_str)
    if not prof:
        return
    notes = list(prof.get("custom_notes") or [])
    pinned = list(prof.get("pinned_facts") or [])
    if len(notes) <= 10:
        return

    _CONSOLIDATION_IN_PROGRESS.add(uid_str)
    _CONSOLIDATION_COOLDOWN[uid_str] = now + 1800.0
    try:
        from config import GROQ_API_KEY
        from llm import (
            call_groq_chat,
            get_groq_search_and_chat_candidates,
            call_gemma_ai_studio_chat,
            call_cloudflare_gemma_chat,
        )

        consolidation_prompt = (
            "You are a memory consolidation module. Deduplicate, clean, and organize the user's memory entries.\n"
            "Rules:\n"
            "1. Keep ALL valid existing `pinned_facts` unless an exact duplicate or directly contradicted by a newer entry.\n"
            "2. Promote durable long-term facts (preferences, hardware, profession, pets, hobbies, recurring goals) "
            "from `custom_notes` into `pinned_facts` (max 15 items total).\n"
            "3. Keep only distinct, recent, meaningful short-term context in `custom_notes` (max 8 items total), merging duplicates.\n"
            "4. DISCARD any temporary error logs, stack traces, raw code snippets, Markdown/ASCII tables, raw URLs, "
            "one-off debugging errors, or internal bot prompts.\n"
            "5. Preserve original language (Thai/English) concisely.\n"
            '6. Return ONLY valid JSON: {"pinned_facts": [...], "custom_notes": [...]}\n\n'
            f"Current pinned_facts: {json.dumps(pinned, ensure_ascii=False)}\n"
            f"Current custom_notes: {json.dumps(notes, ensure_ascii=False)}"
        )
        msgs = [{"role": "user", "content": consolidation_prompt}]

        # Background utility routing: Cloudflare Gemma 4 first, then Google AI Studio Gemma 4 26B,
        # preserving Groq's 8K TPM org-wide bucket for interactive fallbacks.
        raw_out = await call_cloudflare_gemma_chat(
            msgs, temperature=0.0, max_tokens=768, purpose="MemoryConsolidate"
        )
        if not raw_out:
            raw_out = await call_gemma_ai_studio_chat(
                msgs,
                temperature=0.0,
                max_output_tokens=768,
                purpose="MemoryConsolidate",
                prefer_fast_26b=True,
            )
        if not raw_out and GROQ_API_KEY:
            for g_mod in await get_groq_search_and_chat_candidates():
                try:
                    raw_out = await call_groq_chat(
                        msgs, g_mod, temperature=0.0, is_coding=False, purpose="MemoryConsolidate"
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
        # The LLM await can take seconds; if the user (or a tool) changed memory meanwhile, writing
        # the stale snapshot would silently drop that change. Skip and let the next trigger retry.
        cur = user_profiles.get(uid_str)
        if (
            cur is not prof
            or list(cur.get("custom_notes") or []) != notes
            or list(cur.get("pinned_facts") or []) != pinned
        ):
            api_log(f"MemoryConsolidate -> uid={uid_str[-4:]} skipped (profile changed during consolidation)")
            _CONSOLIDATION_COOLDOWN.pop(uid_str, None)
            return

        new_pinned = parsed.get("pinned_facts")
        new_notes = parsed.get("custom_notes")
        if isinstance(new_pinned, list) and isinstance(new_notes, list):
            mention_re = _mentioned_name_regex(uid_str)

            def _key(x) -> str:
                return re.sub(r"\s+", " ", str(x or "")).strip()[:150].lower()

            # Exact copies of existing entries are exempt from the mention filter so notes saved by an
            # explicit memory command survive; only new LLM-written text is filtered.
            orig_keys = {_key(x) for x in notes + pinned}

            def _keep(x) -> bool:
                return _is_valid_custom_note(x) and (_key(x) in orig_keys or not mention_re.search(str(x)))

            clean_pinned = [x for x in new_pinned if _keep(x)]
            clean_notes = [x for x in new_notes if _keep(x)]
            prof["pinned_facts"] = _dedupe_clean_list(
                pinned + clean_pinned, max_items=max(15, len(pinned)), max_item_len=150
            )
            kept_pinned = {_key(x) for x in prof["pinned_facts"]}
            overflow = [x for x in clean_pinned if _key(x) not in kept_pinned]
            prof["custom_notes"] = _dedupe_clean_list(
                overflow + clean_notes, max_items=8, max_item_len=150, keep_latest=True
            )
            # Phase 5: Piggyback 1-pass Decision-1 batch audit on favorite_topics during memory consolidation
            cur_favs = list(prof.get("favorite_topics") or [])
            if len(cur_favs) >= 2:
                try:
                    from llm import audit_favorite_topics_with_decision_1
                    audited_favs = await audit_favorite_topics_with_decision_1(cur_favs, purpose="ConsolidateTopicAudit")
                    if audited_favs is not None and audited_favs != cur_favs:
                        # Only drop topics the audit rejected; keep any topic added during the await
                        dropped = {f for f in cur_favs if f not in audited_favs}
                        live_favs = list(prof.get("favorite_topics") or [])
                        prof["favorite_topics"] = [f for f in live_favs if f not in dropped][-12:]
                except Exception:
                    pass
            _DIRTY_SINCE_LAST_BACKUP = True
            await save_user_profiles_local_async()
            api_log(
                f"MemoryConsolidate -> uid={uid_str[-4:]} consolidated "
                f"(pinned={len(prof['pinned_facts'])}, rolling={len(prof['custom_notes'])})"
            )
            await backup_user_profiles_to_discord(force=True)
    except Exception as e:
        api_log(f"MemoryConsolidate -> skipped ({type(e).__name__})")
    finally:
        _CONSOLIDATION_IN_PROGRESS.discard(uid_str)


# Strong references to fire-and-forget tasks: asyncio only keeps weak refs, so unreferenced tasks can be GC'd mid-run
_BG_TASKS: set[asyncio.Task] = set()


def _on_bg_task_done(task: asyncio.Task) -> None:
    _BG_TASKS.discard(task)
    if task.cancelled():
        return
    try:
        exc = task.exception()
    except Exception:
        return
    if exc is not None:
        api_log(f"UserMemory BG task error -> {type(exc).__name__}: {str(exc)[:140]}")


def _schedule_bg_task(coro) -> bool:
    try:
        task = asyncio.get_running_loop().create_task(coro)
    except RuntimeError:
        if state.bot and getattr(state.bot, "loop", None) and state.bot.loop.is_running():
            task = state.bot.loop.create_task(coro)
        else:
            coro.close()
            return False
    _BG_TASKS.add(task)
    task.add_done_callback(_on_bg_task_done)
    return True


def record_user_interaction(
    user,
    user_prompt: str,
    channel_id: int = None,
    learned_memo: str = "",
    is_button_followup: bool = False,
    is_coding: bool = False,
    assistant_reply: str = "",
):
    """
    Updates the persistent profile of the speaker with hygiene-filtered topics (2-mention gate for
    auto-extracted channel topics), interaction count, clean condensed/summarized recent topics,
    and validated LLM memos.
    """
    global _DIRTY_SINCE_LAST_BACKUP
    if user is None or getattr(user, "bot", False):
        return

    uid_str = str(user.id)
    now_str = get_current_thai_datetime_str()
    owner_flag = is_owner_user(user)
    raw_display = getattr(user, "display_name", "") or getattr(user, "name", "Unknown")
    clean_display = re.sub(r"[^\w\u0E00-\u0E7F\s.-]", "", raw_display).strip()[:32] or "Member"

    is_new = uid_str not in user_profiles
    profile = ensure_user_profile_exists(
        uid_str,
        display_name="Partner (Owner)" if owner_flag else clean_display,
        username=getattr(user, "name", ""),
        is_owner=owner_flag,
    )

    if not owner_flag:
        profile["display_name"] = clean_display
    profile["is_owner"] = owner_flag
    profile["interaction_count"] = 1 if is_new else (int(profile.get("interaction_count", 0)) + 1)
    profile["last_seen"] = now_str

    _scrub_profile_memory(profile, user=user)
    # Names of members the speaker recently @mentioned must not land in the speaker's own memory
    mention_re = _mentioned_name_regex(uid_str)
    memo_prompt = re.sub(r"[ \t]{2,}", " ", mention_re.sub("", str(user_prompt or ""))).strip()
    favs = list(profile.get("favorite_topics") or [])
    favs_lower = {f.lower() for f in favs}
    pending_d1_topic_candidate = ""
    if not is_button_followup and channel_id and channel_id in channel_active_topic:
        act_t = channel_active_topic[channel_id].get("topic", "").strip()
        if (
            act_t
            and act_t.lower() not in favs_lower
            and not _is_blocked_favorite_topic(act_t, user=user, profile=profile)
            and not mention_re.search(act_t)
            and _should_promote_auto_favorite_topic(uid_str, act_t, memo_prompt)
        ):
            pending_d1_topic_candidate = act_t

    if not is_button_followup and not _looks_like_internal_bot_or_button_prompt(user_prompt):
        for label, pattern in TOPIC_KEYWORDS_MAP.items():
            if (
                pattern.search(user_prompt)
                and label.lower() not in favs_lower
                and _bump_topic_candidate_count(uid_str, f"kw:{label}")
            ):
                favs.append(label)
                favs_lower.add(label.lower())

    profile["favorite_topics"] = favs[-12:]

    condensed_recent, wants_bg_summary = _condense_recent_topic_sync(
        memo_prompt,
        is_coding=is_coding,
        is_button_followup=is_button_followup,
    )
    if condensed_recent and _is_valid_recent_topic(condensed_recent):
        recents = list(profile.get("recent_topics") or [])
        if not recents or recents[-1].lower() != condensed_recent.lower():
            recents.append(condensed_recent)
            profile["recent_topics"] = _dedupe_clean_list(recents, max_items=6, max_item_len=80, keep_latest=True)
            if wants_bg_summary:
                _schedule_bg_task(
                    _summarize_recent_topic_bg(uid_str, condensed_recent, memo_prompt, assistant_reply)
                )

    if learned_memo:
        clean_memo = re.sub(r"\s+", " ", learned_memo).strip()[:150]
        if _is_valid_custom_note(clean_memo) and not mention_re.search(clean_memo):
            notes = list(profile.get("custom_notes") or [])
            if clean_memo.lower() not in {n.lower() for n in notes}:
                notes.append(clean_memo)
                profile["custom_notes"] = notes[-14:]

    user_profiles[uid_str] = profile
    _DIRTY_SINCE_LAST_BACKUP = True

    # Offload local disk flush to worker thread when inside an active event loop (zero voice jitter)
    if not _schedule_bg_task(save_user_profiles_local_async()):
        save_user_profiles_local()

    if pending_d1_topic_candidate:
        _schedule_bg_task(
            _validate_and_promote_favorite_topic_bg(
                uid_str, pending_d1_topic_candidate, user_message=memo_prompt, user=user
            )
        )

    if len(profile.get("custom_notes") or []) > 10:
        _schedule_bg_task(consolidate_user_memory_async(uid_str))

    _schedule_bg_task(backup_user_profiles_to_discord(force=False))


def get_speaker_static_memory_context(user) -> str:
    """
    Returns ONLY permanent `pinned_facts` for Gemini implicit prefix caching so `systemInstruction`
    remains 100% byte-identical across turns even when auto-detected topics change.
    """
    if user is None:
        return ""
    uid_str = str(getattr(user, "id", ""))
    profile = user_profiles.get(uid_str)
    if not profile:
        return ""

    pinned = "; ".join(profile.get("pinned_facts") or [])
    if pinned:
        return f"- ข้อมูลสำคัญถาวรที่ปักหมุดไว้ (Pinned Facts): **{pinned}**"
    return ""


def get_speaker_volatile_memory_context(user) -> str:
    """
    Returns per-turn or auto-updating user profile fields (`interaction_count`, `last_seen`,
    `favorite_topics`, `custom_notes`, `recent_topics`) meant to be injected at the tail of
    the latest user turn so `systemInstruction` never invalidates Gemini implicit prefix caches.
    """
    if user is None:
        return ""
    uid_str = str(getattr(user, "id", ""))
    profile = user_profiles.get(uid_str)
    if not profile:
        if not is_owner_user(user):
            return "- ประวัติการคุย: นี่เป็นการพูดคุยครั้งแรกๆ กับสมาชิกคนนี้ในเซิร์ฟเวอร์"
        return ""
    has_saved_volatile = bool(
        profile.get("favorite_topics")
        or profile.get("custom_notes")
        or profile.get("recent_topics")
    )
    if int(profile.get("interaction_count", 0)) <= 1 and not has_saved_volatile:
        if not is_owner_user(user):
            return "- ประวัติการคุย: นี่เป็นการพูดคุยครั้งแรกๆ กับสมาชิกคนนี้ในเซิร์ฟเวอร์"

    cnt = profile.get("interaction_count", 1)
    favs = ", ".join(profile.get("favorite_topics") or [])
    notes = "; ".join(profile.get("custom_notes") or [])
    recents = " | ".join(profile.get("recent_topics") or [])

    lines = [
        f"- ประวัติความคุ้นเคยกับผู้พูดคนนี้: เคยคุยกันมาแล้ว **{cnt} ครั้ง** (คุยล่าสุดเมื่อ: {profile.get('last_seen', 'ไม่นานมานี้')})",
    ]
    if favs:
        lines.append(f"- หัวข้อ/ความสนใจหลักของผู้พูดคนนี้: **{favs}**")
    if notes:
        lines.append(f"- บันทึกความจำระยะสั้น (Rolling Notes): **{notes}**")
    if recents:
        lines.append(f"- เรื่องล่าสุดที่เคยคุยกัน: `{recents}`")
    return "\n".join(lines)


def get_speaker_memory_context(user) -> str:
    """Returns full structured memory summary (static + volatile) for backward-compatible callers."""
    parts = [
        p for p in (
            get_speaker_static_memory_context(user),
            get_speaker_volatile_memory_context(user),
        )
        if p
    ]
    return "\n".join(parts)


def resolve_user_mentions_and_build_dossier(
    raw_text: str, guild: discord.Guild | None, bot_user_id: int, speaker_user=None
) -> tuple[str, str]:
    if not raw_text:
        return "", ""

    bot_id_str = str(bot_user_id) if bot_user_id else ""
    mentioned_ids = []
    for m_id in USER_MENTION_REGEX.findall(raw_text):
        if m_id != bot_id_str and m_id not in mentioned_ids:
            mentioned_ids.append(m_id)

    if not mentioned_ids:
        return raw_text, ""

    resolved_text = raw_text
    dossier_entries = []
    speaker_id = str(getattr(speaker_user, "id", "")) if speaker_user is not None else ""

    for uid_str in mentioned_ids[:4]:
        member = guild.get_member(int(uid_str)) if (guild and uid_str.isdigit()) else None
        prof = user_profiles.get(uid_str)
        is_target_owner = is_owner_user(member) if member else (prof.get("is_owner", False) if prof else False)

        if speaker_id and uid_str != speaker_id:
            cand = [getattr(member, a, "") for a in ("display_name", "name", "global_name")] if member else []
            cand += [(prof or {}).get("display_name"), (prof or {}).get("username")]
            cand += ["[คู่หูชมรมบริการ / ผู้สร้างของฉัน]", "คู่หูชมรมบริการ"] if is_target_owner else []
            if not is_target_owner:
                raw_n = (member.display_name if member else None) or (prof or {}).get("display_name") or ""
                cand.append(re.sub(r"[^\w\u0E00-\u0E7F\s.-]", "", raw_n).strip()[:32])
            _record_mentioned_names_for_speaker(speaker_id, cand)

        if is_target_owner:
            readable_tag = "@[คู่หูชมรมบริการ / ผู้สร้างของฉัน]"
            resolved_text = re.sub(rf"<@!?{uid_str}>", readable_tag, resolved_text)
            asking_about_self = (speaker_user and str(getattr(speaker_user, "id", "")) == uid_str)
            dossier_entries.append(
                f"- ข้อมูลของ {readable_tag}: เขาคือคู่หูคนสำคัญในชมรมบริการและผู้ดูแลของฉันเองค่ะ "
                f"{'(ซึ่งก็คือตัวนายที่กำลังถามฉันอยู่นี่แหละ!)' if asking_about_self else ''}"
                + "\n  [กฎเหล็ก: ห้ามเอ่ยหรือพิมพ์ชื่อจริงของเขาเด็ดขาด ให้พูดถึงเขาในฐานะ 'นาย' (หากเขาถามเอง) หรือ 'เขา / คู่หูชมรมบริการของฉัน' (หากคนอื่นถามถึง)]"
            )
            continue

        raw_name = (
            (member.display_name if member else None)
            or (prof.get("display_name") if prof else None)
            or f"User_{uid_str[-4:]}"
        )
        clean_name = re.sub(r"[^\w\u0E00-\u0E7F\s.-]", "", raw_name).strip()[:32] or f"User_{uid_str[-4:]}"
        resolved_text = re.sub(rf"<@!?{uid_str}>", f"@{clean_name}", resolved_text)

        roles_list = []
        if member and hasattr(member, "roles"):
            roles_list = [r.name for r in member.roles if r.name != "@everyone"][-4:]
        roles_str = ", ".join(roles_list) if roles_list else "สมาชิกในเซิร์ฟเวอร์"

        # A mentioned member's memory (pinned facts, notes, topics) is intentionally not exposed to other members
        if prof and int(prof.get("interaction_count", 0)) > 0:
            cnt = prof.get("interaction_count", 1)
            last_t = prof.get("last_seen", "ไม่ระบุ")
            dossier_entries.append(
                f"- ข้อมูลของสมาชิกชื่อ **{clean_name}** (ยศในเซิร์ฟเวอร์: {roles_str}):\n"
                f"  * สถานะความคุ้นเคย: **รู้จักและเคยคุยกับฉันมาแล้ว {cnt} ครั้ง** (คุยกันล่าสุดเมื่อ: {last_t})"
            )
        else:
            dossier_entries.append(
                f"- ข้อมูลของสมาชิกชื่อ **{clean_name}** (ยศในเซิร์ฟเวอร์: {roles_str}):\n"
                f"  * สถานะความคุ้นเคย: **เห็นรายชื่ออยู่ในเซิร์ฟเวอร์นี้ แต่ยังไม่เคยเข้ามาพูดคุยกับฉันในชมรมบริการเลยสักครั้งค่ะ**"
            )

    dossier_block = (
        "<mentioned_users_dossier>\n"
        "### [ข้อมูลแฟ้มประวัติของสมาชิกที่ถูกกล่าวถึงในข้อความนี้ (ใช้ตอบเมื่อถูกถามว่ารู้จักไหม หรือพูดถึงคนนี้)]:\n"
        + "\n".join(dossier_entries)
        + "\n</mentioned_users_dossier>"
    )
    return resolved_text, dossier_block


# ==============================================================================
# EDITABLE PERSISTENT USER MEMORY (`user_profiles.json` in `#yukinon-memory`)
# ==============================================================================
MEMORY_COMMAND_REGEX = re.compile(
    r"^(?:"
    r"(?:ดู|เช็ค|เปิด|แสดง|สรุป|แก้|แก้ไข|อัปเดต|ลบ|ล้าง|รีเซ็ต)\s*(?:ข้อมูล)?(?:ความจำ|โปรไฟล์|บันทึกความจำ)(?:\b|(?=\s|$))|"
    r"(?:ความจำ|โปรไฟล์)(?:ของฉัน|ส่วนตัว)(?:\b|(?=\s|$))|"
    r"(?:จำไว้ว่า|ช่วยจำว่า|ปักหมุดความจำว่า?|บันทึกความจำว่า|เพิ่มบันทึก|เพิ่มโน้ต|เพิ่มหัวข้อที่ชอบ|เพิ่มความสนใจ)(?:\b|(?=\s|$))|"
    r"(?:แก้|แก้ไข|อัปเดต|ลบ|ล้าง)\s*(?:ข้อมูลถาวร|ปักหมุด|หัวข้อที่ชอบ|ความสนใจ|บันทึก|โน้ต|เรื่องล่าสุด|หัวข้อล่าสุด|ชื่อแสดงผล)(?:\b|(?=\s|$))|"
    r"(?:view|show|edit|update|clear|reset)\s+(?:my\s+)?(?:memory|profile)\b|"
    r"remember\s+that\b"
    r")",
    re.IGNORECASE,
)


def is_memory_command_text(text: str) -> bool:
    if not text:
        return False
    cleaned = re.sub(r"<@!?\d+>", "", text).strip()
    return bool(MEMORY_COMMAND_REGEX.search(cleaned))


async def update_user_memory_fields(
    target_uid: str,
    display_name: str | None = None,
    pinned_facts: list[str] | None = None,
    favorite_topics: list[str] | None = None,
    custom_notes: list[str] | None = None,
    recent_topics: list[str] | None = None,
    force_cloud_backup: bool = True,
) -> dict:
    """Updates specified fields on `user_profiles[target_uid]`, saves atomically off-thread, and force-syncs `#yukinon-memory`."""
    global _DIRTY_SINCE_LAST_BACKUP
    prof = ensure_user_profile_exists(target_uid)
    if display_name is not None and display_name.strip():
        clean_disp = re.sub(r"[^\w\u0E00-\u0E7F\s().-]", "", display_name).strip()[:36]
        if clean_disp:
            prof["display_name"] = clean_disp
    if pinned_facts is not None:
        prof["pinned_facts"] = _dedupe_clean_list(pinned_facts, max_items=MAX_PINNED_FACTS, max_item_len=150)
    if favorite_topics is not None:
        prof["favorite_topics"] = _dedupe_clean_list(favorite_topics, max_items=12, max_item_len=80, keep_latest=True)
    if custom_notes is not None:
        prof["custom_notes"] = _dedupe_clean_list(custom_notes, max_items=14, max_item_len=150, keep_latest=True)
    if recent_topics is not None:
        prof["recent_topics"] = _dedupe_clean_list(recent_topics, max_items=8, max_item_len=120, keep_latest=True)

    prof["last_seen"] = get_current_thai_datetime_str()
    user_profiles[target_uid] = prof
    _DIRTY_SINCE_LAST_BACKUP = True
    await save_user_profiles_local_async()
    if force_cloud_backup:
        await backup_user_profiles_to_discord(force=True)
    else:
        _schedule_bg_task(backup_user_profiles_to_discord(force=False))
    return prof


def format_user_memory_card(target_uid: str, header_title: str = "ข้อมูลความจำ (User Memory)") -> str:
    prof = ensure_user_profile_exists(target_uid)
    disp = prof.get("display_name") or f"User_{target_uid[-4:]}"
    cnt = int(prof.get("interaction_count") or 1)
    last_seen = prof.get("last_seen") or "-"

    pinned = prof.get("pinned_facts") or []
    favs = prof.get("favorite_topics") or []
    notes = prof.get("custom_notes") or []
    recents = prof.get("recent_topics") or []

    pinned_lines = (
        "\n".join(f"  `P{i}.` {p}" for i, p in enumerate(pinned, 1))
        if pinned
        else "  *(ยังไม่มีข้อมูลถาวรที่ปักหมุดไว้)*"
    )
    fav_str = ", ".join(f"`{x}`" for x in favs) if favs else "*(ยังไม่มีข้อมูล)*"
    notes_lines = (
        "\n".join(f"  `{i}.` {n}" for i, n in enumerate(notes, 1))
        if notes
        else "  *(ยังไม่มีบันทึกระยะสั้น)*"
    )
    recent_lines = (
        "\n".join(f"  `{i}.` {r}" for i, r in enumerate(recents, 1))
        if recents
        else "  *(ยังไม่มีประวัติหัวข้อล่าสุด)*"
    )

    return (
        f"🧠 **[{header_title}]**\n"
        f"- **ชื่อที่บันทึก (Display Name):** `{disp}` (คุยกันแล้ว `{cnt}` ครั้ง | อัปเดต: `{last_seen}`)\n"
        f"- **ข้อมูลถาวรที่ปักหมุด (Pinned Facts):**\n{pinned_lines}\n"
        f"- **หัวข้อที่ชอบ (Favorite Topics):** {fav_str}\n"
        f"- **บันทึกระยะสั้น (Rolling Notes):**\n{notes_lines}\n"
        f"- **เรื่องที่คุยล่าสุด (Recent Topics):**\n{recent_lines}\n"
        f"-# [MEM_RECORD: uid={target_uid}]"
    )


_MEMORY_USE_SLASH_TH = "ดูความจำได้ด้วยคำสั่ง /memory ในเซิร์ฟเวอร์นะคะ (เห็นเฉพาะคุณค่ะ)"


def memory_notice_without_card(reply_text: str) -> str:
    """Only the owner gets memory cards: keeps the outcome of a memory reply and drops the stored content."""
    first = (reply_text or "").split("\n", 1)[0]
    header = re.match(r"^🧠 \*\*\[(.+)\]\*\*$", first)
    if header:
        outcome = "" if header.group(1) == "ข้อมูลความจำ (User Memory)" else header.group(1)
    else:
        outcome = reply_text if reply_text == _PINNED_FULL_REPLY_TH else ""
    return f"{outcome}\n{_MEMORY_USE_SLASH_TH}".strip()


def _remove_matching(items: list[str], token: str) -> list[str] | None:
    """Substring delete. Returns None when a very short token would wipe several entries."""
    low = token.lower()
    hits = sum(low in x.lower() for x in items)
    if hits > 1 and len(low) < 3:
        return None
    return [x for x in items if low not in x.lower()]


_AMBIGUOUS_DELETE_NOTICE = "[Memory Notice: That search text is too short and matches several entries. Nothing deleted; use the number.]"
_AMBIGUOUS_DELETE_HEADER = "คำค้นสั้นเกินไปและตรงหลายรายการ ยังไม่ได้ลบ ระบุเป็นหมายเลขแทนค่ะ"
_NO_MATCH_DELETE_NOTICE = "[Memory Notice: No entry matches that search text. Nothing deleted.]"
_NO_MATCH_DELETE_HEADER = "ไม่พบรายการที่ตรงกัน ยังไม่ได้ลบค่ะ"


async def apply_tool_memory_action(speaker_user, action: str, value: str = "", force_cloud_backup: bool = True) -> tuple[str, str]:
    """Native function-calling handler for `manage_user_memory` with strict noise hygiene."""
    uid_str = str(getattr(speaker_user, "id", ""))
    if not uid_str:
        return "[Memory Error: Missing user ID]", ""

    owner_flag = is_owner_user(speaker_user)
    raw_disp = getattr(speaker_user, "display_name", "") or getattr(speaker_user, "name", "")
    prof = ensure_user_profile_exists(
        uid_str,
        display_name="Partner (Owner)" if owner_flag else raw_disp,
        username=getattr(speaker_user, "name", ""),
        is_owner=owner_flag,
    )
    act = (action or "view").strip().lower()
    val = re.sub(r"\s+", " ", (value or "")).strip()

    if act == "view":
        return format_user_memory_card(uid_str), uid_str

    # Also covers the passive fact extractor, which saves through add_note
    mention_re = _mentioned_name_regex(uid_str)
    if act in ("pin_fact", "add_note") and val and mention_re.search(val):
        field = "pinned_facts" if act == "pin_fact" else "custom_notes"
        return f"[Memory Notice: Skipped saving another member's name into {field}.]", ""

    if act == "pin_fact" and val:
        if not _is_valid_custom_note(val):
            return "[Memory Notice: Skipped saving non-personal code/log/table/URL noise into pinned_facts.]", ""
        pinned = list(prof.get("pinned_facts") or [])
        if val.lower() in {p.lower() for p in pinned}:
            return f"This fact is already pinned: '{val}'.", uid_str
        if len(pinned) >= MAX_PINNED_FACTS:
            return _PINNED_FULL_NOTICE.format(n=len(pinned)), ""
        pinned.append(val)
        await update_user_memory_fields(uid_str, pinned_facts=pinned)
        return f"Pinned permanent fact to user memory: '{val}'.\n" + format_user_memory_card(uid_str), uid_str

    if act == "add_note" and val:
        if not _is_valid_custom_note(val):
            return "[Memory Notice: Skipped saving non-personal code/log/table/URL noise into custom_notes.]", ""
        notes = list(prof.get("custom_notes") or [])
        notes.append(val)
        await update_user_memory_fields(uid_str, custom_notes=notes, force_cloud_backup=force_cloud_backup)
        if len(notes) > 10:
            _schedule_bg_task(consolidate_user_memory_async(uid_str))
        return f"Saved rolling note to user memory: '{val}'.", uid_str

    if act == "add_topic" and val:
        raw_items = [x.strip() for x in re.split(r"[,;،]+", val) if x.strip()]
        new_items = [
            x for x in raw_items
            if not _is_blocked_favorite_topic(x, user=speaker_user, profile=prof) and not mention_re.search(x)
        ]
        if not new_items:
            return "[Memory Notice: Skipped adding blocked/code/table noise into favorite_topics.]", ""
        favs = list(prof.get("favorite_topics") or []) + new_items
        await update_user_memory_fields(uid_str, favorite_topics=favs)
        return f"Added favorite topic(s): {', '.join(new_items)}.", uid_str

    if act == "delete_fact" and val:
        pinned = list(prof.get("pinned_facts") or [])
        cleaned_idx = re.sub(r"^[pP]", "", val)
        if val.lower() in ("all", "ทั้งหมด"):
            pinned = []
        elif cleaned_idx.isdigit() and 1 <= int(cleaned_idx) <= len(pinned):
            pinned.pop(int(cleaned_idx) - 1)
        else:
            kept = _remove_matching(pinned, val)
            if kept is None:
                return _AMBIGUOUS_DELETE_NOTICE, ""
            if len(kept) == len(pinned):
                return _NO_MATCH_DELETE_NOTICE, ""
            pinned = kept
        await update_user_memory_fields(uid_str, pinned_facts=pinned)
        return f"Updated pinned facts after deleting '{val}'.\n" + format_user_memory_card(uid_str), uid_str

    if act == "delete_note" and val:
        notes = list(prof.get("custom_notes") or [])
        if val.lower() in ("all", "ทั้งหมด"):
            notes = []
        elif val.isdigit() and 1 <= int(val) <= len(notes):
            notes.pop(int(val) - 1)
        else:
            kept = _remove_matching(notes, val)
            if kept is None:
                return _AMBIGUOUS_DELETE_NOTICE, ""
            if len(kept) == len(notes):
                return _NO_MATCH_DELETE_NOTICE, ""
            notes = kept
        await update_user_memory_fields(uid_str, custom_notes=notes)
        return f"Updated rolling notes after deleting '{val}'.\n" + format_user_memory_card(uid_str), uid_str

    return format_user_memory_card(uid_str), uid_str


async def process_memory_request(message, raw_text: str) -> tuple[str, str]:
    """
    Handles viewing, adding, pinning, editing, deleting, and resetting Persistent User Memory
    (`user_profiles.json` stored in `#yukinon-memory`), returning `(reply_text, target_uid)`.
    """
    speaker = message.author
    target_uid = str(speaker.id)
    target_member = speaker

    bot_id_str = str(state.bot.user.id) if (state.bot and state.bot.user) else ""
    if is_owner_user(speaker):
        for m_id in USER_MENTION_REGEX.findall(raw_text):
            if m_id != bot_id_str:
                target_uid = m_id
                if getattr(message, "guild", None) and m_id.isdigit():
                    found_m = message.guild.get_member(int(m_id))
                    if found_m:
                        target_member = found_m
                break

    owner_flag = is_owner_user(target_member) if target_member is not None else False
    raw_disp = getattr(target_member, "display_name", "") or getattr(target_member, "name", "")
    prof = ensure_user_profile_exists(
        target_uid,
        display_name="Partner (Owner)" if owner_flag else raw_disp,
        username=getattr(target_member, "name", ""),
        is_owner=owner_flag,
    )

    text = re.sub(r"<@!?\d+>", "", raw_text.strip()).strip()
    text = re.sub(r"^!(?:memory|memo|profile|ความจำ)\b\s*", "", text, flags=re.IGNORECASE).strip()

    if re.match(r"^(?:รีเซ็ต|ล้าง)\s*(?:ข้อมูล)?(?:ความจำ|โปรไฟล์)(?:ทั้งหมด|ของฉัน)?$", text, re.IGNORECASE) or text.lower() in ("reset", "clear", "reset all", "clear all"):
        await update_user_memory_fields(
            target_uid,
            pinned_facts=[],
            favorite_topics=[],
            custom_notes=[],
            recent_topics=[],
        )
        return (
            format_user_memory_card(target_uid, header_title="รีเซ็ตความจำถาวรเรียบร้อยแล้วค่ะ (คงข้อมูล OT ไว้ให้ครบ)"),
            target_uid,
        )

    if re.match(r"^(?:ลบ|ล้าง)\s*(?:เรื่องล่าสุด|หัวข้อล่าสุด)(?:ทั้งหมด)?$", text, re.IGNORECASE) or text.lower() in ("clear recent", "clear recent_topics"):
        await update_user_memory_fields(target_uid, recent_topics=[])
        return (
            format_user_memory_card(target_uid, header_title="ล้างรายการเรื่องที่คุยล่าสุดเรียบร้อยแล้วค่ะ"),
            target_uid,
        )

    # Explicit "จำไว้ว่า..." / "ปักหมุดความจำ..." writes to permanent `pinned_facts` so FIFO never evicts it!
    m_pin_fact = re.match(
        r"^(?:จำไว้ว่า|ช่วยจำว่า|ปักหมุดความจำว่า?|บันทึกความจำว่า|pin\s+fact|remember\s+that)\s*[:：-]?\s*(.+)$",
        text,
        re.IGNORECASE,
    )
    if m_pin_fact:
        new_fact = m_pin_fact.group(1).strip()
        pinned = list(prof.get("pinned_facts") or [])
        if len(pinned) >= MAX_PINNED_FACTS and new_fact.lower() not in {p.lower() for p in pinned}:
            return _PINNED_FULL_REPLY_TH, target_uid
        pinned.append(new_fact)
        await update_user_memory_fields(target_uid, pinned_facts=pinned)
        return (
            format_user_memory_card(target_uid, header_title="ปักหมุดข้อมูลสำคัญลงในความจำถาวรเรียบร้อยแล้วค่ะ"),
            target_uid,
        )

    m_add_note = re.match(
        r"^(?:เพิ่มบันทึก|เพิ่มโน้ต|add\s+note)\s*[:：-]?\s*(.+)$",
        text,
        re.IGNORECASE,
    )
    if m_add_note:
        new_note = m_add_note.group(1).strip()
        # The next turn's scrub would silently drop it, so refuse up front
        if not _is_valid_custom_note(new_note[:150]):
            return (
                format_user_memory_card(target_uid, header_title="ยังไม่ได้บันทึก: โน้ตสั้นเกินไปหรือเป็นลิงก์/โค้ดค่ะ"),
                target_uid,
            )
        notes = list(prof.get("custom_notes") or [])
        notes.append(new_note)
        await update_user_memory_fields(target_uid, custom_notes=notes)
        return (
            format_user_memory_card(target_uid, header_title="เพิ่มบันทึกระยะสั้นให้เรียบร้อยแล้วค่ะ"),
            target_uid,
        )

    m_add_fav = re.match(
        r"^(?:เพิ่มหัวข้อที่ชอบ|เพิ่มความสนใจ|add\s+topic)\s*[:：-]?\s*(.+)$",
        text,
        re.IGNORECASE,
    )
    if m_add_fav:
        raw_items = [x.strip() for x in re.split(r"[,;،]+", m_add_fav.group(1)) if x.strip()]
        favs = list(prof.get("favorite_topics") or []) + raw_items
        await update_user_memory_fields(target_uid, favorite_topics=favs)
        return (
            format_user_memory_card(target_uid, header_title="เพิ่มหัวข้อที่ชอบเรียบร้อยแล้วค่ะ"),
            target_uid,
        )

    m_edit_pinned = re.match(
        r"^(?:แก้|แก้ไข|อัปเดต)\s*(?:ข้อมูลถาวร|ปักหมุด)\s*[:：-]?\s*(.+)$",
        text,
        re.IGNORECASE,
    )
    if m_edit_pinned:
        val = m_edit_pinned.group(1).strip()
        new_pinned = [] if val in ("-", "ว่าง", "none", "clear") else [x.strip() for x in re.split(r"[;\n]+", val) if x.strip()]
        await update_user_memory_fields(target_uid, pinned_facts=new_pinned)
        return (
            format_user_memory_card(target_uid, header_title="อัปเดตข้อมูลถาวรที่ปักหมุดเรียบร้อยแล้วค่ะ"),
            target_uid,
        )

    m_edit_fav = re.match(
        r"^(?:แก้|แก้ไข|อัปเดต)\s*(?:หัวข้อที่ชอบ|ความสนใจ)\s*[:：-]?\s*(.+)$",
        text,
        re.IGNORECASE,
    )
    if m_edit_fav:
        val = m_edit_fav.group(1).strip()
        new_favs = [] if val in ("-", "ว่าง", "none", "clear") else [x.strip() for x in re.split(r"[,;،]+", val) if x.strip()]
        await update_user_memory_fields(target_uid, favorite_topics=new_favs)
        return (
            format_user_memory_card(target_uid, header_title="อัปเดตหัวข้อที่ชอบเรียบร้อยแล้วค่ะ"),
            target_uid,
        )

    m_edit_notes = re.match(
        r"^(?:แก้|แก้ไข|อัปเดต)\s*(?:บันทึกความจำ|บันทึก|โน้ต)\s*[:：-]?\s*(.+)$",
        text,
        re.IGNORECASE,
    )
    if m_edit_notes:
        val = m_edit_notes.group(1).strip()
        new_notes = [] if val in ("-", "ว่าง", "none", "clear") else [x.strip() for x in re.split(r"[;\n]+", val) if x.strip()]
        await update_user_memory_fields(target_uid, custom_notes=new_notes)
        return (
            format_user_memory_card(target_uid, header_title="อัปเดตบันทึกความจำเรียบร้อยแล้วค่ะ"),
            target_uid,
        )

    m_edit_recent = re.match(
        r"^(?:แก้|แก้ไข|อัปเดต)\s*(?:เรื่องล่าสุด|หัวข้อล่าสุด)\s*[:：-]?\s*(.+)$",
        text,
        re.IGNORECASE,
    )
    if m_edit_recent:
        val = m_edit_recent.group(1).strip()
        new_recents = [] if val in ("-", "ว่าง", "none", "clear") else [x.strip() for x in re.split(r"[;\n]+", val) if x.strip()]
        await update_user_memory_fields(target_uid, recent_topics=new_recents)
        return (
            format_user_memory_card(target_uid, header_title="อัปเดตเรื่องที่คุยล่าสุดเรียบร้อยแล้วค่ะ"),
            target_uid,
        )

    m_edit_name = re.match(
        r"^(?:แก้|แก้ไข|อัปเดต)\s*(?:ชื่อแสดงผล|ชื่อในความจำ)\s*[:：-]?\s*(.+)$",
        text,
        re.IGNORECASE,
    )
    if m_edit_name:
        await update_user_memory_fields(target_uid, display_name=m_edit_name.group(1).strip())
        return (
            format_user_memory_card(target_uid, header_title="อัปเดตชื่อที่แสดงในความจำเรียบร้อยแล้วค่ะ"),
            target_uid,
        )

    m_del_pinned = re.match(
        r"^(?:ลบ|ยกเลิก)\s*(?:ข้อมูลถาวร|ปักหมุด)\s*[:：-]?\s*(.+)$",
        text,
        re.IGNORECASE,
    )
    if m_del_pinned:
        target_tok = m_del_pinned.group(1).strip()
        pinned = list(prof.get("pinned_facts") or [])
        cleaned_idx = re.sub(r"^[pP]", "", target_tok)
        if target_tok.lower() in ("ทั้งหมด", "all"):
            pinned = []
        elif cleaned_idx.isdigit() and 1 <= int(cleaned_idx) <= len(pinned):
            pinned.pop(int(cleaned_idx) - 1)
        else:
            kept = _remove_matching(pinned, target_tok)
            if kept is None:
                return format_user_memory_card(target_uid, header_title=_AMBIGUOUS_DELETE_HEADER), target_uid
            if len(kept) == len(pinned):
                return format_user_memory_card(target_uid, header_title=_NO_MATCH_DELETE_HEADER), target_uid
            pinned = kept
        await update_user_memory_fields(target_uid, pinned_facts=pinned)
        return (
            format_user_memory_card(target_uid, header_title="ลบรายการข้อมูลถาวรเรียบร้อยแล้วค่ะ"),
            target_uid,
        )

    m_del_note = re.match(
        r"^(?:ลบ|ยกเลิก)\s*(?:บันทึกความจำ|บันทึก|โน้ต)\s*[:：-]?\s*(.+)$",
        text,
        re.IGNORECASE,
    )
    if m_del_note:
        target_tok = m_del_note.group(1).strip()
        notes = list(prof.get("custom_notes") or [])
        if target_tok.lower() in ("ทั้งหมด", "all"):
            notes = []
        elif target_tok.isdigit() and 1 <= int(target_tok) <= len(notes):
            notes.pop(int(target_tok) - 1)
        else:
            kept = _remove_matching(notes, target_tok)
            if kept is None:
                return format_user_memory_card(target_uid, header_title=_AMBIGUOUS_DELETE_HEADER), target_uid
            if len(kept) == len(notes):
                return format_user_memory_card(target_uid, header_title=_NO_MATCH_DELETE_HEADER), target_uid
            notes = kept
        await update_user_memory_fields(target_uid, custom_notes=notes)
        return (
            format_user_memory_card(target_uid, header_title="ลบรายการบันทึกความจำเรียบร้อยแล้วค่ะ"),
            target_uid,
        )

    m_del_fav = re.match(
        r"^(?:ลบ|ยกเลิก)\s*(?:หัวข้อที่ชอบ|ความสนใจ)\s*[:：-]?\s*(.+)$",
        text,
        re.IGNORECASE,
    )
    if m_del_fav:
        target_tok = m_del_fav.group(1).strip()
        favs = list(prof.get("favorite_topics") or [])
        if target_tok.lower() in ("ทั้งหมด", "all"):
            favs = []
        elif target_tok.isdigit() and 1 <= int(target_tok) <= len(favs):
            favs.pop(int(target_tok) - 1)
        else:
            kept = _remove_matching(favs, target_tok)
            if kept is None:
                return format_user_memory_card(target_uid, header_title=_AMBIGUOUS_DELETE_HEADER), target_uid
            if len(kept) == len(favs):
                return format_user_memory_card(target_uid, header_title=_NO_MATCH_DELETE_HEADER), target_uid
            favs = kept
        await update_user_memory_fields(target_uid, favorite_topics=favs)
        return (
            format_user_memory_card(target_uid, header_title="ลบหัวข้อที่ชอบเรียบร้อยแล้วค่ะ"),
            target_uid,
        )

    return format_user_memory_card(target_uid), target_uid


# ==============================================================================
# OVERTIME (OT) TRACKER & MONTHLY TABLE SUMMARIZER
# ==============================================================================
OT_AUTO_REPORT_REGEX = re.compile(
    r"^(?:(?:เปิด|ปิด|สลับ|ตั้งค่า|เช็ค|ดู)\s*(?:การ)?(?:แจ้งเตือน|ส่ง|สรุป|รายงาน)?\s*(?:เวลา\s*)?(?:ot|โอที)\s*(?:อัตโนมัติ|รายเดือน|ทาง\s*dm|dm)|"
    r"(?:เปิด|ปิด|สลับ)\s*(?:สรุป|รายงาน)\s*(?:ot|โอที)\s*(?:อัตโนมัติ|รายเดือน)?|"
    r"(?:ot|โอที)\s*(?:auto|อัตโนมัติ)(?:\s+(?:on|off|toggle|status|เปิด|ปิด))?|"
    r"auto(?:\s+(?:on|off|toggle|status|เปิด|ปิด))?)$",
    re.IGNORECASE,
)
OT_TRIGGER_REGEX = re.compile(
    r"^(?:จด|บันทึก|ลง|เพิ่ม|แก้|อัปเดต|สรุป|ดู|เช็ค|ตาราง|ยอด|ลบ|ยกเลิก|เปิด|ปิด|สลับ)\s*(?:สรุป\s*|รายงาน\s*|เวลา\s*)?(?:ot|โอที)(?:\b|(?=\s|$))",
    re.IGNORECASE,
)
OT_SUMMARY_REGEX = re.compile(
    r"^(?:สรุป|ดู|เช็ค|ตาราง|ยอด)\s*(?:เวลา\s*)?(?:ot|โอที)(?:\b|(?=\s|$))|"
    # "OT <month>" anywhere, unless the text is a log command whose detail mentions it
    r"^(?!(?:จด|บันทึก|ลง|เพิ่ม|แก้|อัปเดต)\s*(?:เวลา\s*)?(?:ot|โอที)(?!\s*เดือน)).*?(?:ot|โอที)\s*เดือน",
    re.IGNORECASE,
)
OT_DELETE_REGEX = re.compile(
    r"^(?:ลบ|ยกเลิก)\s*(?:เวลา\s*)?(?:ot|โอที)(?:\b|(?=\s|$))",
    re.IGNORECASE,
)
WEEKEND_TIME_REPLY_REGEX = re.compile(
    r"^(?:เริ่ม(?:\s*เวลา)?|ตั้งแต่(?:\s*เวลา)?)?\s*(\d{1,2})(?:[:.](\d{2}))?\s*(?:น\.?|โมง)?"
    r"(?:\s*(?:-|ถึง|to)\s*(\d{1,2})(?:[:.](\d{2}))?\s*(?:น\.?|โมง)?)?\s*(.*)$",
    re.IGNORECASE,
)

pending_weekend_ot: dict[tuple[int, int], dict] = {}

_OT_NEEDS_RANGE_REPLY = "เป็นวันอื่น ขอเป็นช่วงเวลาหรือจำนวนชั่วโมงค่ะ เช่น `18.00 - 20.00`"
_OT_BAD_DURATION_REPLY = "เวลานี้คิดชั่วโมงไม่ได้ค่ะ เวลาเริ่มกับเลิกต้องต่างกัน และรวมไม่เกิน 24 ชั่วโมง"

_OT_INVALID_TIME_REPLY = (
    "เวลาที่พิมพ์มาไม่ถูกต้องนะคะ ใส่เป็น `HH.MM` หรือ `HH:MM` (00.00 - 23.59) เช่น `09.00` หรือ `18.00 - 20.00` ค่ะ"
)


def _is_valid_ot_hhmm(hour: int, minute: int, allow_24: bool = False) -> bool:
    if not (0 <= minute <= 59):
        return False
    if 0 <= hour <= 23:
        return True
    return bool(allow_24 and hour == 24 and minute == 0)


THAI_MONTH_NAME_TO_NUM = {name: idx for idx, name in enumerate(THAI_MONTHS) if idx > 0}
THAI_SHORT_MONTHS = {
    "ม.ค.": 1, "ม.ค": 1, "มค": 1,
    "ก.พ.": 2, "ก.พ": 2, "กพ": 2,
    "มี.ค.": 3, "มี.ค": 3, "มีค": 3,
    "เม.ย.": 4, "เม.ย": 4, "เมย": 4,
    "พ.ค.": 5, "พ.ค": 5, "พค": 5,
    "มิ.ย.": 6, "มิ.ย": 6, "มิย": 6,
    "ก.ค.": 7, "ก.ค": 7, "กค": 7,
    "ส.ค.": 8, "ส.ค": 8, "สค": 8,
    "ก.ย.": 9, "ก.ย": 9, "กย": 9,
    "ต.ค.": 10, "ต.ค": 10, "ตค": 10,
    "พ.ย.": 11, "พ.ย": 11, "พย": 11,
    "ธ.ค.": 12, "ธ.ค": 12, "ธค": 12,
}
ALL_THAI_MONTH_TOKENS = {**THAI_MONTH_NAME_TO_NUM, **THAI_SHORT_MONTHS}
_MONTH_PATTERN_STR = "|".join(
    re.escape(k) for k in sorted(ALL_THAI_MONTH_TOKENS.keys(), key=len, reverse=True)
)
THAI_SHORT_WEEKDAYS = ("จ.", "อ.", "พ.", "พฤ.", "ศ.", "ส.", "อา.")

# Colloquial Thai spoken-time parser helpers (converts '6 โมงถึงทุ่มนึง' -> '18.00 ถึง 19.00')
_THAI_SPOKEN_NUM_MAP = {
    "หนึ่ง": 1, "นึง": 1, "เอ็ด": 1, "สอง": 2, "สาม": 3, "สี่": 4, "ห้า": 5,
    "หก": 6, "เจ็ด": 7, "แปด": 8, "เก้า": 9, "สิบ": 10, "สิบเอ็ด": 11,
}
_THAI_NUM_TOKEN_PAT = r"(?:สิบเอ็ด|สิบ|หนึ่ง|นึง|สอง|สาม|สี่|ห้า|หก|เจ็ด|แปด|เก้า|1[0-1]|[1-9])"
_THAI_MIN_SUFFIX_PAT = r"(?:\s*(ครึ่ง)|\s*(\d{1,2})\s*นาที|\s*ตรง)?"


def _parse_thai_small_num(tok: str | None) -> int:
    if not tok:
        return 1
    t = tok.strip()
    if t.isdigit():
        return int(t)
    return _THAI_SPOKEN_NUM_MAP.get(t, 1)


def _parse_thai_minutes_suffix(half_grp: str | None, min_grp: str | None) -> int:
    if half_grp:
        return 30
    if min_grp and min_grp.isdigit():
        return min(59, max(0, int(min_grp)))
    return 0


def _normalize_colloquial_thai_times_in_ot_text(text: str) -> str:
    """
    Converts spoken Thai time expressions into 24-hour `HH.MM` format so OT parsing works
    identically for voice commands and casual Thai text:
    - '6 โมงถึงทุ่มนึง' -> '18.00 ถึง 19.00'
    - 'หกโมงเย็นถึงสองทุ่มครึ่ง' -> '18.00 ถึง 20.30'
    - 'บ่ายโมงถึงสี่โมงเย็น' -> '13.00 ถึง 16.00'
    - '9 โมงเช้าถึงเที่ยงครึ่ง' -> '09.00 ถึง 12.30'
    """
    if not text:
        return text
    s = text

    # 1. เที่ยงคืน -> 00.MM
    s = re.sub(
        rf"เที่ยงคืน{_THAI_MIN_SUFFIX_PAT}",
        lambda m: f" 00.{_parse_thai_minutes_suffix(m.group(1), m.group(2)):02d} ",
        s,
    )
    # 2. เที่ยง / เที่ยงวัน -> 12.MM
    s = re.sub(
        rf"เที่ยง(?:วัน)?{_THAI_MIN_SUFFIX_PAT}",
        lambda m: f" 12.{_parse_thai_minutes_suffix(m.group(1), m.group(2)):02d} ",
        s,
    )
    # 3. ตี 1..5 -> 01..05.MM
    s = re.sub(
        rf"ตี\s*(หนึ่ง|สอง|สาม|สี่|ห้า|[1-5]){_THAI_MIN_SUFFIX_PAT}",
        lambda m: f" {_parse_thai_small_num(m.group(1)):02d}.{_parse_thai_minutes_suffix(m.group(2), m.group(3)):02d} ",
        s,
    )
    # 4. บ่ายโมง (13:00) & บ่าย 1..5 โมง (13..17)
    s = re.sub(
        rf"บ่าย\s*โมง{_THAI_MIN_SUFFIX_PAT}",
        lambda m: f" 13.{_parse_thai_minutes_suffix(m.group(1), m.group(2)):02d} ",
        s,
    )
    s = re.sub(
        rf"บ่าย\s*(หนึ่ง|สอง|สาม|สี่|ห้า|[1-5])\s*(?:โมง)?{_THAI_MIN_SUFFIX_PAT}",
        lambda m: f" {12 + _parse_thai_small_num(m.group(1)):02d}.{_parse_thai_minutes_suffix(m.group(2), m.group(3)):02d} ",
        s,
    )
    # 5. X ทุ่ม (1..5 ทุ่ม -> 19..23)
    s = re.sub(
        rf"(หนึ่ง|สอง|สาม|สี่|ห้า|[1-5])\s*ทุ่ม{_THAI_MIN_SUFFIX_PAT}",
        lambda m: f" {18 + _parse_thai_small_num(m.group(1)):02d}.{_parse_thai_minutes_suffix(m.group(2), m.group(3)):02d} ",
        s,
    )
    # 6. ทุ่มนึง / ทุ่มหนึ่ง / ทุ่มครึ่ง / ทุ่ม XX นาที -> 19.MM
    s = re.sub(
        rf"ทุ่ม(?:\s*(?:นึง|หนึ่ง))?{_THAI_MIN_SUFFIX_PAT}",
        lambda m: f" 19.{_parse_thai_minutes_suffix(m.group(1), m.group(2)):02d} ",
        s,
    )
    # 7. X โมงเย็น (4..6 โมงเย็น -> 16..18)
    s = re.sub(
        rf"(สี่|ห้า|หก|[4-6])\s*โมง\s*เย็น{_THAI_MIN_SUFFIX_PAT}",
        lambda m: f" {12 + _parse_thai_small_num(m.group(1)):02d}.{_parse_thai_minutes_suffix(m.group(2), m.group(3)):02d} ",
        s,
    )
    # 8. X โมงเช้า (6..11 โมงเช้า -> 06..11)
    s = re.sub(
        rf"({_THAI_NUM_TOKEN_PAT})\s*โมง\s*เช้า{_THAI_MIN_SUFFIX_PAT}",
        lambda m: f" {_parse_thai_small_num(m.group(1)):02d}.{_parse_thai_minutes_suffix(m.group(2), m.group(3)):02d} ",
        s,
    )

    # 9. Bare 'X โมง' in OT context (1..6 โมง -> 13..18 evening/afternoon; 7..11 โมง -> 07..11 morning)
    def _bare_mong_repl(m):
        h_raw = _parse_thai_small_num(m.group(1))
        mm = _parse_thai_minutes_suffix(m.group(2), m.group(3))
        hh = (12 + h_raw) if 1 <= h_raw <= 6 else h_raw
        return f" {hh:02d}.{mm:02d} "

    s = re.sub(
        rf"({_THAI_NUM_TOKEN_PAT})\s*โมง{_THAI_MIN_SUFFIX_PAT}",
        _bare_mong_repl,
        s,
    )

    return re.sub(r"\s+", " ", s).strip()


def _normalize_ot_year_ce(yy_str: str | None, default_year_ce: int) -> int:
    if not yy_str:
        return default_year_ce
    y = int(yy_str)
    if y > 2400:
        return y - 543
    if y < 100:
        return (y + 2500 - 543) if y >= 60 else (2000 + y)
    return y


def _format_date_thai_ddmmyyyy(dt: datetime) -> str:
    return f"{dt.day:02d}/{dt.month:02d}/{dt.year + 543:04d}"


def _parse_stored_ot_date(date_str: str) -> tuple[int, int, int] | None:
    if not date_str:
        return None
    s = str(date_str).strip()
    m_dmy = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{4})$", s)
    if m_dmy:
        dd, mm, yyyy = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
        year_ce = (yyyy - 543) if yyyy > 2400 else yyyy
        return (year_ce, mm, dd)
    m_iso = re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})$", s)
    if m_iso:
        yyyy, mm, dd = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        year_ce = (yyyy - 543) if yyyy > 2400 else yyyy
        return (year_ce, mm, dd)
    return None


def _normalize_stored_date_to_thai_ddmmyyyy(date_str: str) -> str:
    parsed = _parse_stored_ot_date(date_str)
    if not parsed:
        return str(date_str)
    y_ce, mm, dd = parsed
    return f"{dd:02d}/{mm:02d}/{y_ce + 543:04d}"


def _format_time_dot(dt_or_str) -> str:
    if isinstance(dt_or_str, datetime):
        return dt_or_str.strftime("%H.%M")
    return str(dt_or_str).strip().replace(":", ".")


def _roll_back_yearless_date(dt: datetime, year_text: str | None, default_dt: datetime) -> datetime:
    """'28/12' typed in January means last December, not eleven months ahead."""
    if not year_text and dt - default_dt > timedelta(days=31):
        try:
            return dt.replace(year=dt.year - 1)
        except ValueError:
            pass
    return dt


def _extract_custom_date_from_text(text: str, default_dt: datetime) -> tuple[datetime | None, str]:
    s = text.strip()

    m_yest = re.match(r"^(?:ของ)?(?:เมื่อวาน(?:นี้)?|วานนี้)(?:\b|(?=\s|$))\s*(.*)", s)
    if m_yest:
        return default_dt - timedelta(days=1), m_yest.group(1).strip()

    m_iso = re.match(r"^(?:วันที่\s*)?(\d{4})-(\d{1,2})-(\d{1,2})\b\s*(.*)", s)
    if m_iso:
        yy = _normalize_ot_year_ce(m_iso.group(1), default_dt.year)
        mm, dd, rem = int(m_iso.group(2)), int(m_iso.group(3)), m_iso.group(4)
        try:
            return default_dt.replace(year=yy, month=mm, day=dd), rem.strip()
        except ValueError:
            pass

    m_wan_duan = re.match(
        rf"^(?:ของ)?วันที่\s*(\d{{1,2}})\s*เดือน(?:ที่)?\s*(\d{{1,2}}|{_MONTH_PATTERN_STR})"
        r"(?:\s*(?:ปี|พ\.ศ\.?|ค\.ศ\.?)?\s*(\d{2,4})(?!\s*[:.]\d{2}))?\s*(.*)",
        s,
    )
    if m_wan_duan:
        dd = int(m_wan_duan.group(1))
        m_tok = m_wan_duan.group(2).strip()
        mm = int(m_tok) if m_tok.isdigit() else ALL_THAI_MONTH_TOKENS.get(m_tok, default_dt.month)
        yy = _normalize_ot_year_ce(m_wan_duan.group(3), default_dt.year)
        rem = m_wan_duan.group(4).strip()
        try:
            found = default_dt.replace(year=yy, month=mm, day=dd)
            return _roll_back_yearless_date(found, m_wan_duan.group(3), default_dt), rem
        except ValueError:
            pass

    m_th_month = re.match(
        rf"^(?:(?:ของ)?วันที่\s*)?(\d{{1,2}})\s*({_MONTH_PATTERN_STR})"
        r"(?:\s*(\d{4}|\d{2})(?!\s*[:.]\d{2}))?\s*(.*)",
        s,
    )
    if m_th_month:
        dd = int(m_th_month.group(1))
        m_tok = m_th_month.group(2).strip()
        mm = ALL_THAI_MONTH_TOKENS.get(m_tok, default_dt.month)
        yy = _normalize_ot_year_ce(m_th_month.group(3), default_dt.year)
        rem = m_th_month.group(4).strip()
        try:
            found = default_dt.replace(year=yy, month=mm, day=dd)
            return _roll_back_yearless_date(found, m_th_month.group(3), default_dt), rem
        except ValueError:
            pass

    m_slash = re.match(
        r"^(?:(?:ของ)?วันที่\s*)?(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b\s*(.*)",
        s,
    )
    if m_slash:
        dd, mm = int(m_slash.group(1)), int(m_slash.group(2))
        yy = _normalize_ot_year_ce(m_slash.group(3), default_dt.year)
        rem = m_slash.group(4).strip()
        try:
            found = default_dt.replace(year=yy, month=mm, day=dd)
            return _roll_back_yearless_date(found, m_slash.group(3), default_dt), rem
        except ValueError:
            pass

    m_day_only = re.match(r"^(?:ของ)?วันที่\s*(\d{1,2})(?!\s*[:.])\b\s*(.*)", s)
    if m_day_only:
        dd = int(m_day_only.group(1))
        rem = m_day_only.group(2).strip()
        try:
            return default_dt.replace(day=dd), rem
        except ValueError:
            pass

    return None, s


_MAX_OT_DELETED_DATES = 120


def mark_ot_date_deleted(prof: dict, date_str: str) -> None:
    """
    Records a deleted OT date (tombstone) so `recover_ot_logs_from_work_channels` never re-imports it
    from an old `[OT_RECORD]` message in `#work` channel history on the next restart.
    """
    norm = _normalize_stored_date_to_thai_ddmmyyyy(date_str)
    kept = [d for d in (prof.get("ot_deleted_dates") or []) if d != norm]
    kept.append(norm)
    prof["ot_deleted_dates"] = kept[-_MAX_OT_DELETED_DATES:]


def _clear_ot_date_tombstone(prof: dict, date_str: str) -> None:
    norm = _normalize_stored_date_to_thai_ddmmyyyy(date_str)
    if norm in (prof.get("ot_deleted_dates") or []):
        prof["ot_deleted_dates"] = [d for d in prof["ot_deleted_dates"] if d != norm]


def _has_active_pending_weekend_ot(channel_id: int | None, user_id: int | None) -> bool:
    if not channel_id or not user_id:
        return False
    key = (int(channel_id), int(user_id))
    pending = pending_weekend_ot.get(key)
    if not pending:
        return False
    if time.time() - pending.get("timestamp", 0) > 600:
        pending_weekend_ot.pop(key, None)
        return False
    return True


def is_ot_command_text(text: str, channel_id: int = None, user_id: int = None) -> bool:
    if not text:
        return False
    cleaned = re.sub(r"^<@!?\d+>\s*", "", text.strip()).strip()
    if OT_TRIGGER_REGEX.search(cleaned) or OT_AUTO_REPORT_REGEX.search(cleaned):
        return True
    if _has_active_pending_weekend_ot(channel_id, user_id):
        norm_c = _normalize_colloquial_thai_times_in_ot_text(cleaned)
        if _match_pending_ot_time(norm_c) or cleaned.lower() in ("ยกเลิก", "cancel"):
            return True
    return False


def _format_hours_human(hours_val: float) -> str:
    total_mins = int(round(hours_val * 60))
    h, m = divmod(total_mins, 60)
    if m == 0:
        return f"{h} ชม."
    if h == 0:
        return f"{m} นาที"
    return f"{h} ชม. {m} นาที ({hours_val:.2f} ชม.)"


async def recover_ot_logs_from_work_channels(bot: discord.Client):
    recovered_count = 0
    # Only the footer of the bot's own OT confirmation counts: user text echoed elsewhere in a reply
    # (reminders, chat answers, OT detail) must never write an OT log.
    header = re.compile(r"\*\*\[(?:บันทึกเวลาทำ OT|อัปเดตบันทึกเวลาทำ OT)")
    pattern = re.compile(
        r"(?:\A|\n)-# \[OT_RECORD:\s*uid=(\d+)\s*\|\s*date=([0-9/\-]+)\s*\|\s*"
        r"slot=([0-9:.]+-[0-9:.]+)\s*\|\s*hours=([0-9.]+)\s*\|\s*detail=([^\n]+)\]\s*\Z"
    )
    for guild in bot.guilds:
        for ch in guild.text_channels:
            if not is_ot_work_channel_name(ch.name):
                continue
            try:
                async for msg in ch.history(limit=120):
                    if not bot.user or msg.author.id != bot.user.id or not msg.content:
                        continue
                    if not header.search(msg.content):
                        continue
                    for m in pattern.finditer(msg.content):
                        uid_s, raw_d, slot_s, hrs_s, det_s = m.groups()
                        norm_date = _normalize_stored_date_to_thai_ddmmyyyy(raw_d)
                        parsed_key = _parse_stored_ot_date(norm_date)
                        if not parsed_key:
                            continue
                        start_s, end_s = (slot_s.split("-") + ["18.00", "21.00"])[:2]
                        start_s = _format_time_dot(start_s)
                        end_s = _format_time_dot(end_s)
                        prof = ensure_user_profile_exists(uid_s)
                        if norm_date in (prof.get("ot_deleted_dates") or []):
                            continue
                        prof.setdefault("ot_channel_id", ch.id)
                        ot_list = prof.setdefault("ot_logs", [])
                        if not any(_parse_stored_ot_date(x.get("date", "")) == parsed_key for x in ot_list):
                            ot_list.append({
                                "date": norm_date,
                                "noted_start": start_s,
                                "noted_end": end_s,
                                "hours": float(hrs_s),
                                "detail": det_s.strip(),
                            })
                            recovered_count += 1
            except Exception:
                continue

    if recovered_count > 0:
        for prof in user_profiles.values():
            if isinstance(prof, dict) and "ot_logs" in prof:
                prof["ot_logs"].sort(key=lambda x: _parse_stored_ot_date(x.get("date", "")) or (0, 0, 0))
        await save_user_profiles_local_async()
        print(f"[OT Tracker] Recovered {recovered_count} OT record(s) from #work channel history.", flush=True)


def _sanitize_ot_detail(detail: str) -> str:
    """Brackets and newlines would break (or forge) the `[OT_RECORD: ...]` footer."""
    return re.sub(r"\s+", " ", re.sub(r"[\[\]]", " ", str(detail or ""))).strip()


def _match_pending_ot_time(text: str) -> re.Match | None:
    """A reply to the pending OT question must look like a time, not just start with a number."""
    m = WEEKEND_TIME_REPLY_REGEX.match(text)
    if not m:
        return None
    if (
        m.group(2)
        or m.group(3)
        or not (m.group(5) or "").strip()
        or re.match(r"^(?:เริ่ม|ตั้งแต่)|^\s*\d{1,2}\s*(?:น\.|โมง)", text)
    ):
        return m
    return None


async def _save_and_format_ot_entry(
    prof: dict,
    ot_logs: list[dict],
    uid_str: str,
    work_dt: datetime,
    noted_start_str: str,
    noted_end_str: str,
    ot_hours: float,
    clean_detail: str,
    has_new_detail: bool,
    time_note: str,
    channel_id: int | None = None,
) -> str:
    global _DIRTY_SINCE_LAST_BACKUP
    target_date_th = _format_date_thai_ddmmyyyy(work_dt)
    target_key = (work_dt.year, work_dt.month, work_dt.day)

    noted_start_str = _format_time_dot(noted_start_str)
    noted_end_str = _format_time_dot(noted_end_str)
    clean_detail = _sanitize_ot_detail(clean_detail)

    updated_existing = False
    for entry in ot_logs:
        if _parse_stored_ot_date(entry.get("date", "")) == target_key:
            entry["date"] = target_date_th
            entry["noted_start"] = noted_start_str
            entry["noted_end"] = noted_end_str
            entry["hours"] = ot_hours
            if has_new_detail:
                entry["detail"] = clean_detail
            else:
                clean_detail = _sanitize_ot_detail(entry.get("detail") or clean_detail)
            updated_existing = True
            break

    if not updated_existing:
        ot_logs.append({
            "date": target_date_th,
            "noted_start": noted_start_str,
            "noted_end": noted_end_str,
            "hours": ot_hours,
            "detail": clean_detail,
        })

    for entry in ot_logs:
        entry["date"] = _normalize_stored_date_to_thai_ddmmyyyy(entry.get("date", ""))
        entry["noted_start"] = _format_time_dot(entry.get("noted_start", "18.00"))
        entry["noted_end"] = _format_time_dot(entry.get("noted_end", "-"))

    ot_logs.sort(key=lambda x: _parse_stored_ot_date(x.get("date", "")) or (0, 0, 0))
    prof["ot_logs"] = ot_logs
    _clear_ot_date_tombstone(prof, target_date_th)
    # Default monthly DM auto-report to ON as soon as a user logs OT data (respects explicit user opt-out)
    prof.setdefault("ot_auto_report", True)
    if channel_id:
        prof["ot_channel_id"] = int(channel_id)
    _DIRTY_SINCE_LAST_BACKUP = True
    await save_user_profiles_local_async()
    await backup_user_profiles_to_discord(force=True)

    month_total = 0.0
    month_days = 0
    for e in ot_logs:
        pk = _parse_stored_ot_date(e.get("date", ""))
        if pk and pk[0] == work_dt.year and pk[1] == work_dt.month:
            month_total += float(e.get("hours") or 0.0)
            month_days += 1

    action_word = "อัปเดตบันทึกเวลาทำ OT" if updated_existing else "บันทึกเวลาทำ OT เรียบร้อยแล้วค่ะ"
    hrs_display = _format_hours_human(ot_hours)
    month_total_display = _format_hours_human(month_total)
    weekday_th = THAI_WEEKDAYS[work_dt.weekday()]

    return (
        f"⏱️ **[{action_word}]**\n"
        f"- **วันที่:** `{target_date_th}` ({weekday_th})\n"
        f"- **เวลาที่บันทึก (OT):** **`{noted_start_str} - {noted_end_str} น.`** {time_note}\n"
        f"- **จำนวนชั่วโมง:** **`{hrs_display}`**\n"
        f"- **รายละเอียดงาน:** `{clean_detail}`\n"
        f"- **สะสมเดือน{THAI_MONTHS[work_dt.month]} {work_dt.year + 543}:** `{month_days} วัน` | รวม **`{month_total_display}`**\n"
        f"-# [OT_RECORD: uid={uid_str} | date={target_date_th} | slot={noted_start_str}-{noted_end_str} | hours={ot_hours:.2f} | detail={clean_detail}]"
    )


def build_monthly_ot_summary_markdown(ot_logs: list[dict], target_year: int, target_month: int, auto_report_enabled: bool | None = None) -> str:
    month_entries = []
    for e in ot_logs:
        pk = _parse_stored_ot_date(e.get("date", ""))
        if pk and pk[0] == target_year and pk[1] == target_month:
            month_entries.append(e)

    month_entries.sort(key=lambda x: _parse_stored_ot_date(x.get("date", "")) or (0, 0, 0))
    month_th = THAI_MONTHS[target_month]
    year_be = target_year + 543

    if not month_entries:
        return (
            f"📊 **สรุปเวลาทำ OT ประจำเดือน{month_th} พ.ศ. {year_be}**\n"
            f"ยังไม่มีรายการบันทึก OT ในเดือน{month_th}เลยค่ะ หากวันไหนอยู่ทำงานล่วงเวลา พิมพ์ `จด OT <รายละเอียดงาน>` ทิ้งไว้ได้เลยนะคะ"
        )

    table_lines = [
        f"📊 **ตารางสรุปเวลาทำ OT ประจำเดือน{month_th} พ.ศ. {year_be} ({target_month:02d}/{year_be})**",
        "",
        "| ลำดับ | วันที่ | รายละเอียดงาน | เวลาที่บันทึก (OT) | จำนวนชั่วโมง |",
        "| :---: | :---: | :--- | :---: | :---: |",
    ]
    total_hours = 0.0
    for idx, entry in enumerate(month_entries, 1):
        d_th = _normalize_stored_date_to_thai_ddmmyyyy(entry.get("date", ""))
        n_start = _format_time_dot(entry.get("noted_start", "18.00"))
        n_end = _format_time_dot(entry.get("noted_end", "-"))
        hrs = float(entry.get("hours") or 0.0)
        total_hours += hrs
        hrs_label = f"{int(hrs)} ชม." if hrs.is_integer() else f"{hrs:.2f} ชม."
        det = (entry.get("detail") or "-").replace("|", "\\|")
        table_lines.append(
            f"| {idx} | {d_th} | {det} | {n_start} - {n_end} | {hrs_label} |"
        )

    days_count = len(month_entries)
    avg_hours = total_hours / days_count if days_count else 0.0
    total_human = _format_hours_human(total_hours)

    table_lines.extend([
        "",
        "**📌 สรุปยอดรวมประจำเดือน:**",
        f"- **จำนวนวันที่ทำ OT:** `{days_count} วัน`",
        f"- **รวมชั่วโมง OT ทั้งสิ้น:** **`{total_human}`** (เฉลี่ยวันละ `{avg_hours:.1f} ชม.`)",
        (
            f"-# ส่งสรุป OT อัตโนมัติทาง DM วันที่ 1 ของเดือน: {'เปิดอยู่ (พิมพ์ `!ot auto off` เพื่อปิด)' if auto_report_enabled else 'ปิดอยู่ (พิมพ์ `!ot auto on` เพื่อเปิด)'}"
            if auto_report_enabled is not None
            else "-# อย่าหักโหมจนเสียงานวันพรุ่งนี้ก็แล้วกันนะคะ"
        ),
    ])
    return "\n".join(table_lines)


async def process_ot_request(message: discord.Message, raw_text: str) -> str:
    global _DIRTY_SINCE_LAST_BACKUP
    user = message.author
    uid_str = str(user.id)
    chan_id = int(getattr(getattr(message, "channel", None), "id", 0) or 0)
    pending_key = (chan_id, int(user.id))

    now_th = datetime.now(ZoneInfo("Asia/Bangkok"))
    default_work_dt = (now_th - timedelta(days=1)) if now_th.hour < 5 else now_th

    text = re.sub(r"^<@!?\d+>\s*", "", raw_text.strip()).strip()
    text = re.sub(r"^!ot\b\s*", "", text, flags=re.IGNORECASE).strip()

    if uid_str not in user_profiles:
        record_user_interaction(user, text, channel_id=chan_id or None)
    prof = user_profiles[uid_str]
    ot_logs: list[dict] = list(prof.get("ot_logs") or [])

    if _has_active_pending_weekend_ot(chan_id, user.id) and not OT_TRIGGER_REGEX.search(text):
        if text.lower() in ("ยกเลิก", "cancel"):
            pending_weekend_ot.pop(pending_key, None)
            return "ยกเลิกการรอเวลาเริ่มทำ OT ให้แล้วค่ะ"

        norm_reply = _normalize_colloquial_thai_times_in_ot_text(text)
        tm_match = _match_pending_ot_time(norm_reply)
        if tm_match:
            asked_dt = pending_weekend_ot[pending_key]["work_dt"]
            if tm_match.group(3) is None and asked_dt.date() not in (now_th.date(), default_work_dt.date()):
                return _OT_NEEDS_RANGE_REPLY
            pending_data = pending_weekend_ot.pop(pending_key)
            saved_work_dt: datetime = pending_data["work_dt"]
            saved_end_dt: datetime = pending_data["end_dt"]
            saved_detail: str = pending_data["detail"]
            is_backdated_pending: bool = pending_data.get("is_backdated", False)

            sh = int(tm_match.group(1))
            sm = int(tm_match.group(2) or 0)
            eh_str, em_str = tm_match.group(3), tm_match.group(4)
            extra_detail = (tm_match.group(5) or "").strip(" -:")

            if not _is_valid_ot_hhmm(sh, sm, allow_24=False):
                pending_weekend_ot[pending_key] = pending_data
                return _OT_INVALID_TIME_REPLY

            start_dt = saved_work_dt.replace(hour=sh, minute=sm, second=0, microsecond=0)
            if eh_str is not None:
                eh = int(eh_str)
                em = int(em_str or 0)
                if not _is_valid_ot_hhmm(eh, em, allow_24=True):
                    pending_weekend_ot[pending_key] = pending_data
                    return _OT_INVALID_TIME_REPLY
                end_dt = saved_work_dt.replace(hour=eh % 24, minute=em, second=0, microsecond=0)
                if end_dt <= start_dt:
                    end_dt += timedelta(days=1)
            else:
                end_dt = saved_work_dt.replace(
                    hour=saved_end_dt.hour, minute=saved_end_dt.minute, second=0, microsecond=0
                )
                if saved_end_dt.hour < 5:
                    end_dt += timedelta(days=1)

            diff_mins = int(round((end_dt - start_dt).total_seconds() / 60.0))
            if eh_str is not None and (sh, sm) == (int(eh_str) % 24, int(em_str or 0)):
                pending_weekend_ot[pending_key] = pending_data
                return _OT_BAD_DURATION_REPLY
            if diff_mins <= 0:
                pending_weekend_ot[pending_key] = pending_data
                return (
                    f"เนื่องจากเวลาปัจจุบันคือ `{_format_time_dot(saved_end_dt)} น.` ซึ่งไม่ได้อยู่หลังเวลาเริ่ม `{sh:02d}.{sm:02d} น.` "
                    f"ใส่เป็น**ช่วงเวลาเริ่ม-เลิก**แทนนะคะ เช่น `{sh:02d}.{sm:02d} - 21.00` ค่ะ"
                )

            ot_hours = round(diff_mins / 60.0, 2)
            default_label = "ทำ OT ย้อนหลัง" if is_backdated_pending else "ทำ OT วันหยุด"
            final_detail = extra_detail or saved_detail or f"{default_label} (ไม่ได้ระบุรายละเอียด)"
            note_label = "*(บันทึกย้อนหลัง)*" if is_backdated_pending else "*(เวลาทำ OT วันหยุดตามจริง)*"
            return await _save_and_format_ot_entry(
                prof,
                ot_logs,
                uid_str,
                saved_work_dt,
                f"{sh:02d}.{sm:02d}",
                _format_time_dot(end_dt),
                ot_hours,
                final_detail,
                has_new_detail=bool(extra_detail or saved_detail),
                time_note=note_label,
                channel_id=chan_id or None,
            )

    if OT_AUTO_REPORT_REGEX.search(text):
        low_t = text.lower()
        cur_enabled = is_user_ot_auto_report_enabled(prof)
        if any(tok in low_t for tok in ("ปิด", "off", "disable")):
            await set_user_ot_auto_report(uid_str, False)
            return "🔕 ปิดการส่งสรุป OT อัตโนมัติทาง DM ประจำวันที่ 1 ของเดือนให้แล้วค่ะ (ยังพิมพ์ `!ot` หรือ `สรุป OT` ดูเองได้ตลอดนะคะ)"
        if any(tok in low_t for tok in ("เปิด", "on", "enable")):
            await set_user_ot_auto_report(uid_str, True)
            return "🔔 เปิดการส่งสรุป OT อัตโนมัติทาง DM ประจำวันที่ 1 ของเดือนให้เรียบร้อยแล้วค่ะ (จะส่งเฉพาะเดือนที่มีรายการ OT เท่านั้นนะคะ)"
        if any(tok in low_t for tok in ("สลับ", "toggle")):
            new_state = await set_user_ot_auto_report(uid_str, not cur_enabled)
            if new_state:
                return "🔔 สลับเป็น **เปิดใช้งาน** ส่งสรุป OT อัตโนมัติทาง DM วันที่ 1 ของเดือนแล้วค่ะ (จะส่งเฉพาะเดือนที่มีรายการ OT เท่านั้น)"
            return "🔕 สลับเป็น **ปิดใช้งาน** ส่งสรุป OT อัตโนมัติทาง DM แล้วค่ะ"
        status_th = "**เปิดอยู่** (ส่งทาง DM อัตโนมัติวันที่ 1 เฉพาะเดือนที่มีข้อมูล OT)" if cur_enabled else "**ปิดอยู่**"
        return (
            f"⚙️ สถานะการส่งสรุป OT อัตโนมัติทาง DM ตอนนี้: {status_th}\n"
            "-# พิมพ์ `!ot auto on` เพื่อเปิด หรือ `!ot auto off` เพื่อปิดได้ตลอดเวลาค่ะ"
        )

    if OT_DELETE_REGEX.search(text) or text.lower().startswith(("delete ", "remove ", "ลบ")):
        pending_weekend_ot.pop(pending_key, None)
        del_body = re.sub(r"^(?:ลบ|ยกเลิก|delete|remove)\s*(?:เวลา\s*)?(?:ot|โอที)?\s*", "", text, flags=re.IGNORECASE).strip()
        custom_del_dt, _ = _extract_custom_date_from_text(del_body, default_work_dt)
        # Never guess which day to delete: today only when no date was written at all
        if custom_del_dt is None and not re.fullmatch(
            r"(?:(?:ของ)?\s*(?:วันนี้|today))?(?:\s*(?:ค่ะ|คะ|ครับ|หน่อย|ด้วย|ที|นะ|please))*", del_body, re.IGNORECASE
        ):
            return "ยังอ่านวันที่ที่จะลบไม่ออกเลยยังไม่ได้ลบอะไรค่ะ ระบุเป็นวันที่ได้ไหมคะ เช่น `ลบ OT 25/12`"
        target_dt = custom_del_dt or default_work_dt
        target_key = (target_dt.year, target_dt.month, target_dt.day)
        target_date_th = _format_date_thai_ddmmyyyy(target_dt)

        before_len = len(ot_logs)
        ot_logs = [
            entry for entry in ot_logs
            if _parse_stored_ot_date(entry.get("date", "")) != target_key
        ]
        prof["ot_logs"] = ot_logs
        if len(ot_logs) < before_len:
            mark_ot_date_deleted(prof, target_date_th)
        _DIRTY_SINCE_LAST_BACKUP = True
        await save_user_profiles_local_async()
        await backup_user_profiles_to_discord(force=True)

        if len(ot_logs) < before_len:
            return f"🗑️ ลบรายการบันทึก OT ของวันที่ **`{target_date_th}`** ออกให้เรียบร้อยแล้วค่ะ"
        return f"ไม่พบรายการบันทึก OT ของวันที่ **`{target_date_th}`** ในระบบค่ะ"

    if not text or OT_SUMMARY_REGEX.search(text) or text.lower().startswith(("summary", "list", "table", "สรุป", "ดู", "ตาราง")):
        target_year = default_work_dt.year
        target_month = default_work_dt.month

        ym_m = re.search(r"(\d{4})-(\d{1,2})", text)
        m_slash_ym = re.search(r"\b(\d{1,2})/(\d{4})\b", text)
        m_num_m = re.search(r"เดือน(?:ที่)?\s*(\d{1,2})", text)
        if ym_m:
            target_year = _normalize_ot_year_ce(ym_m.group(1), default_work_dt.year)
            target_month = int(ym_m.group(2))
        elif m_slash_ym:
            target_month = int(m_slash_ym.group(1))
            target_year = _normalize_ot_year_ce(m_slash_ym.group(2), default_work_dt.year)
        elif m_num_m and 1 <= int(m_num_m.group(1)) <= 12:
            target_month = int(m_num_m.group(1))
        else:
            for m_name, m_idx in THAI_MONTH_NAME_TO_NUM.items():
                if m_name in text:
                    target_month = m_idx
                    break
            else:
                for s_name, m_idx in THAI_SHORT_MONTHS.items():
                    if s_name in text:
                        target_month = m_idx
                        break

        return build_monthly_ot_summary_markdown(
            ot_logs, target_year, target_month, auto_report_enabled=is_user_ot_auto_report_enabled(prof)
        )

    detail_str = re.sub(
        r"^(?:จด|บันทึก|ลง|เพิ่ม|แก้|อัปเดต)\s*(?:เวลา\s*)?(?:ot|โอที)(?:\b|(?=\s|$))\s*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()

    custom_dt, detail_str = _extract_custom_date_from_text(detail_str, default_work_dt)
    is_custom_date = (custom_dt is not None)
    work_dt = custom_dt if is_custom_date else default_work_dt
    target_date_th = _format_date_thai_ddmmyyyy(work_dt)
    is_weekend = (work_dt.weekday() >= 5)

    # Convert colloquial spoken Thai times ('6 โมงถึงทุ่มนึง' -> '18.00 ถึง 19.00') before range/until matching
    detail_str = _normalize_colloquial_thai_times_in_ot_text(detail_str)

    range_time_m = re.match(
        r"^(?:ตั้งแต่(?:\s*เวลา)?|เริ่ม(?:\s*เวลา)?)?\s*(\d{1,2})[:.](\d{2})\s*(?:น\.?)?\s*(?:-|ถึง|to)\s*(\d{1,2})[:.](\d{2})(?:\s*น\.?)?\s*(.*)",
        detail_str,
        flags=re.IGNORECASE,
    )
    if range_time_m:
        sh, sm = int(range_time_m.group(1)), int(range_time_m.group(2))
        eh, em = int(range_time_m.group(3)), int(range_time_m.group(4))
        if not (_is_valid_ot_hhmm(sh, sm, allow_24=False) and _is_valid_ot_hhmm(eh, em, allow_24=True)):
            return _OT_INVALID_TIME_REPLY
        if (sh, sm) == (eh % 24, em):
            return _OT_BAD_DURATION_REPLY
        pending_weekend_ot.pop(pending_key, None)
        rem_detail = range_time_m.group(5).strip(" -:")
        start_dt = work_dt.replace(hour=sh, minute=sm, second=0, microsecond=0)
        end_dt = work_dt.replace(hour=eh % 24, minute=em, second=0, microsecond=0)
        if end_dt <= start_dt:
            end_dt += timedelta(days=1)
        diff_mins = max(15, int(round((end_dt - start_dt).total_seconds() / 60.0)))
        ot_hours = round(diff_mins / 60.0, 2)
        clean_detail = rem_detail or "ทำ OT (ไม่ได้ระบุรายละเอียด)"
        note_str = "*(บันทึกย้อนหลัง)*" if is_custom_date else "*(ระบุช่วงเวลาโดยตรง)*"
        return await _save_and_format_ot_entry(
            prof,
            ot_logs,
            uid_str,
            work_dt,
            f"{sh:02d}.{sm:02d}",
            f"{eh:02d}.{em:02d}",
            ot_hours,
            clean_detail,
            has_new_detail=bool(rem_detail),
            time_note=note_str,
            channel_id=chan_id or None,
        )

    if is_weekend or is_custom_date:
        wknd_start_m = re.match(
            r"^(?:เริ่ม(?:\s*เวลา)?|ตั้งแต่(?:\s*เวลา)?)\s*(\d{1,2})(?:[:.](\d{2}))?\s*(?:น\.?|โมง)?\s*(.*)",
            detail_str,
            flags=re.IGNORECASE,
        ) or re.match(
            r"^(\d{1,2})[:.](\d{2})(?:\s*น\.?)?(?:\s+|$)(.*)",
            detail_str,
        )

        if wknd_start_m:
            sh = int(wknd_start_m.group(1))
            sm = int(wknd_start_m.group(2) or 0)
            if not _is_valid_ot_hhmm(sh, sm, allow_24=False):
                return _OT_INVALID_TIME_REPLY
            pending_weekend_ot.pop(pending_key, None)
            rem_detail = (wknd_start_m.group(3) or "").strip(" -:")
            start_dt = work_dt.replace(hour=sh, minute=sm, second=0, microsecond=0)

            dur_m = re.match(
                r"^(\d+(?:\.\d+)?)\s*(?:ชั่วโมง|ชม\.?|hrs?\.?|hours?|h)\b\s*(.*)",
                rem_detail,
                flags=re.IGNORECASE,
            )
            if not dur_m and work_dt.date() not in (now_th.date(), default_work_dt.date()):
                # "now" is not the end time of another day
                return _OT_NEEDS_RANGE_REPLY
            if dur_m:
                ot_hours = round(float(dur_m.group(1)), 2)
                if not 0 < ot_hours <= 24:
                    return _OT_BAD_DURATION_REPLY
                rem_detail = dur_m.group(2).strip(" -:")
                end_dt = start_dt + timedelta(minutes=int(round(ot_hours * 60)))
            else:
                end_dt = work_dt.replace(
                    hour=now_th.hour, minute=now_th.minute, second=0, microsecond=0
                )
                if now_th.hour < 5:
                    end_dt += timedelta(days=1)
                diff_mins = int(round((end_dt - start_dt).total_seconds() / 60.0))
                if diff_mins <= 0:
                    return (
                        f"เวลาเริ่ม (`{sh:02d}.{sm:02d} น.`) ต้องมาก่อนเวลาสิ้นสุด (`{_format_time_dot(end_dt)} น.`) นะคะ "
                        f"ถ้าจดย้อนหลัง ใส่เป็นช่วงเวลาแทนนะคะ เช่น `จด OT {target_date_th} {sh:02d}.{sm:02d} - 21.00` ค่ะ"
                    )
                ot_hours = round(diff_mins / 60.0, 2)

            default_label = "ทำ OT ย้อนหลัง" if is_custom_date else "ทำ OT วันหยุด"
            clean_detail = rem_detail or f"{default_label} (ไม่ได้ระบุรายละเอียด)"
            note_str = "*(บันทึกย้อนหลัง)*" if is_custom_date else "*(เวลาทำ OT วันหยุดตามจริง)*"
            return await _save_and_format_ot_entry(
                prof,
                ot_logs,
                uid_str,
                work_dt,
                f"{sh:02d}.{sm:02d}",
                _format_time_dot(end_dt),
                ot_hours,
                clean_detail,
                has_new_detail=bool(rem_detail),
                time_note=note_str,
                channel_id=chan_id or None,
            )

        saved_detail = detail_str.strip(" -:")
        pending_weekend_ot[pending_key] = {
            "work_dt": work_dt,
            "end_dt": now_th,
            "detail": saved_detail,
            "is_backdated": is_custom_date,
            "timestamp": time.time(),
        }
        weekday_th = THAI_WEEKDAYS[work_dt.weekday()]
        detail_note = f" (งาน: `{saved_detail}`)" if saved_detail else ""

        addr_subj = "นาย" if is_owner_user(user) else ""
        if is_custom_date:
            return (
                f"🗓️ บันทึก OT ย้อนหลังของวันที่ **`{target_date_th}`** ({weekday_th}){detail_note}\n"
                f"วันนั้น{addr_subj}เริ่มทำ OT กี่โมงถึงกี่โมงคะ? **(พิมพ์ตอบเป็นช่วงเวลา เช่น `18.00 - 20.00`)**"
            )
        return (
            f"🗓️ วันนี้เป็น**{weekday_th}** (`{target_date_th}` — วันหยุดสุดสัปดาห์) จะไม่ได้เริ่มนับจาก 17.00 น. เหมือนวันทำงานปกตินะคะ{detail_note}\n"
            f"{addr_subj}เริ่มทำ OT ตั้งแต่กี่โมงคะ? **(พิมพ์ตอบแค่เวลาเริ่ม เช่น `09.00` หรือช่วงเวลา `09.00 - 17.00` ได้เลย เดี๋ยวฉันบันทึกให้ทันทีค่ะ)**"
        )

    explicit_hrs_m = re.match(
        r"^(\d+(?:\.\d+)?)\s*(?:ชั่วโมง|ชม\.?|hrs?\.?|hours?|h)\b\s*(.*)",
        detail_str,
        flags=re.IGNORECASE,
    )
    until_time_m = re.match(
        r"^(?:ถึง(?:\s*เวลา)?\s*)?(\d{1,2})[:.](\d{2})(?:\s*น\.?)?\s*(.*)",
        detail_str,
    )

    if explicit_hrs_m:
        ot_hours = round(float(explicit_hrs_m.group(1)), 2)
        if not 0 < ot_hours <= 24:
            return _OT_BAD_DURATION_REPLY
        detail_str = explicit_hrs_m.group(2).strip()
        end_dt = work_dt.replace(hour=18, minute=0, second=0, microsecond=0) + timedelta(
            minutes=int(round(ot_hours * 60))
        )
        noted_end_str = _format_time_dot(end_dt)
        actual_finish_str = _format_time_dot(end_dt - timedelta(hours=1))
    elif until_time_m:
        fin_h, fin_m = int(until_time_m.group(1)), int(until_time_m.group(2))
        if not _is_valid_ot_hhmm(fin_h, fin_m, allow_24=True):
            return _OT_INVALID_TIME_REPLY
        detail_str = until_time_m.group(3).strip()
        finish_dt = work_dt.replace(hour=fin_h % 24, minute=fin_m, second=0, microsecond=0)
        if fin_h < 5 or fin_h == 24:
            finish_dt += timedelta(days=1)
        start_actual = work_dt.replace(hour=17, minute=0, second=0, microsecond=0)
        diff_mins = max(30, int(round((finish_dt - start_actual).total_seconds() / 60.0)))
        ot_hours = round(diff_mins / 60.0, 2)
        noted_end_dt = finish_dt + timedelta(hours=1)
        noted_end_str = _format_time_dot(noted_end_dt)
        actual_finish_str = _format_time_dot(finish_dt)
    else:
        start_actual = work_dt.replace(hour=17, minute=0, second=0, microsecond=0)
        raw_diff_mins = (now_th - start_actual).total_seconds() / 60.0
        if raw_diff_mins <= 0:
            return (
                f"ตอนนี้เพิ่งเวลา **{_format_time_dot(now_th)} น.** เองนะคะ (ยังไม่หลังเวลาเริ่ม OT วันทำงาน 17.00 น. เลยค่ะ) "
                "หรือหากต้องการจดย้อนหลัง สามารถระบุวันที่และช่วงเวลาได้นะคะ เช่น `จด OT 5 พ.ย. 18.00 - 20.00 แก้โปรแกรม Gen PDF` ค่ะ"
            )
        diff_mins = int(round(raw_diff_mins))
        ot_hours = round(diff_mins / 60.0, 2)
        noted_end_dt = now_th + timedelta(hours=1)
        noted_end_str = _format_time_dot(noted_end_dt)
        actual_finish_str = _format_time_dot(now_th)

    clean_detail = detail_str.strip(" -:") or "ทำ OT (ไม่ได้ระบุรายละเอียด)"
    return await _save_and_format_ot_entry(
        prof,
        ot_logs,
        uid_str,
        work_dt,
        "18.00",
        noted_end_str,
        ot_hours,
        clean_detail,
        has_new_detail=bool(detail_str.strip()),
        time_note=f"*(เวลาเลิกจริง {actual_finish_str} น. | คิดจาก 17.00 -> เลื่อน +1 ชม. เป็น 18.00 - {noted_end_str} น.)*",
        channel_id=chan_id or None,
    )