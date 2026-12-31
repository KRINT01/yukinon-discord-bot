"""
Persistent one-time reminders ("เตือนฉันพรุ่งนี้ 9 โมงให้ส่งรายงาน").

- Storage: `user_profiles[uid]["reminders"]` so reminders ride the existing local JSON +
  `#yukinon-memory` Discord backup and survive Render redeploys.
- Parsing: deterministic Thai/English parser (zero API cost) shared by `!remind`, the natural-language
  fast path in `bot.py`, and the `manage_reminder` native tool.
- Delivery: `dispatch_due_reminders()` (polled by `bot.py`) posts in the origin channel pinging only the
  owner of the reminder, falling back to DM; reminders missed during downtime are delivered late with a note.
"""
import asyncio
import re
import time
import uuid
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import discord

from config import THAI_WEEKDAYS, THAI_MONTHS, api_log
from persona import is_owner_user

BKK_TZ = ZoneInfo("Asia/Bangkok")
MAX_ACTIVE_REMINDERS_PER_USER = 25
MAX_REMINDER_HORIZON_DAYS = 366
MAX_REMINDER_TEXT_CHARS = 200
_DEFAULT_TIME_WHEN_ONLY_DAY = (9, 0)
_LATE_NOTICE_THRESHOLD_SEC = 120

# ------------------------------------------------------------------------------
# Parser
# ------------------------------------------------------------------------------
_REL_UNIT_SECONDS = {
    "นาที": 60, "minute": 60, "minutes": 60, "min": 60, "mins": 60, "m": 60,
    "ชั่วโมง": 3600, "ชม.": 3600, "ชม": 3600, "hour": 3600, "hours": 3600, "hr": 3600, "hrs": 3600, "h": 3600,
    "วัน": 86400, "day": 86400, "days": 86400, "d": 86400,
    "สัปดาห์": 604800, "อาทิตย์": 604800, "week": 604800, "weeks": 604800, "w": 604800,
}
_REL_RE = re.compile(
    r"(?:อีก|in|after)\s*(ครึ่ง|\d+(?:\.\d+)?)\s*"
    r"(นาที|ชั่วโมง|ชม\.?|วัน|สัปดาห์|อาทิตย์|"
    r"minutes|minute|mins|min|hours|hour|hrs|hr|days|day|weeks|week|m|h|d|w)(?![A-Za-z])"
    r"(\s*ครึ่ง)?",
    re.IGNORECASE,
)
_ISO_DT_RE = re.compile(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?:[ T](\d{1,2}):(\d{2}))?(?!\d)")
_SLASH_DATE_RE = re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?(?![\d/])")
_THAI_MONTH_TOKENS = {name: idx for idx, name in enumerate(THAI_MONTHS) if idx > 0}
_THAI_MONTH_TOKENS.update({
    "ม.ค.": 1, "ม.ค": 1, "ก.พ.": 2, "ก.พ": 2, "มี.ค.": 3, "มี.ค": 3, "เม.ย.": 4, "เม.ย": 4,
    "พ.ค.": 5, "พ.ค": 5, "มิ.ย.": 6, "มิ.ย": 6, "ก.ค.": 7, "ก.ค": 7, "ส.ค.": 8, "ส.ค": 8,
    "ก.ย.": 9, "ก.ย": 9, "ต.ค.": 10, "ต.ค": 10, "พ.ย.": 11, "พ.ย": 11, "ธ.ค.": 12, "ธ.ค": 12,
})
_THAI_MONTH_DATE_RE = re.compile(
    r"(?<!\d)(\d{1,2})\s*("
    + "|".join(re.escape(k) for k in sorted(_THAI_MONTH_TOKENS, key=len, reverse=True))
    + r")(?:\s*(\d{4}))?"
)
_DAY_WORD_RE = re.compile(
    r"(วันนี้|คืนนี้|เย็นนี้|พรุ่งนี้|มะรืน(?:นี้)?|"
    r"\btoday\b|\btonight\b|\bday\s+after\s+tomorrow\b|\btomorrow\b)",
    re.IGNORECASE,
)
_DAY_WORD_OFFSETS = {
    "วันนี้": 0, "คืนนี้": 0, "เย็นนี้": 0, "today": 0, "tonight": 0,
    "พรุ่งนี้": 1, "tomorrow": 1,
    "มะรืน": 2, "มะรืนนี้": 2, "day after tomorrow": 2,
}
_THAI_WEEKDAY_NAMES = {
    "จันทร์": 0, "อังคาร": 1, "พุธ": 2, "พฤหัสบดี": 3, "พฤหัส": 3, "ศุกร์": 4, "เสาร์": 5, "อาทิตย์": 6,
}
_EN_WEEKDAY_NAMES = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6,
}
_TH_WD_ALT = r"(?:จันทร์|อังคาร|พุธ|พฤหัสบดี|พฤหัส|ศุกร์|เสาร์|อาทิตย์)"
_WEEKDAY_RE = re.compile(
    rf"วัน({_TH_WD_ALT})(?:นี้|หน้า)?|({_TH_WD_ALT})(?:นี้|หน้า)|"
    r"\b(?:next\s+|this\s+)?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    re.IGNORECASE,
)
# Evening day words: default time when none is given, and morning-looking hours are shifted to PM
_EVENING_DAY_WORD_DEFAULTS = {"เย็นนี้": (18, 0), "คืนนี้": (20, 0), "tonight": (20, 0)}
_EXPLICIT_TH_POST_MIDNIGHT_RE = re.compile(r"(?:เที่ยงคืน|ตี\s*(?:[1-5]|หนึ่ง|สอง|สาม|สี่|ห้า))")
# A number followed by a currency is a price, not a clock time
_HHMM_RE = re.compile(
    r"(?<![\d.:/])([01]?\d|2[0-3])[:.]([0-5]\d)(?!\d)(?!\s*(?:บาท|฿|baht\b|usd\b|dollars?\b))\s*(?:น\.?)?",
    re.IGNORECASE,
)
# Further parts of one relative offset: '1 ชั่วโมง 30 นาที', '2 hours and 15 minutes'
_REL_MORE_RE = re.compile(
    r"\s*(?:กับ|and\b|,)?\s*(\d+(?:\.\d+)?)\s*(นาที|ชั่วโมง|ชม\.?|วัน|minutes|minute|mins|min|hours|hour|hrs|hr|days|day)"
    r"(?![A-Za-z])",
    re.IGNORECASE,
)
_AMPM_RE = re.compile(r"(?<![\d:])(1[0-2]|0?[1-9])(?::([0-5]\d))?\s*(am|pm)\b", re.IGNORECASE)

# Leading command words / fillers removed from the reminder message
_LEADING_FILLER_RE = re.compile(
    r"^\s*(?:!(?:remind|reminder|เตือน)\s*)?(?:ช่วย)?(?:ตั้ง(?:การ)?)?(?:เตือน(?:ความจำ)?)\s*"
    r"(?:(?:ฉัน|ผม|หนู|เรา|เค้า|ด้วย|หน่อย|ที|นะ|ให้)\s*)*|"
    r"^\s*(?:!(?:remind|reminder)\s*)?(?:please\s+)?(?:remind\s+me|set\s+(?:a\s+)?reminder)\s*(?:to|that|about)?\s*",
    re.IGNORECASE,
)
_CONNECTOR_TRIM_RE = re.compile(
    r"^(?:\s*(?:ว่า|ให้|ตอน|เวลา|ที่|นะ|ด้วย|หน่อย|to|that|about|at|on|-|:|,))+\s*|"
    r"(?:\s*(?:ตอน|เวลา|นะ|ด้วย|หน่อย|นะคะ|นะครับ|ค่ะ|ครับ|at|on|-|:|,))+\s*$",
    re.IGNORECASE,
)

# Requires an explicit request form ('ช่วยเตือน', 'ตั้งเตือน', 'เตือนฉัน...') so phrases such as
# 'เตือนภัยน้ำท่วม 18.00' never become reminders.
REMINDER_COMMAND_REGEX = re.compile(
    r"^\s*(?:(?:ช่วย|ตั้ง(?:การ)?)(?:ตั้ง)?เตือน(?:ความจำ)?|เตือน(?:ความจำ)?\s*(?:ฉัน|ผม|หนู|เรา|ด้วย|หน่อย|ที)|"
    r"(?:please\s+)?remind\s+me\b|set\s+(?:a\s+)?reminder\b)",
    re.IGNORECASE,
)
REMINDER_LIST_REGEX = re.compile(
    r"^\s*(?:(?:ดู|เช็ค|แสดง)\s*(?:รายการ)?(?:การ)?เตือน(?:ความจำ)?(?:ของฉัน|ทั้งหมด)?|"
    r"(?:my\s+)?reminders?(?:\s+list)?|list\s+reminders?)\s*$",
    re.IGNORECASE,
)
REMINDER_CANCEL_REGEX = re.compile(
    r"^\s*(?:(?:ยกเลิก|ลบ)\s*(?:การ)?เตือน(?:ความจำ)?|cancel\s+reminders?|delete\s+reminders?)\s*(.*)$",
    re.IGNORECASE,
)


def _now_bkk() -> datetime:
    return datetime.now(BKK_TZ)


def _normalize_year_ce(raw_year: str | None, default_year: int) -> int:
    if not raw_year:
        return default_year
    y = int(raw_year)
    if y > 2400:
        return y - 543
    if y < 100:
        return 2000 + y
    return y


def _normalize_spoken_times(text: str) -> str:
    """Reuses the OT colloquial Thai time normalizer ('บ่ายสาม' -> '15.00', 'สองทุ่ม' -> '20.00')."""
    from user_memory import _normalize_colloquial_thai_times_in_ot_text

    return _normalize_colloquial_thai_times_in_ot_text(text)


def parse_reminder_request(raw_text: str, now: datetime | None = None) -> dict:
    """
    Parses a reminder request into `{"ok": True, "due": datetime, "message": str}` or
    `{"ok": False, "error": "no_time" | "past" | "too_far"}`.

    Supported forms (Thai/English, Bangkok time):
    - Relative: 'อีก 30 นาที', 'อีกครึ่งชั่วโมง', 'อีก 1 ชั่วโมงครึ่ง', 'in 2 hours', 'in 3 days'
    - Day words: 'วันนี้', 'คืนนี้', 'พรุ่งนี้', 'มะรืน', 'today', 'tomorrow', weekday names (next occurrence)
    - Dates: '25/12', '25/12/2569', '5 พ.ค.', '5 พฤษภาคม 2569', '2026-05-05 09:00'
    - Times: '18.30', '18:30 น.', '6pm', colloquial 'บ่ายสาม', 'สองทุ่ม', '9 โมงเช้า'
    A day without a time defaults to 09:00; a time without a day means the next occurrence of that time.
    """
    now = (now or _now_bkk()).astimezone(BKK_TZ)
    raw_str = str(raw_text or "").strip()
    has_explicit_th_post_midnight = bool(_EXPLICIT_TH_POST_MIDNIGHT_RE.search(raw_str))
    text = _normalize_spoken_times(raw_str)
    spans: list[tuple[int, int]] = []
    due: datetime | None = None

    m_rel = _REL_RE.search(text)
    if m_rel:
        # An explicit day or date written before it wins: the later 'in 3 days' is part of the message
        earlier = text[: m_rel.start()]
        if any(rx.search(earlier) for rx in (_ISO_DT_RE, _THAI_MONTH_DATE_RE, _SLASH_DATE_RE, _DAY_WORD_RE)):
            m_rel = None
    if m_rel:
        amount = 0.5 if m_rel.group(1) == "ครึ่ง" else float(m_rel.group(1))
        unit = m_rel.group(2).lower()
        seconds = _REL_UNIT_SECONDS.get(unit, _REL_UNIT_SECONDS.get(unit.rstrip("."), 60)) * amount
        if m_rel.group(3):
            seconds += _REL_UNIT_SECONDS.get(unit, 60) * 0.5
        rel_end = m_rel.end()
        last_unit_sec = _REL_UNIT_SECONDS.get(unit, _REL_UNIT_SECONDS.get(unit.rstrip("."), 60))
        while True:
            m_more = _REL_MORE_RE.match(text, rel_end)
            if not m_more:
                break
            more_unit = m_more.group(2).lower()
            unit_sec = _REL_UNIT_SECONDS.get(more_unit, _REL_UNIT_SECONDS.get(more_unit.rstrip("."), 60))
            if unit_sec >= last_unit_sec:
                break
            seconds += unit_sec * float(m_more.group(1))
            last_unit_sec, rel_end = unit_sec, m_more.end()
        # Keep seconds on relative offsets so 'อีก 1 นาที' at :45 fires in 60s instead of 15s
        # and 'อีก 0.5 นาที' at :15 never truncates into the past.
        due = (now + timedelta(seconds=seconds)).replace(microsecond=0)
        spans.append((m_rel.start(), rel_end))
    else:
        target_date = None
        m_iso = _ISO_DT_RE.search(text)
        hh_mm: tuple[int, int] | None = None
        if m_iso:
            try:
                target_date = datetime(
                    _normalize_year_ce(m_iso.group(1), now.year), int(m_iso.group(2)), int(m_iso.group(3)),
                    tzinfo=BKK_TZ,
                ).date()
                if m_iso.group(4) is not None:
                    hh, mm = int(m_iso.group(4)), int(m_iso.group(5))
                    if 0 <= hh <= 23:
                        hh_mm = (hh, mm)
                spans.append(m_iso.span())
            except ValueError:
                target_date = None

        explicit_year = False
        if target_date is None:
            for date_re in (_THAI_MONTH_DATE_RE, _SLASH_DATE_RE):
                m_d = date_re.search(text)
                if not m_d:
                    continue
                try:
                    dd = int(m_d.group(1))
                    mm_tok = m_d.group(2)
                    month = int(mm_tok) if mm_tok.isdigit() else _THAI_MONTH_TOKENS[mm_tok]
                    explicit_year = bool(m_d.group(3))
                    year = _normalize_year_ce(m_d.group(3), now.year)
                    target_date = datetime(year, month, dd, tzinfo=BKK_TZ).date()
                    spans.append(m_d.span())
                    break
                except (ValueError, KeyError):
                    continue

        evening_default: tuple[int, int] | None = None
        if target_date is None:
            m_day = _DAY_WORD_RE.search(text)
            if m_day:
                key = re.sub(r"\s+", " ", m_day.group(1).lower())
                target_date = (now + timedelta(days=_DAY_WORD_OFFSETS.get(key, 0))).date()
                evening_default = _EVENING_DAY_WORD_DEFAULTS.get(key)
                spans.append(m_day.span())

        weekday_target = None
        if target_date is None:
            m_wd = _WEEKDAY_RE.search(text)
            if m_wd:
                th_name = m_wd.group(1) or m_wd.group(2)
                weekday_target = (
                    _THAI_WEEKDAY_NAMES.get(th_name)
                    if th_name
                    else _EN_WEEKDAY_NAMES.get((m_wd.group(3) or "").lower())
                )
                spans.append(m_wd.span())

        explicit_post_midnight_time = has_explicit_th_post_midnight
        if hh_mm is None:
            m_t = _HHMM_RE.search(text)
            if m_t:
                hh_raw = m_t.group(1)
                hh_mm = (int(hh_raw), int(m_t.group(2)))
                if hh_raw.startswith("0") and 0 <= hh_mm[0] <= 4:
                    explicit_post_midnight_time = True
                spans.append(m_t.span())
            else:
                m_ap = _AMPM_RE.search(text)
                if m_ap:
                    ap_tok = m_ap.group(3).lower()
                    hh = int(m_ap.group(1)) % 12 + (12 if ap_tok == "pm" else 0)
                    hh_mm = (hh, int(m_ap.group(2) or 0))
                    if ap_tok == "am":
                        explicit_post_midnight_time = True
                    spans.append(m_ap.span())

        if target_date is None and weekday_target is None and hh_mm is None:
            return {"ok": False, "error": "no_time"}

        if hh_mm is None:
            hh, mm = evening_default or _DEFAULT_TIME_WHEN_ONLY_DAY
        else:
            hh, mm = hh_mm
            if evening_default:
                # 'คืนนี้เที่ยงคืน' / 'คืนนี้ตี 1' / 'tonight at 1am' / 'คืนนี้ 00.30' means after midnight tonight (+1 day)
                if hh == 0 or (explicit_post_midnight_time and 1 <= hh <= 5):
                    if target_date is not None:
                        target_date = target_date + timedelta(days=1)
                elif 1 <= hh <= 11:
                    hh += 12
        if weekday_target is not None:
            days_ahead = (weekday_target - now.weekday()) % 7
            candidate = (now + timedelta(days=days_ahead)).replace(hour=hh, minute=mm, second=0, microsecond=0)
            if candidate <= now:
                candidate += timedelta(days=7)
            due = candidate
        elif target_date is not None:
            due = datetime(target_date.year, target_date.month, target_date.day, hh, mm, tzinfo=BKK_TZ)
            # '25/12' without a year that already passed this year means next year
            if due <= now and not explicit_year and not m_iso and not _DAY_WORD_RE.search(text):
                try:
                    due = due.replace(year=due.year + 1)
                except ValueError:
                    pass
        else:
            due = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
            if due <= now:
                due += timedelta(days=1)

    if due <= now:
        return {"ok": False, "error": "past"}
    if due - now > timedelta(days=MAX_REMINDER_HORIZON_DAYS):
        return {"ok": False, "error": "too_far"}

    remainder = text
    for start, end in sorted(spans, reverse=True):
        remainder = f"{remainder[:start]} {remainder[end:]}"
    remainder = _LEADING_FILLER_RE.sub("", remainder.strip())
    remainder = re.sub(r"\s+", " ", remainder).strip()
    for _ in range(3):
        remainder = _CONNECTOR_TRIM_RE.sub("", remainder).strip()
    return {"ok": True, "due": due, "message": remainder[:MAX_REMINDER_TEXT_CHARS]}


def format_reminder_due_th(due: datetime) -> str:
    d = due.astimezone(BKK_TZ)
    return (
        f"{THAI_WEEKDAYS[d.weekday()]}ที่ {d.day} {THAI_MONTHS[d.month]} {d.year + 543} "
        f"เวลา {d.strftime('%H.%M')} น."
    )


# ------------------------------------------------------------------------------
# Storage
# ------------------------------------------------------------------------------
def _get_user_reminders(uid_str: str) -> list[dict]:
    from user_memory import user_profiles

    prof = user_profiles.get(uid_str)
    if not isinstance(prof, dict):
        return []
    rems = prof.get("reminders")
    return rems if isinstance(rems, list) else []


def _due_ts(item) -> float | None:
    """None for a damaged record, so one bad entry never stops every other reminder."""
    try:
        return float(item.get("due_ts") or 0.0)
    except (AttributeError, TypeError, ValueError):
        return None


def _neutralize_tags(text: str) -> str:
    """User text is echoed by the bot; it must not look like an OT record footer."""
    return re.sub(r"\[(\s*OT_RECORD)", r"(\1", text or "", flags=re.IGNORECASE)


async def _persist_profiles() -> None:
    import user_memory

    user_memory._DIRTY_SINCE_LAST_BACKUP = True
    await user_memory.save_user_profiles_local_async()
    await user_memory.backup_user_profiles_to_discord(force=True)


async def add_reminder(user, due: datetime, message_text: str, channel_id: int | None, guild_id: int | None) -> dict:
    """Stores a reminder and returns it, or `{"error": "limit"}` when the user has too many active reminders."""
    from user_memory import ensure_user_profile_exists

    uid_str = str(user.id)
    owner_flag = is_owner_user(user)
    prof = ensure_user_profile_exists(
        uid_str,
        display_name="Partner (Owner)" if owner_flag else (getattr(user, "display_name", "") or ""),
        username=getattr(user, "name", ""),
        is_owner=owner_flag,
    )
    rems = prof.get("reminders") if isinstance(prof.get("reminders"), list) else []
    if len(rems) >= MAX_ACTIVE_REMINDERS_PER_USER:
        return {"error": "limit"}
    existing_ids = {r.get("id") for r in rems}
    rid = uuid.uuid4().hex[:4]
    while rid in existing_ids:
        rid = uuid.uuid4().hex[:4]
    item = {
        "id": rid,
        "due_ts": due.timestamp(),
        "text": _neutralize_tags((message_text or "").strip())[:MAX_REMINDER_TEXT_CHARS],
        "channel_id": int(channel_id or 0),
        "guild_id": int(guild_id or 0),
        "created_ts": time.time(),
    }
    rems.append(item)
    rems.sort(key=lambda r: _due_ts(r) or 0.0)
    prof["reminders"] = rems
    await _persist_profiles()
    api_log(f"Reminder -> set id={rid} uid={uid_str[-4:]} due={due.strftime('%Y-%m-%d %H:%M')}")
    return item


async def cancel_reminders(uid_str: str, token: str) -> list[dict]:
    """Cancels by id, by 'all'/'ทั้งหมด', or by list index (1-based). Returns the removed reminders."""
    rems = _get_user_reminders(uid_str)
    tok = (token or "").strip().lower().lstrip("#")
    if not rems or not tok:
        return []
    if tok in ("all", "ทั้งหมด"):
        removed = list(rems)
    elif tok.isdigit() and 1 <= int(tok) <= len(rems) and not any(r.get("id") == tok for r in rems):
        removed = [rems[int(tok) - 1]]
    else:
        removed = [r for r in rems if str(r.get("id", "")).lower() == tok]
    if not removed:
        return []
    removed_ids = {id(r) for r in removed}
    from user_memory import user_profiles

    user_profiles[uid_str]["reminders"] = [r for r in rems if id(r) not in removed_ids]
    await _persist_profiles()
    return removed


def format_reminder_list(user) -> str:
    rems = _get_user_reminders(str(user.id))
    if not rems:
        return (
            "ตอนนี้ยังไม่มีรายการเตือนที่ตั้งไว้เลยค่ะ "
            "ตั้งได้ เช่น `!remind พรุ่งนี้ 9.00 ส่งรายงาน` หรือพิมพ์ `เตือนฉันอีก 30 นาทีให้โทรหาลูกค้า` ค่ะ"
        )
    lines = [f"⏰ **รายการเตือนที่ตั้งไว้ ({len(rems)} รายการ)**"]
    for idx, r in enumerate(rems, 1):
        due = datetime.fromtimestamp(_due_ts(r) or 0.0, BKK_TZ)
        text = r.get("text") or "(ไม่ได้ระบุข้อความ)"
        lines.append(f"{idx}. `{r.get('id')}` — **{format_reminder_due_th(due)}** — {text}")
    lines.append("-# ยกเลิกได้ด้วย `!remind cancel <รหัส>` หรือ `!remind cancel all`")
    return "\n".join(lines)


# ------------------------------------------------------------------------------
# Request handling (prefix command, natural-language fast path, native tool)
# ------------------------------------------------------------------------------
_ERROR_REPLIES_TH = {
    "no_time": (
        "ยังไม่รู้เลยค่ะว่าจะให้เตือนตอนไหน ระบุเวลาให้ชัดอีกนิดนะคะ เช่น `!remind อีก 30 นาที ปิดเตา`, "
        "`!remind พรุ่งนี้ 9.00 ส่งรายงาน` หรือ `!remind 25/12 18.00 ซื้อของขวัญ` ค่ะ"
    ),
    "past": "เวลานั้นผ่านไปแล้วนะคะ ระบุเวลาที่ยังมาไม่ถึงมาใหม่อีกทีค่ะ",
    "too_far": f"ตั้งเตือนล่วงหน้าได้ไม่เกิน {MAX_REMINDER_HORIZON_DAYS} วันนะคะ",
    "limit": f"ตั้งเตือนไว้ครบ {MAX_ACTIVE_REMINDERS_PER_USER} รายการแล้วค่ะ ยกเลิกรายการเก่าออกก่อนนะคะ (`!remind list`)",
}


def is_reminder_command_text(text: str) -> bool:
    t = (text or "").strip()
    return bool(REMINDER_COMMAND_REGEX.match(t) or REMINDER_LIST_REGEX.match(t) or REMINDER_CANCEL_REGEX.match(t))


async def process_reminder_request(message, raw_text: str, strict: bool = True) -> tuple[str | None, str]:
    """
    Handles set / list / cancel for `!remind` and the natural-language fast path.
    Returns `(reply_text, reminder_id)`. With `strict=False`, returns `(None, "")` when the
    time could not be parsed so the caller can fall back to the LLM + `manage_reminder` tool.
    """
    user = message.author
    text = re.sub(r"^\s*!(?:remind|reminder|เตือน)\b\s*", "", (raw_text or "").strip(), flags=re.IGNORECASE).strip()

    if not text or REMINDER_LIST_REGEX.match(text) or text.lower() in ("list", "ls", "รายการ"):
        return format_reminder_list(user), ""

    m_cancel = REMINDER_CANCEL_REGEX.match(text) or re.match(r"^(?:cancel|ยกเลิก|ลบ)\s+(.+)$", text, re.IGNORECASE)
    if m_cancel:
        token = (m_cancel.group(1) or "").strip()
        if not token:
            return "ระบุรหัสรายการที่จะยกเลิกด้วยนะคะ เช่น `!remind cancel a1b2` (ดูรหัสได้จาก `!remind list`) ค่ะ", ""
        removed = await cancel_reminders(str(user.id), token)
        if not removed:
            return f"ไม่พบรายการเตือนรหัส `{token}` ค่ะ ลองดูรหัสจาก `!remind list` อีกทีนะคะ", ""
        if len(removed) == 1:
            return f"ยกเลิกการเตือน `{removed[0].get('id')}` ({removed[0].get('text') or 'ไม่มีข้อความ'}) ให้แล้วค่ะ", ""
        return f"ยกเลิกการเตือนทั้งหมด {len(removed)} รายการให้แล้วค่ะ", ""

    parsed = parse_reminder_request(text)
    if not parsed.get("ok"):
        if not strict and parsed.get("error") == "no_time":
            return None, ""
        return _ERROR_REPLIES_TH.get(parsed.get("error"), _ERROR_REPLIES_TH["no_time"]), ""

    channel = getattr(message, "channel", None)
    guild = getattr(message, "guild", None)
    item = await add_reminder(
        user,
        parsed["due"],
        parsed["message"],
        channel_id=getattr(channel, "id", None),
        guild_id=getattr(guild, "id", None),
    )
    if item.get("error"):
        return _ERROR_REPLIES_TH.get(item["error"], _ERROR_REPLIES_TH["limit"]), ""
    return build_reminder_confirmation(item), item["id"]


def build_reminder_confirmation(item: dict) -> str:
    due = datetime.fromtimestamp(float(item["due_ts"]), BKK_TZ)
    what = f"ว่า **{item['text']}**" if item.get("text") else ""
    return (
        f"⏰ ได้ค่ะ เดี๋ยวฉันจะเตือนให้ตอน **{format_reminder_due_th(due)}** {what}".rstrip() + "\n"
        f"-# รหัส `{item['id']}` · ดูทั้งหมด `!remind list` · ยกเลิก `!remind cancel {item['id']}`"
    )


async def execute_reminder_tool(speaker_user, channel_id: int | None, guild_id: int | None, args: dict) -> str:
    """`manage_reminder` native tool backend. Returns plain-text results for the model."""
    if speaker_user is None:
        return "[Tool Error: Speaker user context unavailable for reminders.]"
    action = str(args.get("action") or "set").strip().lower()
    uid_str = str(speaker_user.id)

    if action == "list":
        return format_reminder_list(speaker_user)

    if action == "cancel":
        token = str(args.get("reminder_id") or "").strip()
        if not token:
            return "[Tool Error: 'reminder_id' is required to cancel (use 'all' to cancel every reminder).]"
        removed = await cancel_reminders(uid_str, token)
        if not removed:
            return f"[Tool Notice: No reminder matched '{token}'.]\n" + format_reminder_list(speaker_user)
        return f"Cancelled {len(removed)} reminder(s): " + ", ".join(
            f"{r.get('id')} ({r.get('text') or '-'})" for r in removed
        )

    when = str(args.get("when") or "").strip()
    msg_text = str(args.get("message") or "").strip()
    parsed = parse_reminder_request(when)
    if not parsed.get("ok"):
        return (
            f"[Tool Error: Could not schedule reminder ({parsed.get('error')}). "
            "Pass 'when' as 'YYYY-MM-DD HH:MM' Bangkok time (future, within 366 days) or a relative phrase such as "
            "'อีก 30 นาที'. If the user did not give a time, ask them for it instead of guessing.]"
        )
    item = await add_reminder(
        speaker_user,
        parsed["due"],
        msg_text or parsed["message"],
        channel_id=channel_id,
        guild_id=guild_id,
    )
    if item.get("error"):
        return f"[Tool Notice: {_ERROR_REPLIES_TH['limit']}]"
    due = datetime.fromtimestamp(float(item["due_ts"]), BKK_TZ)
    return (
        f"Reminder scheduled (id={item['id']}) for {format_reminder_due_th(due)} "
        f"with message '{item['text'] or '-'}'. Confirm the exact time and message to the user briefly, "
        f"and mention they can cancel with `!remind cancel {item['id']}`."
    )


class ReminderActionView(discord.ui.View):
    """Single 'cancel this reminder' button, usable only by the reminder's owner."""

    def __init__(self, owner_id: int, reminder_id: str):
        super().__init__(timeout=600.0)
        self.owner_id = int(owner_id)
        self.reminder_id = reminder_id
        self.message: discord.Message | None = None
        self.delete_message_on_timeout = False

    async def on_timeout(self):
        msg = self.message
        self.message = None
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
            f"UI View Error (ReminderActionView / {getattr(item, 'label', type(item).__name__)}) -> "
            f"{type(error).__name__}: {str(error)[:160]}"
        )
        err_msg = f"ติดขัดนิดหน่อยค่ะ (`{type(error).__name__}`) ลองใหม่อีกทีนะคะ"
        try:
            if interaction.response.is_done():
                await interaction.followup.send(err_msg, ephemeral=True)
            else:
                await interaction.response.send_message(err_msg, ephemeral=True)
        except Exception:
            pass

    @discord.ui.button(label="ยกเลิกการเตือนนี้", style=discord.ButtonStyle.secondary, emoji="🗑️")
    async def btn_cancel(self, interaction: discord.Interaction, button: discord.ui.Button):
        if interaction.user.id != self.owner_id:
            await interaction.response.send_message("ปุ่มนี้ให้เฉพาะคนที่ตั้งการเตือนกดเท่านั้นนะคะ", ephemeral=True)
            return
        # Acknowledge BEFORE disk + Discord cloud backup so slow I/O never hits the 3-second interaction limit
        await interaction.response.defer()
        removed = await cancel_reminders(str(self.owner_id), self.reminder_id)
        self.stop()
        self.message = None
        note = (
            f"ยกเลิกการเตือน `{self.reminder_id}` ให้แล้วค่ะ"
            if removed
            else f"การเตือน `{self.reminder_id}` ไม่อยู่ในรายการแล้วค่ะ (อาจเตือนไปแล้วหรือถูกยกเลิกก่อนหน้านี้)"
        )
        try:
            await interaction.edit_original_response(content=f"🗑️ {note}", view=None)
        except Exception:
            await interaction.followup.send(note, ephemeral=True)


# ------------------------------------------------------------------------------
# Delivery
# ------------------------------------------------------------------------------
async def _can_view(channel, uid_int: int) -> bool:
    """A user who left the server or lost access gets the reminder by DM instead."""
    guild = getattr(channel, "guild", None)
    if guild is None or not hasattr(guild, "get_member") or not hasattr(channel, "permissions_for"):
        return True
    member = guild.get_member(uid_int)
    if member is None:
        try:
            member = await guild.fetch_member(uid_int)
        except Exception:
            return False
    return bool(getattr(channel.permissions_for(member), "view_channel", True))


async def _resolve_delivery_target(bot: discord.Client, uid_int: int, channel_id: int):
    """Origin channel when the bot can still post there, otherwise the user's DM."""
    if channel_id:
        ch = bot.get_channel(channel_id)
        if ch is not None and not isinstance(ch, discord.DMChannel):
            me = getattr(getattr(ch, "guild", None), "me", None)
            perms = ch.permissions_for(me) if me is not None and hasattr(ch, "permissions_for") else None
            if (perms is None or perms.send_messages) and await _can_view(ch, uid_int):
                return ch
        elif ch is not None:
            return ch
    user = bot.get_user(uid_int)
    if user is None:
        try:
            user = await bot.fetch_user(uid_int)
        except Exception:
            return None
    try:
        return await user.create_dm()
    except Exception:
        return None


_MAX_DELIVERY_ATTEMPTS = 5
_RETRY_BASE_SEC = 60


def _requeue(uid_str: str, item: dict) -> bool:
    """Puts a reminder back after a temporary send error, with a growing delay."""
    from user_memory import user_profiles

    prof = user_profiles.get(uid_str)
    attempts = int(item.get("attempts") or 0) + 1
    if not isinstance(prof, dict) or attempts >= _MAX_DELIVERY_ATTEMPTS:
        api_log(f"Reminder -> giving up id={item.get('id')} uid={uid_str[-4:]} after {attempts} attempt(s)")
        return False
    retry = dict(item, attempts=attempts, orig_due_ts=item.get("orig_due_ts") or item.get("due_ts"))
    retry["due_ts"] = time.time() + _RETRY_BASE_SEC * 2 ** (attempts - 1)
    rems = prof.get("reminders") if isinstance(prof.get("reminders"), list) else []
    prof["reminders"] = sorted(rems + [retry], key=lambda r: _due_ts(r) or 0.0)
    return True


def _is_permanent_send_error(error: Exception) -> bool:
    return getattr(error, "status", None) in (403, 404)


async def dispatch_due_reminders(bot: discord.Client) -> int:
    """
    Removes and persists every due reminder BEFORE sending (so a restart never double-sends), then
    puts back those that failed with a temporary error. Returns the number delivered.
    """
    from user_memory import user_profiles, META_KEY

    now_ts = time.time()
    due_items: list[tuple[str, dict]] = []
    for uid_str, prof in list(user_profiles.items()):
        if uid_str == META_KEY or not isinstance(prof, dict):
            continue
        rems = prof.get("reminders")
        if not isinstance(rems, list) or not rems:
            continue
        ready = [r for r in rems if _due_ts(r) is not None and _due_ts(r) <= now_ts]
        if ready:
            prof["reminders"] = [r for r in rems if r not in ready]
            due_items.extend((uid_str, r) for r in ready)
    if not due_items:
        return 0
    delivered = 0
    requeued = False
    pending = list(due_items)
    try:
        # Inside the handler: a shutdown during this first save must not drop the batch
        await _persist_profiles()
        while pending:
            uid_str, r = pending[0]
            sent, retry = await _deliver_reminder(bot, uid_str, r, now_ts)
            pending.pop(0)
            delivered += sent
            if retry:
                requeued = _requeue(uid_str, r) or requeued
    except asyncio.CancelledError:
        # Shutting down mid-batch: keep what was not sent
        for uid_str, r in pending:
            requeued = _requeue(uid_str, r) or requeued
        if requeued:
            await _persist_profiles()
        raise
    if requeued:
        await _persist_profiles()
    return delivered


async def _deliver_reminder(bot: discord.Client, uid_str: str, r: dict, now_ts: float) -> tuple[int, bool]:
    """Returns `(1 if sent else 0, True if worth retrying)`."""
    try:
        if not uid_str.isdigit():
            return 0, False
        uid_int = int(uid_str)
        target = await _resolve_delivery_target(bot, uid_int, int(r.get("channel_id") or 0))
        if target is None:
            api_log(f"Reminder -> id={r.get('id')} uid={uid_str[-4:]} undeliverable (no channel/DM)")
            return 0, True
        late_sec = now_ts - float(r.get("orig_due_ts") or r.get("due_ts") or now_ts)
        created = datetime.fromtimestamp(float(r.get("created_ts") or now_ts), BKK_TZ)
        text = r.get("text") or "ถึงเวลาที่ตั้งไว้แล้วค่ะ"
        reason = "ส่งครั้งก่อนไม่สำเร็จ" if r.get("attempts") else "ฉันเพิ่งกลับมาออนไลน์"
        late_note = (
            f"\n-# (ช้ากว่ากำหนดประมาณ {max(1, int(late_sec // 60))} นาที เพราะ{reason} ขอโทษด้วยนะคะ)"
            if late_sec >= _LATE_NOTICE_THRESHOLD_SEC
            else ""
        )
        is_dm = isinstance(target, discord.DMChannel)
        mention = "" if is_dm else f"<@{uid_int}> "
        content = (
            f"⏰ {mention}ถึงเวลาที่ฝากให้ฉันเตือนแล้วค่ะ: **{text}**\n"
            f"-# ตั้งไว้เมื่อ {format_reminder_due_th(created)} · รหัส `{r.get('id')}`{late_note}"
        )
        only_owner_ping = discord.AllowedMentions(everyone=False, roles=False, users=[discord.Object(id=uid_int)])
        try:
            await target.send(content, allowed_mentions=only_owner_ping)
            api_log(f"Reminder -> delivered id={r.get('id')} uid={uid_str[-4:]} ({'DM' if is_dm else 'channel'})")
            return 1, False
        except Exception as e:
            api_log(f"Reminder -> channel delivery failed id={r.get('id')} ({type(e).__name__}: {str(e)[:80]})")
            if is_dm:
                return 0, not _is_permanent_send_error(e)
        # Channel send failed (deleted channel / lost permission): fall back to DM once
        dm_target = await _resolve_delivery_target(bot, uid_int, 0)
        if dm_target is None:
            return 0, True
        try:
            await dm_target.send(content.replace(mention, "", 1), allowed_mentions=only_owner_ping)
            api_log(f"Reminder -> delivered id={r.get('id')} uid={uid_str[-4:]} (DM fallback)")
            return 1, False
        except Exception as e:
            api_log(f"Reminder -> DM fallback failed id={r.get('id')} ({type(e).__name__})")
            return 0, not _is_permanent_send_error(e)
    except Exception as e:
        api_log(f"Reminder -> delivery error id={r.get('id')} ({type(e).__name__})")
        return 0, True