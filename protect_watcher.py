"""
UniFi Protect Phase 2 — Scheduled Bot Vision Watch Loop:
  - Background `asyncio` loop polling armed cameras on staggered schedule (`Semaphore(2)`).
  - Layer 1: OpenCV (or Pillow fallback) luminance-normalized motion gate with top-12% OSD
    clock & bottom-right watermark masking, IR lighting-shift guard, and PTZ global-shift guard.
  - Layer 2: Periodic static sweep (non-PTZ outdoor cameras) comparing against saved baseline notes.
  - Gemma 4 Vision structured JSON classifier (Google AI Studio 26B -> 31B with 12s timeout &
    cooldowns of 300s on 5xx, 90s on timeout, 60s on 429 -> Cloudflare `@cf/google/gemma-4-26b-a4b-it` capped at 250 fallback calls/day).
  - Anti-spam per-(camera, category) cooldown with human-count & severity escalation.
  - Strictly owner-only `!watch` commands and interactive Discord alert buttons.
  - All snapshots stay transient in RAM (never written to disk or channel attachment history).
"""
from __future__ import annotations

import asyncio
import copy
import io
import json
import re
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import discord

import config
from config import (
    api_log,
    begin_turn_trace,
    debug_log,
    format_discord_http_error_brief,
)
from persona import is_owner_user, sanitize_yukino_output
from unifi_protect import (
    GROUP_LABELS_TH,
    VALID_CAMERA_GROUPS,
    call_protect_gemma_vision_async,
    chat_error_line,
    fetch_camera_snapshot_async,
    inspect_camera_snapshot_with_gemma_async,
    is_channel_exposed,
    is_protect_configured,
    list_cameras_async,
    private_reply_ctx,
    resolve_camera_target,
)
import unifi_protect

VALID_WATCH_MODES = ("off", "home", "night", "away")
VALID_WATCH_TARGETS = ("human", "foreign_object", "vehicle", "animal")
VALID_SENSITIVITIES = ("low", "normal", "high")
VALID_PROVIDERS = ("auto", "google", "cloudflare")
MIN_WATCH_INTERVAL_SEC = 10
MAX_WATCH_INTERVAL_SEC = 600

TARGET_LABELS_TH = {
    "human": "บุคคล (Human)",
    "foreign_object": "วัตถุแปลกปลอม (Foreign Object)",
    "vehicle": "ยานพาหนะ (Vehicle)",
    "animal": "สัตว์ (Animal)",
}

# (changed_pct_min, largest_blob_pct_min)
MOTION_THRESHOLDS = {
    "outdoor": {
        "low": (2.8, 1.0),
        "normal": (1.8, 0.6),
        "high": (1.0, 0.35),
    },
    "indoor": {
        "low": (1.5, 0.6),
        "normal": (0.9, 0.35),
        "high": (0.5, 0.2),
    },
}

DEFAULT_WATCH_CONFIG = {
    "mode": "off",
    "alert_channel_id": 0,
    "interval_sec": 60,
    "cooldown_min": 5,
    "sweep_min": 30,
    "sensitivity": "normal",
    "provider": "auto",
    "cf_daily_cap": 250,
    "overlay": True,
    "schedules": {
        "outdoor": "22.00-06.00",
        "indoor": "23.00-06.00",
    },
    "targets": {
        "outdoor": ["human", "foreign_object"],
        "indoor": ["human", "foreign_object"],
    },
    "camera_overrides": {},  # legacy cam_id -> "on" | "off" | "24h" | "HH.MM-HH.MM[ repeat]" (kept synced)
    "camera_settings": {},   # cam_id -> {schedule, interval_sec, sensitivity, cooldown_min, sweep_min, targets, overlay, zone}
    "ptz_cameras": {},       # cam_id -> bool
    "baseline_notes": {},    # cam_id -> list[str]
    "schedules_once": {},    # group -> "HH.MM-HH.MM once@YYYY-MM-DD", on top of `schedules`
    "snoozed_until": {},     # cam_id -> wall time.time()
    "cf_used": {},           # {"date": "YYYY-MM-DD", "count": n} reserved CF fallback calls
}

# Vision retry delays after a failed check; after the last one only new motion retries
VISION_RETRY_DELAYS_SEC = (0.0, 60.0, 180.0, 300.0)
VISION_DEGRADED_AFTER_FAILS = 3
SEND_RETRY_LIMIT = 3
SKIP_NOTICE_AFTER_SEC = 300.0
CAMERA_PROBLEM_AFTER_COUNT = 3
ARMED_CAMERA_LIST_MAX_AGE_SEC = 60.0
CF_RESERVE_BLOCK = 10

_TIME_RANGE_RE = re.compile(
    r"^\s*(\d{1,2})[:.](\d{2})\s*(?:-|–|ถึง|to)\s*(\d{1,2})[:.](\d{2})\s*$",
    re.IGNORECASE,
)
_TIME_RANGE_WITH_REPEAT_RE = re.compile(
    r"^\s*(\d{1,2}[:.]\d{2}\s*(?:-|–|ถึง|to)\s*\d{1,2}[:.]\d{2})(?:\s+(.+?))?\s*$",
    re.IGNORECASE,
)

_WEEKDAY_CANON = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_WEEKDAY_ALIASES = {
    "mon": 0, "monday": 0, "จ": 0, "จันทร์": 0,
    "tue": 1, "tues": 1, "tuesday": 1, "อ": 1, "อังคาร": 1,
    "wed": 2, "wednesday": 2, "พ": 2, "พุธ": 2,
    "thu": 3, "thur": 3, "thurs": 3, "thursday": 3, "พฤ": 3, "พฤหัส": 3, "พฤหัสบดี": 3,
    "fri": 4, "friday": 4, "ศ": 4, "ศุกร์": 4,
    "sat": 5, "saturday": 5, "ส": 5, "เสาร์": 5,
    "sun": 6, "sunday": 6, "อา": 6, "อาทิตย์": 6,
}
_ZONE_PRESETS = {
    "left": [0, 0, 50, 100],
    "right": [50, 0, 100, 100],
    "top": [0, 0, 100, 50],
    "bottom": [0, 50, 100, 100],
    "center": [20, 20, 80, 80],
    "top-left": [0, 0, 50, 50],
    "top-right": [50, 0, 100, 50],
    "bottom-left": [0, 50, 50, 100],
    "bottom-right": [50, 50, 100, 100],
}

# Transient in-RAM watcher state (never written to disk)
_watcher_task: asyncio.Task | None = None
_prev_gray_frames: dict[str, tuple[object, float]] = {}   # cam_id -> (small_gray_frame, raw_mean)
_clear_gray_frames: dict[str, tuple[object, float]] = {}  # cam_id -> (known_empty_small_gray, raw_mean)
_camera_had_target: dict[str, bool] = {}                  # cam_id -> True when last Vision check saw target
_last_poll_ts: dict[str, float] = {}                      # cam_id -> monotonic ts of last poll
_last_sweep_ts: dict[str, float] = {}                     # cam_id -> monotonic ts
_last_alert_state: dict[tuple[str, str], dict] = {}       # (cam_id, category) -> {"ts": float, "human_count": int}
_camera_snoozed_until: dict[str, float] = {}              # cam_id -> wall time.time()
_camera_fail_backoff_until: dict[str, float] = {}         # cam_id -> monotonic ts
_camera_consec_errors: dict[str, int] = {}
_camera_blank_count: dict[str, int] = {}
_camera_problem: dict[str, str] = {}                      # cam_id -> problem already reported
_pending_vision: dict[str, dict] = {}                     # cam_id -> {"fails": int, "next": monotonic ts}
_send_fail_count: dict[str, int] = {}
_notices_sent: set[str] = set()                           # one-off monitoring notices
_skip_state: dict = {"reason": "", "since": 0.0, "since_th": ""}
_cf_restored_date: str = ""

_daily_stats: dict = {
    "date": "",
    "ticks": 0,
    "snapshots_ok": 0,
    "snapshots_err": 0,
    "motion_triggers": 0,
    "departure_skips": 0,
    "static_sweeps": 0,
    "ptz_shifts": 0,
    "vision_google": 0,
    "vision_cf": 0,
    "alerts_sent": 0,
    "last_tick_th": "",
}


def _now_bkk() -> datetime:
    return datetime.now(ZoneInfo("Asia/Bangkok"))


def _reset_daily_stats_if_needed(now_dt: datetime | None = None) -> None:
    dt = now_dt or _now_bkk()
    day_key = dt.strftime("%Y-%m-%d")
    if _daily_stats["date"] != day_key:
        _daily_stats.update({
            "date": day_key,
            "ticks": 0,
            "snapshots_ok": 0,
            "snapshots_err": 0,
            "motion_triggers": 0,
            "departure_skips": 0,
            "static_sweeps": 0,
            "ptz_shifts": 0,
            "vision_google": 0,
            "vision_cf": 0,
            "alerts_sent": 0,
            "last_tick_th": "",
        })


def parse_schedule_range(spec: str) -> tuple[int, int] | None:
    """Parses `HH.MM-HH.MM` or `HH:MM-HH:MM` (with optional repeat suffix) into `(start_minutes, end_minutes)`."""
    s = (spec or "").strip()
    m_full = _TIME_RANGE_WITH_REPEAT_RE.match(s)
    range_part = m_full.group(1) if m_full else s
    m = _TIME_RANGE_RE.match(range_part or "")
    if not m:
        return None
    sh, sm, eh, em = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
    if not (0 <= sh <= 23 and 0 <= sm <= 59 and 0 <= eh <= 24 and 0 <= em <= 59):
        return None
    if eh == 24 and em != 0:
        return None
    return sh * 60 + sm, (eh % 24) * 60 + em


def _parse_repeat_clause(repeat_raw: str | None) -> tuple[str, set[int] | None, str | None] | None:
    """
    Parses a schedule repeat suffix into `(kind, weekday_set, once_start_date_iso)`.
    Supports: `daily`, `weekdays`/`mon-fri`, `weekends`/`sat-sun`, custom days (`mon,wed,fri`),
    `once`, and anchored `once@YYYY-MM-DD`. Returns None if invalid.
    """
    r = (repeat_raw or "").strip().lower()
    if not r or r in ("daily", "everyday", "repeat", "ทุกวัน"):
        return ("daily", None, None)
    if r in ("weekdays", "weekday", "mon-fri", "workdays", "วันธรรมดา", "จ-ศ"):
        return ("weekdays", {0, 1, 2, 3, 4}, None)
    if r in ("weekends", "weekend", "sat-sun", "วันหยุด", "ส-อา"):
        return ("weekends", {5, 6}, None)
    if r in ("once", "1", "ครั้งเดียว", "norepeat", "no-repeat"):
        return ("once", None, None)
    m_once = re.match(r"^once@(\d{4}-\d{2}-\d{2})$", r)
    if m_once:
        try:
            datetime.strptime(m_once.group(1), "%Y-%m-%d")
            return ("once", None, m_once.group(1))
        except Exception:
            return None

    # Day range like `mon-thu` or comma/space-separated day list like `mon,wed,fri`
    m_rng = re.match(r"^([a-z\u0E00-\u0E7F]+)\s*[-–]\s*([a-z\u0E00-\u0E7F]+)$", r)
    if m_rng and m_rng.group(1) in _WEEKDAY_ALIASES and m_rng.group(2) in _WEEKDAY_ALIASES:
        d0 = _WEEKDAY_ALIASES[m_rng.group(1)]
        d1 = _WEEKDAY_ALIASES[m_rng.group(2)]
        days: set[int] = set()
        cur = d0
        for _ in range(7):
            days.add(cur)
            if cur == d1:
                break
            cur = (cur + 1) % 7
        return ("days", days, None)

    toks = [t.strip() for t in re.split(r"[\s,]+", r) if t.strip()]
    if toks and all(t in _WEEKDAY_ALIASES for t in toks):
        return ("days", {_WEEKDAY_ALIASES[t] for t in toks}, None)
    return None


def _compute_once_start_date_iso(start_m: int, end_m: int, now_dt: datetime) -> str:
    """Computes the YYYY-MM-DD start date of the active or next occurrence of `(start_m, end_m)`."""
    from datetime import timedelta
    cur_m = now_dt.hour * 60 + now_dt.minute
    if start_m > end_m:
        # Overnight window (e.g. 08.00-05.30): if we're in the 00:00..05:30 tail, window started yesterday
        if cur_m < end_m:
            return (now_dt.date() - timedelta(days=1)).isoformat()
        return now_dt.date().isoformat()
    # Same-day window (e.g. 08.00-18.00): if already past end_m today, target tomorrow's window
    if start_m < end_m and cur_m >= end_m:
        return (now_dt.date() + timedelta(days=1)).isoformat()
    return now_dt.date().isoformat()


def is_valid_schedule_spec(spec: str) -> bool:
    s = (spec or "").strip().lower()
    if s in ("off", "ปิด", "24h", "always", "allday", "ตลอดวัน", "24/7"):
        return True
    m_full = _TIME_RANGE_WITH_REPEAT_RE.match(s)
    if not m_full:
        return False
    if parse_schedule_range(m_full.group(1)) is None:
        return False
    return _parse_repeat_clause(m_full.group(2)) is not None


def normalize_schedule_spec(spec: str, *, now_dt: datetime | None = None) -> str:
    """Normalizes schedule string (`off`, `24h`, `HH.MM-HH.MM`, or `HH.MM-HH.MM <weekdays|weekends|days|once@YYYY-MM-DD>`)."""
    s = (spec or "").strip().lower()
    if s in ("off", "ปิด"):
        return "off"
    if s in ("24h", "always", "allday", "ตลอดวัน", "24/7"):
        return "24h"
    m_full = _TIME_RANGE_WITH_REPEAT_RE.match(s)
    if not m_full:
        return "off"
    parsed = parse_schedule_range(m_full.group(1))
    rep = _parse_repeat_clause(m_full.group(2))
    if parsed is None or rep is None:
        return "off"
    s_min, e_min = parsed
    base = f"{s_min // 60:02d}.{s_min % 60:02d}-{e_min // 60:02d}.{e_min % 60:02d}"
    kind, days, once_date = rep
    if kind == "daily":
        return base
    if kind == "weekdays":
        return f"{base} weekdays"
    if kind == "weekends":
        return f"{base} weekends"
    if kind == "days" and days:
        if days == {0, 1, 2, 3, 4, 5, 6}:
            return base
        if days == {0, 1, 2, 3, 4}:
            return f"{base} weekdays"
        if days == {5, 6}:
            return f"{base} weekends"
        ordered = ",".join(_WEEKDAY_CANON[d] for d in sorted(days))
        return f"{base} {ordered}"
    if kind == "once":
        anchor_date = once_date or _compute_once_start_date_iso(s_min, e_min, now_dt or _now_bkk())
        return f"{base} once@{anchor_date}"
    return base


def is_schedule_expired(spec: str, now_dt: datetime | None = None) -> bool:
    """Returns True when a non-repeating `once@YYYY-MM-DD` schedule window has fully ended."""
    from datetime import timedelta
    s = (spec or "").strip().lower()
    m_full = _TIME_RANGE_WITH_REPEAT_RE.match(s)
    if not m_full:
        return False
    parsed = parse_schedule_range(m_full.group(1))
    rep = _parse_repeat_clause(m_full.group(2))
    if not parsed or not rep or rep[0] != "once" or not rep[2]:
        return False
    start_m, end_m = parsed
    dt = now_dt or _now_bkk()
    tz = dt.tzinfo or ZoneInfo("Asia/Bangkok")
    start_d = datetime.strptime(rep[2], "%Y-%m-%d").date()
    end_d = start_d + timedelta(days=1) if start_m >= end_m else start_d
    end_dt = datetime(end_d.year, end_d.month, end_d.day, end_m // 60, end_m % 60, tzinfo=tz)
    return dt >= end_dt


def is_time_in_schedule(spec: str, now_dt: datetime | None = None) -> bool:
    """
    Evaluates whether `now_dt` (Asia/Bangkok) falls inside `spec`:
    - Supports overnight wrap-around (e.g. `22.00-06.00` or `08.00-05.30`).
    - Supports `daily`, `weekdays`, `weekends`, custom day lists (`mon,wed,fri`), and `once@YYYY-MM-DD`,
      anchoring overnight tails (`00:00..end`) to the start day so Friday `08.00-05.30 weekdays`
      completes cleanly at Saturday `05:30`.
    """
    from datetime import timedelta
    s = (spec or "").strip().lower()
    if s in ("", "off", "ปิด"):
        return False
    if s in ("24h", "always", "allday", "ตลอดวัน", "24/7"):
        return True
    m_full = _TIME_RANGE_WITH_REPEAT_RE.match(s)
    if not m_full:
        return False
    parsed = parse_schedule_range(m_full.group(1))
    rep = _parse_repeat_clause(m_full.group(2))
    if parsed is None or rep is None:
        return False
    start_m, end_m = parsed
    kind, days, once_date = rep
    dt = now_dt or _now_bkk()
    tz = dt.tzinfo or ZoneInfo("Asia/Bangkok")

    if kind == "once":
        anchor_iso = once_date or _compute_once_start_date_iso(start_m, end_m, dt)
        start_d = datetime.strptime(anchor_iso, "%Y-%m-%d").date()
        end_d = start_d + timedelta(days=1) if start_m >= end_m else start_d
        start_dt = datetime(start_d.year, start_d.month, start_d.day, start_m // 60, start_m % 60, tzinfo=tz)
        end_dt = datetime(end_d.year, end_d.month, end_d.day, end_m // 60, end_m % 60, tzinfo=tz)
        return start_dt <= dt < end_dt

    cur_m = dt.hour * 60 + dt.minute
    if start_m == end_m:
        in_time = True
        anchor_weekday = dt.weekday()
    elif start_m < end_m:
        in_time = start_m <= cur_m < end_m
        anchor_weekday = dt.weekday()
    else:
        if cur_m >= start_m:
            in_time = True
            anchor_weekday = dt.weekday()
        elif cur_m < end_m:
            in_time = True
            anchor_weekday = (dt.weekday() - 1) % 7
        else:
            in_time = False
            anchor_weekday = dt.weekday()

    if not in_time:
        return False
    if days is not None:
        return anchor_weekday in days
    return True


def normalize_roi_zone(raw_zone) -> list[int] | None:
    """Validates a Motion ROI zone `[x1_pct, y1_pct, x2_pct, y2_pct]` in `0..100` (returns None if invalid/full)."""
    if raw_zone is None:
        return None
    if isinstance(raw_zone, str):
        s = raw_zone.strip().lower()
        if not s or s in ("off", "clear", "full", "all", "none", "reset", "default"):
            return None
        if s in _ZONE_PRESETS:
            return list(_ZONE_PRESETS[s])
        nums = re.findall(r"\d+", s)
        if len(nums) != 4:
            return None
        vals = [int(n) for n in nums]
    elif isinstance(raw_zone, (list, tuple)) and len(raw_zone) == 4:
        try:
            vals = [int(round(float(v))) for v in raw_zone]
        except Exception:
            return None
    else:
        return None

    x1, y1, x2, y2 = [max(0, min(100, v)) for v in vals]
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    if (x2 - x1) < 8 or (y2 - y1) < 8:
        return None
    if x1 == 0 and y1 == 0 and x2 == 100 and y2 == 100:
        return None
    return [x1, y1, x2, y2]


def normalize_watch_config(raw: dict | None) -> dict:
    """Returns a complete, validated watch configuration dict with safe defaults & per-camera overrides."""
    cfg = copy.deepcopy(DEFAULT_WATCH_CONFIG)
    if not isinstance(raw, dict):
        return cfg

    mode = str(raw.get("mode") or "off").strip().lower()
    if mode in VALID_WATCH_MODES:
        cfg["mode"] = mode

    try:
        # -1 = owner cleared the channel, so the env fallback stays off too
        cfg["alert_channel_id"] = max(-1, int(raw.get("alert_channel_id") or 0))
    except Exception:
        cfg["alert_channel_id"] = 0

    try:
        cfg["interval_sec"] = max(MIN_WATCH_INTERVAL_SEC, min(MAX_WATCH_INTERVAL_SEC, int(raw.get("interval_sec") or 60)))
    except Exception:
        cfg["interval_sec"] = 60

    try:
        cfg["cooldown_min"] = max(1, min(60, int(raw.get("cooldown_min") or 5)))
    except Exception:
        cfg["cooldown_min"] = 5

    try:
        raw_sw = raw.get("sweep_min")
        cfg["sweep_min"] = 0 if raw_sw == 0 else max(0, min(240, int(30 if raw_sw is None else raw_sw)))
    except Exception:
        cfg["sweep_min"] = 30

    sens = str(raw.get("sensitivity") or "normal").strip().lower()
    if sens in VALID_SENSITIVITIES:
        cfg["sensitivity"] = sens

    prov = str(raw.get("provider") or "auto").strip().lower()
    if prov in VALID_PROVIDERS:
        cfg["provider"] = prov

    try:
        cfg["cf_daily_cap"] = max(
            0, min(1000, int(raw.get("cf_daily_cap") if raw.get("cf_daily_cap") is not None else 250))
        )
    except Exception:
        cfg["cf_daily_cap"] = 250

    if "overlay" in raw:
        cfg["overlay"] = bool(raw.get("overlay"))

    if isinstance(raw.get("schedules"), dict):
        for grp in VALID_CAMERA_GROUPS:
            val = str(raw["schedules"].get(grp) or "").strip()
            if val and is_valid_schedule_spec(val):
                cfg["schedules"][grp] = normalize_schedule_spec(val)

    if isinstance(raw.get("targets"), dict):
        for grp in VALID_CAMERA_GROUPS:
            t_list = raw["targets"].get(grp)
            if isinstance(t_list, list):
                clean_t = [str(x).strip().lower() for x in t_list if str(x).strip().lower() in VALID_WATCH_TARGETS]
                if clean_t:
                    cfg["targets"][grp] = list(dict.fromkeys(clean_t))

    # Merge legacy `camera_overrides` and rich `camera_settings` seamlessly
    clean_ov: dict[str, str] = {}
    if isinstance(raw.get("camera_overrides"), dict):
        for cid, val in raw["camera_overrides"].items():
            s_cid = str(cid or "").strip()
            s_val = str(val or "").strip().lower()
            if s_cid and (s_val in ("on", "off", "24h") or is_valid_schedule_spec(s_val)):
                clean_ov[s_cid] = s_val if s_val in ("on", "off", "24h") else normalize_schedule_spec(s_val)

    clean_cs: dict[str, dict] = {}
    if isinstance(raw.get("camera_settings"), dict):
        for cid, entry in raw["camera_settings"].items():
            s_cid = str(cid or "").strip()
            if not s_cid or not isinstance(entry, dict):
                continue
            c_out: dict = {}
            if "schedule" in entry:
                sv = str(entry.get("schedule") or "").strip().lower()
                if sv in ("on", "off", "24h") or is_valid_schedule_spec(sv):
                    norm_sv = sv if sv in ("on", "off", "24h") else normalize_schedule_spec(sv)
                    c_out["schedule"] = norm_sv
                    clean_ov[s_cid] = norm_sv
            if "interval_sec" in entry and entry["interval_sec"] is not None:
                try:
                    c_out["interval_sec"] = max(MIN_WATCH_INTERVAL_SEC, min(MAX_WATCH_INTERVAL_SEC, int(entry["interval_sec"])))
                except Exception:
                    pass
            if "sensitivity" in entry:
                sv_s = str(entry.get("sensitivity") or "").strip().lower()
                if sv_s in VALID_SENSITIVITIES:
                    c_out["sensitivity"] = sv_s
            if "cooldown_min" in entry and entry["cooldown_min"] is not None:
                try:
                    c_out["cooldown_min"] = max(1, min(60, int(entry["cooldown_min"])))
                except Exception:
                    pass
            if "sweep_min" in entry and entry["sweep_min"] is not None:
                try:
                    r_sw = entry["sweep_min"]
                    c_out["sweep_min"] = 0 if r_sw == 0 else max(0, min(240, int(r_sw)))
                except Exception:
                    pass
            if isinstance(entry.get("targets"), list):
                ct = [str(x).strip().lower() for x in entry["targets"] if str(x).strip().lower() in VALID_WATCH_TARGETS]
                if ct:
                    c_out["targets"] = list(dict.fromkeys(ct))
            if "overlay" in entry and entry["overlay"] is not None:
                c_out["overlay"] = bool(entry["overlay"])
            if "zone" in entry:
                nz = normalize_roi_zone(entry.get("zone"))
                if nz is not None:
                    c_out["zone"] = nz
            if c_out:
                clean_cs[s_cid] = c_out

    # Ensure every legacy `camera_overrides` entry is mirrored in `camera_settings`
    for s_cid, ov_v in clean_ov.items():
        clean_cs.setdefault(s_cid, {})["schedule"] = ov_v

    cfg["camera_overrides"] = clean_ov
    cfg["camera_settings"] = clean_cs

    if isinstance(raw.get("ptz_cameras"), dict):
        cfg["ptz_cameras"] = {
            str(cid).strip(): bool(flag)
            for cid, flag in raw["ptz_cameras"].items()
            if str(cid).strip()
        }

    if isinstance(raw.get("baseline_notes"), dict):
        clean_bn = {}
        for cid, notes in raw["baseline_notes"].items():
            s_cid = str(cid or "").strip()
            if s_cid and isinstance(notes, list):
                cleaned = [str(n).strip()[:120] for n in notes if str(n or "").strip()]
                if cleaned:
                    clean_bn[s_cid] = cleaned[-10:]
        cfg["baseline_notes"] = clean_bn

    if isinstance(raw.get("schedules_once"), dict):
        for grp in VALID_CAMERA_GROUPS:
            val = str(raw["schedules_once"].get(grp) or "").strip()
            if val and is_valid_schedule_spec(val):
                cfg["schedules_once"][grp] = normalize_schedule_spec(val)

    if isinstance(raw.get("snoozed_until"), dict):
        for cid, ts in raw["snoozed_until"].items():
            try:
                cfg["snoozed_until"][str(cid)] = float(ts)
            except (TypeError, ValueError):
                pass

    cf_used = raw.get("cf_used")
    if isinstance(cf_used, dict):
        try:
            cfg["cf_used"] = {"date": str(cf_used.get("date") or ""), "count": max(0, int(cf_used.get("count") or 0))}
        except (TypeError, ValueError):
            pass

    return cfg


def get_watch_config() -> dict:
    try:
        from user_memory import get_protect_config
        p_cfg = get_protect_config()
        return normalize_watch_config(p_cfg.get("watch") if isinstance(p_cfg, dict) else None)
    except Exception:
        return copy.deepcopy(DEFAULT_WATCH_CONFIG)


async def save_watch_config(watch_cfg: dict) -> dict:
    from user_memory import get_protect_config, save_protect_config

    clean = normalize_watch_config(watch_cfg)
    full_cfg = get_protect_config()
    if not isinstance(full_cfg, dict):
        full_cfg = {"groups": {}, "aliases": {}}
    full_cfg["watch"] = clean
    await save_protect_config(full_cfg)
    return clean


async def update_watch_config(mutate) -> dict:
    """
    Applies one change to the latest saved config. There is no await between the read and the
    assignment inside `save_protect_config`, so concurrent changes cannot be overwritten.
    """
    cfg = get_watch_config()
    mutate(cfg)
    return await save_watch_config(cfg)


def _restore_snoozes(watch_cfg: dict) -> None:
    now_wall = time.time()
    for cid, until in (watch_cfg.get("snoozed_until") or {}).items():
        if until > now_wall:
            _camera_snoozed_until[cid] = max(until, _camera_snoozed_until.get(cid, 0.0))


async def _set_snooze(cam_ids: list[str], until: float | None) -> None:
    for cid in cam_ids:
        if until is None:
            _camera_snoozed_until.pop(cid, None)
        else:
            _camera_snoozed_until[cid] = until

    def _apply(cfg: dict) -> None:
        now_wall = time.time()
        saved = {c: t for c, t in (cfg.get("snoozed_until") or {}).items() if t > now_wall}
        for cid in cam_ids:
            if until is None:
                saved.pop(cid, None)
            else:
                saved[cid] = until
        cfg["snoozed_until"] = saved

    try:
        await update_watch_config(_apply)
    except Exception as e:
        api_log(f"ProtectWatch -> could not persist snooze: {str(e)[:120]}")


def _group_schedule_active(watch_cfg: dict, grp: str, sched: str, now_dt: datetime | None) -> bool:
    once = (watch_cfg.get("schedules_once") or {}).get(grp)
    if once and is_time_in_schedule(once, now_dt):
        return True
    return is_time_in_schedule(sched, now_dt)


def is_camera_ptz(cam: dict, watch_cfg: dict) -> bool:
    cid = str(cam.get("id") or "")
    ptz_map = watch_cfg.get("ptz_cameras") or {}
    if cid in ptz_map:
        return bool(ptz_map[cid])
    return bool(cam.get("is_ptz"))


def get_effective_camera_settings(cam: dict, watch_cfg: dict) -> dict:
    """
    Resolves effective settings for `cam` via inheritance:
    Per-Camera (`camera_settings[cam_id]`) -> Group (`outdoor`/`indoor`) -> Global default.
    """
    cid = str(cam.get("id") or "")
    grp = str(cam.get("group") or "unassigned").lower()
    grp_key = "indoor" if grp == "indoor" else "outdoor"
    cs = dict((watch_cfg.get("camera_settings") or {}).get(cid) or {})
    legacy_ov = (watch_cfg.get("camera_overrides") or {}).get(cid)
    if "schedule" not in cs and legacy_ov:
        cs["schedule"] = legacy_ov

    sched_override = cs.get("schedule")
    eff_targets = list(cs["targets"]) if cs.get("targets") else list((watch_cfg.get("targets") or {}).get(grp_key) or ("human", "foreign_object"))
    return {
        "schedule": sched_override,
        "interval_sec": int(cs["interval_sec"]) if "interval_sec" in cs else int(watch_cfg.get("interval_sec") or 60),
        "sensitivity": str(cs["sensitivity"]) if "sensitivity" in cs else str(watch_cfg.get("sensitivity") or "normal"),
        "cooldown_min": int(cs["cooldown_min"]) if "cooldown_min" in cs else int(watch_cfg.get("cooldown_min") or 5),
        "sweep_min": int(cs["sweep_min"]) if "sweep_min" in cs else int(watch_cfg.get("sweep_min") or 0),
        "targets": eff_targets,
        "overlay": bool(cs["overlay"]) if "overlay" in cs else bool(watch_cfg.get("overlay", True)),
        "zone": normalize_roi_zone(cs.get("zone")),
        "is_ptz": is_camera_ptz(cam, watch_cfg),
        "overrides_set": set(cs.keys()),
    }


def prune_expired_once_schedules(watch_cfg: dict, now_dt: datetime | None = None) -> bool:
    """Removes any expired `once@YYYY-MM-DD` camera/group schedules cleanly. Returns True if modified."""
    dt = now_dt or _now_bkk()
    changed = False
    cs_map = watch_cfg.get("camera_settings") or {}
    ov_map = watch_cfg.get("camera_overrides") or {}
    for cid in list(cs_map.keys()):
        sched = (cs_map.get(cid) or {}).get("schedule")
        if sched and is_schedule_expired(sched, dt):
            cs_map[cid].pop("schedule", None)
            if not cs_map[cid]:
                cs_map.pop(cid, None)
            ov_map.pop(cid, None)
            changed = True
    for cid in list(ov_map.keys()):
        if is_schedule_expired(ov_map[cid], dt):
            ov_map.pop(cid, None)
            changed = True
    scheds = watch_cfg.get("schedules") or {}
    for grp in VALID_CAMERA_GROUPS:
        val = scheds.get(grp)
        if val and is_schedule_expired(val, dt):
            scheds[grp] = DEFAULT_WATCH_CONFIG["schedules"][grp]
            changed = True
    once_map = watch_cfg.get("schedules_once") or {}
    for grp in list(once_map.keys()):
        if is_schedule_expired(once_map[grp], dt):
            once_map.pop(grp, None)
            changed = True
    return changed


def is_camera_armed_now(cam: dict, watch_cfg: dict, now_dt: datetime | None = None) -> tuple[bool, str]:
    """
    Determines whether `cam` should be monitored right now under `watch_cfg`.
    Returns `(is_armed, reason_tag)`.
    """
    mode = str(watch_cfg.get("mode") or "off").lower()
    if mode == "off":
        return False, "mode=off"

    cid = str(cam.get("id") or "")
    grp = str(cam.get("group") or "unassigned").lower()
    cs_entry = (watch_cfg.get("camera_settings") or {}).get(cid) or {}
    ov = cs_entry.get("schedule") or (watch_cfg.get("camera_overrides") or {}).get(cid)

    if ov == "off":
        return False, "override=off"
    if ov == "24h":
        return True, "override=24h"
    if ov and ov != "on":
        if is_schedule_expired(ov, now_dt):
            ov = None  # Expired `once` falls back cleanly to group/global schedule
        else:
            active = is_time_in_schedule(ov, now_dt)
            return active, f"override={ov}"

    schedules = watch_cfg.get("schedules") or {}
    if mode == "away":
        if grp in ("outdoor", "indoor") or ov == "on":
            return True, "mode=away(24h)"
        return False, "unassigned"

    if mode == "home":
        if grp == "outdoor":
            sched = schedules.get("outdoor") or "22.00-06.00"
            return _group_schedule_active(watch_cfg, "outdoor", sched, now_dt), f"home/outdoor({sched})"
        if grp == "indoor":
            return False, "home/indoor=off"
        if ov == "on":
            sched = schedules.get("outdoor") or "22.00-06.00"
            return _group_schedule_active(watch_cfg, "outdoor", sched, now_dt), "override=on"
        return False, "unassigned"

    if mode == "night":
        if grp == "outdoor":
            sched = schedules.get("outdoor") or "22.00-06.00"
            return _group_schedule_active(watch_cfg, "outdoor", sched, now_dt), f"night/outdoor({sched})"
        if grp == "indoor":
            sched = schedules.get("indoor") or "23.00-06.00"
            return _group_schedule_active(watch_cfg, "indoor", sched, now_dt), f"night/indoor({sched})"
        if ov == "on":
            sched = schedules.get("outdoor") or "22.00-06.00"
            return _group_schedule_active(watch_cfg, "outdoor", sched, now_dt), "override=on"
        return False, "unassigned"

    return False, "unknown_mode"

# ==============================================================================
# LAYER 1: OPENCV (WITH PILLOW FALLBACK) MOTION GATE + TOP-LEFT OSD MASK + ROI + CLEAR SCENE
# ==============================================================================
def _decode_masked_small_gray_sync(jpeg_bytes: bytes) -> tuple[object | None, float, float]:
    """
    Decodes JPEG to a compact `320x180` grayscale frame (`~57 KB`), computes raw mean/std
    (for blank & IR lighting-jump guards), and zeroes out:
      - Top-left corner (`y < 18, x < 116`, ~10% x 36%): ticking timestamps on TP-Link VIGI
        & Reolink Doorbell while keeping top-center/top-right doorway zones completely unmasked.
      - Bottom-right corner (`y >= 152, x >= 210`): static camera name watermark.
    Returns `(gray_frame_or_None, raw_mean, raw_std)`.
    """
    try:
        import cv2
        import numpy as np

        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if gray is not None and gray.size > 0:
            small = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
            raw_mean = float(np.mean(small))
            raw_std = float(np.std(small))
            small[0:18, 0:116] = 0
            small[152:180, 210:320] = 0
            return small, raw_mean, raw_std
    except Exception:
        pass

    try:
        from PIL import Image, ImageDraw, ImageStat

        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            small = im.convert("L").resize((320, 180))
            stat = ImageStat.Stat(small)
            raw_mean = float(stat.mean[0]) if stat.mean else 0.0
            raw_std = float(stat.stddev[0]) if stat.stddev else 0.0
            dr = ImageDraw.Draw(small)
            dr.rectangle([0, 0, 115, 17], fill=0)
            dr.rectangle([210, 152, 320, 180], fill=0)
            return small, raw_mean, raw_std
    except Exception:
        return None, 0.0, 0.0


def _compute_pair_diff_metrics_sync(
    cur_frame: object,
    ref_frame: object,
    *,
    roi_zone: list[int] | None = None,
) -> tuple[float, float, list[int] | None, bool]:
    """
    Luminance-normalized diff between two `320x180` masked grayscale frames strictly inside
    `roi_zone` (or full frame minus top-left clock & bottom-right watermark).
    Returns `(changed_pct, largest_blob_pct, motion_box_2d, ok)`.
    """
    norm_zone = normalize_roi_zone(roi_zone)
    try:
        import cv2
        import numpy as np

        if isinstance(cur_frame, np.ndarray) and isinstance(ref_frame, np.ndarray):
            cur_f = cur_frame.astype(np.float32)
            ref_f = ref_frame.astype(np.float32)
            if norm_zone is not None:
                zx1 = max(0, min(319, int(round((norm_zone[0] / 100.0) * 320))))
                zy1 = max(0, min(179, int(round((norm_zone[1] / 100.0) * 180))))
                zx2 = max(zx1 + 1, min(320, int(round((norm_zone[2] / 100.0) * 320))))
                zy2 = max(zy1 + 1, min(180, int(round((norm_zone[3] / 100.0) * 180))))
                mask = np.zeros((180, 320), dtype=bool)
                mask[zy1:zy2, zx1:zx2] = True
            else:
                mask = np.ones((180, 320), dtype=bool)
            mask[0:18, 0:116] = False
            mask[152:180, 210:320] = False
            active_px = int(np.count_nonzero(mask))
            if active_px < 160:
                mask = np.ones((180, 320), dtype=bool)
                mask[0:18, 0:116] = False
                mask[152:180, 210:320] = False
                active_px = int(np.count_nonzero(mask))
            active_area = float(max(1, active_px))

            c_mean = float(np.mean(cur_f[mask]))
            r_mean = float(np.mean(ref_f[mask]))
            if abs(c_mean - r_mean) > 1.0:
                cur_norm = np.clip(cur_f - (c_mean - r_mean), 0, 255).astype(np.uint8)
            else:
                cur_norm = cur_frame.copy()
            cur_norm[~mask] = 0
            ref_u8 = ref_frame.copy()
            ref_u8[~mask] = 0

            blur_cur = cv2.GaussianBlur(cur_norm, (5, 5), 0)
            blur_ref = cv2.GaussianBlur(ref_u8, (5, 5), 0)
            diff = cv2.absdiff(blur_cur, blur_ref)
            _, thresh = cv2.threshold(diff, 24, 255, cv2.THRESH_BINARY)
            thresh[~mask] = 0

            changed_px = int(cv2.countNonZero(thresh))
            changed_pct = round((changed_px / active_area) * 100.0, 2)
            largest_blob_pct = 0.0
            motion_box_2d: list[int] | None = None
            if changed_px > 0:
                num_lbl, _, stats, _ = cv2.connectedComponentsWithStats(thresh, connectivity=8)
                if num_lbl > 1:
                    areas = stats[1:, cv2.CC_STAT_AREA]
                    best_idx = int(np.argmax(areas)) + 1
                    max_area = int(stats[best_idx, cv2.CC_STAT_AREA])
                    largest_blob_pct = round((max_area / active_area) * 100.0, 2)
                    bx = int(stats[best_idx, cv2.CC_STAT_LEFT])
                    by = int(stats[best_idx, cv2.CC_STAT_TOP])
                    bw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
                    bh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
                    motion_box_2d = [
                        max(0, min(1000, int(round((by / 180.0) * 1000)))),
                        max(0, min(1000, int(round((bx / 320.0) * 1000)))),
                        max(0, min(1000, int(round(((by + bh) / 180.0) * 1000)))),
                        max(0, min(1000, int(round(((bx + bw) / 320.0) * 1000)))),
                    ]
            return changed_pct, largest_blob_pct, motion_box_2d, True
    except Exception:
        pass

    try:
        from PIL import ImageChops, ImageFilter

        if norm_zone is not None:
            zx1 = max(0, min(319, int(round((norm_zone[0] / 100.0) * 320))))
            zy1 = max(0, min(179, int(round((norm_zone[1] / 100.0) * 180))))
            zx2 = max(zx1 + 4, min(320, int(round((norm_zone[2] / 100.0) * 320))))
            zy2 = max(zy1 + 4, min(180, int(round((norm_zone[3] / 100.0) * 180))))
            b1 = cur_frame.crop((zx1, zy1, zx2, zy2)).filter(ImageFilter.GaussianBlur(radius=1.5))
            b2 = ref_frame.crop((zx1, zy1, zx2, zy2)).filter(ImageFilter.GaussianBlur(radius=1.5))
            active_area = float(max(1, (zx2 - zx1) * (zy2 - zy1)))
        else:
            b1 = cur_frame.filter(ImageFilter.GaussianBlur(radius=1.5))
            b2 = ref_frame.filter(ImageFilter.GaussianBlur(radius=1.5))
            active_area = float((320 * 180) - (18 * 116) - (110 * 28))
        diff_im = ImageChops.difference(b1, b2)
        hist = diff_im.histogram()
        changed_px = sum(hist[26:]) if len(hist) >= 256 else 0
        changed_pct = round((changed_px / active_area) * 100.0, 2)
        return changed_pct, changed_pct, None, True
    except Exception:
        return 0.0, 0.0, None, False


def analyze_motion_diff_sync(
    cam_id: str,
    jpeg_bytes: bytes,
    *,
    cam_group: str = "outdoor",
    sensitivity: str = "normal",
    is_ptz: bool = False,
    roi_zone: list[int] | None = None,
) -> dict:
    """
    Compares `jpeg_bytes` against the previous in-RAM `320x180` grayscale frame for `cam_id`
    (respecting optional per-camera `roi_zone` and empty-scene departure-ghost filtering).
    Returns:
      `status`: `"baseline_init" | "blank" | "lighting_shift" | "ptz_shift" | "departure_clear" | "motion" | "still" | "decode_error"`
      `has_motion`: bool
      `changed_pct`: float
      `largest_blob_pct`: float
      `luma_delta`: float
    """
    cur_frame, raw_mean, raw_std = _decode_masked_small_gray_sync(jpeg_bytes)
    if cur_frame is None:
        return {
            "status": "decode_error",
            "has_motion": False,
            "changed_pct": 0.0,
            "largest_blob_pct": 0.0,
            "luma_delta": 0.0,
        }

    if raw_std < 2.5:
        return {
            "status": "blank",
            "has_motion": False,
            "changed_pct": 0.0,
            "largest_blob_pct": 0.0,
            "luma_delta": 0.0,
        }

    prev_entry = _prev_gray_frames.get(cam_id)
    _prev_gray_frames[cam_id] = (cur_frame, raw_mean)
    if prev_entry is None:
        _clear_gray_frames[cam_id] = (cur_frame, raw_mean)
        _camera_had_target[cam_id] = False
        return {
            "status": "baseline_init",
            "has_motion": False,
            "changed_pct": 0.0,
            "largest_blob_pct": 0.0,
            "luma_delta": 0.0,
        }

    prev_frame, prev_mean = prev_entry
    luma_delta = abs(raw_mean - prev_mean)
    if luma_delta > 35.0:
        _clear_gray_frames[cam_id] = (cur_frame, raw_mean)
        _camera_had_target[cam_id] = False
        return {
            "status": "lighting_shift",
            "has_motion": False,
            "changed_pct": 0.0,
            "largest_blob_pct": 0.0,
            "luma_delta": round(luma_delta, 1),
        }

    grp_key = "indoor" if cam_group == "indoor" else "outdoor"
    sens_key = sensitivity if sensitivity in VALID_SENSITIVITIES else "normal"
    min_changed_pct, min_blob_pct = MOTION_THRESHOLDS[grp_key][sens_key]

    changed_pct, largest_blob_pct, motion_box_2d, ok = _compute_pair_diff_metrics_sync(
        cur_frame, prev_frame, roi_zone=roi_zone
    )
    if not ok:
        return {
            "status": "decode_error",
            "has_motion": False,
            "changed_pct": 0.0,
            "largest_blob_pct": 0.0,
            "luma_delta": round(luma_delta, 1),
        }

    if is_ptz and changed_pct >= 50.0:
        _clear_gray_frames.pop(cam_id, None)
        _camera_had_target[cam_id] = False
        return {
            "status": "ptz_shift",
            "has_motion": False,
            "changed_pct": changed_pct,
            "largest_blob_pct": largest_blob_pct,
            "luma_delta": round(luma_delta, 1),
        }

    triggered = bool(changed_pct >= min_changed_pct and largest_blob_pct >= min_blob_pct)

    # Feature 1 — Empty-Scene Background Reference ("No Departure Ghosts"):
    # If the previous Vision check saw a target and the new frame triggers motion ONLY because
    # that target left (matching the last verified empty scene), skip the redundant Vision call!
    if triggered and _camera_had_target.get(cam_id):
        clear_entry = _clear_gray_frames.get(cam_id)
        if clear_entry is not None:
            clear_frame, clear_mean = clear_entry
            if abs(raw_mean - clear_mean) <= 25.0:
                c_chg, c_blob, _, c_ok = _compute_pair_diff_metrics_sync(
                    cur_frame, clear_frame, roi_zone=roi_zone
                )
                if c_ok and not (c_chg >= min_changed_pct and c_blob >= min_blob_pct):
                    _camera_had_target[cam_id] = False
                    _clear_gray_frames[cam_id] = (cur_frame, raw_mean)
                    return {
                        "status": "departure_clear",
                        "has_motion": False,
                        "changed_pct": changed_pct,
                        "largest_blob_pct": largest_blob_pct,
                        "clear_diff_pct": c_chg,
                        "luma_delta": round(luma_delta, 1),
                        "motion_box_2d": motion_box_2d,
                    }
    elif not triggered and not _camera_had_target.get(cam_id):
        # Gradually track natural daylight drift on confirmed empty scenes
        _clear_gray_frames[cam_id] = (cur_frame, raw_mean)

    return {
        "status": "motion" if triggered else "still",
        "has_motion": triggered,
        "changed_pct": changed_pct,
        "largest_blob_pct": largest_blob_pct,
        "luma_delta": round(luma_delta, 1),
        "motion_box_2d": motion_box_2d,
    }

# ==============================================================================
# LAYER 2: GEMMA 4 STRUCTURED JSON DETECTOR + FAST CLOUDFLARE FAILOVER
# ==============================================================================
def _build_detection_prompt(
    cam: dict,
    *,
    is_ptz: bool,
    baseline_notes: list[str],
    check_kind: str = "motion",
) -> str:
    zone = GROUP_LABELS_TH.get(cam.get("group", "unassigned"), cam.get("group", "unassigned"))
    lines = [
        f"You are a precision home security Vision AI inspecting a camera snapshot from '{cam['name']}' (Zone: {zone}, Check: {check_kind}).",
        "Analyze ONLY what is clearly visible in the pixels—never hallucinate or invent people or objects.",
    ]
    if is_ptz:
        lines.append(
            "IMPORTANT (PTZ CAMERA): This camera can pan/tilt/zoom. Ignore shifted background scenery, neighboring houses, "
            "or normal street traffic outside the property wall. Focus on humans/intruders and clearly abnormal objects inside the property."
        )
    if baseline_notes:
        notes_str = "; ".join(baseline_notes[-8:])
        lines.append(
            f"KNOWN NORMAL BASELINE (do NOT flag these as foreign_object_detected): {notes_str}"
        )
    lines.append(
        "Return ONLY valid compact JSON with these exact keys (no markdown fences, no extra prose):\n"
        "{\n"
        '  "human_detected": true/false,\n'
        '  "human_count": integer (0 if none),\n'
        '  "foreign_object_detected": true/false (unusual/new object, package, open gate/door, tampered item not in baseline),\n'
        '  "vehicle_detected": true/false (new or moving car/motorcycle inside or right at the entrance, ignoring known baseline cars),\n'
        '  "animal_detected": true/false,\n'
        '  "alert_categories": ["human" | "foreign_object" | "vehicle" | "animal"],\n'
        '  "severity": "none" | "low" | "medium" | "high",\n'
        '  "summary_th": "สรุปสั้นๆ 1-2 ประโยคถึงสิ่งที่เห็นในภาพนี้จริง ด้วยภาษาพูดธรรมชาติของยูกิโนะ (สุภาพ คมคาย ลงท้ายค่ะ/นะคะ ไม่ใช้ภาษาทางการแบบรายงาน รปภ. และไม่ใส่อิโมจิ)",\n'
        '  "objects_seen": ["short English/Thai tags of key visible non-human objects"],\n'
        '  "detections": [{"label": "human|foreign_object|vehicle|animal", "confidence": 0.0-1.0, "box_2d": [ymin, xmin, ymax, xmax]}] (0-1000 normalized tight bounding boxes for detected targets; empty [] if none)\n'
        "}"
    )
    return "\n".join(lines)


OVERLAY_UNIFI_BLUE = (60, 180, 255)       # UniFi Protect sky-blue corners
OVERLAY_UNIFI_PILL_BG = (52, 164, 242, 218)  # Semi-transparent UniFi Protect blue badge
OVERLAY_UNIFI_CORNER_RGBA = (72, 188, 255, 232)
OVERLAY_BOX_COLORS = {
    "human": OVERLAY_UNIFI_BLUE,
    "foreign_object": OVERLAY_UNIFI_BLUE,
    "vehicle": OVERLAY_UNIFI_BLUE,
    "animal": OVERLAY_UNIFI_BLUE,
}
OVERLAY_LABEL_NAMES = {
    "human": "Human",
    "foreign_object": "Object",
    "vehicle": "Vehicle",
    "animal": "Animal",
}
_DET_LABEL_ALIASES = {
    "human": "human",
    "person": "human",
    "people": "human",
    "man": "human",
    "woman": "human",
    "intruder": "human",
    "foreign_object": "foreign_object",
    "object": "foreign_object",
    "package": "foreign_object",
    "parcel": "foreign_object",
    "box": "foreign_object",
    "bag": "foreign_object",
    "vehicle": "vehicle",
    "car": "vehicle",
    "truck": "vehicle",
    "motorcycle": "vehicle",
    "motorbike": "vehicle",
    "bike": "vehicle",
    "animal": "animal",
    "dog": "animal",
    "cat": "animal",
    "bird": "animal",
    "pet": "animal",
}


def _normalize_detection_boxes(raw_dets, allowed_categories: set[str] | None = None) -> list[dict]:
    """Validates and normalizes `detections` entries (`label`, `confidence`, `box_2d` in 0-1000)."""
    if not isinstance(raw_dets, list):
        return []
    out: list[dict] = []
    for item in raw_dets[:6]:
        if not isinstance(item, dict):
            continue
        raw_lbl = str(item.get("label") or item.get("category") or "").strip().lower()
        norm_lbl = _DET_LABEL_ALIASES.get(raw_lbl, "")
        if not norm_lbl or (allowed_categories is not None and norm_lbl not in allowed_categories):
            continue
        raw_box = item.get("box_2d")
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
            continue
        try:
            y1, x1, y2, x2 = [int(round(float(v))) for v in raw_box]
        except Exception:
            continue
        y1 = max(0, min(1000, y1))
        x1 = max(0, min(1000, x1))
        y2 = max(0, min(1000, y2))
        x2 = max(0, min(1000, x2))
        if y2 <= y1 or x2 <= x1:
            continue
        # Reject tiny noise (<0.8%) or lazy full-frame boxes (>96% x >96%); keeps distant pedestrians on 640x360!
        if (y2 - y1) < 8 or (x2 - x1) < 8:
            continue
        if (y2 - y1) > 960 and (x2 - x1) > 960:
            continue
        conf = None
        if item.get("confidence") is not None:
            try:
                c_val = float(item["confidence"])
                if c_val > 1.0 and c_val <= 100.0:
                    c_val /= 100.0
                conf = round(max(0.0, min(1.0, c_val)), 2)
            except Exception:
                conf = None
        out.append({
            "label": norm_lbl,
            "confidence": conf,
            "box_2d": [y1, x1, y2, x2],
            "source": "vision",
        })
    return out


def _draw_unifi_category_icon(overlay_im, lbl_key: str, ix: int, iy: int, size: int) -> None:
    """
    Draws a crisp 3x supersampled minimal white vector icon inside the UniFi Protect-style blue pill,
    staying proportional and sharp at both 640x360 (12px) and 2K (20px+).
    """
    from PIL import Image, ImageDraw

    s = max(10, int(size))
    scale = 3
    ss = s * scale
    icon_canvas = Image.new("RGBA", (ss, ss), (0, 0, 0, 0))
    idraw = ImageDraw.Draw(icon_canvas)
    white = (255, 255, 255, 255)
    cx = ss // 2
    lw = max(3, int(round(ss * 0.11)))

    if lbl_key == "human":
        # Clean proportional walking-person silhouette
        hr = max(3, int(round(ss * 0.145)))
        hy = int(round(ss * 0.19))
        idraw.ellipse([cx - hr, hy - hr, cx + hr, hy + hr], fill=white)
        neck_y = int(round(ss * 0.37))
        hip_y = int(round(ss * 0.65))
        foot_y = int(round(ss * 0.94))
        # Torso
        idraw.line([cx, neck_y, cx, hip_y], fill=white, width=max(4, int(round(ss * 0.16))))
        # Arms
        arm_y = int(round(ss * 0.44))
        arm_dx = int(round(ss * 0.27))
        idraw.line([cx - arm_dx, arm_y + int(round(ss * 0.11)), cx, arm_y, cx + arm_dx, arm_y + int(round(ss * 0.11))], fill=white, width=lw)
        # Stride legs
        leg_dx = int(round(ss * 0.23))
        idraw.line([cx, hip_y, cx - leg_dx, foot_y], fill=white, width=lw)
        idraw.line([cx, hip_y, cx + leg_dx, foot_y], fill=white, width=lw)
    elif lbl_key == "vehicle":
        top_y = int(round(ss * 0.22))
        mid_y = int(round(ss * 0.48))
        bot_y = int(round(ss * 0.76))
        idraw.polygon(
            [(int(ss * 0.14), mid_y), (int(ss * 0.26), top_y), (int(ss * 0.74), top_y), (int(ss * 0.86), mid_y)],
            fill=white,
        )
        idraw.rectangle([int(ss * 0.08), mid_y, int(ss * 0.92), bot_y], fill=white)
        wr = max(3, int(round(ss * 0.11)))
        idraw.ellipse([int(ss * 0.16), bot_y - wr, int(ss * 0.16) + wr * 2, bot_y + wr], fill=white)
        idraw.ellipse([int(ss * 0.84) - wr * 2, bot_y - wr, int(ss * 0.84), bot_y + wr], fill=white)
    elif lbl_key == "animal":
        pr = max(4, int(round(ss * 0.20)))
        py = int(round(ss * 0.67))
        idraw.ellipse([cx - pr, py - pr, cx + pr, py + pr], fill=white)
        tr = max(2, int(round(ss * 0.11)))
        for dx, dy in ((-int(round(ss * 0.27)), -int(round(ss * 0.20))), (0, -int(round(ss * 0.32))), (int(round(ss * 0.27)), -int(round(ss * 0.20)))):
            tx, ty = cx + dx, py + dy
            idraw.ellipse([tx - tr, ty - tr, tx + tr, ty + tr], fill=white)
    else:
        pad = max(3, int(round(ss * 0.12)))
        idraw.rectangle([pad, pad, ss - pad, ss - pad], outline=white, width=lw)
        idraw.line([pad, ss // 2, ss - pad, ss // 2], fill=white, width=max(2, lw - 1))

    resampling = getattr(Image, "Resampling", Image)
    icon_small = icon_canvas.resize((s, s), resampling.LANCZOS)
    icon_canvas.close()
    overlay_im.alpha_composite(icon_small, (int(ix), int(iy)))
    icon_small.close()


def _draw_unifi_corner_brackets(draw, x1: int, y1: int, x2: int, y2: int, color_rgba: tuple[int, int, int, int], stroke_w: int) -> None:
    """Draws UniFi Protect-style L-shaped corner brackets at all 4 corners of a detection box."""
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    arm_x = max(8, min(34, int(round(bw * 0.24)), max(6, bw // 3)))
    arm_y = max(8, min(34, int(round(bh * 0.24)), max(6, bh // 3)))
    w = max(2, int(stroke_w))

    # Top-left corner
    draw.rectangle([x1, y1, x1 + arm_x, y1 + w - 1], fill=color_rgba)
    draw.rectangle([x1, y1, x1 + w - 1, y1 + arm_y], fill=color_rgba)
    # Top-right corner
    draw.rectangle([x2 - arm_x, y1, x2, y1 + w - 1], fill=color_rgba)
    draw.rectangle([x2 - w + 1, y1, x2, y1 + arm_y], fill=color_rgba)
    # Bottom-left corner
    draw.rectangle([x1, y2 - w + 1, x1 + arm_x, y2], fill=color_rgba)
    draw.rectangle([x1, y2 - arm_y, x1 + w - 1, y2], fill=color_rgba)
    # Bottom-right corner
    draw.rectangle([x2 - arm_x, y2 - w + 1, x2, y2], fill=color_rgba)
    draw.rectangle([x2 - w + 1, y2 - arm_y, x2, y2], fill=color_rgba)


def _rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 2) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def render_detection_overlay_jpeg_sync(
    jpeg_bytes: bytes,
    detections: list[dict] | None,
    *,
    matched_categories: list[str] | None = None,
    fallback_motion_box_2d: list[int] | None = None,
    jpeg_quality: int = 86,
) -> bytes:
    """
    Draws UniFi Protect-style minimal sky-blue L-shaped corner brackets and a translucent
    blue rounded pill with crisp 3x supersampled white icon + white label/confidence text
    and anti-overlap pill stacking onto an alert JPEG in RAM.
    """
    if not jpeg_bytes:
        return jpeg_bytes
    allowed = set(matched_categories) if matched_categories else None
    boxes = [
        d for d in (detections or [])
        if isinstance(d, dict) and d.get("box_2d") and (allowed is None or d.get("label") in allowed)
    ]
    if not boxes and fallback_motion_box_2d and len(fallback_motion_box_2d) == 4 and matched_categories:
        fy1, fx1, fy2, fx2 = [int(v) for v in fallback_motion_box_2d]
        fb_w = max(0, fx2 - fx1)
        fb_h = max(0, fy2 - fy1)
        # Only use motion fallback when it is a compact localized blob (reject noisy tree/shadow swaths)
        if 10 <= fb_w <= 240 and 10 <= fb_h <= 700 and (fb_w * fb_h) <= 120000:
            boxes = [{
                "label": matched_categories[0],
                "confidence": None,
                "box_2d": list(fallback_motion_box_2d),
                "source": "motion",
            }]
    if not boxes:
        return jpeg_bytes

    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        return jpeg_bytes

    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            base_rgba = im.convert("RGBA")
        w, h = base_rgba.size
        if w < 64 or h < 64:
            base_rgba.close()
            return jpeg_bytes

        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        stroke_w = max(2, min(4, int(round(max(w, h) / 640.0 * 1.8))))
        font_sz = max(12, min(28, int(round(h / 29.0))))
        font = None
        for fpath in getattr(config, "FONT_CANDIDATES", ()):
            try:
                font = ImageFont.truetype(fpath, font_sz)
                break
            except Exception:
                continue
        if font is None:
            font = ImageFont.load_default()

        # Sort left-to-right for deterministic anti-overlap pill placement
        ordered_boxes = sorted(boxes[:5], key=lambda d: (d["box_2d"][1], d["box_2d"][0]))
        placed_pills: list[tuple[int, int, int, int]] = []

        for det in ordered_boxes:
            lbl_key = str(det.get("label") or "foreign_object")
            base_rgb = OVERLAY_BOX_COLORS.get(lbl_key, OVERLAY_UNIFI_BLUE)
            corner_rgba = (base_rgb[0], base_rgb[1], base_rgb[2], OVERLAY_UNIFI_CORNER_RGBA[3])
            pill_bg = OVERLAY_UNIFI_PILL_BG if base_rgb == OVERLAY_UNIFI_BLUE else (base_rgb[0], base_rgb[1], base_rgb[2], 218)

            y1_n, x1_n, y2_n, x2_n = det["box_2d"]
            x1 = max(2, min(w - 6, int(round((x1_n / 1000.0) * w))))
            y1 = max(2, min(h - 6, int(round((y1_n / 1000.0) * h))))
            x2 = max(x1 + 12, min(w - 2, int(round((x2_n / 1000.0) * w))))
            y2 = max(y1 + 12, min(h - 2, int(round((y2_n / 1000.0) * h))))

            # 1. UniFi Protect-style L-shaped corner brackets
            _draw_unifi_corner_brackets(draw, x1, y1, x2, y2, corner_rgba, stroke_w)

            # 2. Label text (white) + 3x supersampled white vector icon inside rounded translucent blue pill
            base_name = OVERLAY_LABEL_NAMES.get(lbl_key, lbl_key.title())
            conf = det.get("confidence")
            if conf is not None:
                tag_txt = f"{base_name} {int(round(float(conf) * 100))}%"
            elif det.get("source") == "motion":
                tag_txt = f"{base_name} (Motion)"
            else:
                tag_txt = base_name

            try:
                tb = draw.textbbox((0, 0), tag_txt, font=font)
                tw = tb[2] - tb[0]
                th = tb[3] - tb[1]
                t_off_x, t_off_y = tb[0], tb[1]
            except Exception:
                tw = len(tag_txt) * max(6, font_sz // 2)
                th = font_sz
                t_off_x, t_off_y = 0, 0

            icon_sz = max(12, min(22, int(round(max(th, font_sz * 0.85) * 1.05))))
            icon_gap = max(4, font_sz // 4)
            pad_x = max(6, font_sz // 2)
            pad_y = max(3, font_sz // 4)

            pill_w = pad_x + icon_sz + icon_gap + tw + pad_x
            pill_h = max(th, icon_sz) + pad_y * 2
            gap_above = max(3, stroke_w + 1)

            base_px1 = min(max(2, x1), max(2, w - pill_w - 2))
            default_py1 = y1 - pill_h - gap_above
            if default_py1 < 2:
                default_py1 = min(y1 + stroke_w + 2, max(2, h - pill_h - 2))

            # Build collision-avoiding candidate positions for closely grouped detections
            cand_positions: list[tuple[int, int]] = [(base_px1, default_py1)]
            # Nudge upward above any colliding pill
            for prev in placed_pills:
                if _rects_overlap((base_px1, default_py1, base_px1 + pill_w, default_py1 + pill_h), prev):
                    up_y = prev[1] - pill_h - 3
                    if up_y >= 2:
                        cand_positions.append((base_px1, up_y))
                    right_x = prev[2] + 3
                    if right_x + pill_w <= w - 2:
                        cand_positions.append((right_x, default_py1))
            # Below box bottom edge
            below_y = y2 + gap_above
            if below_y + pill_h <= h - 2:
                cand_positions.append((base_px1, below_y))
            # Inside top-left of box
            in_y = min(y1 + stroke_w + 2, max(2, h - pill_h - 2))
            cand_positions.append((base_px1, in_y))

            chosen_rect = (base_px1, default_py1, min(w - 2, base_px1 + pill_w), min(h - 2, default_py1 + pill_h))
            for cx_p, cy_p in cand_positions:
                rect = (cx_p, cy_p, min(w - 2, cx_p + pill_w), min(h - 2, cy_p + pill_h))
                if not any(_rects_overlap(rect, prev) for prev in placed_pills):
                    chosen_rect = rect
                    break
            px1, py1, px2, py2 = chosen_rect
            placed_pills.append(chosen_rect)

            radius = max(3, min(8, pill_h // 4))
            if hasattr(draw, "rounded_rectangle"):
                draw.rounded_rectangle([px1, py1, px2, py2], radius=radius, fill=pill_bg)
            else:
                draw.rectangle([px1, py1, px2, py2], fill=pill_bg)

            icon_x = px1 + pad_x
            icon_y = py1 + (pill_h - icon_sz) // 2
            _draw_unifi_category_icon(overlay, lbl_key, icon_x, icon_y, icon_sz)

            text_x = icon_x + icon_sz + icon_gap - t_off_x
            text_y = py1 + (pill_h - th) // 2 - t_off_y
            draw.text((text_x, text_y), tag_txt, fill=(255, 255, 255, 255), font=font)

        composited = Image.alpha_composite(base_rgba, overlay).convert("RGB")
        base_rgba.close()
        overlay.close()
        out_buf = io.BytesIO()
        composited.save(out_buf, format="JPEG", quality=jpeg_quality, optimize=True)
        composited.close()
        return out_buf.getvalue()
    except Exception:
        return jpeg_bytes


def render_zone_preview_jpeg_sync(
    jpeg_bytes: bytes,
    zone_pct: list[int] | None = None,
    *,
    cam_label: str = "",
    jpeg_quality: int = 86,
) -> bytes:
    """
    Renders a visual Motion ROI Zone helper snapshot with a 10%-step X/Y coordinate grid (0..100)
    and highlights the active ROI zone (shading outside slightly darker) so owners can read off
    exact `x1,y1,x2,y2` percentages in Discord.
    """
    if not jpeg_bytes:
        return jpeg_bytes
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        return jpeg_bytes

    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            base_rgba = im.convert("RGBA")
        w, h = base_rgba.size
        if w < 64 or h < 64:
            base_rgba.close()
            return jpeg_bytes

        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        font_sz = max(11, min(22, int(round(h / 34.0))))
        font = None
        for fpath in getattr(config, "FONT_CANDIDATES", ()):
            try:
                font = ImageFont.truetype(fpath, font_sz)
                break
            except Exception:
                continue
        if font is None:
            font = ImageFont.load_default()

        norm_z = normalize_roi_zone(zone_pct)
        if norm_z is not None:
            x1 = int(round((norm_z[0] / 100.0) * w))
            y1 = int(round((norm_z[1] / 100.0) * h))
            x2 = int(round((norm_z[2] / 100.0) * w))
            y2 = int(round((norm_z[3] / 100.0) * h))
            shade = (10, 14, 22, 115)
            # Dim outside ROI
            if y1 > 0:
                draw.rectangle([0, 0, w, y1], fill=shade)
            if y2 < h:
                draw.rectangle([0, y2, w, h], fill=shade)
            if x1 > 0:
                draw.rectangle([0, y1, x1, y2], fill=shade)
            if x2 < w:
                draw.rectangle([x2, y1, w, y2], fill=shade)
            sw = max(2, min(4, int(round(max(w, h) / 640.0 * 2.0))))
            draw.rectangle([x1, y1, x2, y2], outline=(60, 210, 255, 245), width=sw)
            lbl = f"Motion Zone ({norm_z[0]},{norm_z[1]})-({norm_z[2]},{norm_z[3]})"
            tb = draw.textbbox((0, 0), lbl, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            lx1 = min(max(4, x1), max(4, w - tw - 16))
            ly1 = y1 - th - 10 if (y1 - th - 10) >= 4 else min(y1 + 6, max(4, h - th - 10))
            draw.rectangle([lx1, ly1, lx1 + tw + 12, ly1 + th + 6], fill=(20, 130, 210, 225))
            draw.text((lx1 + 6 - tb[0], ly1 + 3 - tb[1]), lbl, fill=(255, 255, 255, 255), font=font)

        # Draw subtle 10%-step coordinate grid lines + edge labels (10..90)
        grid_col = (255, 255, 255, 85)
        for pct in range(10, 100, 10):
            gx = int(round((pct / 100.0) * w))
            gy = int(round((pct / 100.0) * h))
            draw.line([gx, 0, gx, h], fill=grid_col, width=1)
            draw.line([0, gy, w, gy], fill=grid_col, width=1)
            tag = str(pct)
            tb = draw.textbbox((0, 0), tag, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            # X label at bottom edge
            bx1 = max(2, min(w - tw - 6, gx - tw // 2 - 2))
            by1 = max(2, h - th - 8)
            draw.rectangle([bx1, by1, bx1 + tw + 4, by1 + th + 4], fill=(12, 16, 24, 185))
            draw.text((bx1 + 2 - tb[0], by1 + 2 - tb[1]), tag, fill=(245, 250, 255, 255), font=font)
            # Y label at left edge
            ly1 = max(2, min(h - th - 6, gy - th // 2 - 2))
            draw.rectangle([2, ly1, 2 + tw + 4, ly1 + th + 4], fill=(12, 16, 24, 185))
            draw.text((4 - tb[0], ly1 + 2 - tb[1]), tag, fill=(245, 250, 255, 255), font=font)

        composited = Image.alpha_composite(base_rgba, overlay).convert("RGB")
        base_rgba.close()
        overlay.close()
        out_buf = io.BytesIO()
        composited.save(out_buf, format="JPEG", quality=jpeg_quality, optimize=True)
        composited.close()
        return out_buf.getvalue()
    except Exception:
        return jpeg_bytes

def _as_bool(value) -> bool:
    return value is True or str(value).strip().lower() in ("true", "1")


def _salvage_detection_flags(text: str) -> dict:
    """Recovers the detection flags from a truncated reply; empty unless a target was detected."""
    data: dict = {}
    for key in ("human_detected", "foreign_object_detected", "vehicle_detected", "animal_detected"):
        if re.search(rf'"{key}"\s*:\s*"?true\b', text, re.IGNORECASE):
            data[key] = True
    if data:
        m_cnt = re.search(r'"human_count"\s*:\s*"?(\d+)', text)
        if m_cnt:
            data["human_count"] = int(m_cnt.group(1))
    return data


def parse_vision_detection_json(raw_text: str) -> dict:
    """Safely parses Gemma 4 Vision JSON detection output into a normalized dict."""
    default = {
        "human_detected": False,
        "human_count": 0,
        "foreign_object_detected": False,
        "vehicle_detected": False,
        "animal_detected": False,
        "alert_categories": [],
        "severity": "none",
        "summary_th": "",
        "objects_seen": [],
        "detections": [],
        "parse_ok": False,
    }
    if not raw_text:
        return default
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(raw_text).strip(), flags=re.IGNORECASE)
    m = re.search(r"\{[\s\S]*\}", cleaned)
    data = None
    if m:
        try:
            data = json.loads(m.group(0))
        except Exception:
            data = None
    if not isinstance(data, dict):
        data = _salvage_detection_flags(cleaned)
        if not data:
            return default

    human_det = _as_bool(data.get("human_detected"))
    try:
        human_cnt = max(0, int(data.get("human_count") or (1 if human_det else 0)))
    except Exception:
        human_cnt = 1 if human_det else 0
    if human_cnt > 0:
        human_det = True

    foreign_det = _as_bool(data.get("foreign_object_detected"))
    vehicle_det = _as_bool(data.get("vehicle_detected"))
    animal_det = _as_bool(data.get("animal_detected"))

    cats: list[str] = []
    raw_cats = data.get("alert_categories")
    if isinstance(raw_cats, list):
        for c in raw_cats:
            cl = str(c or "").strip().lower()
            if cl in VALID_WATCH_TARGETS and cl not in cats:
                cats.append(cl)
    if human_det and "human" not in cats:
        cats.insert(0, "human")
    if foreign_det and "foreign_object" not in cats:
        cats.append("foreign_object")
    if vehicle_det and "vehicle" not in cats:
        cats.append("vehicle")
    if animal_det and "animal" not in cats:
        cats.append("animal")

    sev = str(data.get("severity") or "none").strip().lower()
    if sev not in ("none", "low", "medium", "high"):
        sev = "high" if human_det else ("medium" if foreign_det else ("low" if cats else "none"))

    objs = []
    if isinstance(data.get("objects_seen"), list):
        objs = [str(o).strip()[:60] for o in data["objects_seen"] if str(o or "").strip()][:8]

    return {
        "human_detected": human_det,
        "human_count": human_cnt,
        "foreign_object_detected": foreign_det,
        "vehicle_detected": vehicle_det,
        "animal_detected": animal_det,
        "alert_categories": cats,
        "severity": sev,
        "summary_th": sanitize_yukino_output(str(data.get("summary_th") or "").strip())[:360],
        "objects_seen": objs,
        "detections": _normalize_detection_boxes(data.get("detections")),
        "parse_ok": True,
    }


def _can_use_cf_background_budget(watch_cfg: dict) -> bool:
    global _cf_restored_date
    _reset_daily_stats_if_needed()
    today = _daily_stats["date"]
    if _cf_restored_date != today:
        _cf_restored_date = today
        used = watch_cfg.get("cf_used") or {}
        if used.get("date") == today:
            _daily_stats["vision_cf"] = max(int(_daily_stats.get("vision_cf", 0)), int(used.get("count") or 0))
    cap = int(watch_cfg.get("cf_daily_cap", 250))
    return int(_daily_stats.get("vision_cf", 0)) < cap


async def _reserve_cf_budget() -> None:
    """Persists the CF count in blocks, so a restart never undercounts and saves stay rare."""
    today = _daily_stats["date"]
    used = int(_daily_stats["vision_cf"])
    try:
        saved = get_watch_config().get("cf_used") or {}
        if saved.get("date") == today and int(saved.get("count") or 0) >= used:
            return
        await update_watch_config(
            lambda c: c.update({"cf_used": {"date": today, "count": used + CF_RESERVE_BLOCK - 1}})
        )
    except Exception as e:
        api_log(f"ProtectWatch -> could not persist CF count: {str(e)[:120]}")


async def classify_camera_frame_async(
    jpeg_bytes: bytes,
    cam: dict,
    watch_cfg: dict,
    *,
    check_kind: str = "motion",
    enforce_cf_cap: bool = True,
) -> tuple[dict, str]:
    """
    Runs Gemma 4 Vision structured JSON classification on `jpeg_bytes`.
    Returns `(parsed_detection_dict, provider_model_used)`.
    """
    _reset_daily_stats_if_needed()
    is_ptz = is_camera_ptz(cam, watch_cfg)
    baseline_notes = list((watch_cfg.get("baseline_notes") or {}).get(cam["id"]) or [])
    prompt = _build_detection_prompt(cam, is_ptz=is_ptz, baseline_notes=baseline_notes, check_kind=check_kind)

    prov_mode = str(watch_cfg.get("provider") or "auto").lower()
    allow_cf = prov_mode in ("auto", "cloudflare")
    if allow_cf and enforce_cf_cap and not _can_use_cf_background_budget(watch_cfg):
        allow_cf = False
        if prov_mode == "cloudflare":
            prov_mode = "google"
        debug_log("protect", "WatchCfCapReached", f"cap={watch_cfg.get('cf_daily_cap')} -> google-only until midnight")

    raw_txt, used_model = await call_protect_gemma_vision_async(
        jpeg_bytes,
        prompt,
        cam_name=cam["name"],
        max_output_tokens=800,
        response_json=True,
        max_dim=1024,
        provider_mode=prov_mode,
        allow_cf_fallback=allow_cf,
        purpose=f"Watch-{check_kind}",
    )
    if used_model.startswith("cf/"):
        _daily_stats["vision_cf"] += 1
        await _reserve_cf_budget()
    else:
        _daily_stats["vision_google"] += 1

    parsed = parse_vision_detection_json(raw_txt)
    debug_log(
        "protect",
        "WatchClassify",
        f"cam={cam['name']} kind={check_kind} model={used_model} ok={parsed['parse_ok']} "
        f"cats={parsed['alert_categories']} human={parsed['human_count']} sev={parsed['severity']}",
        preview=parsed.get("summary_th") or raw_txt[:200],
    )
    return parsed, used_model


# ==============================================================================
# ANTI-SPAM COOLDOWN, ESCALATION & INTERACTIVE OWNER-ONLY ALERT VIEW
# ==============================================================================
def should_emit_alert(
    cam_id: str,
    matched_categories: list[str],
    human_count: int,
    cooldown_min: int,
    *,
    now_mono: float | None = None,
    now_wall: float | None = None,
) -> tuple[bool, list[str]]:
    """
    Checks camera snooze and per-(cam_id, category) cooldown with escalation:
      - If camera is snoozed -> suppress.
      - Any category outside cooldown -> emit.
      - If `human` is inside cooldown BUT `human_count` increased -> escalate & emit!
    Returns `(should_send, trigger_categories)`.
    """
    if not matched_categories:
        return False, []
    t_wall = time.time() if now_wall is None else now_wall
    if t_wall < float(_camera_snoozed_until.get(cam_id, 0.0)):
        return False, []

    t_mono = time.monotonic() if now_mono is None else now_mono
    cd_sec = max(60.0, float(cooldown_min) * 60.0)
    to_fire: list[str] = []

    for cat in matched_categories:
        prev = _last_alert_state.get((cam_id, cat))
        if prev is None or (t_mono - float(prev.get("ts") or 0.0)) >= cd_sec:
            to_fire.append(cat)
        elif cat == "human" and human_count > int(prev.get("human_count") or 0):
            to_fire.append(cat)

    return bool(to_fire), to_fire


def record_alert_emitted(cam_id: str, categories: list[str], human_count: int, *, now_mono: float | None = None) -> None:
    t_mono = time.monotonic() if now_mono is None else now_mono
    for cat in categories:
        _last_alert_state[(cam_id, cat)] = {
            "ts": t_mono,
            "human_count": int(human_count if cat == "human" else 0),
        }


def _format_alert_embed(
    cam: dict,
    detection: dict,
    matched_cats: list[str],
    *,
    check_kind: str,
    used_model: str,
    motion_info: dict | None = None,
) -> discord.Embed:
    is_human = "human" in matched_cats
    sev = detection.get("severity") or ("high" if is_human else "medium")
    color = discord.Color.red() if (is_human or sev == "high") else discord.Color.gold()
    cat_badges = ", ".join(TARGET_LABELS_TH.get(c, c) for c in matched_cats)
    title_ico = "🚨" if is_human else "⚠️"
    alias_s = f" ({cam['alias']})" if cam.get("alias") else ""
    embed = discord.Embed(
        title=f"{title_ico} แจ้งเตือนกล้อง #{cam.get('index', '?')} {cam['name']}{alias_s}",
        color=color,
    )
    summary = detection.get("summary_th") or "ฉันเห็นความเคลื่อนไหวผิดปกติจากกล้องตัวนี้ค่ะ ลองเช็คภาพดูหน่อยนะคะ"
    grp_th = GROUP_LABELS_TH.get(cam.get("group", "unassigned"), "Unassigned")
    ts_str = _now_bkk().strftime("%d/%m/%Y %H.%M.%S")
    lines = [
        f"**ตรวจพบ:** `{cat_badges}`" + (f" (`{detection.get('human_count', 0)}` คน)" if is_human else ""),
        f"**รายละเอียด:** {summary}",
        f"**กลุ่ม:** `{grp_th}` | **เวลา:** `{ts_str}`",
        f"-# โหมดตรวจ: `{check_kind}` · `{used_model}`",
    ]
    if motion_info and motion_info.get("changed_pct"):
        lines.append(
            f"-# Motion diff: `{motion_info['changed_pct']}%` (blob `{motion_info.get('largest_blob_pct', 0)}%`)"
        )
    embed.description = "\n".join(lines)
    embed.set_image(url="attachment://alert.jpg")
    return embed


_HUMAN_TAG_RE = re.compile(r"\b(?:person|people|human|man|men|woman|women|intruder)s?\b|บุคคล|คน", re.IGNORECASE)


def _downscale_jpeg_sync(jpeg_bytes: bytes, max_dim: int = 1280) -> bytes:
    """Shrinks the frame an alert view keeps in RAM (Vision only uses this size anyway)."""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            if max(im.size) <= max_dim:
                return jpeg_bytes
            rgb = im.convert("RGB")
            rgb.thumbnail((max_dim, max_dim))
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=82)
            return buf.getvalue()
    except Exception:
        return jpeg_bytes


class ProtectAlertView(discord.ui.View):
    """Owner-only interactive controls attached to every Phase 2 security alert."""

    def __init__(
        self,
        cam: dict,
        alert_jpeg: bytes,
        detected_objects: list[str],
        summary_th: str = "",
        categories: list[str] | None = None,
    ):
        super().__init__(timeout=1800)
        self.cam = dict(cam)
        self.alert_jpeg = alert_jpeg
        self.detected_objects = list(detected_objects or [])
        self.summary_th = summary_th
        self.categories = list(categories or [])
        self.message: discord.Message | None = None

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if not is_owner_user(interaction.user):
            await interaction.response.send_message("ปุ่มควบคุมระบบเฝ้าระวังนี้ให้เฉพาะเจ้าของบอทใช้เท่านั้นนะคะ", ephemeral=True)
            return False
        return True

    async def on_timeout(self) -> None:
        self.alert_jpeg = b""
        for item in getattr(self, "children", ()):
            item.disabled = True
        if self.message is not None:
            try:
                await self.message.edit(view=self)
            except Exception:
                pass

    @discord.ui.button(label="ปกติ (จำสภาพนี้)", emoji="✅", style=discord.ButtonStyle.success)
    async def baseline_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.defer(ephemeral=True)
        try:
            cam_id = self.cam["id"]
            tags = [o for o in self.detected_objects if not _HUMAN_TAG_RE.search(o)]
            if "human" in self.categories or not tags:
                await interaction.followup.send(
                    "ภาพนี้ฉันเลือกเองไม่ได้ว่าอะไรคือของปกติค่ะ ช่วยพิมพ์บอกเองนะคะ: "
                    f"`!watch baseline {self.cam.get('index', self.cam['name'])} add <สิ่งของที่อยู่ประจำ>`",
                    ephemeral=True,
                )
                return
            note_text = ", ".join(tags[:4])[:120]

            def _add_note(cfg: dict) -> None:
                notes = list(cfg["baseline_notes"].get(cam_id) or [])
                if note_text not in notes:
                    notes.append(note_text)
                cfg["baseline_notes"][cam_id] = notes[-10:]

            await update_watch_config(_add_note)
            await interaction.followup.send(
                f"จำสภาพปกติของกล้อง **`{self.cam['name']}`** ไว้ให้แล้วค่ะ: `{note_text}`\n"
                "-# รอบหน้าฉันจะไม่นับสิ่งนี้เป็นของแปลกปลอมอีกนะคะ (ดูหรือแก้ได้ที่ `!watch baseline`)",
                ephemeral=True,
            )
        except Exception as e:
            await interaction.followup.send(f"บันทึกสภาพปกติไม่สำเร็จค่ะ {chat_error_line(e, 'WatchBaselineBtn')}", ephemeral=True)

    @discord.ui.button(label="ดูภาพล่าสุด", emoji="🔄", style=discord.ButtonStyle.primary)
    async def latest_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.defer()
        try:
            raw_b, meta = await fetch_camera_snapshot_async(self.cam["id"], high_quality=True)
            self.alert_jpeg = await asyncio.to_thread(_downscale_jpeg_sync, raw_b)
            ts = _now_bkk().strftime("%d/%m/%Y %H.%M.%S")
            await interaction.followup.send(
                content=f"ภาพล่าสุดจากกล้อง **`#{self.cam.get('index', '?')} {self.cam['name']}`** (`{meta.get('width', 0)}×{meta.get('height', 0)}` | `{ts}`)",
                file=discord.File(io.BytesIO(raw_b), filename="latest.jpg"),
            )
        except Exception as e:
            await interaction.followup.send(f"ดึงภาพล่าสุดไม่สำเร็จค่ะ {chat_error_line(e, 'WatchLatestBtn')}", ephemeral=True)

    @discord.ui.button(label="วิเคราะห์ละเอียด", emoji="🔍", style=discord.ButtonStyle.secondary)
    async def deep_inspect_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.defer(thinking=True)
        try:
            jpeg_b = self.alert_jpeg
            if not jpeg_b:
                jpeg_b, _ = await fetch_camera_snapshot_async(self.cam["id"], high_quality=True)
                self.alert_jpeg = jpeg_b
            report = await inspect_camera_snapshot_with_gemma_async(
                jpeg_b, self.cam["name"], self.cam.get("group", "unassigned")
            )
            await interaction.followup.send(
                f"**รายละเอียดภาพจากกล้อง `{self.cam['name']}`**\n{report}"
            )
        except Exception as e:
            await interaction.followup.send(f"วิเคราะห์ภาพไม่สำเร็จค่ะ {chat_error_line(e, 'WatchInspectBtn')}", ephemeral=True)

    @discord.ui.button(label="พักกล้องนี้ 30 นาที", emoji="🔕", style=discord.ButtonStyle.danger)
    async def snooze_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        until = time.time() + 1800.0
        _camera_snoozed_until[self.cam["id"]] = until
        await interaction.response.send_message(
            f"พักแจ้งเตือนกล้อง **`{self.cam['name']}`** ไว้ให้ 30 นาทีแล้วค่ะ (ยกเลิกได้ด้วย `!watch snooze {self.cam.get('index', self.cam['name'])} off`)",
            ephemeral=True,
        )
        # Saved after the reply: the save uploads a backup and may exceed the interaction deadline
        await _set_snooze([self.cam["id"]], until)


# ==============================================================================
# BACKGROUND WATCH LOOP (RAM & MANGA SAFE, STAGGERED POLLING)
# ==============================================================================
def _should_skip_tick_for_resources() -> str:
    """Protects Render 512 MB container during heavy manga rendering or high RAM usage."""
    try:
        m_sem = getattr(config, "manga_semaphore", None)
        if m_sem is not None and m_sem.locked():
            return "manga_active"
    except Exception:
        pass
    try:
        import psutil
        rss_mb = psutil.Process().memory_info().rss / (1024 ** 2)
        limit_mb = float(getattr(config, "CONTAINER_RAM_LIMIT_MB", 512) or 512)
        if rss_mb >= limit_mb * 0.85:
            return f"ram_high({rss_mb:.0f}/{limit_mb:.0f}MB)"
    except Exception:
        pass
    return ""


def _resolve_alert_channel_id(watch_cfg: dict) -> int:
    cid = int(watch_cfg.get("alert_channel_id") or 0)
    if cid > 0:
        return cid
    if cid < 0:
        return 0
    return int(getattr(config, "PROTECT_ALERT_CHANNEL_ID", 0) or 0)


async def _resolve_alert_channel_async(bot: discord.Client, watch_cfg: dict):
    cid = _resolve_alert_channel_id(watch_cfg)
    if not cid or bot is None:
        return None
    ch = bot.get_channel(cid)
    if ch is None:
        try:
            ch = await bot.fetch_channel(cid)
        except Exception:
            ch = None
    return ch


def _mark_vision_failed(cam_id: str, now_mono: float) -> None:
    fails = int((_pending_vision.get(cam_id) or {}).get("fails", 0)) + 1
    delay = VISION_RETRY_DELAYS_SEC[fails - 1] if fails <= len(VISION_RETRY_DELAYS_SEC) else float("inf")
    _pending_vision[cam_id] = {"fails": fails, "next": now_mono + delay}


async def _send_notice(channel, text: str) -> bool:
    try:
        await channel.send(content=text)
        return True
    except Exception as e:
        api_log(f"ProtectWatch -> failed to post notice: {format_discord_http_error_brief(e)}")
        return False


async def _report_camera_health(channel, cam: dict, problem: str) -> None:
    """Posts one notice when a camera starts failing (`problem`) and one when it recovers (empty)."""
    cid = cam["id"]
    label = f"`#{cam.get('index', '?')} {cam['name']}`"
    if problem and _camera_problem.get(cid) != problem:
        text = {
            "disconnected": f"กล้อง {label} หลุดการเชื่อมต่อ ตอนนี้ฉันเฝ้าให้ไม่ได้นะคะ",
            "snapshot": f"ฉันดึงภาพจากกล้อง {label} ไม่ได้ติดต่อกันหลายรอบแล้วค่ะ ช่วยเช็คกล้องหน่อยนะคะ",
            "blank": f"ภาพจากกล้อง {label} มืดสนิทหรือเรียบผิดปกติมาหลายรอบแล้วค่ะ เลนส์อาจถูกบังอยู่นะคะ",
        }[problem]
        if await _send_notice(channel, text):
            _camera_problem[cid] = problem
    elif not problem and cid in _camera_problem:
        if await _send_notice(channel, f"กล้อง {label} กลับมาใช้งานได้แล้วค่ะ"):
            _camera_problem.pop(cid, None)


async def _notice_once(channel, key: str, active: bool, text: str, recovery: str = "") -> None:
    if not active:
        if recovery and key in _notices_sent and not await _send_notice(channel, recovery):
            return
        _notices_sent.discard(key)
    elif key not in _notices_sent and await _send_notice(channel, text):
        _notices_sent.add(key)


async def evaluate_camera_once_async(
    cam: dict,
    watch_cfg: dict,
    *,
    force_vision: bool = False,
    enforce_cf_cap: bool = True,
) -> dict:
    """
    Runs one complete Layer 1 -> Layer 2 check for a single camera using its effective
    (per-camera -> group -> global) settings.
    Returns a structured evaluation record (does not post to Discord itself).
    """
    cid = cam["id"]
    grp = str(cam.get("group") or "unassigned").lower()
    eff = get_effective_camera_settings(cam, watch_cfg)
    is_ptz = eff["is_ptz"]
    roi_zone = eff["zone"]
    now_mono = time.monotonic()

    if not force_vision and now_mono < float(_camera_fail_backoff_until.get(cid, 0.0)):
        return {"cam": cam, "status": "backoff", "should_alert": False}

    try:
        jpeg_bytes, snap_meta = await fetch_camera_snapshot_async(cid, high_quality=True, quiet_api_log=(not force_vision))
        _camera_consec_errors[cid] = 0
        _daily_stats["snapshots_ok"] += 1
    except Exception as e:
        _daily_stats["snapshots_err"] += 1
        err_cnt = _camera_consec_errors.get(cid, 0) + 1
        _camera_consec_errors[cid] = err_cnt
        if err_cnt >= 3:
            _camera_fail_backoff_until[cid] = now_mono + 300.0
        debug_log("protect", "WatchSnapErr", f"cam={cam['name']} consec={err_cnt} err={str(e)[:100]}")
        return {"cam": cam, "status": "snapshot_error", "error": e, "should_alert": False}

    motion_info = await asyncio.to_thread(
        analyze_motion_diff_sync,
        cid,
        jpeg_bytes,
        cam_group=grp,
        sensitivity=eff["sensitivity"],
        is_ptz=is_ptz,
        roi_zone=roi_zone,
    )

    if motion_info["status"] == "ptz_shift":
        _daily_stats["ptz_shifts"] += 1
        debug_log("protect", "WatchPtzShift", f"cam={cam['name']} changed={motion_info['changed_pct']}% -> baseline reset")
    elif motion_info["status"] == "departure_clear":
        _daily_stats["departure_skips"] += 1
        debug_log(
            "protect",
            "WatchDepartureSkip",
            f"cam={cam['name']} diff={motion_info['changed_pct']}% clear_diff={motion_info.get('clear_diff_pct', 0)}% -> skipped redundant Vision",
        )

    # A snoozed camera keeps its frames up to date but spends no Vision quota
    if not force_vision and time.time() < float(_camera_snoozed_until.get(cid, 0.0)):
        return {"cam": cam, "status": "snoozed", "motion": motion_info, "should_alert": False}

    status = motion_info["status"]
    if status == "departure_clear":
        _pending_vision.pop(cid, None)
    pending = _pending_vision.get(cid)

    check_kind = ""
    if force_vision:
        check_kind = "manual"
    elif motion_info["has_motion"]:
        check_kind = "motion"
        _daily_stats["motion_triggers"] += 1
    elif status == "baseline_init":
        check_kind = "startup"
    elif pending and status not in ("blank", "decode_error") and now_mono >= pending["next"]:
        check_kind = "retry"
    elif (
        motion_info["status"] == "still"
        and grp == "outdoor"
        and not is_ptz
        and int(eff["sweep_min"] or 0) > 0
    ):
        sweep_sec = float(eff["sweep_min"]) * 60.0
        last_sw = float(_last_sweep_ts.get(cid, 0.0))
        if last_sw == 0.0:
            _last_sweep_ts[cid] = now_mono
        elif (now_mono - last_sw) >= sweep_sec:
            check_kind = "static_sweep"
            _last_sweep_ts[cid] = now_mono
            _daily_stats["static_sweeps"] += 1

    if status == "lighting_shift" and not force_vision:
        # A floodlight often switches on as someone arrives: look once on the next frame
        _pending_vision[cid] = {"fails": 0, "next": now_mono}

    if not check_kind:
        return {
            "cam": cam,
            "status": motion_info["status"],
            "motion": motion_info,
            "snap_meta": snap_meta,
            "should_alert": False,
        }

    try:
        detection, used_model = await classify_camera_frame_async(
            jpeg_bytes,
            cam,
            watch_cfg,
            check_kind=check_kind,
            enforce_cf_cap=enforce_cf_cap,
        )
    except Exception as e:
        api_log(f"ProtectWatch Vision error (cam={cam['name']}): {str(e)[:120]}")
        if not force_vision:
            _mark_vision_failed(cid, now_mono)
        return {
            "cam": cam,
            "status": "vision_error",
            "error": e,
            "motion": motion_info,
            "should_alert": False,
        }

    watched_targets = set(eff["targets"])
    matched_cats = [c for c in detection.get("alert_categories") or [] if c in watched_targets]

    if not force_vision:
        if detection.get("parse_ok"):
            _pending_vision.pop(cid, None)
        else:
            _mark_vision_failed(cid, now_mono)

    # Update empty-scene reference state from Vision verdict
    if detection.get("parse_ok"):
        if matched_cats or detection.get("alert_categories"):
            _camera_had_target[cid] = True
        else:
            _camera_had_target[cid] = False
            if cid in _prev_gray_frames:
                _clear_gray_frames[cid] = _prev_gray_frames[cid]

    if is_ptz and motion_info["status"] == "ptz_shift":
        matched_cats = [c for c in matched_cats if c != "foreign_object"]

    if force_vision:
        should_fire = bool(matched_cats)
        fire_cats = matched_cats
    else:
        should_fire, fire_cats = should_emit_alert(
            cid,
            matched_cats,
            int(detection.get("human_count") or 0),
            int(eff["cooldown_min"] or 5),
        )

    return {
        "cam": cam,
        "status": "vision_checked",
        "check_kind": check_kind,
        "motion": motion_info,
        "snap_meta": snap_meta,
        "jpeg_bytes": jpeg_bytes,
        "detection": detection,
        "used_model": used_model,
        "matched_categories": matched_cats,
        "fire_categories": fire_cats,
        "should_alert": should_fire,
        "effective_settings": eff,
    }


async def run_watch_tick_async(bot: discord.Client, *, respect_per_camera_interval: bool = False) -> dict:
    """
    Executes one polling tick across armed cameras:
    - Auto-prunes any expired `once@YYYY-MM-DD` schedules.
    - When `respect_per_camera_interval=True` (background scheduler), polls ONLY cameras
      whose own effective `interval_sec` is due, allowing mixed 10s + 60s camera setups.
    """
    _reset_daily_stats_if_needed()
    watch_cfg = get_watch_config()
    mode = str(watch_cfg.get("mode") or "off").lower()
    if mode == "off" or not is_protect_configured():
        _skip_state.update({"reason": "", "since": 0.0, "since_th": ""})
        return {"skipped": "disabled"}

    _restore_snoozes(watch_cfg)
    now_dt = _now_bkk()
    if prune_expired_once_schedules(watch_cfg, now_dt):
        try:
            watch_cfg = await save_watch_config(watch_cfg)
            api_log("ProtectWatch -> pruned expired one-time schedule(s)")
        except Exception:
            pass

    skip_reason = _should_skip_tick_for_resources()
    degraded = False
    if skip_reason:
        if not _skip_state["reason"]:
            _skip_state.update({"since": time.monotonic(), "since_th": now_dt.strftime("%H.%M")})
        _skip_state["reason"] = skip_reason
        # After a long pause, keep watching at one camera per tick instead of staying blind
        degraded = (time.monotonic() - _skip_state["since"]) >= SKIP_NOTICE_AFTER_SEC
        if not degraded:
            debug_log("protect", "WatchTickSkip", f"reason={skip_reason}")
            return {"skipped": skip_reason}
    else:
        _skip_state.update({"reason": "", "since": 0.0, "since_th": ""})

    alert_channel = await _resolve_alert_channel_async(bot, watch_cfg)
    if alert_channel is None:
        debug_log("protect", "WatchTickSkip", "reason=no_alert_channel")
        return {"skipped": "no_alert_channel"}

    await _notice_once(
        alert_channel,
        "resource_skip",
        degraded,
        f"เครื่องติดงานหนักหรือ RAM สูงมาตั้งแต่ `{_skip_state['since_th']}` น. ฉันจะเฝ้าได้แค่รอบละกล้องจนกว่าจะหายนะคะ",
    )

    try:
        cams = await list_cameras_async(
            force_refresh=False, max_age_sec=ARMED_CAMERA_LIST_MAX_AGE_SEC, allow_stale=True
        )
        list_fails = int(unifi_protect._camera_list_cache.get("fail_count", 0))
    except Exception as e:
        api_log(f"ProtectWatch -> list_cameras failed: {str(e)[:120]}")
        cams = None
        list_fails = int(unifi_protect._camera_list_cache.get("fail_count", 0))
    await _notice_once(
        alert_channel,
        "list_failed",
        list_fails >= CAMERA_PROBLEM_AFTER_COUNT,
        "ฉันติดต่อ UniFi Protect เพื่อดึงรายชื่อกล้องไม่ได้หลายรอบแล้วค่ะ การเฝ้าระวังอาจไม่ครบนะคะ",
        recovery="ติดต่อ UniFi Protect ได้อีกครั้งแล้วค่ะ",
    )
    if cams is None:
        return {"skipped": "list_failed"}

    armed_all = [c for c in cams if is_camera_armed_now(c, watch_cfg, now_dt)[0]]
    armed_cams = []
    for c in armed_all:
        if c.get("state") == "CONNECTED":
            armed_cams.append(c)
            if _camera_problem.get(c["id"]) == "disconnected":
                await _report_camera_health(alert_channel, c, "")
        else:
            await _report_camera_health(alert_channel, c, "disconnected")
    if not armed_cams:
        _notices_sent.discard("vision_degraded")
        return {"armed": 0, "polled": 0, "alerts": 0}

    now_mono = time.monotonic()
    if respect_per_camera_interval:
        due_cams = []
        for c in armed_cams:
            eff_c = get_effective_camera_settings(c, watch_cfg)
            last_t = float(_last_poll_ts.get(c["id"], 0.0))
            if last_t == 0.0 or (now_mono - last_t) >= max(MIN_WATCH_INTERVAL_SEC, eff_c["interval_sec"]) - 0.25:
                due_cams.append(c)
        if not due_cams:
            return {"armed": len(armed_cams), "polled": 0, "alerts": 0}
    else:
        due_cams = armed_cams
    if degraded:
        due_cams = sorted(due_cams, key=lambda c: _last_poll_ts.get(c["id"], 0.0))[:1]

    _daily_stats["ticks"] += 1
    _daily_stats["last_tick_th"] = now_dt.strftime("%H.%M.%S")

    min_due_int = min(get_effective_camera_settings(c, watch_cfg)["interval_sec"] for c in due_cams)
    stagger_sec = min(2.5, max(0.25, (min_due_int * 0.25) / max(1, len(due_cams))))

    alerts_sent = 0
    for idx, cam in enumerate(due_cams):
        if idx > 0:
            await asyncio.sleep(stagger_sec)
        _last_poll_ts[cam["id"]] = time.monotonic()
        res = await evaluate_camera_once_async(cam, watch_cfg, force_vision=False, enforce_cf_cap=True)
        status = res.get("status")
        motion_status = (res.get("motion") or {}).get("status")
        if status == "snapshot_error":
            if _camera_consec_errors.get(cam["id"], 0) >= CAMERA_PROBLEM_AFTER_COUNT:
                await _report_camera_health(alert_channel, cam, "snapshot")
        elif motion_status == "blank":
            _camera_blank_count[cam["id"]] = _camera_blank_count.get(cam["id"], 0) + 1
            if _camera_blank_count[cam["id"]] >= CAMERA_PROBLEM_AFTER_COUNT:
                await _report_camera_health(alert_channel, cam, "blank")
        elif status != "backoff":
            _camera_blank_count.pop(cam["id"], None)
            await _report_camera_health(alert_channel, cam, "")
        await _notice_once(
            alert_channel,
            "vision_degraded",
            # Only armed cameras are re-checked, so only their failures can ever clear
            any(
                _pending_vision.get(c["id"], {}).get("fails", 0) >= VISION_DEGRADED_AFTER_FAILS
                for c in armed_cams
            ),
            "ตอนนี้ฉันวิเคราะห์ภาพจากกล้องไม่ได้ติดต่อกันหลายรอบค่ะ ช่วงนี้อาจพลาดการแจ้งเตือน ลองเช็คภาพเองด้วยนะคะ",
        )
        if res.get("should_alert") and res.get("jpeg_bytes"):
            fire_cats = res["fire_categories"]
            det = res["detection"]
            eff = res.get("effective_settings") or get_effective_camera_settings(cam, watch_cfg)
            try:
                emb = _format_alert_embed(
                    cam,
                    det,
                    fire_cats,
                    check_kind=res.get("check_kind", "motion"),
                    used_model=res.get("used_model", "gemma-4"),
                    motion_info=res.get("motion"),
                )
                view = ProtectAlertView(
                    cam,
                    await asyncio.to_thread(_downscale_jpeg_sync, res["jpeg_bytes"]),
                    det.get("objects_seen") or [],
                    summary_th=det.get("summary_th") or "",
                    categories=res.get("matched_categories") or fire_cats,
                )
                attach_bytes = res["jpeg_bytes"]
                if eff["overlay"]:
                    fb_box = (
                        (res.get("motion") or {}).get("motion_box_2d")
                        if (not eff["is_ptz"] and res.get("check_kind") == "motion")
                        else None
                    )
                    attach_bytes = await asyncio.to_thread(
                        render_detection_overlay_jpeg_sync,
                        res["jpeg_bytes"],
                        det.get("detections"),
                        matched_categories=fire_cats,
                        fallback_motion_box_2d=fb_box,
                    )
                try:
                    sent_msg = await alert_channel.send(
                        embed=emb,
                        file=discord.File(io.BytesIO(attach_bytes), filename="alert.jpg"),
                        view=view,
                    )
                except Exception as e:
                    api_log(f"ProtectWatch -> alert send failed, retrying: {format_discord_http_error_brief(e)}")
                    await asyncio.sleep(1.0)
                    sent_msg = await alert_channel.send(
                        embed=emb,
                        file=discord.File(io.BytesIO(res["jpeg_bytes"]), filename="alert.jpg"),
                        view=view,
                    )
                view.message = sent_msg
                record_alert_emitted(cam["id"], fire_cats, int(det.get("human_count") or 0))
                _send_fail_count.pop(cam["id"], None)
                _daily_stats["alerts_sent"] += 1
                alerts_sent += 1
                api_log(
                    f"ProtectWatch ALERT -> cam='{cam['name']}' cats={fire_cats} "
                    f"model={res.get('used_model')} ch={alert_channel.id}"
                )
            except Exception as e:
                api_log(f"ProtectWatch -> failed to post alert for '{cam['name']}': {format_discord_http_error_brief(e)}")
                # The scene may now read as "still", so queue a bounded re-check
                _send_fail_count[cam["id"]] = _send_fail_count.get(cam["id"], 0) + 1
                if _send_fail_count[cam["id"]] <= SEND_RETRY_LIMIT:
                    _pending_vision[cam["id"]] = {"fails": 0, "next": time.monotonic() + 30.0}
                else:
                    # Give up on this event; the next one gets its own re-checks
                    _send_fail_count.pop(cam["id"], None)

    return {"armed": len(armed_cams), "polled": len(due_cams), "alerts": alerts_sent}


async def _watcher_loop_worker(bot: discord.Client) -> None:
    await asyncio.sleep(5.0)
    api_log("ProtectWatch -> background watch loop started.")
    try:
        while True:
            t_start = time.monotonic()
            watch_cfg = get_watch_config()
            try:
                if bot.is_ready() and getattr(config.state, "profiles_restored", True):
                    await run_watch_tick_async(bot, respect_per_camera_interval=True)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                api_log(f"ProtectWatch -> tick error ({type(e).__name__}: {str(e)[:120]})")
            mode = str(watch_cfg.get("mode") or "off").lower()
            base_sleep = 10.0 if mode == "off" else 2.0
            elapsed = time.monotonic() - t_start
            await asyncio.sleep(max(1.5, base_sleep - elapsed))
    except asyncio.CancelledError:
        api_log("ProtectWatch -> background watch loop stopped.")
        raise

def start_protect_watcher(bot: discord.Client) -> bool:
    global _watcher_task
    if _watcher_task is not None and not _watcher_task.done():
        return False
    _watcher_task = asyncio.create_task(_watcher_loop_worker(bot))
    return True


def stop_protect_watcher() -> bool:
    global _watcher_task
    t = _watcher_task
    _watcher_task = None
    if t is not None and not t.done():
        t.cancel()
        return True
    return False


def get_protect_watcher_health() -> dict:
    _reset_daily_stats_if_needed()
    wcfg = get_watch_config()
    return {
        "running": bool(_watcher_task is not None and not _watcher_task.done()),
        "mode": wcfg["mode"],
        "alert_channel_configured": bool(_resolve_alert_channel_id(wcfg)),
        "interval_sec": wcfg["interval_sec"],
        "provider": wcfg["provider"],
        "today": dict(_daily_stats),
    }


# ==============================================================================
# OWNER-ONLY `!watch` COMMAND ROUTER
# ==============================================================================
WATCH_HELP_TEXT = (
    "**`!watch` — ระบบเฝ้าระวังกล้อง UniFi Protect**\n"
    "- `!watch` หรือ `!watch status` — ดูสถานะโหมดเฝ้าระวัง กล้องที่ทำงานอยู่ และสถิติวันนี้\n"
    "- `!watch channel here` — ตั้งห้องแชทส่วนตัวนี้เป็นห้องรับแจ้งเตือน (คำสั่ง `!cam`/`!watch` ยังใช้จากห้องอื่นได้ตามปกติ)\n"
    "- `!watch mode <off|home|night|away>` (หรือ `!watch home|night|away|off`) — เปลี่ยนโหมดเฝ้าระวัง\n"
    "- `!watch schedule <outdoor|indoor> <HH.MM-HH.MM [daily|weekdays|weekends|mon,wed,fri|once]|24h|off>` — ตั้งช่วงเวลาทำงานของกลุ่ม (รองรับข้ามคืน เช่น `08.00-05.30 once`)\n"
    "- `!watch cam <เลข/ชื่อ>` — ดูค่าที่ตั้งไว้เฉพาะของกล้องนั้นๆ\n"
    "- `!watch cam <เลข/ชื่อ> <on|off|24h|HH.MM-HH.MM [repeat|once]|reset>` — ตั้งเวลาเฉพาะรายกล้อง\n"
    "- `!watch cam <เลข/ชื่อ> <interval|sensitivity|cooldown|sweep|targets|overlay> <ค่า|default>` — ตั้งค่าเฉพาะรายกล้อง (แยกจากค่ากลาง)\n"
    "- `!watch cam <เลข/ชื่อ> zone [x1,y1,x2,y2|left|right|top|bottom|center|off]` — ดูกริดพิกัด 0-100 หรือตั้งโซนจับความเคลื่อนไหวเฉพาะกล้อง\n"
    "- `!watch ptz <เลข/ชื่อ> <on|off>` — ระบุกล้อง PTZ (กันแจ้งเตือนผิดพลาดตอนหมุนมุมกล้อง)\n"
    "- `!watch targets <outdoor|indoor|all> <human,foreign_object,vehicle,animal>` — เลือกประเภทสิ่งที่ให้แจ้งเตือน (ระดับกลุ่ม)\n"
    "- `!watch sensitivity <low|normal|high>` | `!watch interval <10-600 วินาที>` | `!watch cooldown <นาที>` | `!watch sweep <นาที|off>` | `!watch overlay <on|off>` — ตั้งค่ากลาง (Global)\n"
    "- `!watch provider <auto|google|cloudflare>` — เลือกช่องทางวิเคราะห์ภาพ\n"
    "- `!watch baseline <เลข/ชื่อ> [add <ข้อความ>|clear]` — ดู/เพิ่ม/ล้างบันทึกสภาพปกติของกล้อง\n"
    "- `!watch snooze <เลข/ชื่อ|all> [นาที|off]` — พักแจ้งเตือนชั่วคราว\n"
    "- `!watch check [เลข/ชื่อ|outdoor|indoor]` — ลองตรวจภาพจากกล้องทันทีในห้องนี้"
)


def _format_camera_watch_detail(cam: dict, watch_cfg: dict) -> str:
    eff = get_effective_camera_settings(cam, watch_cfg)
    ov = eff["overrides_set"]
    armed, reason = is_camera_armed_now(cam, watch_cfg)
    def _tag(k: str) -> str:
        return " *(เฉพาะกล้อง)*" if k in ov else " *(ค่ากลาง)*"
    sched_disp = eff["schedule"] or f"ตามกลุ่ม ({watch_cfg['schedules'].get(cam.get('group', 'outdoor'), '22.00-06.00')})"
    zone_disp = f"`{eff['zone'][0]},{eff['zone'][1]},{eff['zone'][2]},{eff['zone'][3]}` *(เฉพาะกล้อง)*" if eff["zone"] else "`ทั้งภาพ (Full)` *(ค่ากลาง)*"
    sw_disp = f"`{eff['sweep_min']}m`" if eff["sweep_min"] > 0 else "`off`"
    bn = (watch_cfg.get("baseline_notes") or {}).get(cam["id"]) or []
    lines = [
        f"**การตั้งค่าเฝ้าระวังกล้อง `#{cam.get('index', '?')} {cam['name']}`** ({'🟢 Armed' if armed else '⚪ Disarmed'} · `{reason}`)",
        f"- **เวลาทำงาน:** `{sched_disp}`{_tag('schedule')}",
        f"- **รอบตรวจ:** `{eff['interval_sec']}s`{_tag('interval_sec')} | **ความไว:** `{eff['sensitivity']}`{_tag('sensitivity')} | **คูลดาวน์:** `{eff['cooldown_min']}m`{_tag('cooldown_min')}",
        f"- **กรอบตรวจจับ:** `{'on' if eff['overlay'] else 'off'}`{_tag('overlay')} | **Static Sweep:** {sw_disp}{_tag('sweep_min')} | **PTZ:** `{'on' if eff['is_ptz'] else 'off'}`",
        f"- **สิ่งที่ตรวจจับ:** `{', '.join(eff['targets'])}`{_tag('targets')}",
        f"- **โซนจับความเคลื่อนไหว (ROI):** {zone_disp}",
    ]
    if bn:
        lines.append(f"- **สภาพปกติที่จำไว้ ({len(bn)}):** `{'; '.join(bn[:3])}`")
    lines.append(f"-# แก้ค่าเฉพาะกล้อง: `!watch cam {cam.get('index', cam['name'])} sensitivity high` | `interval 10` | `zone` | `reset`")
    return "\n".join(lines)


def _format_watch_status_message(watch_cfg: dict, cams: list[dict]) -> str:
    _reset_daily_stats_if_needed()
    now_dt = _now_bkk()
    _restore_snoozes(watch_cfg)
    ch_id = _resolve_alert_channel_id(watch_cfg)
    ch_str = f"<#{ch_id}>" if ch_id else "⚠️ ยังไม่ได้ตั้ง (พิมพ์ `!watch channel here` ในห้องส่วนตัว)"
    mode = watch_cfg["mode"]
    mode_badge = {"off": "⚪ OFF", "home": "🟢 HOME", "night": "🌙 NIGHT", "away": "🛡️ AWAY"}.get(mode, mode.upper())

    armed_list = []
    ptz_list = []
    snoozed_list = []
    custom_cam_list = []
    now_wall = time.time()
    for c in cams:
        armed, _ = is_camera_armed_now(c, watch_cfg, now_dt)
        eff = get_effective_camera_settings(c, watch_cfg)
        if armed:
            extras = []
            if "interval_sec" in eff["overrides_set"]:
                extras.append(f"{eff['interval_sec']}s")
            if "sensitivity" in eff["overrides_set"]:
                extras.append(eff["sensitivity"])
            if eff["zone"]:
                extras.append("zone")
            ext_s = f"({','.join(extras)})" if extras else ""
            armed_list.append(f"`#{c['index']} {c['name']}`{ext_s}")
        if eff["overrides_set"]:
            custom_cam_list.append(f"`#{c['index']} {c['name']}`")
        if eff["is_ptz"]:
            ptz_list.append(f"`#{c['index']} {c['name']}`")
        snz_until = float(_camera_snoozed_until.get(c["id"], 0.0))
        if snz_until > now_wall:
            rem_m = max(1, int((snz_until - now_wall + 59) // 60))
            snoozed_list.append(f"`#{c['index']} {c['name']}` ({rem_m}m)")

    scheds = watch_cfg["schedules"]
    tgts = watch_cfg["targets"]
    sw_txt = f"ทุก `{watch_cfg['sweep_min']}` นาที (Outdoor ไม่ใช่ PTZ)" if watch_cfg["sweep_min"] > 0 else "ปิดอยู่"
    st = _daily_stats

    lines = [
        f"**สถานะระบบเฝ้าระวัง UniFi Protect** ({mode_badge})",
        f"- **ห้องรับแจ้งเตือน:** {ch_str}",
        f"- **เวลาทำงาน (กลุ่ม):** Outdoor `{scheds['outdoor']}` | Indoor `{scheds['indoor']}` (เวลาปัจจุบัน `{now_dt.strftime('%H.%M น.')}`)",
        f"- **กล้องที่กำลังเฝ้าระวังตอนนี้ (`{len(armed_list)}/{len(cams)}`):** " + (", ".join(armed_list) if armed_list else "*ไม่มี*"),
        f"- **สิ่งที่ตรวจจับ (กลุ่ม):** Outdoor `{', '.join(tgts['outdoor'])}` | Indoor `{', '.join(tgts['indoor'])}`",
        f"- **ค่ากลาง (Global):** รอบตรวจ `{watch_cfg['interval_sec']}s` | ความไว `{watch_cfg['sensitivity']}` | คูลดาวน์ `{watch_cfg['cooldown_min']}m` | กรอบตรวจจับ `{'on' if watch_cfg.get('overlay', True) else 'off'}` | Static Sweep: {sw_txt}",
        f"- **Vision Provider:** `{watch_cfg['provider']}` (CF Fallback วันนี้ `{st['vision_cf']}/{watch_cfg['cf_daily_cap']}` | Google `{st['vision_google']}`)",
    ]
    once_map = watch_cfg.get("schedules_once") or {}
    if once_map:
        lines.append("- **เวลาเพิ่มครั้งเดียว:** " + " | ".join(f"{g} `{v}`" for g, v in once_map.items()))
    if _skip_state["reason"]:
        lines.append(f"- ⚠️ **ตรวจได้ไม่เต็มที่ตั้งแต่ `{_skip_state['since_th']}` น.:** `{_skip_state['reason']}`")
    if custom_cam_list:
        lines.append(f"- **กล้องที่ตั้งค่าเฉพาะตัว:** {', '.join(custom_cam_list)} (ดูรายละเอียด: `!watch cam <เลข>`)")
    if ptz_list:
        lines.append(f"- **กล้อง PTZ:** {', '.join(ptz_list)}")
    if snoozed_list:
        lines.append(f"- **พักแจ้งเตือนชั่วคราว:** {', '.join(snoozed_list)}")
    lines.append(
        f"- **สถิติวันนี้ (`{st['date']}`):** รอบตรวจ `{st['ticks']}` | ภาพ `{st['snapshots_ok']}` (err `{st['snapshots_err']}`) | "
        f"Motion `{st['motion_triggers']}` | ข้ามตอนเดินออก `{st.get('departure_skips', 0)}` | Sweep `{st['static_sweeps']}` | PTZ Shift `{st['ptz_shifts']}` | แจ้งเตือน `{st['alerts_sent']}`"
    )
    lines.append("-# พิมพ์ `!watch help` เพื่อดูคำสั่งทั้งหมดค่ะ")
    return "\n".join(lines)

async def handle_watch_command(ctx, raw_args: str = "") -> None:
    """Owner-only `!watch` command router (callable from any channel; alerts go to locked alert channel)."""
    if not is_owner_user(ctx.author):
        await ctx.send("คำสั่งระบบเฝ้าระวังกล้องนี้ให้เฉพาะเจ้าของบอทใช้เท่านั้นนะคะ")
        return

    begin_turn_trace(getattr(ctx.channel, "id", None), f"!watch {raw_args}".strip(), kind="protect")
    args = (raw_args or "").strip()
    tokens = args.split() if args else []
    sub = tokens[0].lower() if tokens else "status"
    rest = tokens[1:]

    if sub in ("help", "?", "-h"):
        await ctx.send(WATCH_HELP_TEXT)
        return

    if not is_protect_configured():
        api_log("ProtectWatch -> UNIFI_API_KEY is not set")
        await ctx.send("ยังไม่ได้ตั้งค่ากุญแจ UniFi เลยค่ะ ช่วยใส่ในการตั้งค่าของบอทก่อนนะคะ")
        return

    watch_cfg = get_watch_config()

    if sub in ("status", "stat", "info", "list"):
        async with ctx.typing():
            try:
                cams = await list_cameras_async(force_refresh=False)
            except Exception:
                cams = []
            await ctx.send(_format_watch_status_message(watch_cfg, cams)[:1950])
        return

    if sub in ("channel", "ch", "alertchannel"):
        arg0 = rest[0].lower() if rest else "here"
        pub_warning = "\n-# หมายเหตุ: ห้องนี้คนอื่นยังมองเห็นได้นะคะ ถ้าจะรับภาพกล้องแนะนำให้ใช้ห้องส่วนตัวค่ะ"
        if arg0 in ("clear", "off", "none", "reset"):
            watch_cfg["alert_channel_id"] = -1
            await save_watch_config(watch_cfg)
            await ctx.send("ยกเลิกห้องรับแจ้งเตือนให้แล้วค่ะ จนกว่าจะตั้งใหม่ฉันจะไม่ส่งแจ้งเตือนนะคะ")
            return
        if arg0 in ("here", "this", "นี้"):
            watch_cfg["alert_channel_id"] = int(ctx.channel.id)
            await save_watch_config(watch_cfg)
            exposed = is_channel_exposed(ctx.channel, getattr(ctx, "guild", None), ctx.author)
            pub_note = pub_warning if exposed else ""
            await ctx.send(
                f"ต่อไปถ้าเจออะไรผิดปกติ ฉันจะแจ้งเตือนในห้อง <#{ctx.channel.id}> นะคะ\n"
                f"-# คำสั่ง `!cam` กับ `!watch` ยังพิมพ์ใช้จากห้องอื่นได้ตามปกติค่ะ{pub_note}"
            )
            return
        m_ch = re.search(r"(\d{15,22})", arg0)
        if m_ch:
            new_id = int(m_ch.group(1))
            target = await _resolve_alert_channel_async(getattr(ctx, "bot", None), {"alert_channel_id": new_id})
            guild = getattr(target, "guild", None)
            allowed = getattr(config, "ALLOWED_GUILD_IDS", None)
            usable = guild is not None and (not allowed or guild.id in allowed)
            if usable:
                try:
                    perms = target.permissions_for(guild.me)
                    usable = bool(perms.send_messages and perms.attach_files)
                except Exception:
                    usable = False
            if not usable:
                await ctx.send("ห้องนั้นฉันใช้ไม่ได้ค่ะ ต้องเป็นห้องในเซิร์ฟเวอร์ที่อนุญาต และฉันต้องมีสิทธิ์ส่งข้อความกับแนบไฟล์นะคะ")
                return
            await update_watch_config(lambda c: c.update({"alert_channel_id": new_id}))
            pub_note = pub_warning if is_channel_exposed(target, guild, ctx.author) else ""
            await ctx.send(f"ต่อไปฉันจะส่งแจ้งเตือนไปที่ห้อง <#{new_id}> นะคะ{pub_note}")
            return
        await ctx.send("ใช้ `!watch channel here` ในห้องส่วนตัวที่ต้องการรับแจ้งเตือน หรือ `!watch channel <#channel>` นะคะ")
        return

    if sub in VALID_WATCH_MODES or sub in ("mode", "preset", "arm", "disarm"):
        if sub in VALID_WATCH_MODES:
            target_mode = sub
        elif sub == "disarm":
            target_mode = "off"
        else:
            target_mode = rest[0].lower() if rest else ""
        alias_map = {"ปิด": "off", "บ้าน": "home", "อยู่บ้าน": "home", "กลางคืน": "night", "นอน": "night", "ไม่อยู่บ้าน": "away", "ออกนอกบ้าน": "away"}
        target_mode = alias_map.get(target_mode, target_mode)
        if target_mode not in VALID_WATCH_MODES:
            await ctx.send("ระบุโหมดให้ถูกต้องนะคะ: `off`, `home`, `night`, หรือ `away` เช่น `!watch mode home` ค่ะ")
            return
        watch_cfg["mode"] = target_mode
        await save_watch_config(watch_cfg)
        ch_warn = ""
        if target_mode != "off" and not _resolve_alert_channel_id(watch_cfg):
            ch_warn = "\n-# อย่าลืมไปพิมพ์ `!watch channel here` ในห้องส่วนตัวที่อยากให้ฉันแจ้งเตือนด้วยนะคะ"
        await ctx.send(f"สลับโหมดเฝ้าระวังเป็น **`{target_mode.upper()}`** ให้แล้วค่ะ{ch_warn}")
        return

    if sub in ("schedule", "sched", "time"):
        if len(rest) < 2:
            await ctx.send("พิมพ์ให้ครบหน่อยนะคะ เช่น `!watch schedule outdoor 22.00-06.00` หรือ `24h` / `off`")
            return
        grp = rest[0].lower()
        if grp in ("out", "outside", "ภายนอก"):
            grp = "outdoor"
        elif grp in ("in", "inside", "ภายใน"):
            grp = "indoor"
        if grp not in VALID_CAMERA_GROUPS:
            await ctx.send("ระบุกลุ่ม `outdoor` หรือ `indoor` นะคะ")
            return
        raw_spec = " ".join(rest[1:]).strip()
        if not is_valid_schedule_spec(raw_spec):
            await ctx.send("รูปแบบเวลาไม่ถูกต้องค่ะ ใส่เป็น `HH.MM-HH.MM [daily|weekdays|weekends|mon,wed,fri|once]` (เช่น `08.00-05.30 once`), `24h`, หรือ `off` นะคะ")
            return
        norm_spec = normalize_schedule_spec(raw_spec)
        if " once@" in norm_spec:
            watch_cfg["schedules_once"][grp] = norm_spec
        else:
            watch_cfg["schedules"][grp] = norm_spec
            watch_cfg["schedules_once"].pop(grp, None)
        await save_watch_config(watch_cfg)
        await ctx.send(f"ตั้งเวลาเฝ้ากล้องกลุ่ม **{GROUP_LABELS_TH[grp]}** เป็น **`{norm_spec}`** ให้แล้วค่ะ")
        return

    if sub in ("cam", "camera"):
        if not rest:
            await ctx.send(
                "พิมพ์หมายเลขหรือชื่อกล้องด้วยนะคะ เช่น `!watch cam 9` (ดูค่าเฉพาะกล้อง), "
                "`!watch cam 9 sensitivity high`, `!watch cam 9 interval 10`, `!watch cam 9 08.00-05.30 once`, หรือ `!watch cam 9 zone`"
            )
            return
        async with ctx.typing():
            try:
                cams = await list_cameras_async(force_refresh=False)
            except Exception as e:
                await ctx.send(f"ดึงรายชื่อกล้องไม่สำเร็จค่ะ {chat_error_line(e, 'WatchCommand')}")
                return
        cam_obj, err = resolve_camera_target(rest[0], cams)
        if cam_obj is None:
            await ctx.send(err)
            return

        watch_cfg = get_watch_config()  # re-read: other changes may have landed during the listing
        cid = cam_obj["id"]
        cam_lbl = f"`#{cam_obj['index']} {cam_obj['name']}`"
        if len(rest) == 1:
            await ctx.send(_format_camera_watch_detail(cam_obj, watch_cfg)[:1950])
            return

        cs_map = copy.deepcopy(watch_cfg.get("camera_settings") or {})
        ov_map = dict(watch_cfg.get("camera_overrides") or {})
        c_cfg = dict(cs_map.get(cid) or {})
        prop = rest[1].lower()
        prop_args = rest[2:]

        async def _commit_cam_cfg() -> None:
            if c_cfg:
                cs_map[cid] = c_cfg
            else:
                cs_map.pop(cid, None)
            if "schedule" in c_cfg:
                ov_map[cid] = c_cfg["schedule"]
            else:
                ov_map.pop(cid, None)
            watch_cfg["camera_settings"] = cs_map
            watch_cfg["camera_overrides"] = ov_map
            await save_watch_config(watch_cfg)

        if prop in ("default", "reset", "clear", "auto") and not prop_args:
            c_cfg.clear()
            await _commit_cam_cfg()
            await ctx.send(f"ล้างการตั้งค่าเฉพาะของกล้อง {cam_lbl} กลับไปใช้ค่ากลางและเวลาตามกลุ่มปกติแล้วค่ะ")
            return

        if prop in ("interval", "poll"):
            if not prop_args:
                eff = get_effective_camera_settings(cam_obj, watch_cfg)
                await ctx.send(f"รอบตรวจของกล้อง {cam_lbl} ตอนนี้คือ `{eff['interval_sec']}s` (ตั้งใหม่: `!watch cam {cam_obj['index']} interval 10` หรือ `default`)")
                return
            v0 = prop_args[0].lower()
            if v0 in ("default", "reset", "clear", "global"):
                c_cfg.pop("interval_sec", None)
                await _commit_cam_cfg()
                await ctx.send(f"คืนค่ารอบตรวจกล้อง {cam_lbl} กลับไปใช้ค่ากลาง (`{watch_cfg['interval_sec']}s`) แล้วค่ะ")
                return
            if not v0.isdigit():
                await ctx.send(f"ใส่จำนวนวินาทีระหว่าง {MIN_WATCH_INTERVAL_SEC}–{MAX_WATCH_INTERVAL_SEC} หรือ `default` นะคะ")
                return
            sec = max(MIN_WATCH_INTERVAL_SEC, min(MAX_WATCH_INTERVAL_SEC, int(v0)))
            c_cfg["interval_sec"] = sec
            await _commit_cam_cfg()
            await ctx.send(f"ตั้งรอบตรวจเฉพาะกล้อง {cam_lbl} เป็นทุก **`{sec}` วินาที** แล้วค่ะ")
            return

        if prop in ("sensitivity", "sens"):
            if not prop_args:
                eff = get_effective_camera_settings(cam_obj, watch_cfg)
                await ctx.send(f"ความไวของกล้อง {cam_lbl} ตอนนี้คือ `{eff['sensitivity']}` (รองรับ: `low`, `normal`, `high`, `default`)")
                return
            v0 = prop_args[0].lower()
            if v0 in ("default", "reset", "clear", "global"):
                c_cfg.pop("sensitivity", None)
                await _commit_cam_cfg()
                await ctx.send(f"คืนค่าความไวกล้อง {cam_lbl} กลับไปใช้ค่ากลาง (`{watch_cfg['sensitivity']}`) แล้วค่ะ")
                return
            if v0 not in VALID_SENSITIVITIES:
                await ctx.send("ความไวรองรับ `low`, `normal`, `high`, หรือ `default` นะคะ")
                return
            c_cfg["sensitivity"] = v0
            await _commit_cam_cfg()
            await ctx.send(f"ตั้งความไวเฉพาะกล้อง {cam_lbl} เป็น **`{v0}`** แล้วค่ะ")
            return

        if prop in ("cooldown", "cd"):
            if not prop_args:
                eff = get_effective_camera_settings(cam_obj, watch_cfg)
                await ctx.send(f"คูลดาวน์ของกล้อง {cam_lbl} ตอนนี้คือ `{eff['cooldown_min']} นาที`")
                return
            v0 = prop_args[0].lower()
            if v0 in ("default", "reset", "clear", "global"):
                c_cfg.pop("cooldown_min", None)
                await _commit_cam_cfg()
                await ctx.send(f"คืนค่าคูลดาวน์กล้อง {cam_lbl} กลับไปใช้ค่ากลาง (`{watch_cfg['cooldown_min']} นาที`) แล้วค่ะ")
                return
            if not v0.isdigit():
                await ctx.send("ใส่จำนวนนาทีระหว่าง 1–60 หรือ `default` นะคะ")
                return
            mins = max(1, min(60, int(v0)))
            c_cfg["cooldown_min"] = mins
            await _commit_cam_cfg()
            await ctx.send(f"ตั้งคูลดาวน์เฉพาะกล้อง {cam_lbl} เป็น **`{mins}` นาที** แล้วค่ะ")
            return

        if prop == "sweep":
            if not prop_args:
                eff = get_effective_camera_settings(cam_obj, watch_cfg)
                await ctx.send(f"Static Sweep ของกล้อง {cam_lbl} ตอนนี้คือ `{eff['sweep_min']} นาที`")
                return
            v0 = prop_args[0].lower()
            if v0 in ("default", "reset", "clear", "global"):
                c_cfg.pop("sweep_min", None)
                await _commit_cam_cfg()
                await ctx.send(f"คืนค่า Static Sweep กล้อง {cam_lbl} กลับไปใช้ค่ากลางแล้วค่ะ")
                return
            if v0 in ("off", "0", "ปิด"):
                c_cfg["sweep_min"] = 0
                await _commit_cam_cfg()
                await ctx.send(f"ปิด Static Sweep เฉพาะกล้อง {cam_lbl} ให้แล้วค่ะ")
                return
            if not v0.isdigit():
                await ctx.send("ระบุจำนวนนาที (10–240), `off`, หรือ `default` นะคะ")
                return
            mins = max(10, min(240, int(v0)))
            c_cfg["sweep_min"] = mins
            await _commit_cam_cfg()
            await ctx.send(f"ตั้ง Static Sweep เฉพาะกล้อง {cam_lbl} เป็นทุก **`{mins}` นาที** แล้วค่ะ")
            return

        if prop in ("targets", "target", "detect"):
            if not prop_args:
                eff = get_effective_camera_settings(cam_obj, watch_cfg)
                await ctx.send(f"ประเภทตรวจจับของกล้อง {cam_lbl} ตอนนี้คือ `{', '.join(eff['targets'])}`")
                return
            if prop_args[0].lower() in ("default", "reset", "clear", "global"):
                c_cfg.pop("targets", None)
                await _commit_cam_cfg()
                await ctx.send(f"คืนค่าประเภทตรวจจับของกล้อง {cam_lbl} กลับไปใช้ตามกลุ่มแล้วค่ะ")
                return
            raw_items = [t.strip().lower() for tok in prop_args for t in tok.split(",") if t.strip()]
            valid_items = list(dict.fromkeys(x for x in raw_items if x in VALID_WATCH_TARGETS))
            if not valid_items:
                await ctx.send(f"ประเภทที่รองรับ: `{', '.join(VALID_WATCH_TARGETS)}` หรือ `default` ค่ะ")
                return
            c_cfg["targets"] = valid_items
            await _commit_cam_cfg()
            await ctx.send(f"ตั้งประเภทตรวจจับเฉพาะกล้อง {cam_lbl} เป็น **`{', '.join(valid_items)}`** แล้วค่ะ")
            return

        if prop in ("overlay", "box", "boxes", "bbox"):
            if not prop_args:
                eff = get_effective_camera_settings(cam_obj, watch_cfg)
                await ctx.send(f"กรอบตรวจจับของกล้อง {cam_lbl} ตอนนี้: `{'on' if eff['overlay'] else 'off'}`")
                return
            v0 = prop_args[0].lower()
            if v0 in ("default", "reset", "clear", "global"):
                c_cfg.pop("overlay", None)
                await _commit_cam_cfg()
                await ctx.send(f"คืนค่ากรอบตรวจจับกล้อง {cam_lbl} กลับไปใช้ค่ากลางแล้วค่ะ")
                return
            if v0 in ("on", "true", "1", "เปิด"):
                c_cfg["overlay"] = True
            elif v0 in ("off", "false", "0", "ปิด"):
                c_cfg["overlay"] = False
            else:
                await ctx.send("ระบุ `on`, `off`, หรือ `default` นะคะ")
                return
            await _commit_cam_cfg()
            await ctx.send(f"ตั้งกรอบตรวจจับเฉพาะกล้อง {cam_lbl} เป็น **`{'on' if c_cfg['overlay'] else 'off'}`** แล้วค่ะ")
            return

        if prop in ("zone", "roi"):
            ctx = private_reply_ctx(ctx)
            if prop_args:
                raw_z = " ".join(prop_args).strip().lower()
                if raw_z in ("off", "clear", "full", "all", "none", "reset", "default"):
                    c_cfg.pop("zone", None)
                    await _commit_cam_cfg()
                    _prev_gray_frames.pop(cid, None)
                    _clear_gray_frames.pop(cid, None)
                    await ctx.send(f"ยกเลิกโซนตรวจจับเฉพาะของกล้อง {cam_lbl} กลับไปจับความเคลื่อนไหวเต็มภาพแล้วค่ะ")
                    return
                parsed_z = normalize_roi_zone(raw_z)
                if parsed_z is None:
                    await ctx.send(
                        "รูปแบบโซนไม่ถูกต้องค่ะ ใส่เป็นเปอร์เซ็นต์ `x1,y1,x2,y2` (0-100 เช่น `25,0,58,38`), "
                        "`left`/`right`/`top`/`bottom`/`center`, หรือ `off` (พิมพ์ `!watch cam "
                        f"{cam_obj['index']} zone` เฉยๆ เพื่อดูกริดพิกัดบนภาพจริงค่ะ)"
                    )
                    return
                c_cfg["zone"] = parsed_z
                await _commit_cam_cfg()
                _prev_gray_frames.pop(cid, None)
                _clear_gray_frames.pop(cid, None)
                zone_note = f"ตั้งโซนจับความเคลื่อนไหวของกล้อง {cam_lbl} เป็น **`{parsed_z[0]},{parsed_z[1]},{parsed_z[2]},{parsed_z[3]}`** แล้วค่ะ"
            else:
                parsed_z = normalize_roi_zone(c_cfg.get("zone"))
                z_txt = f"`{parsed_z[0]},{parsed_z[1]},{parsed_z[2]},{parsed_z[3]}`" if parsed_z else "`ทั้งภาพ (Full)`"
                zone_note = (
                    f"โซนจับความเคลื่อนไหวปัจจุบันของกล้อง {cam_lbl}: {z_txt}\n"
                    f"-# ดูตัวเลขแกน X (ด้านล่าง) และแกน Y (ด้านซ้าย) แล้วสั่ง `!watch cam {cam_obj['index']} zone x1,y1,x2,y2` ได้เลยค่ะ"
                )
            try:
                raw_b, _ = await fetch_camera_snapshot_async(cid, high_quality=True)
                preview_b = await asyncio.to_thread(render_zone_preview_jpeg_sync, raw_b, parsed_z, cam_label=cam_obj["name"])
                await ctx.send(content=zone_note, file=discord.File(io.BytesIO(preview_b), filename="zone_preview.jpg"))
            except Exception:
                await ctx.send(zone_note)
            return

        # Schedule override: `!watch cam <id> [schedule] <on|off|24h|HH.MM-HH.MM [repeat|once]|default>`
        sched_raw = " ".join(prop_args if prop in ("schedule", "sched", "time") else rest[1:]).strip().lower()
        if sched_raw in ("default", "reset", "clear", "auto"):
            c_cfg.pop("schedule", None)
            await _commit_cam_cfg()
            await ctx.send(f"คืนเวลาทำงานของกล้อง {cam_lbl} กลับไปใช้ตามกลุ่มปกติแล้วค่ะ")
            return
        if sched_raw in ("on", "off", "24h"):
            ov_val = sched_raw
        elif is_valid_schedule_spec(sched_raw):
            ov_val = normalize_schedule_spec(sched_raw)
        else:
            await ctx.send(
                "ค่าที่รองรับ: `on`, `off`, `24h`, `HH.MM-HH.MM [daily|weekdays|weekends|mon,wed,fri|once]`, "
                "`interval`, `sensitivity`, `cooldown`, `sweep`, `targets`, `overlay`, `zone`, หรือ `reset` ค่ะ"
            )
            return
        c_cfg["schedule"] = ov_val
        await _commit_cam_cfg()
        await ctx.send(f"ตั้งเวลาเฝ้าเฉพาะกล้อง {cam_lbl} เป็น **`{ov_val}`** ให้แล้วค่ะ")
        return

    if sub == "ptz":
        if len(rest) < 2:
            await ctx.send("พิมพ์ให้ครบหน่อยนะคะ เช่น `!watch ptz 6 on`")
            return
        flag_s = rest[1].lower()
        if flag_s not in ("on", "off", "true", "false", "1", "0", "เปิด", "ปิด"):
            await ctx.send("ระบุ `on` หรือ `off` นะคะ เช่น `!watch ptz 6 on` ค่ะ")
            return
        is_on = flag_s in ("on", "true", "1", "เปิด")
        async with ctx.typing():
            try:
                cams = await list_cameras_async(force_refresh=False)
            except Exception as e:
                await ctx.send(f"ดึงรายชื่อกล้องไม่สำเร็จค่ะ {chat_error_line(e, 'WatchCommand')}")
                return
            cam_obj, err = resolve_camera_target(rest[0], cams)
            if cam_obj is None:
                await ctx.send(err)
                return
            watch_cfg = get_watch_config()
            ptz_map = dict(watch_cfg.get("ptz_cameras") or {})
            ptz_map[cam_obj["id"]] = is_on
            watch_cfg["ptz_cameras"] = ptz_map
            await save_watch_config(watch_cfg)
            state_th = "เปิดโหมด PTZ (ข้าม Static Sweep & รีเซ็ตเฟรมเมื่อหมุนมุมกล้อง)" if is_on else "ปิดโหมด PTZ"
            await ctx.send(f"ตั้งค่ากล้อง `#{cam_obj['index']} {cam_obj['name']}` เป็น **{state_th}** แล้วค่ะ")
        return

    if sub in ("targets", "target", "detect"):
        if len(rest) < 2:
            await ctx.send("พิมพ์ให้ครบหน่อยนะคะ เช่น `!watch targets outdoor human,foreign_object`")
            return
        scope = rest[0].lower()
        groups_to_set = list(VALID_CAMERA_GROUPS) if scope == "all" else ([scope] if scope in VALID_CAMERA_GROUPS else [])
        if not groups_to_set:
            await ctx.send("ระบุกลุ่มเป็น `outdoor`, `indoor`, หรือ `all` นะคะ")
            return
        raw_items = [t.strip().lower() for tok in rest[1:] for t in tok.split(",") if t.strip()]
        valid_items = list(dict.fromkeys(x for x in raw_items if x in VALID_WATCH_TARGETS))
        if not valid_items:
            await ctx.send(f"ประเภทที่รองรับ: `{', '.join(VALID_WATCH_TARGETS)}` ค่ะ")
            return
        for g in groups_to_set:
            watch_cfg["targets"][g] = valid_items
        await save_watch_config(watch_cfg)
        await ctx.send(f"ตั้งประเภทที่จะให้เฝ้าดูของ `{scope}` เป็น **`{', '.join(valid_items)}`** แล้วค่ะ")
        return

    if sub in ("sensitivity", "sens"):
        val = rest[0].lower() if rest else ""
        if val not in VALID_SENSITIVITIES:
            await ctx.send(f"ความไวรองรับ: `low`, `normal`, หรือ `high` (ปัจจุบัน: `{watch_cfg['sensitivity']}`) ค่ะ")
            return
        watch_cfg["sensitivity"] = val
        await save_watch_config(watch_cfg)
        await ctx.send(f"ปรับความไวการจับความเคลื่อนไหวเป็น **`{val}`** ให้แล้วค่ะ")
        return

    if sub in ("interval", "poll"):
        if not rest or not rest[0].isdigit():
            await ctx.send(f"ใส่จำนวนวินาทีระหว่าง {MIN_WATCH_INTERVAL_SEC}–{MAX_WATCH_INTERVAL_SEC} นะคะ ตอนนี้ตั้งไว้ที่ `{watch_cfg['interval_sec']}s`")
            return
        sec = max(MIN_WATCH_INTERVAL_SEC, min(MAX_WATCH_INTERVAL_SEC, int(rest[0])))
        watch_cfg["interval_sec"] = sec
        await save_watch_config(watch_cfg)
        fast_note = "\n-# โหมดเช็คถี่ช่วยให้จับคนเดินผ่านช่วงสั้นๆ ได้ดีขึ้นค่ะ (OpenCV กรองภาพนิ่งให้ก่อนทุกครั้ง ไม่ได้เรียก Vision ทุกรอบ)" if sec <= 20 else ""
        await ctx.send(f"ตั้งรอบเช็คกล้องเป็นทุก **`{sec}` วินาที** แล้วค่ะ{fast_note}")
        return

    if sub in ("overlay", "box", "boxes", "bbox"):
        val = rest[0].lower() if rest else ""
        if val in ("on", "true", "1", "เปิด"):
            watch_cfg["overlay"] = True
        elif val in ("off", "false", "0", "ปิด"):
            watch_cfg["overlay"] = False
        elif not val:
            watch_cfg["overlay"] = not bool(watch_cfg.get("overlay", True))
        else:
            await ctx.send("ระบุ `on` หรือ `off` นะคะ เช่น `!watch overlay on` หรือ `!watch overlay off`")
            return
        await save_watch_config(watch_cfg)
        st_th = "เปิดกรอบตรวจจับบนภาพแจ้งเตือน" if watch_cfg["overlay"] else "ปิดกรอบตรวจจับ (ส่งภาพต้นฉบับโล่งๆ)"
        await ctx.send(f"ตั้งค่าเป็น **{st_th}** แล้วค่ะ")
        return

    if sub in ("cooldown", "cd"):
        if not rest or not rest[0].isdigit():
            await ctx.send(f"ใส่จำนวนนาทีระหว่าง 1–60 นะคะ ตอนนี้ตั้งไว้ที่ `{watch_cfg['cooldown_min']} นาที`")
            return
        mins = max(1, min(60, int(rest[0])))
        watch_cfg["cooldown_min"] = mins
        await save_watch_config(watch_cfg)
        await ctx.send(f"ตั้งระยะห่างการแจ้งเตือนซ้ำเป็น **`{mins}` นาที** ต่อกล้องแล้วค่ะ")
        return

    if sub == "sweep":
        if not rest:
            await ctx.send(f"ระบุจำนวนนาที (10–240) หรือ `off` ค่ะ ปัจจุบันคือ `{watch_cfg['sweep_min']} นาที`")
            return
        if rest[0].lower() in ("off", "0", "ปิด"):
            watch_cfg["sweep_min"] = 0
            await save_watch_config(watch_cfg)
            await ctx.send("ปิดการตรวจภาพนิ่งตามรอบให้แล้วค่ะ ต่อไปจะดูให้เฉพาะตอนมีการเคลื่อนไหวเท่านั้นนะคะ")
            return
        if not rest[0].isdigit():
            await ctx.send("ระบุเป็นตัวเลขนาที (10–240) หรือ `off` นะคะ")
            return
        mins = max(10, min(240, int(rest[0])))
        watch_cfg["sweep_min"] = mins
        await save_watch_config(watch_cfg)
        await ctx.send(f"ตั้งรอบเช็คภาพนิ่ง (Outdoor ที่ไม่ใช่ PTZ) เป็นทุก **`{mins}` นาที** แล้วค่ะ")
        return

    if sub in ("provider", "ai", "model"):
        val = rest[0].lower() if rest else ""
        if val not in VALID_PROVIDERS:
            await ctx.send(f"ระบุ `auto`, `google`, หรือ `cloudflare` ค่ะ (ปัจจุบัน: `{watch_cfg['provider']}`)")
            return
        watch_cfg["provider"] = val
        await save_watch_config(watch_cfg)
        await ctx.send(f"เปลี่ยน Provider ของระบบเฝ้าระวังเป็น **`{val}`** แล้วค่ะ")
        return

    if sub == "baseline":
        if not rest:
            await ctx.send("พิมพ์ให้ครบหน่อยนะคะ เช่น `!watch baseline 6` หรือ `!watch baseline 6 add รถเก๋งสีขาวจอดซ้ายมือ`")
            return
        async with ctx.typing():
            try:
                cams = await list_cameras_async(force_refresh=False)
            except Exception as e:
                await ctx.send(f"ดึงรายชื่อกล้องไม่สำเร็จค่ะ {chat_error_line(e, 'WatchCommand')}")
                return
            cam_obj, err = resolve_camera_target(rest[0], cams)
            if cam_obj is None:
                await ctx.send(err)
                return
            watch_cfg = get_watch_config()
            bn_map = dict(watch_cfg.get("baseline_notes") or {})
            notes = list(bn_map.get(cam_obj["id"]) or [])
            if len(rest) == 1:
                if not notes:
                    await ctx.send(f"กล้อง `#{cam_obj['index']} {cam_obj['name']}` ยังไม่มีบันทึกสภาพปกติค่ะ")
                else:
                    body = "\n".join(f"- `{i}.` {n}" for i, n in enumerate(notes, 1))
                    await ctx.send(f"**สภาพปกติที่จำไว้ของกล้อง `#{cam_obj['index']} {cam_obj['name']}`**\n{body}")
                return
            act_b = rest[1].lower()
            if act_b in ("clear", "reset", "ลบ"):
                bn_map.pop(cam_obj["id"], None)
                watch_cfg["baseline_notes"] = bn_map
                await save_watch_config(watch_cfg)
                await ctx.send(f"ล้างบันทึกสภาพปกติของกล้อง `#{cam_obj['index']} {cam_obj['name']}` ออกให้แล้วค่ะ")
                return
            note_txt = " ".join(rest[2:] if act_b == "add" else rest[1:]).strip()[:120]
            if not note_txt:
                await ctx.send("ใส่ข้อความสภาพปกติที่จะเพิ่มด้วยนะคะ เช่น `!watch baseline 6 add รถเก๋งสีขาวจอดซ้ายมือ` ค่ะ")
                return
            if note_txt not in notes:
                notes.append(note_txt)
            bn_map[cam_obj["id"]] = notes[-10:]
            watch_cfg["baseline_notes"] = bn_map
            await save_watch_config(watch_cfg)
            await ctx.send(f"จำสภาพปกติของกล้อง `#{cam_obj['index']} {cam_obj['name']}` เพิ่มไว้ให้แล้วค่ะ: `{note_txt}`")
        return

    if sub in ("snooze", "mute", "pause"):
        if not rest:
            await ctx.send("พิมพ์ให้ครบหน่อยนะคะ เช่น `!watch snooze 6 30` หรือ `!watch snooze all off`")
            return
        async with ctx.typing():
            try:
                cams = await list_cameras_async(force_refresh=False)
            except Exception as e:
                await ctx.send(f"ดึงรายชื่อกล้องไม่สำเร็จค่ะ {chat_error_line(e, 'WatchCommand')}")
                return
            target_tok = rest[0].lower()
            dur_tok = rest[1].lower() if len(rest) >= 2 else "30"
            targets_c = cams if target_tok == "all" else []
            if target_tok != "all":
                c_obj, err = resolve_camera_target(rest[0], cams)
                if c_obj is None:
                    await ctx.send(err)
                    return
                targets_c = [c_obj]
            if dur_tok in ("off", "0", "clear", "resume", "ยกเลิก"):
                await _set_snooze([c["id"] for c in targets_c], None)
                lbl = "ทุกกล้อง" if target_tok == "all" else f"`#{targets_c[0]['index']} {targets_c[0]['name']}`"
                await ctx.send(f"ยกเลิกการพักแจ้งเตือนของ {lbl} ให้แล้วค่ะ")
                return
            if not dur_tok.isdigit():
                await ctx.send("ระบุจำนวนนาทีเป็นตัวเลข (เช่น `30`) หรือ `off` นะคะ")
                return
            mins = max(1, min(720, int(dur_tok)))
            until_ts = time.time() + mins * 60.0
            await _set_snooze([c["id"] for c in targets_c], until_ts)
            lbl = "ทุกกล้อง" if target_tok == "all" else f"`#{targets_c[0]['index']} {targets_c[0]['name']}`"
            await ctx.send(f"พักแจ้งเตือนของ {lbl} ไว้ให้ **{mins} นาที** แล้วค่ะ")
        return

    if sub in ("check", "test", "scan"):
        ctx = private_reply_ctx(ctx)
        async with ctx.typing():
            try:
                cams = await list_cameras_async(force_refresh=False)
            except Exception as e:
                await ctx.send(f"ดึงรายชื่อกล้องไม่สำเร็จค่ะ {chat_error_line(e, 'WatchCommand')}")
                return
            q = " ".join(rest).strip()
            target_cams: list[dict] = []
            if not q or q.lower() == "outdoor":
                target_cams = [c for c in cams if c["group"] == "outdoor" and c["state"] == "CONNECTED"]
                if not target_cams:
                    target_cams = [c for c in cams if c["state"] == "CONNECTED"][:3]
            elif q.lower() == "indoor":
                target_cams = [c for c in cams if c["group"] == "indoor" and c["state"] == "CONNECTED"]
            else:
                c_obj, err = resolve_camera_target(q, cams)
                if c_obj is None:
                    await ctx.send(err)
                    return
                target_cams = [c_obj]

            if not target_cams:
                await ctx.send("ไม่พบกล้องที่เชื่อมต่ออยู่ในกลุ่มที่ระบุค่ะ")
                return

            if len(target_cams) == 1:
                c = target_cams[0]
                res = await evaluate_camera_once_async(c, watch_cfg, force_vision=True, enforce_cf_cap=False)
                if res.get("status") in ("snapshot_error", "vision_error"):
                    await ctx.send(
                        f"ตรวจกล้อง `{c['name']}` ไม่ได้ค่ะ {chat_error_line(res.get('error'), 'WatchCheck')}"
                    )
                    return
                det = res["detection"]
                matched = res["matched_categories"]
                if matched:
                    emb = _format_alert_embed(
                        c, det, matched, check_kind="manual_check", used_model=res["used_model"], motion_info=res.get("motion")
                    )
                    view = ProtectAlertView(
                        c,
                        await asyncio.to_thread(_downscale_jpeg_sync, res["jpeg_bytes"]),
                        det.get("objects_seen") or [],
                        summary_th=det.get("summary_th") or "",
                        categories=matched,
                    )
                    attach_bytes = res["jpeg_bytes"]
                    eff_c = res.get("effective_settings") or get_effective_camera_settings(c, watch_cfg)
                    if eff_c["overlay"]:
                        attach_bytes = await asyncio.to_thread(
                            render_detection_overlay_jpeg_sync,
                            res["jpeg_bytes"],
                            det.get("detections"),
                            matched_categories=matched,
                            fallback_motion_box_2d=None,
                        )
                    sent = await ctx.send(
                        embed=emb,
                        file=discord.File(io.BytesIO(attach_bytes), filename="alert.jpg"),
                        view=view,
                    )
                    view.message = sent
                else:
                    summary = det.get("summary_th") or "ตอนนี้ดูเรียบร้อยดี ไม่มีอะไรผิดปกติค่ะ"
                    emb = discord.Embed(
                        title=f"กล้อง #{c['index']} {c['name']} — ปกติ",
                        description=(
                            f"{summary}\n"
                            f"-# เวลา `{_now_bkk().strftime('%d/%m/%Y %H.%M.%S')}` · `{res['used_model']}`"
                        ),
                        color=discord.Color.green(),
                    )
                    emb.set_image(url="attachment://check.jpg")
                    await ctx.send(embed=emb, file=discord.File(io.BytesIO(res["jpeg_bytes"]), filename="check.jpg"))
                return

            rows = []
            for c in target_cams:
                res = await evaluate_camera_once_async(c, watch_cfg, force_vision=True, enforce_cf_cap=False)
                if res.get("status") in ("snapshot_error", "vision_error"):
                    rows.append(f"- 🔴 `#{c['index']} {c['name']}` — {chat_error_line(res.get('error'), 'WatchCheck')}")
                    continue
                det = res["detection"]
                matched = res["matched_categories"]
                ico = "🚨" if "human" in matched else ("⚠️" if matched else "🟢")
                cat_s = f"[`{','.join(matched)}`] " if matched else ""
                rows.append(f"- {ico} **`#{c['index']} {c['name']}`** {cat_s}— {det.get('summary_th') or 'ปกติ'} (`{res['used_model']}`)")
            await ctx.send(f"**ผลตรวจกล้อง (`{len(target_cams)}` ตัว)**\n" + "\n".join(rows)[:1850])
        return

    await ctx.send(WATCH_HELP_TEXT)
