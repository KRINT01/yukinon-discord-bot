"""
UniFi Protect Phase 2 — Scheduled Bot Vision Watch Loop:
  - Background `asyncio` loop polling armed cameras on staggered schedule (`Semaphore(2)`).
  - Layer 1: OpenCV (or Pillow fallback) luminance-normalized motion gate with top-12% OSD
    clock & bottom-right watermark masking, IR lighting-shift guard, and PTZ global-shift guard.
  - Layer 2: Periodic static sweep (non-PTZ outdoor cameras) comparing against saved baseline notes.
  - Gemma 4 Vision structured JSON classifier (Google AI Studio 31B -> 26B with 8s timeout &
    120s cooldown -> Cloudflare `@cf/google/gemma-4-26b-a4b-it` capped at 250 fallback calls/day).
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
)
from persona import is_owner_user, sanitize_yukino_output
from unifi_protect import (
    GROUP_LABELS_TH,
    VALID_CAMERA_GROUPS,
    _sanitize_inline_code,
    call_protect_gemma_vision_async,
    fetch_camera_snapshot_async,
    inspect_camera_snapshot_with_gemma_async,
    is_protect_configured,
    list_cameras_async,
    resolve_camera_target,
)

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
    "camera_overrides": {},  # cam_id -> "on" | "off" | "24h" | "HH.MM-HH.MM"
    "ptz_cameras": {},       # cam_id -> bool
    "baseline_notes": {},    # cam_id -> list[str]
}

_TIME_RANGE_RE = re.compile(
    r"^\s*(\d{1,2})[:.](\d{2})\s*(?:-|–|ถึง|to)\s*(\d{1,2})[:.](\d{2})\s*$",
    re.IGNORECASE,
)

# Transient in-RAM watcher state (never written to disk)
_watcher_task: asyncio.Task | None = None
_prev_gray_frames: dict[str, tuple[object, float]] = {}  # cam_id -> (small_gray_frame, raw_mean)
_last_sweep_ts: dict[str, float] = {}                    # cam_id -> monotonic ts
_last_alert_state: dict[tuple[str, str], dict] = {}      # (cam_id, category) -> {"ts": float, "human_count": int}
_camera_snoozed_until: dict[str, float] = {}             # cam_id -> wall time.time()
_camera_fail_backoff_until: dict[str, float] = {}        # cam_id -> monotonic ts
_camera_consec_errors: dict[str, int] = {}

_daily_stats: dict = {
    "date": "",
    "ticks": 0,
    "snapshots_ok": 0,
    "snapshots_err": 0,
    "motion_triggers": 0,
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
            "static_sweeps": 0,
            "ptz_shifts": 0,
            "vision_google": 0,
            "vision_cf": 0,
            "alerts_sent": 0,
            "last_tick_th": "",
        })


def parse_schedule_range(spec: str) -> tuple[int, int] | None:
    """Parses `HH.MM-HH.MM` or `HH:MM-HH:MM` into `(start_minutes, end_minutes)`."""
    m = _TIME_RANGE_RE.match(spec or "")
    if not m:
        return None
    sh, sm, eh, em = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
    if not (0 <= sh <= 23 and 0 <= sm <= 59 and 0 <= eh <= 24 and 0 <= em <= 59):
        return None
    if eh == 24 and em != 0:
        return None
    return sh * 60 + sm, (eh % 24) * 60 + em


def is_valid_schedule_spec(spec: str) -> bool:
    s = (spec or "").strip().lower()
    if s in ("off", "ปิด", "24h", "always", "allday", "ตลอดวัน", "24/7"):
        return True
    return parse_schedule_range(s) is not None


def normalize_schedule_spec(spec: str) -> str:
    s = (spec or "").strip().lower()
    if s in ("off", "ปิด"):
        return "off"
    if s in ("24h", "always", "allday", "ตลอดวัน", "24/7"):
        return "24h"
    parsed = parse_schedule_range(s)
    if parsed is None:
        return "off"
    s_min, e_min = parsed
    return f"{s_min // 60:02d}.{s_min % 60:02d}-{e_min // 60:02d}.{e_min % 60:02d}"


def is_time_in_schedule(spec: str, now_dt: datetime | None = None) -> bool:
    """Evaluates whether `now_dt` (Asia/Bangkok) falls inside `spec` (supports midnight wrap-around)."""
    s = (spec or "").strip().lower()
    if s in ("", "off", "ปิด"):
        return False
    if s in ("24h", "always", "allday", "ตลอดวัน", "24/7"):
        return True
    parsed = parse_schedule_range(s)
    if parsed is None:
        return False
    start_m, end_m = parsed
    dt = now_dt or _now_bkk()
    cur_m = dt.hour * 60 + dt.minute
    if start_m == end_m:
        return True
    if start_m < end_m:
        return start_m <= cur_m < end_m
    return cur_m >= start_m or cur_m < end_m


def normalize_watch_config(raw: dict | None) -> dict:
    """Returns a complete, validated watch configuration dict with safe defaults."""
    cfg = copy.deepcopy(DEFAULT_WATCH_CONFIG)
    if not isinstance(raw, dict):
        return cfg

    mode = str(raw.get("mode") or "off").strip().lower()
    if mode in VALID_WATCH_MODES:
        cfg["mode"] = mode

    try:
        cfg["alert_channel_id"] = max(0, int(raw.get("alert_channel_id") or 0))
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

    if isinstance(raw.get("camera_overrides"), dict):
        clean_ov = {}
        for cid, val in raw["camera_overrides"].items():
            s_cid = str(cid or "").strip()
            s_val = str(val or "").strip().lower()
            if s_cid and (s_val in ("on", "off", "24h") or is_valid_schedule_spec(s_val)):
                clean_ov[s_cid] = s_val if s_val in ("on", "off", "24h") else normalize_schedule_spec(s_val)
        cfg["camera_overrides"] = clean_ov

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


def is_camera_ptz(cam: dict, watch_cfg: dict) -> bool:
    cid = str(cam.get("id") or "")
    ptz_map = watch_cfg.get("ptz_cameras") or {}
    if cid in ptz_map:
        return bool(ptz_map[cid])
    return bool(cam.get("is_ptz"))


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
    overrides = watch_cfg.get("camera_overrides") or {}
    ov = overrides.get(cid)

    if ov == "off":
        return False, "override=off"
    if ov == "24h":
        return True, "override=24h"
    if ov and ov != "on":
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
            return is_time_in_schedule(sched, now_dt), f"home/outdoor({sched})"
        if grp == "indoor":
            return False, "home/indoor=off"
        if ov == "on":
            sched = schedules.get("outdoor") or "22.00-06.00"
            return is_time_in_schedule(sched, now_dt), "override=on"
        return False, "unassigned"

    if mode == "night":
        if grp == "outdoor":
            sched = schedules.get("outdoor") or "22.00-06.00"
            if sched == "off":
                sched = "22.00-06.00"
            return is_time_in_schedule(sched, now_dt), f"night/outdoor({sched})"
        if grp == "indoor":
            sched = schedules.get("indoor") or "23.00-06.00"
            if sched == "off":
                sched = "23.00-06.00"
            return is_time_in_schedule(sched, now_dt), f"night/indoor({sched})"
        if ov == "on":
            sched = schedules.get("outdoor") or "22.00-06.00"
            return is_time_in_schedule(sched, now_dt), "override=on"
        return False, "unassigned"

    return False, "unknown_mode"


# ==============================================================================
# LAYER 1: OPENCV (WITH PILLOW FALLBACK) MOTION GATE + OSD MASK + PTZ GUARD
# ==============================================================================
def _decode_masked_small_gray_sync(jpeg_bytes: bytes) -> tuple[object | None, float, float]:
    """
    Decodes JPEG to a compact `320x180` grayscale frame (`~57 KB`), computes raw mean/std
    (for blank & IR lighting-jump guards), and zeroes out:
      - Top 12% strip (`y < 22`): ticking timestamps on TP-Link VIGI & Reolink Doorbell.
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
            small[0:22, :] = 0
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
            dr.rectangle([0, 0, 320, 21], fill=0)
            dr.rectangle([210, 152, 320, 180], fill=0)
            return small, raw_mean, raw_std
    except Exception:
        return None, 0.0, 0.0


def analyze_motion_diff_sync(
    cam_id: str,
    jpeg_bytes: bytes,
    *,
    cam_group: str = "outdoor",
    sensitivity: str = "normal",
    is_ptz: bool = False,
) -> dict:
    """
    Compares `jpeg_bytes` against the previous in-RAM `320x180` grayscale frame for `cam_id`.
    Returns:
      `status`: `"baseline_init" | "blank" | "lighting_shift" | "ptz_shift" | "motion" | "still" | "decode_error"`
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

    active_area = float((320 * 180) - (320 * 22) - (110 * 28))
    changed_pct = 0.0
    largest_blob_pct = 0.0
    motion_box_2d: list[int] | None = None

    used_cv2 = False
    try:
        import cv2
        import numpy as np

        if isinstance(cur_frame, np.ndarray) and isinstance(prev_frame, np.ndarray):
            used_cv2 = True
            cur_f = cur_frame.astype(np.float32)
            prev_f = prev_frame.astype(np.float32)
            mask = np.ones((180, 320), dtype=bool)
            mask[0:22, :] = False
            mask[152:180, 210:320] = False
            c_mean = float(np.mean(cur_f[mask]))
            p_mean = float(np.mean(prev_f[mask]))
            if abs(c_mean - p_mean) > 1.0:
                cur_norm = np.clip(cur_f - (c_mean - p_mean), 0, 255).astype(np.uint8)
            else:
                cur_norm = cur_frame
            cur_norm[~mask] = 0
            prev_u8 = prev_frame.copy()
            prev_u8[~mask] = 0

            blur_cur = cv2.GaussianBlur(cur_norm, (5, 5), 0)
            blur_prev = cv2.GaussianBlur(prev_u8, (5, 5), 0)
            diff = cv2.absdiff(blur_cur, blur_prev)
            _, thresh = cv2.threshold(diff, 24, 255, cv2.THRESH_BINARY)
            thresh[~mask] = 0

            changed_px = int(cv2.countNonZero(thresh))
            changed_pct = round((changed_px / active_area) * 100.0, 2)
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
    except Exception:
        used_cv2 = False

    if not used_cv2:
        try:
            from PIL import ImageChops, ImageFilter

            b1 = cur_frame.filter(ImageFilter.GaussianBlur(radius=1.5))
            b2 = prev_frame.filter(ImageFilter.GaussianBlur(radius=1.5))
            diff_im = ImageChops.difference(b1, b2)
            hist = diff_im.histogram()
            changed_px = sum(hist[26:]) if len(hist) >= 256 else 0
            changed_pct = round((changed_px / active_area) * 100.0, 2)
            largest_blob_pct = changed_pct
        except Exception:
            return {
                "status": "decode_error",
                "has_motion": False,
                "changed_pct": 0.0,
                "largest_blob_pct": 0.0,
                "luma_delta": round(luma_delta, 1),
            }

    if is_ptz and changed_pct >= 50.0:
        return {
            "status": "ptz_shift",
            "has_motion": False,
            "changed_pct": changed_pct,
            "largest_blob_pct": largest_blob_pct,
            "luma_delta": round(luma_delta, 1),
        }

    triggered = bool(changed_pct >= min_changed_pct and largest_blob_pct >= min_blob_pct)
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
        '  "summary_th": "สรุปสั้นๆ 1-2 ประโยคด้วยภาษาพูดธรรมชาติของยูกิโนะ (สุภาพ คมคาย ลงท้ายค่ะ/นะคะ ไม่ใช้ภาษาทางการแบบรายงาน รปภ. และไม่ใส่อิโมจิ เช่น มีคนเดินอยู่ใกล้ประตูรั้ว 1 คนค่ะ หรือ หน้าบ้านเรียบร้อยดี ไม่มีอะไรผิดปกติค่ะ)",\n'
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
        # Reject tiny noise (<1.5%) or lazy full-frame boxes (>96% x >96%)
        if (y2 - y1) < 15 or (x2 - x1) < 15:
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


def _draw_unifi_category_icon(draw, lbl_key: str, ix: int, iy: int, size: int) -> None:
    """Draws a crisp minimal white vector icon inside the UniFi Protect-style blue pill."""
    white = (255, 255, 255, 255)
    s = max(8, int(size))
    cx = ix + s // 2
    lw = max(1, s // 7)

    if lbl_key == "human":
        # Head circle
        hr = max(2, int(round(s * 0.16)))
        hy = iy + hr + 1
        draw.ellipse([cx - hr, hy - hr, cx + hr, hy + hr], fill=white)
        # Torso + stride legs (UniFi Protect walking-person cue)
        neck_y = hy + hr + 1
        hip_y = iy + int(round(s * 0.64))
        foot_y = iy + s - 1
        draw.line([cx, neck_y, cx, hip_y], fill=white, width=max(2, lw + 1))
        # Arms
        arm_y = neck_y + max(1, int(round(s * 0.12)))
        arm_dx = max(2, int(round(s * 0.28)))
        draw.line([cx - arm_dx, arm_y + 1, cx, arm_y, cx + arm_dx, arm_y + 2], fill=white, width=lw)
        # Legs
        leg_dx = max(2, int(round(s * 0.24)))
        draw.line([cx, hip_y, cx - leg_dx, foot_y], fill=white, width=lw)
        draw.line([cx, hip_y, cx + leg_dx, foot_y], fill=white, width=lw)
    elif lbl_key == "vehicle":
        # Minimal compact car silhouette
        top_y = iy + int(round(s * 0.22))
        mid_y = iy + int(round(s * 0.48))
        bot_y = iy + int(round(s * 0.76))
        draw.polygon(
            [(ix + 2, mid_y), (ix + max(3, s // 4), top_y), (ix + s - max(3, s // 4), top_y), (ix + s - 2, mid_y)],
            fill=white,
        )
        draw.rectangle([ix + 1, mid_y, ix + s - 1, bot_y], fill=white)
        wr = max(1, s // 7)
        draw.ellipse([ix + 2, bot_y - wr, ix + 2 + wr * 2, bot_y + wr], fill=white)
        draw.ellipse([ix + s - 2 - wr * 2, bot_y - wr, ix + s - 2, bot_y + wr], fill=white)
    elif lbl_key == "animal":
        # Minimal paw icon (main pad + 3 toes)
        pr = max(2, int(round(s * 0.22)))
        py = iy + int(round(s * 0.66))
        draw.ellipse([cx - pr, py - pr, cx + pr, py + pr], fill=white)
        tr = max(1, int(round(s * 0.12)))
        for dx, dy in ((-int(round(s * 0.26)), -int(round(s * 0.18))), (0, -int(round(s * 0.30))), (int(round(s * 0.26)), -int(round(s * 0.18)))):
            tx, ty = cx + dx, py + dy
            draw.ellipse([tx - tr, ty - tr, tx + tr, ty + tr], fill=white)
    else:
        # Minimal package / object box outline
        pad = max(1, s // 8)
        draw.rectangle([ix + pad, iy + pad, ix + s - pad, iy + s - pad], outline=white, width=lw)
        draw.line([ix + pad, iy + s // 2, ix + s - pad, iy + s // 2], fill=white, width=1)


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
    blue rounded pill with crisp white icon + white label/confidence text onto an alert JPEG
    in RAM (returns original `jpeg_bytes` if Pillow is unavailable or no boxes apply).
    """
    if not jpeg_bytes:
        return jpeg_bytes
    allowed = set(matched_categories) if matched_categories else None
    boxes = [
        d for d in (detections or [])
        if isinstance(d, dict) and d.get("box_2d") and (allowed is None or d.get("label") in allowed)
    ]
    if not boxes and fallback_motion_box_2d and len(fallback_motion_box_2d) == 4 and matched_categories:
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

        for det in boxes[:5]:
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

            # 2. Label text (white) + compact white vector icon inside rounded translucent blue pill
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

            icon_sz = max(9, min(20, int(round(th * 0.95))))
            icon_gap = max(4, font_sz // 4)
            pad_x = max(6, font_sz // 2)
            pad_y = max(3, font_sz // 4)

            pill_w = pad_x + icon_sz + icon_gap + tw + pad_x
            pill_h = max(th, icon_sz) + pad_y * 2
            gap_above = max(3, stroke_w + 1)

            px1 = min(max(2, x1), max(2, w - pill_w - 2))
            py1 = y1 - pill_h - gap_above
            if py1 < 2:
                py1 = min(y1 + stroke_w + 2, max(2, h - pill_h - 2))
            px2 = min(w - 2, px1 + pill_w)
            py2 = min(h - 2, py1 + pill_h)
            radius = max(3, min(8, pill_h // 4))

            if hasattr(draw, "rounded_rectangle"):
                draw.rounded_rectangle([px1, py1, px2, py2], radius=radius, fill=pill_bg)
            else:
                draw.rectangle([px1, py1, px2, py2], fill=pill_bg)

            icon_x = px1 + pad_x
            icon_y = py1 + (pill_h - icon_sz) // 2
            _draw_unifi_category_icon(draw, lbl_key, icon_x, icon_y, icon_sz)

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
    if not m:
        return default
    try:
        data = json.loads(m.group(0))
        if not isinstance(data, dict):
            return default
    except Exception:
        return default

    human_det = bool(data.get("human_detected"))
    try:
        human_cnt = max(0, int(data.get("human_count") or (1 if human_det else 0)))
    except Exception:
        human_cnt = 1 if human_det else 0
    if human_cnt > 0:
        human_det = True

    foreign_det = bool(data.get("foreign_object_detected"))
    vehicle_det = bool(data.get("vehicle_detected"))
    animal_det = bool(data.get("animal_detected"))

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
    _reset_daily_stats_if_needed()
    cap = int(watch_cfg.get("cf_daily_cap", 250))
    return int(_daily_stats.get("vision_cf", 0)) < cap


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
        max_output_tokens=480,
        max_dim=1024,
        provider_mode=prov_mode,
        allow_cf_fallback=allow_cf,
        purpose=f"Watch-{check_kind}",
    )
    if used_model.startswith("cf/"):
        _daily_stats["vision_cf"] += 1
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


class ProtectAlertView(discord.ui.View):
    """Owner-only interactive controls attached to every Phase 2 security alert."""

    def __init__(self, cam: dict, alert_jpeg: bytes, detected_objects: list[str], summary_th: str = ""):
        super().__init__(timeout=1800)
        self.cam = dict(cam)
        self.alert_jpeg = alert_jpeg
        self.detected_objects = list(detected_objects or [])
        self.summary_th = summary_th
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
            watch_cfg = get_watch_config()
            bn_map = dict(watch_cfg.get("baseline_notes") or {})
            cur_notes = list(bn_map.get(self.cam["id"]) or [])
            non_human_objs = [
                o for o in self.detected_objects
                if not any(h in o.lower() for h in ("person", "human", "man", "woman", "people", "บุคคล", "คน"))
            ]
            note_text = ", ".join(non_human_objs[:4]) if non_human_objs else (self.summary_th[:90] or "normal scene object")
            if note_text and note_text not in cur_notes:
                cur_notes.append(note_text[:120])
                bn_map[self.cam["id"]] = cur_notes[-10:]
                watch_cfg["baseline_notes"] = bn_map
                await save_watch_config(watch_cfg)
            await interaction.followup.send(
                f"จำสภาพปกติของกล้อง **`{self.cam['name']}`** ไว้ให้แล้วค่ะ: `{note_text}`\n"
                "-# รอบหน้าฉันจะไม่เตือนเรื่องนี้อีกนะคะ (ดูหรือแก้ได้ที่ `!watch baseline`)",
                ephemeral=True,
            )
        except Exception as e:
            await interaction.followup.send(f"บันทึกสภาพปกติไม่สำเร็จค่ะ: {e}", ephemeral=True)

    @discord.ui.button(label="ดูภาพล่าสุด", emoji="🔄", style=discord.ButtonStyle.primary)
    async def latest_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.defer()
        try:
            raw_b, meta = await fetch_camera_snapshot_async(self.cam["id"], high_quality=True)
            self.alert_jpeg = raw_b
            ts = _now_bkk().strftime("%d/%m/%Y %H.%M.%S")
            await interaction.followup.send(
                content=f"ภาพล่าสุดจากกล้อง **`#{self.cam.get('index', '?')} {self.cam['name']}`** (`{meta.get('width', 0)}×{meta.get('height', 0)}` | `{ts}`)",
                file=discord.File(io.BytesIO(raw_b), filename="latest.jpg"),
            )
        except Exception as e:
            await interaction.followup.send(f"ดึงภาพล่าสุดไม่สำเร็จค่ะ: {e}", ephemeral=True)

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
            await interaction.followup.send(f"วิเคราะห์ภาพไม่สำเร็จค่ะ: {e}", ephemeral=True)

    @discord.ui.button(label="พักกล้องนี้ 30 นาที", emoji="🔕", style=discord.ButtonStyle.danger)
    async def snooze_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        _camera_snoozed_until[self.cam["id"]] = time.time() + 1800.0
        await interaction.response.send_message(
            f"พักแจ้งเตือนกล้อง **`{self.cam['name']}`** ไว้ให้ 30 นาทีแล้วค่ะ (ยกเลิกได้ด้วย `!watch snooze {self.cam.get('index', self.cam['name'])} off`)",
            ephemeral=True,
        )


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


async def evaluate_camera_once_async(
    cam: dict,
    watch_cfg: dict,
    *,
    force_vision: bool = False,
    enforce_cf_cap: bool = True,
) -> dict:
    """
    Runs one complete Layer 1 -> Layer 2 check for a single camera.
    Returns a structured evaluation record (does not post to Discord itself).
    """
    cid = cam["id"]
    grp = str(cam.get("group") or "unassigned").lower()
    is_ptz = is_camera_ptz(cam, watch_cfg)
    now_mono = time.monotonic()

    if not force_vision and now_mono < float(_camera_fail_backoff_until.get(cid, 0.0)):
        return {"cam": cam, "status": "backoff", "should_alert": False}

    try:
        jpeg_bytes, snap_meta = await fetch_camera_snapshot_async(cid, high_quality=True)
        _camera_consec_errors[cid] = 0
        _daily_stats["snapshots_ok"] += 1
    except Exception as e:
        _daily_stats["snapshots_err"] += 1
        err_cnt = _camera_consec_errors.get(cid, 0) + 1
        _camera_consec_errors[cid] = err_cnt
        if err_cnt >= 3:
            _camera_fail_backoff_until[cid] = now_mono + 300.0
        debug_log("protect", "WatchSnapErr", f"cam={cam['name']} consec={err_cnt} err={str(e)[:100]}")
        return {"cam": cam, "status": "snapshot_error", "error": str(e), "should_alert": False}

    motion_info = await asyncio.to_thread(
        analyze_motion_diff_sync,
        cid,
        jpeg_bytes,
        cam_group=grp,
        sensitivity=str(watch_cfg.get("sensitivity") or "normal"),
        is_ptz=is_ptz,
    )

    if motion_info["status"] == "ptz_shift":
        _daily_stats["ptz_shifts"] += 1
        debug_log("protect", "WatchPtzShift", f"cam={cam['name']} changed={motion_info['changed_pct']}% -> baseline reset")

    check_kind = ""
    if force_vision:
        check_kind = "manual"
    elif motion_info["has_motion"]:
        check_kind = "motion"
        _daily_stats["motion_triggers"] += 1
    elif (
        motion_info["status"] == "still"
        and grp == "outdoor"
        and not is_ptz
        and int(watch_cfg.get("sweep_min") or 0) > 0
    ):
        sweep_sec = float(watch_cfg["sweep_min"]) * 60.0
        last_sw = float(_last_sweep_ts.get(cid, 0.0))
        if last_sw == 0.0:
            _last_sweep_ts[cid] = now_mono
        elif (now_mono - last_sw) >= sweep_sec:
            check_kind = "static_sweep"
            _last_sweep_ts[cid] = now_mono
            _daily_stats["static_sweeps"] += 1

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
        return {
            "cam": cam,
            "status": "vision_error",
            "error": str(e),
            "motion": motion_info,
            "should_alert": False,
        }

    grp_key = "indoor" if grp == "indoor" else "outdoor"
    watched_targets = set((watch_cfg.get("targets") or {}).get(grp_key) or ("human", "foreign_object"))
    matched_cats = [c for c in detection.get("alert_categories") or [] if c in watched_targets]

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
            int(watch_cfg.get("cooldown_min") or 5),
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
    }


async def run_watch_tick_async(bot: discord.Client) -> dict:
    """Executes one complete polling cycle across all currently armed cameras."""
    _reset_daily_stats_if_needed()
    watch_cfg = get_watch_config()
    mode = str(watch_cfg.get("mode") or "off").lower()
    if mode == "off" or not is_protect_configured():
        return {"skipped": "disabled"}

    skip_reason = _should_skip_tick_for_resources()
    if skip_reason:
        debug_log("protect", "WatchTickSkip", f"reason={skip_reason}")
        return {"skipped": skip_reason}

    alert_channel = await _resolve_alert_channel_async(bot, watch_cfg)
    if alert_channel is None:
        debug_log("protect", "WatchTickSkip", "reason=no_alert_channel")
        return {"skipped": "no_alert_channel"}

    try:
        cams = await list_cameras_async(force_refresh=False)
    except Exception as e:
        api_log(f"ProtectWatch -> list_cameras failed: {str(e)[:120]}")
        return {"skipped": "list_failed"}

    now_dt = _now_bkk()
    armed_cams = [
        c for c in cams
        if c.get("state") == "CONNECTED" and is_camera_armed_now(c, watch_cfg, now_dt)[0]
    ]
    if not armed_cams:
        return {"armed": 0, "alerts": 0}

    _daily_stats["ticks"] += 1
    _daily_stats["last_tick_th"] = now_dt.strftime("%H.%M.%S")

    interval_sec = max(MIN_WATCH_INTERVAL_SEC, int(watch_cfg.get("interval_sec") or 60))
    stagger_sec = min(3.0, max(0.25, (interval_sec * 0.35) / max(1, len(armed_cams))))

    alerts_sent = 0
    for idx, cam in enumerate(armed_cams):
        if idx > 0:
            await asyncio.sleep(stagger_sec)
        res = await evaluate_camera_once_async(cam, watch_cfg, force_vision=False, enforce_cf_cap=True)
        if res.get("should_alert") and res.get("jpeg_bytes"):
            fire_cats = res["fire_categories"]
            det = res["detection"]
            record_alert_emitted(cam["id"], fire_cats, int(det.get("human_count") or 0))
            _daily_stats["alerts_sent"] += 1
            alerts_sent += 1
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
                    res["jpeg_bytes"],
                    det.get("objects_seen") or [],
                    summary_th=det.get("summary_th") or "",
                )
                attach_bytes = res["jpeg_bytes"]
                if watch_cfg.get("overlay", True):
                    attach_bytes = await asyncio.to_thread(
                        render_detection_overlay_jpeg_sync,
                        res["jpeg_bytes"],
                        det.get("detections"),
                        matched_categories=fire_cats,
                        fallback_motion_box_2d=(res.get("motion") or {}).get("motion_box_2d"),
                    )
                sent_msg = await alert_channel.send(
                    embed=emb,
                    file=discord.File(io.BytesIO(attach_bytes), filename="alert.jpg"),
                    view=view,
                )
                view.message = sent_msg
                api_log(
                    f"ProtectWatch ALERT -> cam='{cam['name']}' cats={fire_cats} "
                    f"model={res.get('used_model')} ch={alert_channel.id}"
                )
            except Exception as e:
                api_log(f"ProtectWatch -> failed to post alert for '{cam['name']}': {type(e).__name__}: {str(e)[:100]}")

    return {"armed": len(armed_cams), "alerts": alerts_sent}


async def _watcher_loop_worker(bot: discord.Client) -> None:
    await asyncio.sleep(5.0)
    api_log("ProtectWatch -> background watch loop started.")
    try:
        while True:
            t_start = time.monotonic()
            watch_cfg = get_watch_config()
            interval_sec = max(MIN_WATCH_INTERVAL_SEC, int(watch_cfg.get("interval_sec") or 60))
            try:
                if bot.is_ready() and getattr(config.state, "profiles_restored", True):
                    await run_watch_tick_async(bot)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                api_log(f"ProtectWatch -> tick error ({type(e).__name__}: {str(e)[:120]})")
            elapsed = time.monotonic() - t_start
            sleep_for = max(2.0, float(interval_sec) - elapsed)
            await asyncio.sleep(sleep_for)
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
    "- `!watch mode <off|home|night|away>` (หรือ `!watch home|night|away|off`) — เปลี่ยนโหมดเฝ้าระวัง (`home` = Outdoor 22.00-06.00, Indoor ปิด)\n"
    "- `!watch schedule <outdoor|indoor> <HH.MM-HH.MM|24h|off>` — ตั้งช่วงเวลาทำงานของแต่ละกลุ่ม\n"
    "- `!watch cam <เลข/ชื่อ> <on|off|24h|HH.MM-HH.MM|default>` — ตั้งค่าเฉพาะรายกล้อง\n"
    "- `!watch ptz <เลข/ชื่อ> <on|off>` — ระบุกล้อง PTZ (กันแจ้งเตือนผิดพลาดตอนหมุนมุมกล้อง)\n"
    "- `!watch targets <outdoor|indoor|all> <human,foreign_object,vehicle,animal>` — เลือกประเภทสิ่งที่ให้แจ้งเตือน\n"
    "- `!watch sensitivity <low|normal|high>` | `!watch interval <10-600 วินาที>` | `!watch cooldown <นาที>` | `!watch sweep <นาที|off>` | `!watch overlay <on|off>`\n"
    "- `!watch provider <auto|google|cloudflare>` — เลือกช่องทางวิเคราะห์ภาพ (`auto` สลับไป Cloudflare เร็วใน 8s)\n"
    "- `!watch baseline <เลข/ชื่อ> [add <ข้อความ>|clear]` — ดู/เพิ่ม/ล้างบันทึกสภาพปกติของกล้อง\n"
    "- `!watch snooze <เลข/ชื่อ|all> [นาที|off]` — พักแจ้งเตือนชั่วคราว\n"
    "- `!watch check [เลข/ชื่อ|outdoor|indoor]` — ลองตรวจภาพจากกล้องทันทีในห้องนี้"
)


def _format_watch_status_message(watch_cfg: dict, cams: list[dict]) -> str:
    _reset_daily_stats_if_needed()
    now_dt = _now_bkk()
    ch_id = _resolve_alert_channel_id(watch_cfg)
    ch_str = f"<#{ch_id}>" if ch_id else "⚠️ ยังไม่ได้ตั้ง (พิมพ์ `!watch channel here` ในห้องส่วนตัว)"
    mode = watch_cfg["mode"]
    mode_badge = {"off": "⚪ OFF", "home": "🟢 HOME", "night": "🌙 NIGHT", "away": "🛡️ AWAY"}.get(mode, mode.upper())

    armed_list = []
    ptz_list = []
    snoozed_list = []
    now_wall = time.time()
    for c in cams:
        armed, _ = is_camera_armed_now(c, watch_cfg, now_dt)
        if armed:
            armed_list.append(f"`#{c['index']} {c['name']}`")
        if is_camera_ptz(c, watch_cfg):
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
        f"- **เวลาทำงาน:** Outdoor `{scheds['outdoor']}` | Indoor `{scheds['indoor']}` (เวลาปัจจุบัน `{now_dt.strftime('%H.%M น.')}`)",
        f"- **กล้องที่กำลังเฝ้าระวังตอนนี้ (`{len(armed_list)}/{len(cams)}`):** " + (", ".join(armed_list) if armed_list else "*ไม่มี*"),
        f"- **สิ่งที่ตรวจจับ:** Outdoor `{', '.join(tgts['outdoor'])}` | Indoor `{', '.join(tgts['indoor'])}`",
        f"- **ตั้งค่า:** รอบตรวจ `{watch_cfg['interval_sec']}s` | ความไว `{watch_cfg['sensitivity']}` | คูลดาวน์ `{watch_cfg['cooldown_min']}m` | กรอบตรวจจับ `{'on' if watch_cfg.get('overlay', True) else 'off'}` | Static Sweep: {sw_txt}",
        f"- **Vision Provider:** `{watch_cfg['provider']}` (CF Fallback วันนี้ `{st['vision_cf']}/{watch_cfg['cf_daily_cap']}` | Google `{st['vision_google']}`)",
    ]
    if ptz_list:
        lines.append(f"- **กล้อง PTZ:** {', '.join(ptz_list)}")
    if snoozed_list:
        lines.append(f"- **พักแจ้งเตือนชั่วคราว:** {', '.join(snoozed_list)}")
    lines.append(
        f"- **สถิติวันนี้ (`{st['date']}`):** รอบตรวจ `{st['ticks']}` | ภาพ `{st['snapshots_ok']}` (err `{st['snapshots_err']}`) | "
        f"Motion `{st['motion_triggers']}` | Sweep `{st['static_sweeps']}` | PTZ Shift `{st['ptz_shifts']}` | แจ้งเตือน `{st['alerts_sent']}`"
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
        await ctx.send("ยังไม่ได้ใส่ `UNIFI_API_KEY` ใน Environment Variables เลยนะคะ")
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
        if arg0 in ("clear", "off", "none", "reset"):
            watch_cfg["alert_channel_id"] = 0
            await save_watch_config(watch_cfg)
            await ctx.send("ยกเลิกห้องรับแจ้งเตือนที่ตั้งไว้ให้แล้วค่ะ")
            return
        if arg0 in ("here", "this", "นี้"):
            watch_cfg["alert_channel_id"] = int(ctx.channel.id)
            await save_watch_config(watch_cfg)
            pub_note = ""
            guild = getattr(ctx, "guild", None)
            if guild is not None and hasattr(ctx.channel, "permissions_for"):
                try:
                    if ctx.channel.permissions_for(guild.default_role).read_messages:
                        pub_note = "\n-# หมายเหตุ: ห้องนี้สมาชิกอื่นในเซิร์ฟเวอร์ยังมองเห็นได้นะคะ ถ้าจะรับภาพกล้องแนะนำให้ปิดสิทธิ์ @everyone หรือใช้ห้องส่วนตัวค่ะ"
                except Exception:
                    pass
            await ctx.send(
                f"ต่อไปถ้าเจออะไรผิดปกติ ฉันจะแจ้งเตือนในห้อง <#{ctx.channel.id}> นะคะ\n"
                f"-# คำสั่ง `!cam` กับ `!watch` ยังพิมพ์ใช้จากห้องอื่นได้ตามปกติค่ะ{pub_note}"
            )
            return
        m_ch = re.search(r"(\d{15,22})", arg0)
        if m_ch:
            watch_cfg["alert_channel_id"] = int(m_ch.group(1))
            await save_watch_config(watch_cfg)
            await ctx.send(f"ต่อไปฉันจะส่งแจ้งเตือนไปที่ห้อง <#{watch_cfg['alert_channel_id']}> นะคะ")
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
            await ctx.send("รูปแบบเวลาไม่ถูกต้องค่ะ ใส่เป็น `HH.MM-HH.MM` (เช่น `22.00-06.00`), `24h`, หรือ `off` นะคะ")
            return
        norm_spec = normalize_schedule_spec(raw_spec)
        watch_cfg["schedules"][grp] = norm_spec
        await save_watch_config(watch_cfg)
        await ctx.send(f"ตั้งเวลาเฝ้ากล้องกลุ่ม **{GROUP_LABELS_TH[grp]}** เป็น **`{norm_spec}`** ให้แล้วค่ะ")
        return

    if sub in ("cam", "camera"):
        if len(rest) < 2:
            await ctx.send("พิมพ์ให้ครบหน่อยนะคะ เช่น `!watch cam 8 off` หรือ `!watch cam 6 22.00-06.00`")
            return
        async with ctx.typing():
            try:
                cams = await list_cameras_async(force_refresh=False)
            except Exception as e:
                await ctx.send(f"ดึงรายชื่อกล้องไม่สำเร็จค่ะ: {e}")
                return
            cam_obj, err = resolve_camera_target(rest[0], cams)
            if cam_obj is None:
                await ctx.send(err)
                return
            spec_raw = " ".join(rest[1:]).strip().lower()
            ov_map = dict(watch_cfg.get("camera_overrides") or {})
            if spec_raw in ("default", "reset", "clear", "auto"):
                ov_map.pop(cam_obj["id"], None)
                watch_cfg["camera_overrides"] = ov_map
                await save_watch_config(watch_cfg)
                await ctx.send(f"คืนค่ากล้อง `#{cam_obj['index']} {cam_obj['name']}` ให้กลับไปใช้เวลาตามกลุ่มปกติแล้วค่ะ")
                return
            if spec_raw in ("on", "off", "24h"):
                ov_val = spec_raw
            elif is_valid_schedule_spec(spec_raw):
                ov_val = normalize_schedule_spec(spec_raw)
            else:
                await ctx.send("ค่าที่รองรับ: `on`, `off`, `24h`, `HH.MM-HH.MM`, หรือ `default` ค่ะ")
                return
            ov_map[cam_obj["id"]] = ov_val
            watch_cfg["camera_overrides"] = ov_map
            await save_watch_config(watch_cfg)
            await ctx.send(f"ตั้งค่าเฉพาะกล้อง `#{cam_obj['index']} {cam_obj['name']}` เป็น **`{ov_val}`** ให้แล้วค่ะ")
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
                await ctx.send(f"ดึงรายชื่อกล้องไม่สำเร็จค่ะ: {e}")
                return
            cam_obj, err = resolve_camera_target(rest[0], cams)
            if cam_obj is None:
                await ctx.send(err)
                return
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
                await ctx.send(f"ดึงรายชื่อกล้องไม่สำเร็จค่ะ: {e}")
                return
            cam_obj, err = resolve_camera_target(rest[0], cams)
            if cam_obj is None:
                await ctx.send(err)
                return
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
                await ctx.send(f"ดึงรายชื่อกล้องไม่สำเร็จค่ะ: {e}")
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
                for c in targets_c:
                    _camera_snoozed_until.pop(c["id"], None)
                lbl = "ทุกกล้อง" if target_tok == "all" else f"`#{targets_c[0]['index']} {targets_c[0]['name']}`"
                await ctx.send(f"ยกเลิกการพักแจ้งเตือนของ {lbl} ให้แล้วค่ะ")
                return
            if not dur_tok.isdigit():
                await ctx.send("ระบุจำนวนนาทีเป็นตัวเลข (เช่น `30`) หรือ `off` นะคะ")
                return
            mins = max(1, min(720, int(dur_tok)))
            until_ts = time.time() + mins * 60.0
            for c in targets_c:
                _camera_snoozed_until[c["id"]] = until_ts
            lbl = "ทุกกล้อง" if target_tok == "all" else f"`#{targets_c[0]['index']} {targets_c[0]['name']}`"
            await ctx.send(f"พักแจ้งเตือนของ {lbl} ไว้ให้ **{mins} นาที** แล้วค่ะ")
        return

    if sub in ("check", "test", "scan"):
        async with ctx.typing():
            try:
                cams = await list_cameras_async(force_refresh=False)
            except Exception as e:
                await ctx.send(f"ดึงรายชื่อกล้องไม่สำเร็จค่ะ: {e}")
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
                        f"ตรวจกล้อง `{c['name']}` ไม่ได้ค่ะ: `{_sanitize_inline_code(res.get('error', ''), 120)}`"
                    )
                    return
                det = res["detection"]
                matched = res["matched_categories"]
                if matched:
                    emb = _format_alert_embed(
                        c, det, matched, check_kind="manual_check", used_model=res["used_model"], motion_info=res.get("motion")
                    )
                    view = ProtectAlertView(
                        c, res["jpeg_bytes"], det.get("objects_seen") or [], summary_th=det.get("summary_th") or ""
                    )
                    attach_bytes = res["jpeg_bytes"]
                    if watch_cfg.get("overlay", True):
                        attach_bytes = await asyncio.to_thread(
                            render_detection_overlay_jpeg_sync,
                            res["jpeg_bytes"],
                            det.get("detections"),
                            matched_categories=matched,
                            fallback_motion_box_2d=(res.get("motion") or {}).get("motion_box_2d"),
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
                    rows.append(f"- 🔴 `#{c['index']} {c['name']}` — `{_sanitize_inline_code(res.get('error', ''), 80)}`")
                    continue
                det = res["detection"]
                matched = res["matched_categories"]
                ico = "🚨" if "human" in matched else ("⚠️" if matched else "🟢")
                cat_s = f"[`{','.join(matched)}`] " if matched else ""
                rows.append(f"- {ico} **`#{c['index']} {c['name']}`** {cat_s}— {det.get('summary_th') or 'ปกติ'} (`{res['used_model']}`)")
            await ctx.send(f"**ผลตรวจกล้อง (`{len(target_cams)}` ตัว)**\n" + "\n".join(rows)[:1850])
        return

    await ctx.send(WATCH_HELP_TEXT)
