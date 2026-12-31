import os
import re
import difflib
import json
import time
import uuid
import shutil
import tempfile
import asyncio
from urllib.parse import quote_plus

import aiohttp
import discord

from config import (
    HTTPS,
    GEMINI_API_KEY,
    GEMINI_PREVIEW_MODEL,
    GEMINI_CODE_FLASH_MODEL,
    GROQ_API_KEY,
    OPENROUTER_API_KEY,
    OPENROUTER_MANGA_MODEL,
    THAI_CHAR_REGEX,
    IMAGE_EXTENSIONS,
    manga_semaphore,
    state,
    clean_url,
    api_log,
    debug_log,
    begin_turn_trace,
    has_active_turn_trace,
    is_debug_verbose,
    get_http_session,
    get_cached_channel_attachments,
    load_temp_image_cache,
    release_unused_memory,
    is_discord_cloudflare_1015,
)
from llm import (
    call_gemini_generate_content_self_healing,
    call_gemma_ai_studio_vision,
    call_cloudflare_vision_chat,
    call_cloudflare_vision_fallback_qwen,
    call_cloudflare_gemma_chat,
    call_groq_vision_chat,
    call_openrouter_multi_image_manga_batch,
    _fetch_google_ai_studio_model_names,
    get_google_model_cooldown,
    set_google_model_cooldown,
)
import manga_cv_render as _mcr_mod
from manga_cv_render import (
    HAS_CV2,
    _sanitize_text_for_manga_font,
    _detect_page_bubbles_and_build_som_b64_sync,
    render_translated_manga_image_sync,
    _release_cv_page_masks,
)

MANGA_TRANSLATOR_VERSION = "v17.46"
MANGA_CV_VER = getattr(_mcr_mod, "MANGA_CV_RENDER_VERSION", "old")
MAX_MANGA_VISION_BATCH_PAGES = 6   # Max pages per Vision call (keeps 1120px/1280px furigana sharp & prevents 503/timeouts)
MAX_MANGA_BATCH_PAGES = 48         # Total pages supported across up to 12-part X threads (progressive 10p chapters)
# Dynamic parallel hedge tuned to avoid premature duplicate Vision quota burn on normal 15-19s 2-4p batches
MANGA_BATCH_HEDGE_DELAY_SMALL_SEC = 22.0
MANGA_BATCH_HEDGE_DELAY_LARGE_SEC = 32.0

# Batch 3: Adaptive Stage 2 polish threshold & disk-backed /tmp streaming root
MAX_ADAPTIVE_SKIP_POLISH_BUBBLES = 4
MANGA_STREAM_TMP_ROOT = os.path.join(tempfile.gettempdir(), "yukinon_manga_jobs")
_MANGA_JOB_STALE_SEC = 1200.0  # 20-minute orphan cleanup guard
_ACTIVE_MANGA_JOB_DIRS: set[str] = set()  # queued and running jobs, never pruned

_FLASH_LITE_EXCLUDED = ("2.5", "2.0", "1.5", "latest", "image", "tts", "audio", "live", "embedding")
_HANGUL_REGEX = re.compile(r"[\u1100-\u11FF\u3130-\u318F\uAC00-\uD7AF]")
_SOURCE_EAST_ASIAN_REGEX = re.compile(r"[\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]")
_HIRAGANA_OR_KANJI_REGEX = re.compile(r"[\u3040-\u309F\u4E00-\u9FFF]")
_KATAKANA_REGEX = re.compile(r"[\u30A0-\u30FF]")
_ASCII_LATIN_WORD_REGEX = re.compile(r"[A-Za-z]{2,}")
_COMMON_SAFE_THAI_LOAN_ABBREVS = frozenset({
    "ok", "dm", "hp", "mp", "xp", "tv", "pc", "ai", "sns", "id", "ng", "vr", "gps", "rpg", "npc", "bgm", "op", "ed",
})
_LEAKED_CONTAINER_ARTIFACT_REGEX = re.compile(
    r"^(?:\{\s*['\"][^'\"]+['\"]\s*:.*\}|\[\s*['\"\{].*\])$",
    re.DOTALL,
)

# Set-of-Mark (SoM) JSON responseSchema with explicit `propertyOrdering`:
# - Every numbered CV bubble `[k]` maps 1-to-1 via `"bubble_id": k` (zero coordinate drift!).
# - Unmarked borderless/open bubbles use `"bubble_id": null` + `"box_2d"` emitted AFTER `"source_text"`.
MANGA_BATCH_SOM_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "pages": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "page_index": {"type": "INTEGER"},
                    "summary": {"type": "STRING"},
                    "bubbles": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "id": {"type": "INTEGER"},
                                "bubble_id": {"type": "INTEGER", "nullable": True},
                                "should_translate": {"type": "BOOLEAN"},
                                "speaker_or_note": {"type": "STRING"},
                                "source_text": {"type": "STRING"},
                                "box_2d": {
                                    "type": "ARRAY",
                                    "items": {"type": "INTEGER"},
                                    "nullable": True,
                                },
                                "translated_text": {"type": "STRING"},
                            },
                            "propertyOrdering": [
                                "id",
                                "bubble_id",
                                "source_text",
                                "speaker_or_note",
                                "should_translate",
                                "box_2d",
                                "translated_text",
                            ],
                            "required": [
                                "id",
                                "bubble_id",
                                "should_translate",
                                "speaker_or_note",
                                "source_text",
                                "translated_text",
                            ],
                        },
                    },
                },
                "propertyOrdering": ["page_index", "summary", "bubbles"],
                "required": ["page_index", "summary", "bubbles"],
            },
        }
    },
    "propertyOrdering": ["pages"],
    "required": ["pages"],
}

MANGA_SINGLE_SOM_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "summary": {"type": "STRING"},
        "bubbles": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "id": {"type": "INTEGER"},
                    "bubble_id": {"type": "INTEGER", "nullable": True},
                    "should_translate": {"type": "BOOLEAN"},
                    "speaker_or_note": {"type": "STRING"},
                    "source_text": {"type": "STRING"},
                    "box_2d": {
                        "type": "ARRAY",
                        "items": {"type": "INTEGER"},
                        "nullable": True,
                    },
                    "translated_text": {"type": "STRING"},
                },
                "propertyOrdering": [
                    "id",
                    "bubble_id",
                    "source_text",
                    "speaker_or_note",
                    "should_translate",
                    "box_2d",
                    "translated_text",
                ],
                "required": [
                    "id",
                    "bubble_id",
                    "should_translate",
                    "speaker_or_note",
                    "source_text",
                    "translated_text",
                ],
            },
        },
    },
    "propertyOrdering": ["summary", "bubbles"],
    "required": ["summary", "bubbles"],
}


# ==============================================================================
# BATCH 3: DISK-BACKED /tmp PAGE STREAMING HELPERS (ZERO RAW-PAGE RAM RESIDENCY)
# ==============================================================================
def _create_manga_job_dir_sync(req_id: str) -> str:
    """Creates an isolated `/tmp` job directory and opportunistically prunes stale orphan jobs."""
    os.makedirs(MANGA_STREAM_TMP_ROOT, exist_ok=True)
    now = time.time()
    try:
        for entry in os.scandir(MANGA_STREAM_TMP_ROOT):
            if entry.is_dir() and os.path.normpath(entry.path) not in _ACTIVE_MANGA_JOB_DIRS:
                try:
                    if (now - entry.stat().st_mtime) > _MANGA_JOB_STALE_SEC:
                        shutil.rmtree(entry.path, ignore_errors=True)
                except OSError:
                    pass
    except OSError:
        pass

    safe_req = re.sub(r"[^A-Za-z0-9_-]+", "", req_id or "")[:24] or uuid.uuid4().hex[:8]
    job_dir = os.path.join(MANGA_STREAM_TMP_ROOT, f"{safe_req}_{uuid.uuid4().hex[:6]}")
    os.makedirs(job_dir, exist_ok=True)
    _ACTIVE_MANGA_JOB_DIRS.add(os.path.normpath(job_dir))
    return job_dir


def _write_manga_page_to_job_dir_sync(job_dir: str, page_idx: int, raw_bytes: bytes) -> str:
    out_path = os.path.join(job_dir, f"in_p{page_idx:02d}.bin")
    with open(out_path, "wb") as f:
        f.write(raw_bytes)
    return out_path


def _spill_pages_to_job_dir_sync(
    pages_bytes: list[tuple[bytes, str]], req_id: str
) -> tuple[str, list[tuple[str, str]]]:
    """Spills in-memory `(raw_bytes, fname)` pages into an isolated `/tmp` job directory."""
    job_dir = _create_manga_job_dir_sync(req_id)
    disk_pages: list[tuple[str, str]] = []
    try:
        for idx, (raw_b, fname) in enumerate(pages_bytes, 1):
            p_path = _write_manga_page_to_job_dir_sync(job_dir, idx, raw_b)
            disk_pages.append((p_path, fname))
    except BaseException:
        # The caller never gets job_dir, so it must be released here
        _cleanup_manga_job_dir_sync(job_dir)
        raise
    return job_dir, disk_pages


def _read_page_bytes_sync(page_source: bytes | str) -> bytes:
    """Reads raw image bytes from either a `/tmp` file path (`str`) or an in-memory `bytes` buffer."""
    if isinstance(page_source, (bytes, bytearray)):
        return bytes(page_source)
    if isinstance(page_source, str) and page_source and os.path.exists(page_source):
        with open(page_source, "rb") as f:
            return f.read()
    return b""


_PAGE_TOO_LARGE_NOTE = "หน้านี้ภาพใหญ่เกินไป เลยแปลไม่ได้ค่ะ ลองย่อรูปแล้วส่งใหม่นะคะ"


def _page_source_too_large_sync(page_source: bytes | str) -> bool:
    """True when detection and rendering skip this page because of its size."""
    from manga_cv_detect import _page_too_large, _probe_image_header

    pixels, fmt, _ = _probe_image_header(_read_page_bytes_sync(page_source))
    return _page_too_large(pixels, fmt, can_reduce=HAS_CV2)


def _detect_page_bubbles_from_source_sync(
    page_source: bytes | str, max_dim: int, quality: int
) -> tuple[str, list[dict]]:
    raw_b = _read_page_bytes_sync(page_source)
    if not raw_b:
        return "", []
    return _detect_page_bubbles_and_build_som_b64_sync(raw_b, max_dim, quality)


def _render_manga_page_to_disk_sync(
    page_source: bytes | str,
    bubbles: list[dict],
    page_cv: list[dict],
    out_jpg_path: str,
    render_stats: dict | None = None,
) -> bool:
    """
    Streams one manga page from `/tmp` (or raw bytes), renders translated bubbles,
    and writes the finished JPEG directly to `out_jpg_path` so rendered buffers
    never accumulate simultaneously in container RAM across 1-12 pages.
    """
    raw_b = _read_page_bytes_sync(page_source)
    if not raw_b:
        return False
    rendered_jpg = render_translated_manga_image_sync(
        raw_b, bubbles, page_cv, render_stats=render_stats
    )
    if not rendered_jpg:
        return False
    with open(out_jpg_path, "wb") as f:
        f.write(rendered_jpg)
    return True


def _downscale_b64_jpeg_sync(b64_img: str, max_dim: int = 960, quality: int = 80) -> str:
    """Downscales an already-annotated SoM base64 JPEG in RAM for fast Cloudflare multi-image fallback."""
    if not b64_img:
        return b64_img
    try:
        import base64
        import io
        from PIL import Image

        raw_b = base64.b64decode(b64_img)
        with Image.open(io.BytesIO(raw_b)) as im:
            rgb = im.convert("RGB")
            if max(rgb.size) <= max_dim:
                return b64_img
            rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=int(quality), optimize=True)
            return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return b64_img


def _copy_original_page_to_jpg_sync(page_source: bytes | str, out_jpg_path: str) -> bool:
    """Converts/writes an untouched 0-bubble splash page to JPEG so Discord galleries keep full page order."""
    raw_b = _read_page_bytes_sync(page_source)
    if not raw_b:
        return False
    try:
        from manga_cv_detect import MAX_DECODE_PIXELS, _probe_image_header

        if _probe_image_header(raw_b)[0] > MAX_DECODE_PIXELS:
            raise ValueError("page too large to re-encode")

        import io
        from PIL import Image

        with Image.open(io.BytesIO(raw_b)) as im:
            im.convert("RGB").save(out_jpg_path, format="JPEG", quality=90, optimize=True)
        return True
    except Exception:
        try:
            with open(out_jpg_path, "wb") as f:
                f.write(raw_b)
            return True
        except Exception:
            return False


def _cleanup_manga_job_dir_sync(job_dir: str) -> None:
    if job_dir:
        _ACTIVE_MANGA_JOB_DIRS.discard(os.path.normpath(job_dir))
    if job_dir and os.path.isdir(job_dir):
        shutil.rmtree(job_dir, ignore_errors=True)


_DISCORD_UPLOAD_LIMIT_BYTES = 10 * 1024 * 1024 - 256 * 1024


def _group_files_by_upload_size(files: list) -> list[list]:
    """Splits attachments into groups of at most 10 files that fit one Discord message."""
    groups: list[list] = []
    used = 0
    for df in files:
        try:
            size = os.path.getsize(df.fp.name)
        except (OSError, TypeError, AttributeError):
            size = 0
        if not groups or len(groups[-1]) >= 10 or used + size > _DISCORD_UPLOAD_LIMIT_BYTES:
            groups.append([])
            used = 0
        groups[-1].append(df)
        used += size
    return groups


def _is_gemini_model_on_cooldown(model_id: str) -> bool:
    return time.time() < get_google_model_cooldown(model_id)


def _mark_gemini_model_cooldown(model_id: str, duration_sec: float) -> None:
    set_google_model_cooldown(model_id, duration_sec)


_LANG_URL_STRIP_REGEX = re.compile(r"https?://\S+", re.IGNORECASE)
_TARGET_TH_EXPLICIT_REGEX = re.compile(
    r"(?:(?:to|into|->|=>)\s*(?:thai|th)\b|เป็นไทย|แปลไทย|ภาษาไทย)",
    re.IGNORECASE,
)
_TARGET_EN_EXPLICIT_REGEX = re.compile(
    r"(?:(?:to|into|->|=>)\s*(?:english|eng|en)\b|เป็นอิ้ง|แปลอิ้ง|เป็นอังกฤษ|แปลอังกฤษ|ภาษาอังกฤษ)",
    re.IGNORECASE,
)
_TARGET_TH_TOKEN_REGEX = re.compile(r"(?:\b(?:thai|th)\b|ไทย)", re.IGNORECASE)
_TARGET_EN_TOKEN_REGEX = re.compile(r"(?:\b(?:english|eng|en)\b|อังกฤษ|อิ้ง)", re.IGNORECASE)


_SOURCE_LANG_PHRASE_REGEX = re.compile(
    r"(?:จาก\s*(?:ภาษา)?\s*(?:อังกฤษ|อิ้ง|ไทย)|\bfrom\s+(?:english|eng|en|thai|th)\b)",
    re.IGNORECASE,
)


def _detect_target_translation_lang(user_prompt: str) -> tuple[str, str]:
    # Strip URLs first so paths like `/en/` or `/th/` inside a link never override user language args
    cleaned_p = _LANG_URL_STRIP_REGEX.sub(" ", user_prompt or "").strip()
    cleaned_p = _SOURCE_LANG_PHRASE_REGEX.sub(" ", cleaned_p)
    if _TARGET_TH_EXPLICIT_REGEX.search(cleaned_p):
        return "th", "Thai"
    if _TARGET_EN_EXPLICIT_REGEX.search(cleaned_p):
        return "en", "English"
    if _TARGET_EN_TOKEN_REGEX.search(cleaned_p):
        return "en", "English"
    if _TARGET_TH_TOKEN_REGEX.search(cleaned_p):
        return "th", "Thai"
    if THAI_CHAR_REGEX.search(cleaned_p):
        return "th", "Thai"
    return "en", "English"


def _is_pure_english_or_latin_source(src_text: str) -> bool:
    """
    True when `src_text` contains English/Latin text (or numbers+Latin units like `170cm`,
    `Character Profile`, `170cm`, `HP 100`) and NO East Asian (JP/ZH/KR) or Thai characters.
    Used when translating to a non-English target (e.g. Thai) so original crisp English typography
    on character sheets/posters is preserved untouched on the image!
    """
    s = (src_text or "").strip()
    if not s:
        return False
    if _SOURCE_EAST_ASIAN_REGEX.search(s) or THAI_CHAR_REGEX.search(s):
        return False
    return bool(re.search(r"[A-Za-z]", s))


def _parse_flash_lite_version(model_id: str) -> tuple[int, int]:
    m = re.search(r"gemini-(\d+)(?:\.(\d+))?-flash-lite", (model_id or "").lower())
    if not m:
        return (0, 0)
    return (int(m.group(1)), int(m.group(2) or 0))


async def _discover_manga_batch_models() -> list[tuple[str, bool]]:
    """
    Returns the ordered model chain for multi-page `MangaBatch` using `llm.py`'s shared
    1-hour Google AI Studio catalog cache:
      1. `gemini-3.5-flash-lite`
      2. Any strictly newer (>3.5) `flash-lite` model discovered via shared catalog
      3. `GEMINI_PREVIEW_MODEL` (e.g. `gemini-3-flash-preview`, healthy when flash-lite 503s)
      4. `GEMINI_CODE_FLASH_MODEL`, then `gemini-3.6-flash`
      5. `gemini-3.1-flash-lite`
      6. `gemma-4-26b-a4b-it` (fast 4B-active MoE, tried BEFORE dense 31B)
      7. `gemma-4-31b-it`
    Each entry is `(model_id, is_gemma)`.
    """
    newer_flash_lites: list[str] = []
    if GEMINI_API_KEY:
        all_models = await _fetch_google_ai_studio_model_names()
        found = []
        for name in all_models:
            lower_name = name.lower()
            if "flash-lite" in lower_name and not any(bad in lower_name for bad in _FLASH_LITE_EXCLUDED):
                ver = _parse_flash_lite_version(name)
                if ver > (3, 5):
                    found.append((ver, name))
        found.sort(reverse=True)
        newer_flash_lites = [n for _, n in found]

    chain: list[tuple[str, bool]] = []
    seen: set[str] = set()

    gemini_candidates = (
        ["gemini-3.5-flash-lite"]
        + newer_flash_lites
        + [m for m in (GEMINI_PREVIEW_MODEL, GEMINI_CODE_FLASH_MODEL, "gemini-3.6-flash") if m]
        + ["gemini-3.1-flash-lite"]
    )
    for m_id in gemini_candidates:
        if m_id and m_id not in seen:
            seen.add(m_id)
            chain.append((m_id, False))

    for g_id in ("gemma-4-26b-a4b-it", "gemma-4-31b-it"):
        if g_id not in seen:
            seen.add(g_id)
            chain.append((g_id, True))

    return chain

# ==============================================================================
# STAGE 2: JSON NORMALIZATION, WRONG-LANGUAGE AUTO-REPAIR & BATCH ORCHESTRATION
# ==============================================================================
def _extract_norm_box_2d(raw_box) -> list[float] | None:
    if raw_box is None:
        return None

    coords: list[float] | None = None
    if isinstance(raw_box, (list, tuple)):
        if len(raw_box) == 1 and isinstance(raw_box[0], (list, tuple)) and len(raw_box[0]) == 4:
            raw_box = raw_box[0]
        if len(raw_box) == 4:
            try:
                coords = [float(v) for v in raw_box]
            except Exception:
                coords = None
    elif isinstance(raw_box, dict):
        lower_d = {str(k).lower(): v for k, v in raw_box.items()}
        y1 = lower_d.get("ymin", lower_d.get("y_min", lower_d.get("top", lower_d.get("y1"))))
        x1 = lower_d.get("xmin", lower_d.get("x_min", lower_d.get("left", lower_d.get("x1"))))
        y2 = lower_d.get("ymax", lower_d.get("y_max", lower_d.get("bottom", lower_d.get("y2"))))
        x2 = lower_d.get("xmax", lower_d.get("x_max", lower_d.get("right", lower_d.get("x2"))))
        if None not in (y1, x1, y2, x2):
            try:
                coords = [float(y1), float(x1), float(y2), float(x2)]
            except Exception:
                coords = None
    elif isinstance(raw_box, str):
        nums = re.findall(r"-?\d+(?:\.\d+)?", raw_box)
        if len(nums) == 4:
            try:
                coords = [float(v) for v in nums]
            except Exception:
                coords = None

    if not coords or len(coords) != 4:
        return None

    if all(0.0 <= v <= 1.0 for v in coords) and max(coords) > 0.0:
        coords = [v * 1000.0 for v in coords]

    ymin, xmin, ymax, xmax = coords
    if abs(ymax - ymin) < 2.0 or abs(xmax - xmin) < 2.0:
        return None

    return coords


def _is_valid_target_script(tr_text: str, src_text: str, target_lang_name: str) -> bool:
    """
    Universal script sanity check (zero ad-hoc typo regexes):
    Rejects empty outputs, leaked Python/JSON dict/list artifacts (e.g. `{'1': '...'}`),
    leaked Korean Hangul, untranslated East Asian text, or wrong-language translations.
    Allows English phonetic renderings for Katakana-only loanwords/terms (e.g. `レリック` -> `Relic`,
    `レリクス` -> `Relics`, `ハートビート` -> `Heartbeat`) when target is Thai so they are never
    rejected and sent to Google Translate NMT!
    """
    raw_tr = str(tr_text or "").strip()
    if not raw_tr or _HANGUL_REGEX.search(raw_tr):
        return False
    if _LEAKED_CONTAINER_ARTIFACT_REGEX.match(raw_tr):
        return False
    cleaned = _sanitize_text_for_manga_font(raw_tr)
    if not cleaned:
        return False
    # A bare "?!" or "..." is a fine rendering of a one or two letter exclamation
    if not re.search(r"\w", cleaned) and len(re.sub(r"[^\w]", "", src_text or "")) <= 2:
        return True
    if target_lang_name.lower() == "thai":
        if _SOURCE_EAST_ASIAN_REGEX.search(cleaned):
            return False
        if not THAI_CHAR_REGEX.search(cleaned) and _SOURCE_EAST_ASIAN_REGEX.search(src_text or ""):
            # Permit English word renderings when source is Katakana-only OR a short Katakana-dominant
            # compound term (<= 3 Kanji/Hiragana chars and Katakana >= 2x prose, e.g. `半人工レリック「スート:ハート」`)
            # so Stage 1/2 English technical labels are NEVER mangled by Google Translate NMT!
            s_src = src_text or ""
            hira_cnt = len(re.findall(r"[\u3040-\u309F]", s_src))
            kanji_cnt = len(re.findall(r"[\u4E00-\u9FFF]", s_src))
            katakana_cnt = len(_KATAKANA_REGEX.findall(s_src))
            is_katakana_dominant = (
                katakana_cnt > 0
                and hira_cnt == 0
                and (kanji_cnt == 0 or (kanji_cnt <= 3 and katakana_cnt >= max(4, kanji_cnt * 2)))
            )
            if not (is_katakana_dominant and re.search(r"[A-Za-z]", cleaned)):
                return False
        # v17.37: Reject leaked English coordinate/debug repetition loops inside Thai bubbles (e.g. Page 6 `#7`)!
        _src_low_v = (src_text or "").lower()
        _ungrounded_en = [
            w for w in re.findall(r"[A-Za-z]{3,}", cleaned)
            if w.lower() not in _src_low_v and w.lower() not in _COMMON_SAFE_THAI_LOAN_ABBREVS
        ]
        if len(_ungrounded_en) >= 6 or (len((src_text or "").strip()) <= 10 and len(_ungrounded_en) >= 4):
            return False
        # v17.40: Reject Thai BPE gibberish spirals (single >=36c unspaced Thai token with >=2 stretched 3+-char bursts)
        for _th_run in re.findall(r"[\u0E00-\u0E5B]{36,}", cleaned):
            if len(re.findall(r"([\u0E01-\u0E3A])\1{2,}", _th_run)) >= 2:
                return False
    elif target_lang_name.lower() == "english":
        if _SOURCE_EAST_ASIAN_REGEX.search(raw_tr):
            return False
        if not re.search(r"[A-Za-z]", cleaned) and _SOURCE_EAST_ASIAN_REGEX.search(src_text or ""):
            return False
    return True


def _should_skip_gemma_polish_for_simple_page(
    batch_results: list[tuple[list[dict], str]],
    target_lang_name: str,
) -> bool:
    """
    Adaptive Stage 2 Proofreading Gate:
    Auto-skips the extra Gemma 4 polish round (~6-12s) ONLY on simple 1-page strips
    (`<= MAX_ADAPTIVE_SKIP_POLISH_BUBBLES` bubbles) when every bubble and the scene summary
    already pass strict script, cleanliness, length-proportionality, and zero-leak checks.
    Multi-page batches (`> 1` page) and denser pages (`> 4` bubbles) ALWAYS run Gemma 4 polish.
    """
    if len(batch_results) != 1:
        return False
    bubbles, summary = batch_results[0]
    if not (1 <= len(bubbles) <= MAX_ADAPTIVE_SKIP_POLISH_BUBBLES):
        return False

    is_thai = target_lang_name.lower() == "thai"

    if summary:
        if not _is_valid_target_script(summary, "", target_lang_name):
            return False
        if _SOURCE_EAST_ASIAN_REGEX.search(summary):
            return False

    for b in bubbles:
        # If sanitizer had to strip emojis/Hangul/CJK/malformed tone marks, polish it properly
        if b.get("_raw_translated_text"):
            return False
        src_txt = str(b.get("source_text") or "").strip()
        tr_txt = str(b.get("translated_text") or "").strip()
        if len(tr_txt) < 2:
            return False
        if not _is_valid_target_script(tr_txt, src_txt, target_lang_name):
            return False
        if _SOURCE_EAST_ASIAN_REGEX.search(tr_txt):
            return False
        # Suspiciously truncated translation compared to a long Japanese source sentence
        if len(src_txt) >= 16 and len(tr_txt) < 5:
            return False
        if is_thai:
            # Flag mixed English/romanized syllables inside Thai unless verbatim in source_text or safe abbrev
            src_lower = src_txt.lower()
            for tok in _ASCII_LATIN_WORD_REGEX.findall(tr_txt):
                tl = tok.lower()
                if tl not in _COMMON_SAFE_THAI_LOAN_ABBREVS and tl not in src_lower:
                    return False

    return True


def _dedupe_hallucinated_page_bubbles(
    batch_results: list[tuple[list[dict], str]],
    cv_bubbles_per_page: list[list[dict]],
    req_id: str = "",
) -> list[tuple[list[dict], str]]:
    """
    Universal, zero-regex safeguard against LLM duplicate hallucinations on false-positive
    face/body/clothing badges (e.g., `#5 == #6` or `#8 == #9` on the same page):
    If two distinct `bubble_id`s on the same page carry the exact same non-trivial `source_text`
    (>= 4 non-punctuation characters), keeps ONLY the bubble with the stronger CV text-glyph
    confidence score (`glyph_count`, `rect_fill`, `solidity`) and drops the hallucinated copy.
    """
    total_dropped = 0
    cleaned_results: list[tuple[list[dict], str]] = []

    for p_idx, (bubbles, summary) in enumerate(batch_results):
        if len(bubbles) <= 1:
            cleaned_results.append((bubbles, summary))
            continue

        page_cv = cv_bubbles_per_page[p_idx] if p_idx < len(cv_bubbles_per_page) else []
        cv_by_id = {int(c["bubble_id"]): c for c in page_cv if c.get("bubble_id") is not None}

        def _cv_text_score(b_item: dict) -> float:
            bid = b_item.get("bubble_id")
            if bid is None or int(bid) not in cv_by_id:
                return 0.0
            c = cv_by_id[int(bid)]
            gly = float(c.get("glyph_count") or 0.0)
            rf = float(c.get("rect_fill") or 0.70)
            sol = float(c.get("solidity") or 0.90)
            return (gly * 2.0) + (rf * 10.0) + (sol * 10.0)

        # Collect exact short labels owned by real UI banners (`嬉`, `怒`, `通常`, `基本情報`, etc.)
        # so an adjacent non-banner false positive duplicating a 1-3 char banner label is always dropped!
        banner_src_keys: set[str] = set()
        for b_item in bubbles:
            bid = b_item.get("bubble_id")
            if bid is None:
                continue
            if (cv_by_id.get(int(bid)) or {}).get("is_ui_banner"):
                sk = re.sub(r"[\s\.…!！?？~〜～、。,，・\-―—\x27\x22「」『』()（）]+", "", b_item.get("source_text") or "")
                if sk:
                    banner_src_keys.add(sk)

        # Group by normalized `source_text` (ignore whitespace & common punctuation)
        groups: dict[str, list[int]] = {}
        drop_idx: set[int] = set()
        for idx_b, b_item in enumerate(bubbles):
            bid = b_item.get("bubble_id")
            if bid is None:
                continue
            cv_meta = cv_by_id.get(int(bid)) or {}
            # Never dedupe legitimate repeated UI banners/table headers on character sheets
            if cv_meta.get("is_ui_banner") or cv_meta.get("is_pastel_label"):
                continue
            src_key = re.sub(r"[\s\.…!！?？~〜～、。,，・\-―—\x27\x22「」『』()（）]+", "", b_item.get("source_text") or "")
            if src_key and src_key in banner_src_keys and cv_meta.get("is_outlined_text"):
                drop_idx.add(idx_b)
                continue
            if len(src_key) >= 4 or (len(src_key) >= 3 and bool(_SOURCE_EAST_ASIAN_REGEX.search(src_key))):
                groups.setdefault(src_key, []).append(idx_b)

        def _are_cv_bubbles_adjacent(bid_a, bid_b) -> bool:
            ca = cv_by_id.get(int(bid_a)) if bid_a is not None else None
            cb = cv_by_id.get(int(bid_b)) if bid_b is not None else None
            if not ca or not cb:
                return False
            ay1, ax1, ay2, ax2 = ca["bbox_norm"]
            by1, bx1, by2, bx2 = cb["bbox_norm"]
            gap_x = max(0, max(ax1, bx1) - min(ax2, bx2))
            gap_y = max(0, max(ay1, by1) - min(ay2, by2))
            if gap_x <= 40 and gap_y <= 40:
                return True
            acx, acy = (ax1 + ax2) / 2.0, (ay1 + ay2) / 2.0
            bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
            return ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5 < 180.0

        def _is_weak_cv_badge(bid) -> bool:
            c = cv_by_id.get(int(bid)) if bid is not None else None
            if not c:
                return True
            gly = int(c.get("glyph_count") or 0)
            rf = float(c.get("rect_fill") or 0.0)
            sol = float(c.get("solidity") or 0.0)
            # A bubble with >= 8 crisp glyphs in a separate panel is real dialogue, never a face hallucination!
            if gly >= 8:
                return False
            return (gly < 6) or (rf < 0.65) or (sol < 0.84)

        def _is_outlined_or_halo(bid) -> bool:
            c = cv_by_id.get(int(bid)) if bid is not None else None
            return bool(c and (c.get("is_outlined_text") or c.get("is_halo_whisper")))

        for src_key, idxs in groups.items():
            if len(idxs) <= 1:
                continue
            def _is_pastel_cv(bid) -> bool:
                c_p = cv_by_id.get(int(bid)) if bid is not None else None
                return bool(c_p and c_p.get("is_pastel"))

            def _is_dark_cv(bid) -> bool:
                c_dk = cv_by_id.get(int(bid)) if bid is not None else None
                return bool(c_dk and c_dk.get("is_dark"))

            def _is_strong_classic_cv(bid) -> bool:
                if bid is None or _is_outlined_or_halo(bid) or _is_pastel_cv(bid) or _is_dark_cv(bid):
                    return False
                c_sc = cv_by_id.get(int(bid)) or {}
                return (not _is_weak_cv_badge(bid)) and int(c_sc.get("glyph_count") or 0) >= 5

            best_i = max(idxs, key=lambda ii: (_is_strong_classic_cv(bubbles[ii].get("bubble_id")), _cv_text_score(bubbles[ii]), -ii))
            best_bid = bubbles[best_i].get("bubble_id")
            best_is_classic = _is_strong_classic_cv(best_bid)
            best_cv_obj = (cv_by_id.get(int(best_bid)) or {}) if best_bid is not None else {}
            best_is_strong_flash = bool(best_cv_obj.get("is_flash_or_open_text") and int(best_cv_obj.get("glyph_count") or 0) >= 12)
            for ii in idxs:
                if ii == best_i:
                    continue
                cand_bid = bubbles[ii].get("bubble_id")
                if (
                    _is_weak_cv_badge(cand_bid)
                    or (_are_cv_bubbles_adjacent(best_bid, cand_bid) and not _is_strong_classic_cv(cand_bid))
                    or (best_is_classic and (_is_outlined_or_halo(cand_bid) or _is_pastel_cv(cand_bid)))
                    or (best_is_strong_flash and _is_dark_cv(cand_bid))
                ):
                    drop_idx.add(ii)

        # Drop outlined/halo false-positive badges duplicating a >=6-char substring of a strong white classic enclosed bubble
        classic_keys = [
            (ii, re.sub(r"[\s\.…!！?？~〜～、。,，・\-―—\x27\x22「」『』()（）]+", "", bubbles[ii].get("source_text") or ""))
            for ii in range(len(bubbles))
            if ii not in drop_idx
            and bubbles[ii].get("bubble_id") is not None
            and not _is_outlined_or_halo(bubbles[ii].get("bubble_id"))
            and not (cv_by_id.get(int(bubbles[ii].get("bubble_id"))) or {}).get("is_dark")
            and not _is_weak_cv_badge(bubbles[ii].get("bubble_id"))
            and int((cv_by_id.get(int(bubbles[ii].get("bubble_id"))) or {}).get("glyph_count") or 0) >= 5
        ]
        for ii in range(len(bubbles)):
            if ii in drop_idx or not _is_outlined_or_halo(bubbles[ii].get("bubble_id")):
                continue
            sk_i = re.sub(r"[\s\.…!！?？~〜～、。,，・\-―—\x27\x22「」『』()（）]+", "", bubbles[ii].get("source_text") or "")
            if len(sk_i) < 6:
                continue
            if any(jj != ii and (sk_i in sk_c or sk_c in sk_i) for jj, sk_c in classic_keys if len(sk_c) >= 6):
                drop_idx.add(ii)

        # v17.38: Drop adjacent pure-kana furigana-split duplicate when a nearby Kanji bubble carries the same translation
        # (e.g. Page 39: pure-kana furigana `いちじてったい` split from `一時撤退よっ!!!` inside the same black panel)
        _furi_only_re = re.compile(r"^[\u3041-\u3096\u30A1-\u30FAー]{4,}$")
        _has_kanji_re = re.compile(r"[\u4E00-\u9FFF]")
        for ii in range(len(bubbles)):
            if ii in drop_idx:
                continue
            bid_i = bubbles[ii].get("bubble_id")
            if bid_i is None:
                continue
            c_i = cv_by_id.get(int(bid_i)) or {}
            if c_i.get("is_ui_banner") or c_i.get("is_pastel_label"):
                continue
            sk_i = re.sub(r"[\s\.…!！?？~〜～、。,，・\-―—\x27\x22「」『』()（）]+", "", bubbles[ii].get("source_text") or "")
            if not _furi_only_re.fullmatch(sk_i):
                continue
            tk_i = re.sub(r"[\s\.…!！?？~〜～、。,，・\-―—\x27\x22「」『』()（）]+", "", bubbles[ii].get("translated_text") or "").lower()
            if len(tk_i) < 7:
                continue
            for jj in range(len(bubbles)):
                if jj == ii or jj in drop_idx:
                    continue
                bid_j = bubbles[jj].get("bubble_id")
                if bid_j is None or not _are_cv_bubbles_adjacent(bid_i, bid_j):
                    continue
                sk_j = re.sub(r"[\s\.…!！?？~〜～、。,，・\-―—\x27\x22「」『』()（）]+", "", bubbles[jj].get("source_text") or "")
                if not _has_kanji_re.search(sk_j):
                    continue
                tk_j = re.sub(r"[\s\.…!！?？~〜～、。,，・\-―—\x27\x22「」『』()（）]+", "", bubbles[jj].get("translated_text") or "").lower()
                if len(tk_j) >= 7 and (tk_i in tk_j or tk_j in tk_i):
                    drop_idx.add(ii)
                    break

        if drop_idx:
            total_dropped += len(drop_idx)
        # v17.34: Guarded deterministic adjacent suffix/middle-overlap trimmer (0 API cost):
        # 1) When bubble A ends with adjacent bubble B's entire text (`A = X + B`), trim `B` from `A`.
        # 2) When bubble A ends with a >=7-char phrase that also appears inside the IMMEDIATELY NEXT
        #    bubble B (which has its own distinct text, `len(nk_b) >= len(suf) + 2`), trim that
        #    duplicated tail from `A` while never self-trimming exact duplicates or shorter substrings!
        def _norm_sfx_key(s_in: str) -> str:
            return re.sub(r"[\s\.…!！?？~〜～、。,，・\-―—'\"「」『』()（）]+", "", s_in or "")

        kept_now = [b for ii, b in enumerate(bubbles) if ii not in drop_idx]
        trimmed_suffix_cnt = 0
        for ii_a in range(len(kept_now)):
            b_a = kept_now[ii_a]
            src_a = (b_a.get("source_text") or "").strip()
            nk_a = _norm_sfx_key(src_a)
            if len(nk_a) < 9:
                continue
            matched_tail_len = 0
            matched_b_obj = None
            for ii_b in range(max(0, ii_a - 3), min(len(kept_now), ii_a + 4)):
                if ii_b == ii_a:
                    continue
                b_b = kept_now[ii_b]
                src_b = (b_b.get("source_text") or "").strip()
                nk_b = _norm_sfx_key(src_b)
                if len(nk_b) < 5 or nk_a == nk_b or (nk_a in nk_b):
                    continue
                if len(nk_a) > len(nk_b) + 3 and nk_a.endswith(nk_b):
                    matched_tail_len = len(nk_b)
                    matched_b_obj = b_b
                    break
                if ii_b == (ii_a + 1) and len(nk_b) >= 10:
                    max_suf_l = min(len(nk_a) - 3, len(nk_b) - 2)
                    for suf_l in range(max_suf_l, 7, -1):
                        cand_suf = nk_a[-suf_l:]
                        if cand_suf in nk_b and len(re.findall(r"[\u4E00-\u9FFF\u30A0-\u30FF]", cand_suf)) >= 2:
                            matched_tail_len = suf_l
                            matched_b_obj = b_b
                            break
                    if matched_tail_len:
                        break
            if not matched_tail_len or matched_b_obj is None:
                continue
            rem_chars = matched_tail_len
            cut_pos = len(src_a)
            for p_ch in range(len(src_a) - 1, -1, -1):
                if _norm_sfx_key(src_a[p_ch]):
                    rem_chars -= 1
                    if rem_chars == 0:
                        cut_pos = p_ch
                        break
            new_src_a = src_a[:cut_pos].rstrip(" \t\r\n、。・—―-「『\"'")
            if len(_norm_sfx_key(new_src_a)) < 3:
                continue
            b_a["source_text"] = new_src_a
            b_a["_suffix_trimmed"] = True
            tr_a = (b_a.get("translated_text") or "").strip()
            tr_b = (matched_b_obj.get("translated_text") or "").strip()
            if tr_a and tr_b and len(tr_b) >= 6 and len(tr_a) > len(tr_b) + 3:
                tr_b_core = tr_b.strip(" .!?~\"'()-")
                if tr_b_core and tr_a.rstrip(" .!?~\"'()-").endswith(tr_b_core):
                    idx_cut = tr_a.rfind(tr_b_core)
                    if idx_cut >= 3:
                        new_tr_a = tr_a[:idx_cut].rstrip(" ,;:-—\"'")
                        if len(new_tr_a) >= 2:
                            b_a["translated_text"] = new_tr_a
                            if b_a.get("_raw_translated_text"):
                                b_a["_raw_translated_text"] = new_tr_a
            trimmed_suffix_cnt += 1
        if trimmed_suffix_cnt:
            api_log(f"MangaDedupe [req={req_id}] -> trimmed {trimmed_suffix_cnt} adjacent suffix-overlap duplicate(s)")
        bubbles = kept_now
        drop_idx = set()
        cleaned_results.append((bubbles, summary))

    if total_dropped:
        api_log(
            f"MangaDedupe [req={req_id}] -> dropped {total_dropped} hallucinated duplicate bubble(s) "
            "(kept highest CV text-glyph match)"
        )
    return cleaned_results


_LAST_BATCH_ACCOUNTED_BIDS: dict[str, list[set[int]]] = {}
_LAST_BATCH_DEGRADED_PAGES: dict[str, list[bool]] = {}
_LAST_SINGLE_DEGRADED: dict[str, bool] = {}
_LAST_SINGLE_UNAVAILABLE: set[str] = set()


def _detect_sequential_badge_shift(
    raw_bubbles_or_cleaned: list[dict],
    page_cv: list[dict],
    accounted_bids: set[int] | None = None,
) -> tuple[bool, list[int]]:
    """
    Detects when a multi-page Vision call fell into sequential `1..M` numbering (`M < K`)
    because of false-positive CV badges, leaving trailing high-glyph CV badges `M+1..K`
    unaccounted for (causing every bubble after the first false positive to shift by 1-3 slots).
    Returns `(is_shifted, missing_badge_ids)`.
    """
    if len(page_cv) < 4:
        return False, []
    translated_bids = sorted({
        int(b["bubble_id"])
        for b in raw_bubbles_or_cleaned
        if isinstance(b, dict) and b.get("bubble_id") is not None
    })
    m = len(translated_bids)
    if m < 3 or m >= len(page_cv):
        return False, []
    # v17.40: Mid-page tiny-badge overflow check (catches Page 9 where a tiny <0.8%-area gap badge
    # received a long >=30c dialogue line while a huge >=2.2% white bubble was omitted mid-page!)
    cv_by_id_all = {int(c["bubble_id"]): c for c in page_cv if c.get("bubble_id") is not None}
    omitted_large_white = []
    for _c_lw in page_cv:
        _lw_id = int(_c_lw["bubble_id"])
        if _lw_id in translated_bids:
            continue
        if _c_lw.get("is_dark") or _c_lw.get("is_pastel") or _c_lw.get("is_ui_banner") or _c_lw.get("is_pastel_label"):
            continue
        _lw_bb = _c_lw.get("bbox_norm")
        _lw_area = (
            (max(0, _lw_bb[2] - _lw_bb[0]) * max(0, _lw_bb[3] - _lw_bb[1])) / 1_000_000.0
            if (isinstance(_lw_bb, (list, tuple)) and len(_lw_bb) == 4)
            else 0.0
        )
        if _lw_area >= 0.022 and int(_c_lw.get("glyph_count") or 0) >= 14:
            omitted_large_white.append(_lw_id)
    if omitted_large_white:
        for _b_ov in raw_bubbles_or_cleaned:
            if not isinstance(_b_ov, dict) or _b_ov.get("bubble_id") is None:
                continue
            _c_ov = cv_by_id_all.get(int(_b_ov["bubble_id"]))
            if not _c_ov or _c_ov.get("is_dark"):
                continue
            _ov_bb = _c_ov.get("bbox_norm")
            _ov_area = (
                (max(0, _ov_bb[2] - _ov_bb[0]) * max(0, _ov_bb[3] - _ov_bb[1])) / 1_000_000.0
                if (isinstance(_ov_bb, (list, tuple)) and len(_ov_bb) == 4)
                else 1.0
            )
            if _ov_area < 0.008:
                _ov_src_l = len((_b_ov.get("source_text") or "").strip())
                _ov_tr_l = len((_b_ov.get("translated_text") or "").strip())
                if _ov_src_l >= 14 or _ov_tr_l >= 30:
                    return True, omitted_large_white
    if translated_bids != list(range(1, m + 1)):
        return False, []
    acc = set(accounted_bids) if accounted_bids is not None else set(translated_bids)
    unaccounted_trailing = [
        int(c["bubble_id"])
        for c in page_cv
        if int(c["bubble_id"]) > m
        and int(c["bubble_id"]) not in acc
        and int(c.get("glyph_count") or 0) >= (3 if c.get("is_dark") else 6)
        and not c.get("is_ui_banner")
        and not c.get("is_pastel_label")
    ]
    if unaccounted_trailing:
        all_missing = [int(c["bubble_id"]) for c in page_cv if int(c["bubble_id"]) not in acc]
        return True, all_missing
    # v17.36: Also detect internal sequential shift even when trailing badges were dumped into
    # `empty_badge_ids`: a trailing real/dark badge (>m) went untranslated while a tiny low-glyph
    # badge (<=4 glyphs) inside 1..m received a long multi-word dialogue line!
    trailing_real = [
        int(c["bubble_id"])
        for c in page_cv
        if int(c["bubble_id"]) > m
        and ((c.get("is_dark") and int(c.get("glyph_count") or 0) >= 4) or int(c.get("glyph_count") or 0) >= 12)
        and not c.get("is_ui_banner")
        and not c.get("is_pastel_label")
    ]
    if trailing_real:
        cv_by_id = {int(c["bubble_id"]): c for c in page_cv}
        for _b_s in raw_bubbles_or_cleaned:
            if not isinstance(_b_s, dict) or _b_s.get("bubble_id") is None:
                continue
            _c_s = cv_by_id.get(int(_b_s["bubble_id"]))
            if _c_s and (not _c_s.get("is_dark")):
                _gly_s = int(_c_s.get("glyph_count") or 0)
                _bb_s = _c_s.get("bbox_norm")
                _area_s = (
                    (max(0, _bb_s[2] - _bb_s[0]) * max(0, _bb_s[3] - _bb_s[1])) / 1_000_000.0
                    if (isinstance(_bb_s, (list, tuple)) and len(_bb_s) == 4)
                    else 1.0
                )
                _is_tiny_sfx_badge = (_gly_s <= 4) or (_area_s < 0.012 and _gly_s <= 8)
                if _is_tiny_sfx_badge:
                    _src_l = len((_b_s.get("source_text") or "").strip())
                    _tr_l = len((_b_s.get("translated_text") or "").strip())
                    if _src_l >= 10 or _tr_l >= 24:
                        return True, trailing_real
    return False, []


async def _recover_omitted_pages_async(
    pages_input: list[tuple[bytes | str, str]],
    batch_results: list[tuple[list[dict], str]],
    cv_bubbles_per_page: list[list[dict]],
    target_lang_name: str,
    series_context_hint: str = "",
    req_id: str = "",
    max_pages_to_recover: int = 8,
    accounted_bids_per_page: list[set[int]] | None = None,
    service_unavailable: bool = False,
) -> tuple[list[tuple[list[dict], str]], list[list[dict]]]:
    """
    Automatic safeguard for multi-page batches: re-runs single-page 1280px extraction when a page:
      1) Returned 0 bubbles despite having >= 1 CV bubble (`zero_bubbles` — UNCAPPED so a failed
         5-page sub-batch or 1-bubble page is ALWAYS rescued completely!), OR
      2) Omitted >= 50% of CV bubbles, skipped a high-confidence rectangular narration box
         (`rect_fill >= 0.90`), or exhibited a sequential `1..M` badge-shift (capped at `max_pages_to_recover`).
    """
    num_pages = len(pages_input)
    stored_acc = _LAST_BATCH_ACCOUNTED_BIDS.pop(req_id, None) if req_id else None
    eff_acc_per_page = accounted_bids_per_page if accounted_bids_per_page is not None else stored_acc
    if num_pages <= 1:
        return batch_results, cv_bubbles_per_page

    zero_suspects: list[tuple[int, list[int], str]] = []
    partial_suspects: list[tuple[int, list[int], str]] = []
    for p_idx in range(num_pages):
        page_cv = cv_bubbles_per_page[p_idx] if p_idx < len(cv_bubbles_per_page) else []
        if not page_cv:
            continue
        bubbles, _ = batch_results[p_idx]
        returned_bids = {
            int(b["bubble_id"]) for b in bubbles if b.get("bubble_id") is not None
        }
        acc_bids = (
            eff_acc_per_page[p_idx]
            if (eff_acc_per_page and p_idx < len(eff_acc_per_page))
            else returned_bids
        )
        if len(bubbles) == 0 and len(page_cv) >= 1:
            missing_all = [int(c["bubble_id"]) for c in page_cv]
            # The model answered for every badge (SFX or preserved text): nothing failed
            if set(missing_all) <= set(acc_bids):
                continue
            zero_suspects.append((p_idx, missing_all, "zero_bubbles"))
            continue

        missing_rect_boxes = [
            int(c["bubble_id"])
            for c in page_cv
            if (not c.get("is_pastel"))
            and (not c.get("is_dark"))
            and (not c.get("is_ui_banner"))
            and (not c.get("is_pastel_label"))
            and (not c.get("is_outlined_text"))
            and float(c.get("rect_fill") or 0.0) >= 0.90
            and int(c["bubble_id"]) not in acc_bids
        ]
        missing_dense_badges = [
            int(c["bubble_id"])
            for c in page_cv
            if (not c.get("is_halo_whisper"))
            and (not c.get("is_ui_banner"))
            and (not c.get("is_pastel_label"))
            and (
                (int(c.get("glyph_count") or 0) >= (6 if c.get("is_dark") else 12) and int(c["bubble_id"]) not in acc_bids)
                or (
                    int(c["bubble_id"]) not in returned_bids
                    and not c.get("is_dark") and not c.get("is_pastel") and not c.get("is_outlined_text")
                    and int(c.get("glyph_count") or 0) >= 22
                    and isinstance(c.get("bbox_norm"), (list, tuple)) and len(c["bbox_norm"]) == 4
                    and ((max(0, c["bbox_norm"][2] - c["bbox_norm"][0]) * max(0, c["bbox_norm"][3] - c["bbox_norm"][1])) / 1_000_000.0) >= 0.020
                )
            )
        ]
        # v17.39: Detect classic enclosed white speech bubbles omitted via adjacent merge (Pages 30 & 37)
        # or skipped completely without even entering empty_badge_ids (Page 39)!
        cv_by_id_p = {int(c["bubble_id"]): c for c in page_cv if c.get("bubble_id") is not None}
        missing_speech_bubbles: list[int] = []
        missing_dark_bubbles: list[int] = []
        merged_bubble_omissions: list[int] = []
        for c in page_cv:
            cid_i = int(c["bubble_id"])
            if cid_i in returned_bids:
                continue
            gly_c = int(c.get("glyph_count") or 0)
            sol_c = float(c.get("solidity") or 0.0)
            rf_c = float(c.get("rect_fill") or 0.0)
            bb_c = c.get("bbox_norm")
            area_c = (
                (max(0, bb_c[2] - bb_c[0]) * max(0, bb_c[3] - bb_c[1])) / 1_000_000.0
                if (isinstance(bb_c, (list, tuple)) and len(bb_c) == 4)
                else 0.0
            )
            is_dark_or_halo = bool((c.get("is_dark") or c.get("is_halo_whisper")) and not c.get("is_ui_banner") and not c.get("is_pastel_label"))
            if is_dark_or_halo:
                # v17.40 / v17.42 / v17.43: Catch prominent omitted dark speech bubbles & dark-aura whispers (Pages 15, 22, 23, 31, 34)
                if (
                    (c.get("is_dark") and area_c >= 0.022 and gly_c >= 3)
                    or (c.get("is_halo_whisper") and ((area_c >= 0.020 and gly_c >= 5) or (area_c >= 0.008 and gly_c >= 12)))
                ):
                    missing_dark_bubbles.append(cid_i)
                    continue
                # v17.43: Allow medium omitted dark/halo bubbles (`area >= 1.2%, gly >= 3`, e.g. Page 33 `アンタも!`) into merged-bubble proximity check
                if area_c < 0.012 or gly_c < 3:
                    continue
            else:
                if (
                    c.get("is_pastel") or c.get("is_outlined_text")
                    or c.get("is_halo_whisper") or c.get("is_ui_banner") or c.get("is_pastel_label")
                ):
                    continue
                if cid_i not in acc_bids and gly_c >= 4 and sol_c >= 0.65 and rf_c >= 0.60 and area_c >= 0.0045:
                    missing_speech_bubbles.append(cid_i)
                if gly_c < 5 or sol_c < 0.85 or rf_c < 0.62 or area_c < 0.0035:
                    continue
            if isinstance(bb_c, (list, tuple)) and len(bb_c) == 4:
                cy1, cx1, cy2, cx2 = bb_c
                ccx, ccy = (cx1 + cx2) / 2.0, (cy1 + cy2) / 2.0
                for _b_ret in bubbles:
                    _rbid = _b_ret.get("bubble_id")
                    _rc = cv_by_id_p.get(int(_rbid)) if _rbid is not None else None
                    _rbb = (_rc or {}).get("bbox_norm")
                    if not (isinstance(_rbb, (list, tuple)) and len(_rbb) == 4):
                        continue
                    ry1, rx1, ry2, rx2 = _rbb
                    gap_x = max(0, max(cx1, rx1) - min(cx2, rx2))
                    gap_y = max(0, max(cy1, ry1) - min(cy2, ry2))
                    dist = ((ccx - (rx1 + rx2) / 2.0) ** 2 + (ccy - (ry1 + ry2) / 2.0) ** 2) ** 0.5
                    if (gap_x <= 60 and gap_y <= 60) or dist <= 240.0:
                        _rsrc = (_b_ret.get("source_text") or "").strip()
                        _rtr = (_b_ret.get("translated_text") or "").strip()
                        _has_multi_clause = bool(re.search(r"[？?！!…。\.\-—―]", _rsrc[1:-1])) if len(_rsrc) >= 16 else False
                        if (len(_rsrc) >= 16 and _has_multi_clause) or len(_rtr) >= 34:
                            merged_bubble_omissions.append(cid_i)
                            break

        severe_drop = (len(page_cv) >= 2 and len(bubbles) < max(2, int(len(page_cv) * 0.55)))
        is_shifted, shift_missing = _detect_sequential_badge_shift(bubbles, page_cv, acc_bids)
        if is_shifted or missing_rect_boxes or missing_dense_badges or missing_dark_bubbles or severe_drop or merged_bubble_omissions or missing_speech_bubbles:
            missing_all = shift_missing or missing_rect_boxes or missing_dense_badges or missing_dark_bubbles or merged_bubble_omissions or missing_speech_bubbles or [int(c["bubble_id"]) for c in page_cv if int(c["bubble_id"]) not in acc_bids]
            reason_tag = (
                "sequential_shift" if is_shifted else (
                    "missing_rect" if missing_rect_boxes else (
                        "missing_dense_badge" if missing_dense_badges else (
                            "missing_dark_bubble" if missing_dark_bubbles else (
                                "merged_bubble_omission" if merged_bubble_omissions else (
                                    "missing_speech_bubble" if missing_speech_bubbles else "severe_drop"
                                )
                            )
                        )
                    )
                )
            )
            partial_suspects.append((p_idx, missing_all, reason_tag))

    _prio = {"sequential_shift": 0, "severe_drop": 1, "missing_rect": 2, "missing_dense_badge": 3, "missing_dark_bubble": 4, "merged_bubble_omission": 5, "missing_speech_bubble": 6}
    partial_suspects.sort(key=lambda t: (_prio.get(t[2], 9), t[0]))
    targets = zero_suspects + partial_suspects[:max_pages_to_recover]
    if not targets:
        return batch_results, cv_bubbles_per_page

    degraded_flags = _LAST_BATCH_DEGRADED_PAGES.get(req_id) if req_id else None
    recovered_pages = 0
    for p_idx, missing_ids, reason_tag in targets:
        page_src, fname = pages_input[p_idx]
        old_bubbles, old_summary = batch_results[p_idx]
        api_log(
            f"MangaPageRecover [req={req_id}] -> Page {p_idx + 1}/{num_pages} ({fname}) "
            f"reason={reason_tag} ({len(old_bubbles)}/{len(cv_bubbles_per_page[p_idx])} bubbles, omitted={missing_ids}); re-translating single page"
        )
        try:
            new_bubbles, new_summary, new_cv = await extract_and_translate_manga_bubbles(
                page_src,
                fname,
                target_lang_name,
                series_context_hint=series_context_hint,
                req_id=f"{req_id}-p{p_idx + 1}",
            )
            if new_bubbles and new_cv:
                _ded_rec = _dedupe_hallucinated_page_bubbles([(new_bubbles, new_summary)], [new_cv], req_id=f"{req_id}-p{p_idx + 1}")
                if _ded_rec:
                    new_bubbles, new_summary = _ded_rec[0]
            _rec_sub_id = f"{req_id}-p{p_idx + 1}"
            _rec_is_degraded = bool(_LAST_SINGLE_DEGRADED.pop(_rec_sub_id, False))
            _LAST_SINGLE_UNAVAILABLE.discard(_rec_sub_id)
            if service_unavailable and not new_bubbles:
                _release_cv_page_masks(new_cv)
                api_log(f"MangaPageRecover [req={req_id}] -> translators still unavailable; stopping recovery")
                break
            _old_is_degraded = bool(degraded_flags and p_idx < len(degraded_flags) and degraded_flags[p_idx])
            _new_bids_rec = {int(b["bubble_id"]) for b in new_bubbles if b.get("bubble_id") is not None}
            _covers_omitted = bool(missing_ids) and any(int(mid) in _new_bids_rec for mid in missing_ids)
            if _rec_is_degraded and (not _old_is_degraded):
                # Never let degraded fallback (e.g. Nemotron) overwrite a non-degraded Gemini page unless it adds missing bubbles!
                _accept_rec = (len(new_bubbles) > len(old_bubbles)) and (_covers_omitted or not missing_ids)
            else:
                _accept_rec = (
                    len(new_bubbles) > len(old_bubbles)
                    or (reason_tag == "sequential_shift" and len(new_bubbles) >= len(old_bubbles))
                    or (reason_tag == "sequential_shift" and (not _rec_is_degraded) and len(new_bubbles) >= max(2, len(old_bubbles) - 1) and _covers_omitted)
                    or (reason_tag in ("missing_dense_badge", "missing_rect", "missing_dark_bubble") and len(new_bubbles) >= len(old_bubbles) and _covers_omitted)
                )
            if _accept_rec:
                _release_cv_page_masks(cv_bubbles_per_page[p_idx])
                cv_bubbles_per_page[p_idx] = new_cv
                batch_results[p_idx] = (new_bubbles, new_summary or old_summary)
                if degraded_flags and p_idx < len(degraded_flags):
                    degraded_flags[p_idx] = _rec_is_degraded
                recovered_pages += 1
                api_log(
                    f"MangaPageRecover [req={req_id}] -> Page {p_idx + 1} RECOVERED "
                    f"({len(old_bubbles)} -> {len(new_bubbles)} bubbles)"
                )
                debug_log(
                    "manga",
                    "PageRecovery",
                    f"req={req_id} page={p_idx + 1}/{num_pages} file={fname} reason={reason_tag} status=accepted old={len(old_bubbles)} new={len(new_bubbles)} omitted={missing_ids}",
                )
            else:
                debug_log(
                    "manga",
                    "PageRecovery",
                    f"req={req_id} page={p_idx + 1}/{num_pages} file={fname} reason={reason_tag} status=kept_old old={len(old_bubbles)} new={len(new_bubbles)} omitted={missing_ids}",
                )
                _release_cv_page_masks(new_cv)
        except Exception as e:
            api_log(f"MangaPageRecover [req={req_id}] Page {p_idx + 1} note ({type(e).__name__})")
            if service_unavailable:
                break

    if recovered_pages:
        api_log(f"MangaPageRecover [req={req_id}] -> recovered {recovered_pages} page(s) cleanly")
    return batch_results, cv_bubbles_per_page

def _unwrap_polish_text_value(val, depth: int = 0) -> str:
    """
    Safely extracts a plain string from a Stage 2 polish JSON value without ever
    stringifying a nested Python `dict`/`list` into `"{'1': '...'}"`:
    - Plain `str` -> returned immediately (zero impact on standard flat responses).
    - Nested `dict` with known text keys (`tr`, `translated_text`, `text`, ...) -> unwraps that key.
    - Single-entry nested `dict` (e.g. `{"1": "อ๊ะ..."}`) or 1-element `list` -> unwraps recursively.
    - Ambiguous multi-key dicts/lists -> returns `""` so Stage 1's clean draft is preserved.
    """
    if depth > 3 or val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, dict):
        for key in ("tr", "translated_text", "translation", "text", "polished", "draft", "sum", "summary"):
            if key in val:
                unwrapped = _unwrap_polish_text_value(val[key], depth + 1)
                if unwrapped:
                    return unwrapped
        if len(val) == 1:
            only_val = next(iter(val.values()))
            return _unwrap_polish_text_value(only_val, depth + 1)
        return ""
    if isinstance(val, list):
        if len(val) == 1:
            return _unwrap_polish_text_value(val[0], depth + 1)
        return ""
    return ""


def _parse_polish_json_response(raw_out: str) -> tuple[dict[int, str], dict[int, str]]:
    """
    Parses Stage 2 Gemma 4 polish JSON (`{"s": {"1": "..."}, "b": {"0": "...", ...}}` or
    flat `{"0": "..."}` fallback). Safely unwraps nested single-entry or page-grouped dicts
    (e.g. `{"0": {"1": "อ๊ะ..."}}` or `{"1": {"0": "...", "1": "..."}}`) without ever leaking
    `str(dict)` artifacts. Returns `(summary_map, bubble_map)`.
    """
    if not raw_out:
        return {}, {}
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw_out)
    cleaned = re.sub(r"<\|channel>thought[\s\S]*?<channel\|>", "", cleaned)
    cleaned = re.sub(r"<\|channel>thought\s*", "", cleaned).strip()
    cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned).strip()
    m_obj = re.search(r"\{[\s\S]*\}", cleaned)
    if not m_obj:
        return {}, {}
    target = m_obj.group(0)
    parsed = None
    for cand in (
        target,
        re.sub(r",\s*([}\]])", r"\1", target),
    ):
        try:
            parsed = json.loads(cand)
            break
        except Exception:
            continue
    if not isinstance(parsed, dict):
        return {}, {}

    summary_map: dict[int, str] = {}
    bubble_map: dict[int, str] = {}

    raw_s = parsed.get("s") or parsed.get("summaries")
    if isinstance(raw_s, dict):
        for k_str, val in raw_s.items():
            try:
                unwrapped_s = _unwrap_polish_text_value(val)
                if unwrapped_s:
                    summary_map[int(k_str)] = unwrapped_s
            except Exception:
                continue

    raw_b = parsed.get("b") or parsed.get("bubbles")
    if isinstance(raw_b, dict):
        for k_str, val in raw_b.items():
            try:
                if isinstance(val, str):
                    txt = val.strip()
                    if txt:
                        bubble_map[int(k_str)] = txt
                elif isinstance(val, dict):
                    # Handle page-grouped nested maps like `"1": {"0": "...", "1": "..."}`
                    if (
                        len(val) >= 2
                        and all(str(ik).strip().isdigit() for ik in val.keys())
                        and all(isinstance(iv, str) for iv in val.values())
                    ):
                        for ik, iv in val.items():
                            txt = iv.strip()
                            if txt:
                                bubble_map[int(ik)] = txt
                    else:
                        unwrapped_b = _unwrap_polish_text_value(val)
                        if unwrapped_b:
                            bubble_map[int(k_str)] = unwrapped_b
                else:
                    unwrapped_b = _unwrap_polish_text_value(val)
                    if unwrapped_b:
                        bubble_map[int(k_str)] = unwrapped_b
            except Exception:
                continue
    elif isinstance(raw_b, list):
        for idx_i, val in enumerate(raw_b):
            if isinstance(val, dict):
                try:
                    ki = int(val.get("i", val.get("idx", idx_i)))
                    txt = _unwrap_polish_text_value(val)
                    if txt:
                        bubble_map[ki] = txt
                except Exception:
                    continue
            elif isinstance(val, str):
                txt = val.strip()
                if txt:
                    bubble_map[idx_i] = txt
    else:
        # Flat `{"0": "...", "1": "..."}` format
        for k_str, val in parsed.items():
            if k_str in ("s", "summaries", "b", "bubbles"):
                continue
            try:
                unwrapped_b = _unwrap_polish_text_value(val)
                if unwrapped_b:
                    bubble_map[int(k_str)] = unwrapped_b
            except Exception:
                continue

    return summary_map, bubble_map


async def _call_gemma_ai_studio_polish_json(
    model_id: str,
    prompt_text: str,
    req_id: str,
    timeout_sec: float = 22.0,
) -> tuple[str, float]:
    """
    Calls a Google AI Studio Gemma 4 model (`gemma-4-31b-it` or `gemma-4-26b-a4b-it`) for
    Stage 2 text-only proofreading with automatic HTTP 400 fallback if `responseMimeType` is rejected.
    """
    if not GEMINI_API_KEY or _is_gemini_model_on_cooldown(model_id):
        return "", 0.0

    session = get_http_session()
    url = clean_url(
        f"{HTTPS}generativelanguage.googleapis.com/v1beta/models/"
        f"{model_id}:generateContent"
    )
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt_text}]}],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 4096,
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingLevel": "MINIMAL"},
        },
    }

    for attempt in range(2):
        t0 = time.monotonic()
        try:
            async with session.post(
                url, headers={"x-goog-api-key": GEMINI_API_KEY}, json=payload, timeout=aiohttp.ClientTimeout(total=timeout_sec)
            ) as resp:
                status = resp.status
                body_text = await resp.text()
                elapsed = time.monotonic() - t0
        except asyncio.CancelledError:
            raise
        except Exception as e:
            elapsed = time.monotonic() - t0
            _mark_gemini_model_cooldown(model_id, 180.0)
            api_log(f"MangaPolish [req={req_id}] -> {model_id} FAILED ({type(e).__name__}, {elapsed:.2f}s)")
            return "", elapsed

        if status == 200:
            data = json.loads(body_text)
            state.active_gemma_model = model_id
            state.record_provider_call("gemma_ai_studio")
            r_parts = ((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
            raw_out = "".join(
                p.get("text", "") for p in r_parts
                if p.get("text") and not p.get("thought", False)
            ).strip()
            return raw_out, elapsed

        if status == 400 and attempt == 0:
            changed = False
            if "thinkingConfig" in payload["generationConfig"]:
                payload["generationConfig"].pop("thinkingConfig", None)
                changed = True
            if "responseMimeType" in payload["generationConfig"]:
                payload["generationConfig"].pop("responseMimeType", None)
                changed = True
            if changed:
                api_log(f"MangaPolish [req={req_id}] -> {model_id} HTTP 400 ({elapsed:.2f}s); retrying without thinkingConfig/responseMimeType")
                continue

        if status == 429:
            _mark_gemini_model_cooldown(model_id, 60.0)
        elif status in (500, 503):
            _mark_gemini_model_cooldown(model_id, 180.0)
        elif status == 404:
            _mark_gemini_model_cooldown(model_id, 3600.0)
        api_log(f"MangaPolish [req={req_id}] -> {model_id} HTTP {status} ({elapsed:.2f}s)")
        return "", elapsed

    return "", 0.0



# ==============================================================================
# v17.21: CROSS-PAGE CHARACTER-NAME CONSISTENCY (HONORIFIC ANCHOR + ROMAJI SYNC)
# ==============================================================================
_JP_HONORIFIC_MAP = (
    ("ちゃん", "จัง"),
    ("くん", "คุง"),
    ("君", "คุง"),
    ("さん", "ซัง"),
    ("様", "ซามะ"),
    ("さま", "ซามะ"),
    ("先輩", "รุ่นพี่"),
    ("せんぱい", "รุ่นพี่"),
)
_JP_HONORIFIC_NAME_RE = re.compile(
    r"([\u4E00-\u9FFF\u30A0-\u30FF\u3041-\u3096]{1,6})(?:\s*[（(][\u3041-\u3096\u30A1-\u30FAー]{1,10}[）)])?(ちゃん|くん|君|さん|様|さま|先輩|せんぱい)"
)
_JP_GENERIC_HONORIFIC_STEMS = frozenset({
    "お嬢", "嬢", "お姉", "姉", "お兄", "兄", "お父", "父", "お母", "母",
    "おじ", "おば", "おじい", "おばあ", "お客", "客", "ご主人", "主人",
    "お前", "あなた", "きみ", "みんな", "みな", "だれ", "誰", "ブタ", "ぶた",
    "豚", "猫", "犬", "ネコ", "イヌ", "カイジュウ", "怪獣", "神", "悪魔",
    "お姫", "姫", "王子", "王", "坊", "お坊", "赤ちゃん", "赤", "先輩", "先生",
    "お巡り", "店員", "店長", "社長", "課長", "部長", "奥", "旦那",
})
_THAI_LEADING_PARTICLES_RE = re.compile(
    r"^(?:นี่|เฮ้|อ๊ะ|เอ๊ะ|เอ่อ|ว่าแต่|แล้ว|กับ|ของ|ให้|หรือ|แต่|ก็|นะ|คือ|เป็น|อยู่|ส่วน|เจ้า|คุณ|พี่|น้อง)+"
)
_GENERIC_SPEAKER_ROLE_WORDS = frozenset({
    "girl", "boy", "man", "woman", "male", "female", "narration", "narrator",
    "villain", "hero", "clerk", "owner", "store", "shop", "student", "guard",
    "customer", "pig", "magic", "talking", "cat", "dog", "monster", "alien",
    "bubble", "detail", "banner", "section", "label", "caption", "title",
    "unknown", "speaker", "voice", "sfx", "sound", "effect", "crowd", "group",
    "mother", "father", "mom", "dad", "sister", "brother", "teacher", "doctor",
    "nurse", "friend", "boss", "maid", "butler", "knight", "princess", "prince",
    "king", "queen", "child", "kid", "person", "character", "expression", "note",
    "all", "both", "everyone", "offscreen", "whisper", "thought", "sign", "text",
})
_THAI_HONORIFIC_ALT = "จัง|คุง|ซัง|ซามะ"
_BOUNDARY_BEFORE_CLASS = r"[\s\x22\x27(\[…,.!?~\-]"
_BOUNDARY_AFTER_CLASS = r"[\s\x22\x27)\]…,.!?~\-]"


def _extract_speaker_romaji_names(flat_bubbles: list[dict]) -> set[str]:
    """Extracts proper Romaji character names from `speaker_or_note` (e.g. `<RomajiName> (female)`)."""
    names: set[str] = set()
    for b in flat_bubbles:
        spk = str(b.get("speaker_or_note") or "").strip()
        if not spk:
            continue
        spk_clean = re.sub(r"\([^)]*\)", " ", spk)
        for tok in re.findall(r"\b[A-Z][a-z]{2,18}\b", spk_clean):
            if tok.lower() not in _GENERIC_SPEAKER_ROLE_WORDS:
                names.add(tok)
    return names



_JP_KINSHIP_NON_NAME_KANJI = frozenset({
    "義", "従", "父", "師", "実", "長", "次", "大", "小", "御",
    "義理", "実の", "兄", "姉", "妹", "弟", "先", "後", "美", "女", "男", "お",
})
_JP_KINSHIP_NAME_RE = re.compile(
    r"([\u4E00-\u9FFF]{1,4}|[\u30A1-\u30FA\u30FC]{2,8}|[\u3041-\u3096]{2,6})(?:\s*[（(]([\u3041-\u3096\u30A1-\u30FAー]{1,10})[）)])?(姉さん|姉ちゃん|姉|兄さん|兄ちゃん|兄)(?![妹弟])"
)
_JP_KINSHIP_FURI_AFTER_RE = re.compile(
    r"([\u4E00-\u9FFF]{1,4})(姉さん|姉ちゃん|姉|兄さん|兄ちゃん|兄)(?![妹弟])\s*[（(]\s*([\u3041-\u3096\u30A1-\u30FAー]{2,12})\s*[）)]"
)
_JP_KINSHIP_KANA_TAIL_RE = re.compile(
    r"(?:ねえさん|ねぇさん|ねえちゃん|ねぇちゃん|にいさん|にぃさん|にいちゃん|にぃちゃん|ねえ|ねぇ|にい|にぃ)$"
)
_JP_FIRST_PERSON_POSS_RE = re.compile(r"(?:俺|私|僕|あたし|アタシ|わたし|おれ|ぼく|うち)の")
_TH_PHI_STOPWORDS = (
    "สาว", "ชาย", "น้อง", "ฉัน", "ชั้น", "เขย", "สะใภ้", "เลี้ยง", "เขา", "แก",
)
_TH_STANDALONE_PHI_RE = re.compile(r"(?<!รุ่น)(?<!ลูก)พี่\s*([\u0E00-\u0E5B]{2,18})")
_THAI_VOWEL_LEN_CLASS_MAP = {
    ch: f"[{''.join(grp)}]"
    for grp in (
        ("\u0E38", "\u0E39"),
        ("\u0E34", "\u0E35"),
        ("\u0E36", "\u0E37"),
        ("\u0E30", "\u0E31", "\u0E32"),
    )
    for ch in grp
}


def _extract_thai_name_after_phi(tr_text: str, expected_kana: str = "") -> str:
    """
    Extracts a Thai character name following standalone `พี่` (never `รุ่นพี่`/`ลูกพี่`).
    When `expected_kana` is supplied (furigana-confirmed kinship), validates strictly against
    the kana's phonetic consonant skeletons (including geminate Thai spellings) so common nouns
    (`พี่สาว`, `พี่เขย`, `พี่ฉันนี่`) are rejected while real names ending in `นี่` stay intact!
    """
    if not tr_text or "พี่" not in tr_text:
        return ""
    k_skels: set[str] = set()
    if expected_kana:
        base_skels = _kana_to_phon_skels(expected_kana)
        k_skels |= base_skels
        for bsk in base_skels:
            if len(bsk) >= 2:
                for gi in range(len(bsk)):
                    k_skels.add(bsk[:gi] + bsk[gi] + bsk[gi:])
    kana_ends_ne = bool(expected_kana and expected_kana.endswith(("ね", "ネ")))
    for m in _TH_STANDALONE_PHI_RE.finditer(tr_text):
        run = m.group(1)
        if any(run.startswith(sw) for sw in _TH_PHI_STOPWORDS):
            continue
        if k_skels:
            best = ""
            r_len = len(run)
            for end_i in range(2, min(r_len, 14) + 1):
                if end_i < r_len and ("\u0E30" <= run[end_i] <= "\u0E3A" or "\u0E47" <= run[end_i] <= "\u0E4E"):
                    continue
                if run[end_i - 1] in _THAI_LEAD_VOWEL_SET:
                    continue
                if end_i < r_len and run[end_i] == "\u0E4C":
                    continue
                cand = run[:end_i]
                if any(cand.startswith(sw) for sw in _TH_PHI_STOPWORDS):
                    continue
                if (not kana_ends_ne) and cand.endswith(("เน่", "เนะ")):
                    continue
                if _thai_span_to_phon_skel(cand) in k_skels and len(cand) > len(best):
                    best = cand
            if best:
                return best
        else:
            cand = run
            for _sfx in ("เน่", "เนะ"):
                idx_s = cand.find(_sfx)
                if idx_s >= 2:
                    cand = cand[:idx_s]
                    break
            if 2 <= len(cand) <= 12 and not any(cand.startswith(sw) for sw in _TH_PHI_STOPWORDS) and THAI_CHAR_REGEX.search(cand):
                return cand
    return ""


def _normalize_thai_kinship_phrase(
    tr_text: str,
    canon_th: str,
    allow_pron_corrupt: bool = True,
) -> str:
    """
    Exact vowel-length-variant Thai kinship normalizer for `<Name>姉` / `<Name>兄`:
    - Builds a tight vowel-length regex from `canon_th` (zero cross-vowel collisions with other
      characters, zero hardcoded Thai verb lists, never matches inside `รุ่นพี่`/`ลูกพี่`).
    - Strips ONLY duplicated Japanese kinship suffixes `เน่`/`เนะ` (unless `canon_th` itself ends
      in them), preserving Thai emphasis particles (`นี่`/`นี้`/`เนี่ย`) intact.
    - Optionally repairs 1st-person pronoun drift (`พี่ฉันนี่` -> `พี่<canon_th>`) strictly when
      `allow_pron_corrupt=True` (no 1st-person possessive in source) and not before `แหละ`/`เอง`.
    """
    if not tr_text or not canon_th or "พี่" not in tr_text or not THAI_CHAR_REGEX.search(canon_th):
        return tr_text
    var_pat = "".join(_THAI_VOWEL_LEN_CLASS_MAP.get(ch, re.escape(ch)) for ch in canon_th)
    strip_dup_pat = "(?:เน่|เนะ)?" if not canon_th.endswith(("เน่", "เนะ")) else ""
    pat_name = re.compile(
        rf"(?<!รุ่น)(?<!ลูก)(พี่\s*)({var_pat})({strip_dup_pat})(?![\u0E30-\u0E3A\u0E47-\u0E4E])"
    )
    out = pat_name.sub(
        lambda m: f"{(m.group(1) or 'พี่').strip()}{canon_th}",
        tr_text,
    )
    if allow_pron_corrupt:
        pat_pron = re.compile(
            r"(?<!รุ่น)(?<!ลูก)(พี่\s*)(?:ฉัน|ชั้น)(?:เน่|เนะ|นี่)(?![\u0E30-\u0E3A\u0E47-\u0E4E]|แหละ|เอง)"
        )
        out = pat_pron.sub(
            lambda m: f"{(m.group(1) or 'พี่').strip()}{canon_th}",
            out,
        )
    return out

_TH_KHUN_NON_NAME_PREFIXES = (
    "ครู", "แม่", "พ่อ", "ป้า", "ลุง", "ตา", "ยาย", "ปู่", "ย่า", "น้า", "อา",
    "หมอ", "หนู", "ชาย", "หญิง", "นาย", "เธอ", "เอง", "ก็", "จะ", "ไม่", "ที่",
    "มา", "ไป", "ทำ", "พูด", "ช่วย", "ว่า", "รู้", "เห็น", "ได้", "ต้อง", "เป็น",
    "อยู่", "มี", "คะ", "ค่ะ", "ครับ", "นะ", "นี่", "นั้น", "โน้น", "ผู้", "ท่าน",
    "พี่", "น้อง", "เจ้า", "พระ", "หลวง", "สม", "ค่า", "ภาพ", "สมบัติ", "ธรรม",
)
_TH_KHUN_NAME_RE = re.compile(
    r"(?:^|[\s\x22\x27(\[…,\.\!?\~\-]|ที่|กับ|ของ|ให้|และ|หรือ|ว่า|หา|เจอ|เรียก|บอก)คุณ\s*([\u0E00-\u0E5B]{2,12}?)(?=[\s\x22\x27)\]…,\.\!?\~\-]|ก็|ถึง|ไม่|จะ|ไป|มา|เป็น|คือ|อยู่|เนี่ย|นะ|ล่ะ|แล้ว|และ|กับ|ของ|คน|ใน|สุด|เก่ง|สวย|ดี|คะ|ค่ะ|ครับ|พัง|หาย|แตก|ตก|ตาย|พ่าย|แพ้|เจ็บ|ป่วย|โดน|ถูก|บอก|พูด|ถาม|ดู|มอง|วิ่ง|เดิน|นั่ง|ยืน|นอน|เปิด|ปิด|ออก|เข้า|กลับ|$)"
)


def _extract_thai_name_after_khun(tr_text: str) -> str:
    """Extracts a Thai character name following `คุณ` (when JP `さん` is localized as `คุณ<Name>`)."""
    if not tr_text or "คุณ" not in tr_text:
        return ""
    for m in _TH_KHUN_NAME_RE.finditer(tr_text):
        cand = (m.group(1) or "").strip()
        if not (2 <= len(cand) <= 12) or not THAI_CHAR_REGEX.search(cand):
            continue
        if any(cand.startswith(p) for p in _TH_KHUN_NON_NAME_PREFIXES):
            continue
        return cand
    return ""


def _extract_thai_name_before_honorific(tr_text: str, th_hon: str) -> str:
    """Extracts a clean Thai character name immediately preceding `th_hon`."""
    if not tr_text or th_hon not in tr_text:
        return ""
    m = re.search(
        rf"(?:^|{_BOUNDARY_BEFORE_CLASS})([\u0E00-\u0E7F]{{2,14}})\s*{re.escape(th_hon)}(?![\u0E30-\u0E3A\u0E47-\u0E4E]|หวัด)",
        tr_text,
    )
    if not m:
        return ""
    cand = m.group(1).strip()
    # v17.40: Never cross an earlier Thai honorific glued with no space (e.g. `<NameA>จัง<NameB>คุง` -> `<NameB>`)
    _m_prev_hon = re.search(r"(?:จัง|คุง|ซัง|ซามะ)([\u0E00-\u0E7F]{2,14})$", cand)
    if _m_prev_hon:
        cand = _m_prev_hon.group(1).strip()
    stripped = _THAI_LEADING_PARTICLES_RE.sub("", cand)
    if len(stripped) >= 2:
        cand = stripped
    if not (2 <= len(cand) <= 14) or not THAI_CHAR_REGEX.search(cand):
        return ""
    return cand


def _extract_romaji_name_before_honorific(tr_text: str, th_hon: str, src_text: str) -> str:
    """Extracts a Romaji character name preceding a Thai honorific when not present in `src_text`."""
    if not tr_text or th_hon not in tr_text:
        return ""
    m = re.search(
        rf"(?<![A-Za-z])([A-Za-z][A-Za-z\-]{{1,18}})\s*{re.escape(th_hon)}(?={_BOUNDARY_AFTER_CLASS}|$)",
        tr_text,
    )
    if not m:
        return ""
    rom = m.group(1).strip()
    if rom.lower() in (src_text or "").lower():
        return ""
    return rom


def _build_dialogue_name_glossary_for_thai(flat_bubbles: list[dict]) -> dict[str, str]:
    """
    Scans bubbles across ALL pages to map Japanese name stems to their canonical Thai phonetic
    spelling using honorific anchors. Always picks Thai script over Romaji; tie-breaks by
    frequency then earliest occurrence.
    """
    counts: dict[str, dict[str, int]] = {}
    first_seen: dict[tuple[str, str], int] = {}
    hon_dict = dict(_JP_HONORIFIC_MAP)

    for idx_b, b in enumerate(flat_bubbles):
        src_t = (b.get("source_text") or "").strip()
        tr_t = (b.get("_raw_translated_text") or b.get("translated_text") or "").strip()
        if not src_t or not tr_t:
            continue
        for jp_stem, jp_hon in _JP_HONORIFIC_NAME_RE.findall(src_t):
            _m_hk = re.match(r"^[\u3041-\u3096]+([\u4E00-\u9FFF]{1,4})$", jp_stem)
            if _m_hk:
                jp_stem = _m_hk.group(1)
            if jp_stem in _JP_GENERIC_HONORIFIC_STEMS:
                continue
            th_hon = hon_dict.get(jp_hon, "")
            if not th_hon:
                continue
            th_name = _extract_thai_name_before_honorific(tr_t, th_hon)
            if not th_name and jp_hon == "さん":
                th_name = _extract_thai_name_after_khun(tr_t)
            if not th_name:
                continue
            stem_map = counts.setdefault(jp_stem, {})
            stem_map[th_name] = stem_map.get(th_name, 0) + 1
            if (jp_stem, th_name) not in first_seen:
                first_seen[(jp_stem, th_name)] = idx_b

    canonical: dict[str, str] = {}
    for jp_stem, name_counts in counts.items():
        best_th = max(
            name_counts.keys(),
            key=lambda nm: (name_counts[nm], -first_seen.get((jp_stem, nm), 9999)),
        )
        canonical[jp_stem] = best_th
    return canonical


_JP_KATA_PROPER_RE = re.compile(r"[\u30A1-\u30FA\u30FC]{4,14}")
_JP_BRACKET_KATA_RE = re.compile(r'[『「“"]([\u30A1-\u30FA\u30FC]{4,14})[』」”"]')
_JP_KANJI_FURI_HON_RE = re.compile(
    r"([\u4E00-\u9FFF]{1,4})\s*[（(]\s*([\u3041-\u3096\u30A1-\u30FAー]{2,10})\s*[）)]\s*(ちゃん|くん|君|さん|様|さま|先輩|せんぱい)"
)
_JP_KANJI_INLINE_FURI_RE = re.compile(
    r"([\u4E00-\u9FFF]{1,4})\s*[（(]\s*([\u3041-\u3096\u30A1-\u30FAー]{2,8})\s*[）)]([^\u4E00-\u9FFF\s]?)"
)
_JP_KANJI_SPACE_FURI_HON_RE = re.compile(
    r"([\u4E00-\u9FFF]{1,4})[…\s]+([\u3041-\u3096]{2,8})[…\s]*(ちゃん|ちゃ[…\.]+ん|くん|君|さん|様|さま|先輩|せんぱい)"
)
_JP_FURI_BEFORE_KANJI_HON_RE = re.compile(
    r"(?:^|[\s『「“\"])([\u3041-\u3096]{2,8})\s+([\u4E00-\u9FFF]{1,4})\s*(ちゃん|くん|君|さん|様|さま|先輩|せんぱい)"
)
_JP_BRACKET_KANJI_FURI_RE = re.compile(
    r'『([\u4E00-\u9FFF]{1,4})\s*[（(]\s*([\u3041-\u3096\u30A1-\u30FAー]{2,10})\s*[）)]』'
)
_THAI_QUOTED_NAME_RE = re.compile(r'["\']([\u0E00-\u0E5B][\u0E00-\u0E5B\s]{2,24}[\u0E00-\u0E5B])["\']')
_ENG_QUOTED_NAME_RE = re.compile(r'["\']([A-Za-z][A-Za-z0-9\s\-\']{2,24}[A-Za-z0-9])["\']')
_THAI_VOWEL_STRIP_RE = re.compile(r"[\u0E31\u0E34-\u0E3A\u0E47-\u0E4E]")
_THAI_VOWEL_ALL_RE = re.compile(r"[\u0E30-\u0E3A\u0E47-\u0E4E]")
_THAI_LEAD_VOWEL_SET = frozenset("เแโใไ")
_THAI_PHONETIC_NORM_TBL = str.maketrans("สศษซปพภบตททธคขกจชฉลร", "ซซซซพพพพททททคคคจจจลล")
_KANA_TO_THAI_CONS_MAP = {
    "あ": "อ", "い": "อ", "う": "อ", "え": "อ", "お": "อ",
    "か": "ค", "き": "ค", "く": "ค", "け": "ค", "こ": "ค",
    "が": "ค", "ぎ": "ค", "ぐ": "ค", "げ": "ค", "ご": "ค",
    "さ": "ซ", "し": "จ", "す": "ซ", "せ": "ซ", "そ": "ซ",
    "ざ": "ซ", "じ": "จ", "ず": "ซ", "ぜ": "ซ", "ぞ": "ซ",
    "た": "ท", "ち": "จ", "つ": "ซ", "て": "ท", "と": "ท",
    "だ": "ด", "ぢ": "จ", "づ": "ซ", "で": "ด", "ど": "ด",
    "な": "น", "に": "น", "ぬ": "น", "ね": "น", "の": "น",
    "は": "ฮ", "ひ": "ฮ", "ふ": "ฟ", "へ": "ฮ", "ほ": "ฮ",
    "ば": "พ", "び": "พ", "ぶ": "พ", "べ": "พ", "ぼ": "พ",
    "ぱ": "พ", "ぴ": "พ", "ぷ": "พ", "ぺ": "พ", "ぽ": "พ",
    "ま": "ม", "み": "ม", "む": "ม", "め": "ม", "も": "ม",
    "や": "ย", "ゆ": "ย", "よ": "ย",
    "ら": "ล", "り": "ล", "る": "ล", "れ": "ล", "ろ": "ล",
    "わ": "ว", "を": "ว", "ん": "น",
    "ア": "อ", "イ": "อ", "ウ": "อ", "エ": "อ", "オ": "อ",
    "カ": "ค", "キ": "ค", "ク": "ค", "ケ": "ค", "コ": "ค",
    "ガ": "ค", "ギ": "ค", "グ": "ค", "ゲ": "ค", "ゴ": "ค",
    "サ": "ซ", "シ": "จ", "ス": "ซ", "セ": "ซ", "ソ": "ซ",
    "ザ": "ซ", "ジ": "จ", "ズ": "ซ", "ゼ": "ซ", "ゾ": "ซ",
    "タ": "ท", "チ": "จ", "ツ": "ซ", "テ": "ท", "ト": "ท",
    "ダ": "ด", "ヂ": "จ", "ヅ": "ซ", "デ": "ด", "ド": "ด",
    "ナ": "น", "ニ": "น", "ヌ": "น", "ネ": "น", "ノ": "น",
    "ハ": "ฮ", "ヒ": "ฮ", "フ": "ฟ", "ヘ": "ฮ", "ホ": "ฮ",
    "バ": "พ", "ビ": "พ", "ブ": "พ", "ベ": "พ", "ボ": "พ",
    "パ": "พ", "ピ": "พ", "プ": "พ", "ペ": "พ", "ポ": "พ",
    "マ": "ม", "ミ": "ม", "ム": "ม", "メ": "ม", "モ": "ม",
    "ヤ": "ย", "ユ": "ย", "ヨ": "ย",
    "ラ": "ล", "リ": "ล", "ル": "ล", "レ": "ล", "ロ": "ล",
    "ワ": "ว", "ヲ": "ว", "ン": "น",
}
_ROMAJI_TO_PHON_PAIRS = (("sh", "จ"), ("ch", "จ"), ("ts", "ซ"), ("dz", "ซ"), ("ph", "ฟ"))
_ROMAJI_CHAR_TO_PHON = {
    "k": "ค", "g": "ค", "c": "ค", "q": "ค",
    "s": "ซ", "z": "ซ", "j": "จ",
    "t": "ท", "d": "ด", "n": "น",
    "h": "ฮ", "f": "ฟ", "b": "พ", "p": "พ",
    "m": "ม", "y": "ย", "r": "ล", "l": "ล", "w": "ว",
}
_JP_OKURIGANA_TAIL_SET = frozenset("しなくてたれらるいうえおっ")
_JP_NON_PERSON_STEMS = frozenset({
    "魔物", "人間", "魔法少女", "魔法戦士", "正義", "悪魔", "神官", "魔人",
    "ヒーロー", "ヒロイン", "身体", "握力", "政府", "機関", "管理",
})


def _thai_consonant_skeleton(s: str) -> str:
    """Strips combining marks, silent karan letters, and leading vowels into a phonetic consonant skeleton."""
    s2 = re.sub(r"[\u0E01-\u0E2E]\u0E4C", "", s)
    s2 = _THAI_VOWEL_STRIP_RE.sub("", s2)
    s2 = "".join(ch for ch in s2 if ch not in _THAI_LEAD_VOWEL_SET)
    return s2.translate(_THAI_PHONETIC_NORM_TBL)


def _thai_span_to_phon_skel(s: str) -> str:
    """Strips ALL Thai vowels (including ะ/า/ำ & leading vowels) + silent karan for kana-reading matching."""
    s2 = re.sub(r"[\u0E01-\u0E2E]\u0E4C", "", s)
    s2 = _THAI_VOWEL_ALL_RE.sub("", s2)
    s2 = "".join(ch for ch in s2 if ch not in _THAI_LEAD_VOWEL_SET)
    return s2.translate(_THAI_PHONETIC_NORM_TBL)


def _kana_to_phon_skels(kana: str) -> set[str]:
    """Converts Hiragana/Katakana reading into acceptable normalized Thai phonetic skeletons."""
    raw_seq = []
    for ch in kana:
        if ch in "ぁぃぅぇぉゃゅょっァィゥェォャュョッー":
            continue
        mapped = _KANA_TO_THAI_CONS_MAP.get(ch, "")
        if mapped:
            raw_seq.append((ch, mapped))
    full = "".join(m for _, m in raw_seq)
    variants = {full} if full else set()
    if len(raw_seq) >= 2 and raw_seq[-1][0] in ("い", "う", "イ", "ウ"):
        trimmed = "".join(m for _, m in raw_seq[:-1])
        if trimmed:
            variants.add(trimmed)
    if len(raw_seq) >= 3:
        no_diph = "".join(m for idx_k, (ch_k, m) in enumerate(raw_seq) if idx_k == 0 or ch_k not in ("い", "う", "イ", "ウ"))
        if no_diph:
            variants.add(no_diph)
    return {v for v in variants if v}


def _romaji_to_phon_skels(rom: str) -> set[str]:
    """Converts a Romaji speaker name into normalized Thai phonetic skeletons for speaker-verified furigana."""
    s = re.sub(r"[^a-z]", "", (rom or "").lower())
    if len(s) < 2:
        return set()
    out = []
    i = 0
    while i < len(s):
        matched_dig = False
        for dg, ph in _ROMAJI_TO_PHON_PAIRS:
            if s.startswith(dg, i):
                out.append(ph)
                i += len(dg)
                matched_dig = True
                break
        if matched_dig:
            continue
        ch = s[i]
        if ch in "aeiou":
            if i == 0:
                out.append("อ")
            elif i > 0 and s[i - 1] in "aeiou" and s[i - 1 : i + 1] not in ("ei", "ou", "oo", "ee", "uu", "aa", "ii"):
                out.append("อ")
        elif ch in _ROMAJI_CHAR_TO_PHON:
            if not (i > 0 and s[i - 1] == ch):
                out.append(_ROMAJI_CHAR_TO_PHON[ch])
        i += 1
    full = "".join(out)
    res = {full} if full else set()
    if len(full) >= 2 and full.endswith("อ"):
        res.add(full[:-1])
    return res


def _match_thai_name_for_kana_reading(tr_text: str, kana_reading: str, allow_short: bool = False) -> str:
    """
    Finds a Thai proper-name span inside `tr_text` (including unspaced Thai sentences) whose
    phonetic consonant skeleton matches `kana_reading`.
    Requires >=3 phonetic consonants unless `allow_short=True` (speaker-verified proper name),
    preventing false positives on common Thai vocabulary while confirming inline furigana names!
    """
    k_skels = _kana_to_phon_skels(kana_reading)
    if not k_skels:
        return ""
    min_req_cons = 1 if allow_short else 3
    if max(len(sk) for sk in k_skels) < min_req_cons:
        return ""
    min_k = min(len(sk) for sk in k_skels)
    max_k = max(len(sk) for sk in k_skels)
    min_w = max(3, min_k)
    max_w = max(6, max_k * 4 + 2)
    best = ""
    for m_run in re.finditer(r"[\u0E00-\u0E5B]{2,}", tr_text):
        run_s = m_run.group(0)
        r_len = len(run_s)
        for pos in range(0, r_len - min_w + 1):
            if "\u0E30" <= run_s[pos] <= "\u0E3A" or "\u0E47" <= run_s[pos] <= "\u0E4E":
                continue
            if pos > 0 and run_s[pos - 1] in _THAI_LEAD_VOWEL_SET:
                continue
            for wlen in range(min_w, min(r_len - pos, max_w) + 1):
                end_i = pos + wlen
                if end_i < r_len and ("\u0E30" <= run_s[end_i] <= "\u0E3A" or "\u0E47" <= run_s[end_i] <= "\u0E4E"):
                    continue
                if run_s[end_i - 1] in _THAI_LEAD_VOWEL_SET:
                    continue
                if end_i < r_len and run_s[end_i] == "\u0E4C":
                    continue
                cand = run_s[pos:end_i]
                if cand.endswith(("จัง", "คุง", "ซัง", "ซามะ")):
                    continue
                if not (_THAI_VOWEL_ALL_RE.search(cand) or any(ch in _THAI_LEAD_VOWEL_SET for ch in cand)):
                    continue
                t_skel = _thai_span_to_phon_skel(cand)
                if len(t_skel) >= (2 if allow_short else 3) and t_skel in k_skels:
                    if len(cand) > len(best):
                        best = cand
                elif allow_short and len(t_skel) == 1 and t_skel in k_skels and len(cand) <= 6 and "ย์" in cand:
                    if len(cand) > len(best):
                        best = cand
    return best


def _thai_aligned_phonetic_similarity(cand: str, canon: str) -> float:
    """
    Boundary-aligned Thai transliteration similarity (0..1):
    Requires matching initial & final phonetic consonants so glued Thai text never slips across
    word boundaries while catching transliteration drift across batches.
    """
    if not cand or not canon:
        return 0.0
    if cand == canon:
        return 1.0
    sk_a = _thai_consonant_skeleton(cand)
    sk_b = _thai_consonant_skeleton(canon)
    if len(sk_a) < 3 or len(sk_b) < 3:
        return 0.0
    if sk_a[0] != sk_b[0] or sk_a[-1] != sk_b[-1]:
        return 0.0
    if canon.endswith("ร์") and not cand.endswith(("ร์", "ร")):
        return 0.0
    la, lb = len(sk_a), len(sk_b)
    if abs(la - lb) > max(2, int(max(la, lb) * 0.35)):
        return 0.0
    dp = [0] * (lb + 1)
    for ca in sk_a:
        prev = 0
        for j, cb in enumerate(sk_b, 1):
            cur = dp[j]
            if ca == cb:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = cur
    lcs_sim = (2.0 * dp[lb]) / float(la + lb)
    suf_match = 0
    for ca, cb in zip(reversed(sk_a), reversed(sk_b)):
        if ca == cb:
            suf_match += 1
        else:
            break
    suf_ratio = suf_match / float(min(la, lb))
    return (lcs_sim * 0.65) + (suf_ratio * 0.35)


def _replace_thai_phonetic_variant_in_text(text: str, canon_th: str, min_sim: float = 0.72) -> tuple[str, str]:
    """
    Replaces the strongest boundary-aligned Thai phonetic variant of `canon_th` inside `text`.
    Only applies when `canon_th` is Thai script; returns `(updated_text, replaced_variant_or_empty)`.
    """
    if not text or not canon_th or canon_th in text or len(canon_th) < 4 or not THAI_CHAR_REGEX.search(canon_th):
        return text, ""
    best = None
    best_sim = 0.0
    c_len = len(canon_th)
    for m_run in re.finditer(r"[\u0E00-\u0E5B]+", text):
        run_s = m_run.group(0)
        r_start = m_run.start()
        if len(run_s) < max(4, c_len - 4):
            continue
        for wlen in range(max(4, c_len - 4), min(len(run_s), c_len + 4) + 1):
            for pos in range(0, len(run_s) - wlen + 1):
                cand = run_s[pos : pos + wlen]
                if "\u0E31" <= cand[0] <= "\u0E3A" or "\u0E47" <= cand[0] <= "\u0E4E":
                    continue
                end_idx = pos + wlen
                if end_idx < len(run_s) and ("\u0E31" <= run_s[end_idx] <= "\u0E3A" or "\u0E47" <= run_s[end_idx] <= "\u0E4E"):
                    continue
                if pos > 0 and run_s[pos - 1] in _THAI_LEAD_VOWEL_SET:
                    continue
                sim = _thai_aligned_phonetic_similarity(cand, canon_th)
                if sim > best_sim:
                    best_sim = sim
                    best = (r_start + pos, r_start + end_idx, cand)
    if best and best_sim >= min_sim:
        s_i, e_i, old_seg = best
        if old_seg != canon_th:
            return text[:s_i] + canon_th + text[e_i:], old_seg
    return text, ""


def _extract_furigana_confirmed_names_for_thai(
    flat_bubbles: list[dict],
    return_kana_readings: bool = False,
) -> dict[str, str] | tuple[dict[str, str], dict[str, str]]:
    """
    Extracts Kanji character names whose reading was explicitly confirmed on the page via
    printed ruby furigana in any common OCR layout:
    - Parenthesized honorific: `<Kanji>(<furigana>)ちゃん/くん/さん/...`
    - Space-after honorific:   `<Kanji> <furigana> ちゃん/...`
    - Space-before honorific:  `<furigana> <Kanji>ちゃん/...`
    - Bracketed furigana:      `『<Kanji>(<furigana>)』` + quoted Thai name
    - Inline non-honorific furigana (`<Kanji>(<furigana>)`): confirmed when EITHER the kana
      matches a `speaker_or_note` proper name OR has >=3 phonetic consonants without verb/adj
      okurigana and matches a Thai name span cleanly (zero vocabulary false positives!).
    When `return_kana_readings=True`, returns `(confirmed_kanji_to_th, confirmed_kanji_to_kana)`.
    """
    confirmed: dict[str, str] = {}
    kana_map: dict[str, str] = {}
    hon_dict = dict(_JP_HONORIFIC_MAP)
    speaker_phon_skels: set[str] = set()
    for rom_sn in _extract_speaker_romaji_names(flat_bubbles):
        speaker_phon_skels |= _romaji_to_phon_skels(rom_sn)

    for b in flat_bubbles:
        src_t = (b.get("source_text") or "").strip()
        tr_t = (b.get("translated_text") or b.get("_raw_translated_text") or "").strip()
        if not src_t or not tr_t:
            continue
        for kanji_stem, furi, jp_hon in _JP_KANJI_FURI_HON_RE.findall(src_t):
            if kanji_stem in _JP_GENERIC_HONORIFIC_STEMS or kanji_stem in _JP_NON_PERSON_STEMS:
                continue
            th_hon = hon_dict.get(jp_hon, "")
            th_nm = _extract_thai_name_before_honorific(tr_t, th_hon) if th_hon else ""
            if th_nm:
                confirmed[kanji_stem] = th_nm
                kana_map[kanji_stem] = furi
        for k_stem, k_furi, _k_sfx in _JP_KINSHIP_NAME_RE.findall(src_t):
            if not k_furi or k_stem in _JP_GENERIC_HONORIFIC_STEMS or k_stem in _JP_NON_PERSON_STEMS or k_stem in _JP_KINSHIP_NON_NAME_KANJI:
                continue
            th_nm = _extract_thai_name_after_phi(tr_t, expected_kana=k_furi)
            if th_nm:
                confirmed[k_stem] = th_nm
                kana_map[k_stem] = k_furi
        for k_stem, _k_sfx, k_furi in _JP_KINSHIP_FURI_AFTER_RE.findall(src_t):
            if k_stem in _JP_GENERIC_HONORIFIC_STEMS or k_stem in _JP_NON_PERSON_STEMS or k_stem in _JP_KINSHIP_NON_NAME_KANJI:
                continue
            m_ktail = _JP_KINSHIP_KANA_TAIL_RE.search(k_furi)
            if not m_ktail:
                continue
            stem_kana = k_furi[: m_ktail.start()]
            if len(stem_kana) < 2:
                continue
            th_nm = _extract_thai_name_after_phi(tr_t, expected_kana=stem_kana)
            if th_nm:
                confirmed[k_stem] = th_nm
                kana_map[k_stem] = stem_kana
        for kanji_stem, furi, jp_hon in _JP_KANJI_SPACE_FURI_HON_RE.findall(src_t):
            if kanji_stem in _JP_GENERIC_HONORIFIC_STEMS or kanji_stem in _JP_NON_PERSON_STEMS:
                continue
            norm_hon = "ちゃん" if jp_hon.startswith("ちゃ") else jp_hon
            th_hon = hon_dict.get(norm_hon, "")
            if th_hon:
                tr_norm = re.sub(r"[…\.]+(?=" + re.escape(th_hon) + r")", "", tr_t)
                th_nm = _extract_thai_name_before_honorific(tr_norm, th_hon)
                if th_nm:
                    confirmed[kanji_stem] = th_nm
                    kana_map[kanji_stem] = furi
        for furi, kanji_stem, jp_hon in _JP_FURI_BEFORE_KANJI_HON_RE.findall(src_t):
            if kanji_stem in _JP_GENERIC_HONORIFIC_STEMS or kanji_stem in _JP_NON_PERSON_STEMS:
                continue
            th_hon = hon_dict.get(jp_hon, "")
            th_nm = _extract_thai_name_before_honorific(tr_t, th_hon) if th_hon else ""
            if th_nm:
                confirmed[kanji_stem] = th_nm
                kana_map[kanji_stem] = furi
        bk_furi = _JP_BRACKET_KANJI_FURI_RE.findall(src_t)
        tq_list = [
            q.strip() for q in _THAI_QUOTED_NAME_RE.findall(tr_t)
            if q.strip().count(" ") <= 1 and 2 <= len(q.strip()) <= 26
        ]
        if len(bk_furi) == 1 and len(tq_list) == 1:
            k_stem, furi = bk_furi[0]
            if (
                k_stem not in _JP_GENERIC_HONORIFIC_STEMS
                and k_stem not in _JP_NON_PERSON_STEMS
                and _match_thai_name_for_kana_reading(tq_list[0].replace(" ", ""), furi, allow_short=True)
            ):
                confirmed[k_stem] = tq_list[0]
                kana_map[k_stem] = furi
        for kanji_stem, furi, tail_ch in _JP_KANJI_INLINE_FURI_RE.findall(src_t):
            if kanji_stem in confirmed or kanji_stem in _JP_GENERIC_HONORIFIC_STEMS or kanji_stem in _JP_NON_PERSON_STEMS:
                continue
            k_skels = _kana_to_phon_skels(furi)
            matches_speaker = bool(k_skels & speaker_phon_skels)
            if (not matches_speaker) and (tail_ch in _JP_OKURIGANA_TAIL_SET):
                continue
            th_matched = _match_thai_name_for_kana_reading(tr_t, furi, allow_short=matches_speaker)
            if th_matched:
                confirmed[kanji_stem] = th_matched
                kana_map[kanji_stem] = furi
            elif matches_speaker and len(furi) >= 2 and kanji_stem not in kana_map:
                kana_map[kanji_stem] = furi
    if return_kana_readings:
        return confirmed, kana_map
    return confirmed


def _build_katakana_proper_noun_glossary_for_thai(flat_bubbles: list[dict]) -> dict[str, str]:
    """
    Extracts canonical spellings for Katakana proper nouns/codenames (hero/villain names,
    codenames with no Japanese honorific) from standalone/bracketed anchor bubbles.
    Accepts BOTH clean English renderings (e.g. English-origin Katakana codenames) AND clean
    Thai renderings, preferring clean English when both appear for the same Katakana anchor!
    """
    counts: dict[str, dict[str, int]] = {}
    first_seen: dict[tuple[str, str], int] = {}
    for idx_b, b in enumerate(flat_bubbles):
        src_t = (b.get("source_text") or "").strip()
        tr_t = (b.get("_raw_translated_text") or b.get("translated_text") or "").strip()
        if not src_t or not tr_t:
            continue
        src_stripped = re.sub(r'[\s『』「」“”"\'・!！?？…—–\-]+', "", src_t)
        if _JP_KATA_PROPER_RE.fullmatch(src_stripped):
            # v17.39: Skip repetitive Katakana laughter/SFX (e.g. `シシシッ -> หึๆๆ`)
            if re.fullmatch(r"([\u30A1-\u30FA]{1,2})\1{2,}[ッー]*", src_stripped):
                continue
            tr_trim = re.sub(r'^[\s"\'!?.,…\-]+|[\s"\'!?.,…\-]+$', "", tr_t).strip()
            if 3 <= len(tr_trim) <= 28 and re.fullmatch(r"[A-Za-z][A-Za-z0-9\s\-']+", tr_trim):
                m = counts.setdefault(src_stripped, {})
                m[tr_trim] = m.get(tr_trim, 0) + 3
                first_seen.setdefault((src_stripped, tr_trim), idx_b)
                continue
            if "ๆ" in tr_t:
                continue
            tr_clean = re.sub(r'[\s"\'!?.,…\-]+', "", tr_t)
            if 4 <= len(tr_clean) <= 22 and re.fullmatch(r"[\u0E00-\u0E5B]+", tr_clean):
                m = counts.setdefault(src_stripped, {})
                m[tr_clean] = m.get(tr_clean, 0) + 2
                first_seen.setdefault((src_stripped, tr_clean), idx_b)
            continue
        bk_list = _JP_BRACKET_KATA_RE.findall(src_t)
        if len(bk_list) == 1:
            kt = bk_list[0]
            eq_list = [q.strip() for q in _ENG_QUOTED_NAME_RE.findall(tr_t) if 3 <= len(q.strip()) <= 26]
            if len(eq_list) == 1:
                m = counts.setdefault(kt, {})
                m[eq_list[0]] = m.get(eq_list[0], 0) + 3
                first_seen.setdefault((kt, eq_list[0]), idx_b)
                continue
            tq_list = [
                q.strip() for q in _THAI_QUOTED_NAME_RE.findall(tr_t)
                if " " not in q.strip() and 4 <= len(q.strip()) <= 22
            ]
            if len(tq_list) == 1:
                m = counts.setdefault(kt, {})
                m[tq_list[0]] = m.get(tq_list[0], 0) + 2
                first_seen.setdefault((kt, tq_list[0]), idx_b)
    # v17.39: Pass 2 — if an already-discovered Katakana anchor (>=4 chars) appears in unbracketed
    # dialogue alongside a clean Capitalized English proper name/codename, prefer that clean English form!
    _en_codename_re = re.compile(r"\b[A-Z][a-z]{2,}(?:[ \t-][A-Z][a-z]{2,}){0,2}\b")
    _en_non_codename = frozenset({"The", "This", "That", "Yes", "No", "Wait", "Stop", "What", "Who", "Why", "How", "Hey", "Hello", "Sorry", "Thanks", "Please", "Chapter", "Page", "Part", "Episode"})
    for idx_b, b in enumerate(flat_bubbles):
        src_t = (b.get("source_text") or "").strip()
        tr_t = (b.get("_raw_translated_text") or b.get("translated_text") or "").strip()
        if not src_t or not tr_t:
            continue
        en_cands = [e.strip() for e in _en_codename_re.findall(tr_t) if e.strip() not in _en_non_codename]
        if len(en_cands) != 1:
            continue
        en_val = en_cands[0]
        matched_kts = [kt for kt in counts if len(kt) >= 4 and kt in src_t]
        if len(matched_kts) == 1:
            kt_hit = matched_kts[0]
            m = counts[kt_hit]
            m[en_val] = m.get(en_val, 0) + 3
            first_seen.setdefault((kt_hit, en_val), idx_b)

    canonical: dict[str, str] = {}
    for kt, name_counts in counts.items():
        best_val = max(
            name_counts.keys(),
            key=lambda nm: (
                bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9\s\-']+", nm)),
                name_counts[nm],
                -first_seen.get((kt, nm), 9999),
            ),
        )
        canonical[kt] = best_val
    return canonical


def _build_combined_thai_glossary(
    completed_results: list[tuple[list[dict], str]],
    degraded_flags: list[bool] | None = None,
) -> dict[str, str]:
    """
    Builds cross-chapter Thai glossary from trusted pages:
    - Furigana-confirmed Kanji names (`Kanji(kana)` + honorific/brackets/inline phonetic match) always win.
    - Pure-Kana names and multi-character (2+ Kanji) honorific names are kept as usual.
    - Single-Kanji stems WITHOUT printed ruby furigana are NOT hard-locked across chapters so an
      early un-furigana'd dictionary guess can NEVER override a later page's printed ruby furigana!
    - Katakana proper nouns / codenames carry forward cleanly (preferring English for English-origin codenames).
    """
    trusted = [
        item for idx, item in enumerate(completed_results)
        if not (degraded_flags and idx < len(degraded_flags) and degraded_flags[idx])
    ]
    flat_b = [b for bubs, _ in trusted for b in bubs]
    if not flat_b:
        return {}
    merged: dict[str, str] = _extract_furigana_confirmed_names_for_thai(flat_b)
    single_kanji_hon_counts: dict[str, int] = {}
    for _b_sk in flat_b:
        for _sk_stem, _ in _JP_HONORIFIC_NAME_RE.findall((_b_sk.get("source_text") or "").strip()):
            if len(_sk_stem) == 1 and "\u4E00" <= _sk_stem <= "\u9FFF":
                single_kanji_hon_counts[_sk_stem] = single_kanji_hon_counts.get(_sk_stem, 0) + 1
    for jp_s, th_n in _build_dialogue_name_glossary_for_thai(flat_b).items():
        if jp_s in _JP_NON_PERSON_STEMS or th_n in ("สัตว์ประหลาด", "มนุษย์", "สาวน้อยเวทมนตร์"):
            continue
        is_single_kanji = (len(jp_s) == 1 and "\u4E00" <= jp_s <= "\u9FFF")
        if (not is_single_kanji) or single_kanji_hon_counts.get(jp_s, 0) >= 2:
            merged.setdefault(jp_s, th_n)
    for k, v in _build_katakana_proper_noun_glossary_for_thai(flat_b).items():
        merged.setdefault(k, v)
    return merged


def _detect_furigana_contradictions_for_thai(
    flat_bubbles: list[dict],
    pol_gloss: dict[str, str],
) -> list[tuple[str, str, str]]:
    """
    Detects when an earlier un-furigana'd Kanji guess in `pol_gloss` contradicts an explicit
    inline `<Kanji>(<kana>)` reading printed in `flat_bubbles`.
    Removes each contradicted entry from `pol_gloss` in-place and returns
    `[(kanji_stem, printed_kana, wrong_thai_guess), ...]` so Stage 2 Polish overrides it cleanly!
    """
    if not flat_bubbles or not pol_gloss:
        return []
    furi_counts: dict[str, dict[str, int]] = {}
    for b in flat_bubbles:
        src_t = (b.get("source_text") or "").strip()
        if not src_t:
            continue
        for ks, fr, _ in _JP_KANJI_INLINE_FURI_RE.findall(src_t):
            if ks in pol_gloss and ks not in _JP_GENERIC_HONORIFIC_STEMS and ks not in _JP_NON_PERSON_STEMS:
                furi_counts.setdefault(ks, {})[fr] = furi_counts.setdefault(ks, {}).get(fr, 0) + 1
    overrides: list[tuple[str, str, str]] = []
    for ks, cmap in furi_counts.items():
        top_furi = max(cmap, key=cmap.get)
        cur_th = pol_gloss.get(ks, "")
        if not cur_th or not THAI_CHAR_REGEX.search(cur_th):
            continue
        k_skels = _kana_to_phon_skels(top_furi)
        cur_th_core = re.sub(r"^(?:พี่สาว|พี่ชาย|พี่|คุณ|ท่าน)\s*", "", cur_th).strip()
        cur_th_core = re.sub(r"(?:คุง|จัง|ซัง|ซามะ|เน่|เนะ)$", "", cur_th_core).strip() or cur_th
        t_skel = _thai_span_to_phon_skel(re.sub(r"\s+", "", cur_th_core))
        if k_skels and t_skel and (t_skel not in k_skels):
            overrides.append((ks, top_furi, cur_th))
            pol_gloss.pop(ks, None)
    return overrides

_KATA_LOAN_TO_TH_MAP = {
    "ア": "", "イ": "", "ウ": "ว", "エ": "", "オ": "", "ァ": "", "ィ": "", "ゥ": "ว", "ェ": "", "ォ": "",
    "カ": "ก", "キ": "ก", "ク": "ก", "ケ": "ก", "コ": "ก", "ガ": "ก", "ギ": "ก", "グ": "ก", "ゲ": "ก", "ゴ": "ก",
    "サ": "ซ", "シ": "ซ", "ス": "ซ", "セ": "ซ", "ソ": "ซ", "ザ": "ซ", "ジ": "จ", "ズ": "ซ", "ゼ": "ซ", "ゾ": "ซ",
    "タ": "ท", "チ": "จ", "ツ": "ซ", "テ": "ท", "ト": "ท", "ダ": "ด", "ヂ": "จ", "ヅ": "ซ", "デ": "ด", "ド": "ด",
    "ナ": "น", "ニ": "น", "ヌ": "น", "ネ": "น", "ノ": "น", "ン": "น",
    "ハ": "ฮ", "ヒ": "ฮ", "フ": "ฟ", "ヘ": "ฮ", "ホ": "ฮ", "バ": "บ", "ビ": "บ", "ブ": "บ", "ベ": "บ", "ボ": "บ",
    "パ": "พ", "ピ": "พ", "プ": "พ", "ペ": "พ", "ポ": "พ", "マ": "ม", "ミ": "ม", "ム": "ม", "メ": "ม", "モ": "ม",
    "ヤ": "ย", "ユ": "ว", "ヨ": "ย", "ャ": "ย", "ュ": "ว", "ョ": "ย",
    "ラ": "ล", "リ": "ล", "ル": "ล", "レ": "ล", "ロ": "ล", "ワ": "ว", "ヲ": "ว", "ヴ": "ว",
}
_TH_LOAN_NORM_TBL = str.maketrans({
    "ป": "พ", "ผ": "พ", "ภ": "พ", "ฝ": "ฟ", "ส": "ซ", "ศ": "ซ", "ษ": "ซ", "ร": "ล", "ฬ": "ล",
    "ค": "ก", "ข": "ก", "ฆ": "ก", "ต": "ท", "ถ": "ท", "ธ": "ท", "ฏ": "ท", "ฐ": "ท", "ฑ": "ท", "ฒ": "ท",
    "ฎ": "ด", "ช": "จ", "ฉ": "จ", "ฌ": "จ", "ณ": "น", "ญ": "ย", "ห": "ฮ",
})


def _kata_loan_skels(kata: str) -> set[str]:
    base: list[str] = []
    for ch in kata:
        if ch in "ッー・":
            continue
        m = _KATA_LOAN_TO_TH_MAP.get(ch, "")
        if m and (not base or base[-1] != m):
            base.append(m)
    b_str = "".join(base)
    if not b_str:
        return set()
    out = {b_str, b_str.replace("บ", "ว")}
    for s in list(out):
        if len(s) >= 4 and "ย" in s[1:]:
            out.add(s[0] + s[1:].replace("ย", ""))
    return {s for s in out if len(s) >= 4}


def _th_loan_skel(th_s: str) -> str:
    s2 = re.sub(r"[\u0E01-\u0E2E]\u0E4C", "", th_s)
    s2 = re.sub(r"[\u0E30-\u0E3A\u0E40-\u0E4E]", "", s2)
    s2 = s2.replace("อ", "")
    norm = s2.translate(_TH_LOAN_NORM_TBL)
    out: list[str] = []
    for ch in norm:
        if not out or out[-1] != ch:
            out.append(ch)
    return "".join(out)


def _replace_thai_katakana_with_en_codename(text: str, kt: str, canon_en: str, min_sim: float = 0.82, strict_boundary: bool = False) -> tuple[str, str]:
    """Deterministically replaces Thai phonetic variants of a locked English Katakana codename (0 hardcoded names)."""
    if not text or not kt or not canon_en or canon_en in text or len(kt) < 3:
        return text, ""
    skels = _kata_loan_skels(kt)
    if not skels and len(kt) >= 3:
        _b3_k = []
        for _ch_k in kt:
            if _ch_k in "ッー・":
                continue
            _mk = _KATA_LOAN_TO_TH_MAP.get(_ch_k, "")
            if _mk and (not _b3_k or _b3_k[-1] != _mk):
                _b3_k.append(_mk)
        if len(_b3_k) >= 3:
            _s3_k = "".join(_b3_k)
            skels = {_s3_k, _s3_k.replace("บ", "ว")}
    if not skels:
        return text, ""
    _min_skel_c = min(len(sk) for sk in skels)
    first_cons = {sk[0] for sk in skels}
    min_th_len = max(8, len(kt) + 2) if len(kt) >= 5 else max(4, len(kt))
    max_th_len = len(kt) + 12
    best = None
    best_key = (0.0, 0, -9999)
    for m_run in re.finditer(r"[\u0E00-\u0E5B]+(?:(?:\s+|\.{2,3}\s*)[\u0E00-\u0E5B]+)?", text):
        run_s = m_run.group(0)
        r_start = m_run.start()
        if len(run_s) < min_th_len:
            continue
        for wlen in range(min_th_len, min(len(run_s), max_th_len) + 1):
            for pos in range(0, len(run_s) - wlen + 1):
                cand = run_s[pos : pos + wlen]
                c0 = cand[0]
                if not (("\u0E01" <= c0 <= "\u0E2E") or c0 in _THAI_LEAD_VOWEL_SET):
                    continue
                if cand[-1].isspace() or cand[-1] == ".":
                    continue
                if strict_boundary and pos > 0 and not run_s[pos - 1].isspace():
                    continue
                if (" " in cand or "." in cand) and pos > 0 and not run_s[pos - 1].isspace():
                    continue
                if pos > 0 and run_s[pos - 1] in _THAI_LEAD_VOWEL_SET:
                    continue
                end_idx = pos + wlen
                if end_idx < len(run_s):
                    nxt = run_s[end_idx:]
                    if ("\u0E30" <= nxt[0] <= "\u0E3A" or "\u0E47" <= nxt[0] <= "\u0E4E"):
                        continue
                    if re.match(r"^(?:อ[\u0E01-\u0E2E]\u0E4C|[\u0E01-\u0E2E]\u0E4C)", nxt):
                        continue
                c_sk = _th_loan_skel(re.sub(r"[\s\.]+", "", cand))
                if len(c_sk) < min(4, _min_skel_c) or c_sk[0] not in first_cons:
                    continue
                c_sk_vars = {c_sk}
                if "ย" in c_sk[1:]:
                    c_sk_vars.add(c_sk[0] + c_sk[1:].replace("ย", ""))
                sim = max(difflib.SequenceMatcher(None, cv, esk).ratio() for cv in c_sk_vars for esk in skels)
                if sim >= min_sim:
                    # Prefer highest phonetic match, then single-token over spaced, then SHORTEST exact span (never eats trailing mascot tics!)
                    key = (round(sim, 4), 0 if (" " in cand or "." in cand) else 1, -len(cand))
                    if key > best_key:
                        best_key = key
                        best = (r_start + pos, r_start + end_idx, cand)
    if best:
        s_i, e_i, old_seg = best
        pre_sp = " " if (s_i > 0 and "\u0E01" <= text[s_i - 1] <= "\u0E5B") else ""
        post_sp = " " if (e_i < len(text) and "\u0E01" <= text[e_i] <= "\u0E5B") else ""
        return text[:s_i] + pre_sp + canon_en + post_sp + text[e_i:], old_seg
    return text, ""


def _match_short_katakana_alias_for_en_codename(src_t: str, kt: str, canon_en: str) -> tuple[str, str]:
    """When `src_t` contains ONLY a shortened Katakana word/suffix of a multi-word English codename (e.g. `ブレイド` for `スターブレイド=Star Blade`), returns `(short_kt, short_en)`."""
    en_words = [w for w in re.split(r'\s+', (canon_en or '').strip()) if len(w) >= 3]
    if len(en_words) < 2 or not src_t or not kt:
        return "", ""
    src_no_dots = re.sub(r'[\s…\.\-—―・]+', '', src_t)
    if kt in src_t or kt in src_no_dots:
        return "", ""
    # Check trailing Katakana word in `kt` (length 3..len-2) that appears in `src_t`
    for cut in range(2, len(kt) - 2):
        suf_kt = kt[cut:]
        if len(suf_kt) < 3 or (suf_kt not in src_t and suf_kt not in src_no_dots):
            continue
        last_en = en_words[-1]
        suf_skels = _kata_loan_skels(suf_kt)
        # Allow 3-consonant shortened words (e.g. `ブレイド` -> `บลด`, `シルバー` -> `ซลว`)
        if not suf_skels:
            b3 = []
            for ch in suf_kt:
                if ch in "ッー・":
                    continue
                mm = _KATA_LOAN_TO_TH_MAP.get(ch, "")
                if mm and (not b3 or b3[-1] != mm):
                    b3.append(mm)
            if len(b3) >= 3:
                s3 = "".join(b3)
                suf_skels = {s3, s3.replace("บ", "ว")}
        if not suf_skels:
            continue
        en_s = re.sub(r'[^a-z]', '', last_en.lower())
        en_map = {'p':'พ','b':'บ','f':'ฟ','v':'ว','w':'ว','s':'ซ','z':'ซ','c':'ซ','l':'ล','r':'ล','m':'ม','n':'น','k':'ก','g':'ก','t':'ท','d':'ด','j':'จ','h':'ฮ','y':'ย'}
        en_cons = []
        for ch_e in en_s:
            if ch_e in 'aeiou':
                continue
            me = en_map.get(ch_e, '')
            if me and (not en_cons or en_cons[-1] != me):
                en_cons.append(me)
        en_sk = ''.join(en_cons)
        en_sk_vars = {en_sk, en_sk[:-1]} if (len(en_sk) >= 4 and en_sk.endswith('ล')) else {en_sk}
        if en_sk and max(difflib.SequenceMatcher(None, sk, es).ratio() for sk in suf_skels for es in en_sk_vars if es) >= 0.75:
            return suf_kt, last_en
    return "", ""


def _unify_thai_character_names_across_batch(
    batch_results: list[tuple[list[dict], str]],
    target_lang_name: str,
    req_id: str = "",
    external_glossary: dict[str, str] | None = None,
) -> list[tuple[list[dict], str]]:
    """
    Deterministic cross-page character-name consistency pass for Thai translations (0 API cost):
    1) Unifies any Romaji character name + Thai honorific and minor Thai spelling variants across
       pages using the batch's canonical Thai name map.
    2) Unifies bare Romaji character names matching `speaker_or_note` into the canonical Thai
       spelling whenever the Romaji token is absent from `source_text`.
    """
    if target_lang_name.lower() != "thai":
        return batch_results

    flat_bubbles = [b for bubbles, _ in batch_results for b in bubbles]
    if not flat_bubbles:
        return batch_results

    # Keep ONLY Thai-script values inside `canonical_jp_to_th` / `kata_jp_to_th` so English-origin
    # Katakana codenames never trigger Romaji->Thai bare-token self-duplication!
    canonical_jp_to_th = {
        k: v for k, v in (external_glossary or {}).items()
        if THAI_CHAR_REGEX.search(v or "") and not re.search(r"[A-Za-z]", v or "")
    }
    furi_confirmed_stems: set[str] = set()
    for jp_s, th_n in _extract_furigana_confirmed_names_for_thai(flat_bubbles).items():
        if THAI_CHAR_REGEX.search(th_n):
            canonical_jp_to_th[jp_s] = th_n
            furi_confirmed_stems.add(jp_s)
    for jp_s, th_n in _build_dialogue_name_glossary_for_thai(flat_bubbles).items():
        if THAI_CHAR_REGEX.search(th_n):
            canonical_jp_to_th.setdefault(jp_s, th_n)
    kata_jp_to_th = {
        k: v for k, v in (external_glossary or {}).items()
        if _JP_KATA_PROPER_RE.fullmatch(k) and len(v) >= 4 and THAI_CHAR_REGEX.search(v)
    }
    kata_jp_to_en = {
        k: v for k, v in (external_glossary or {}).items()
        if _JP_KATA_PROPER_RE.fullmatch(k) and len(k) >= 4 and re.fullmatch(r"[A-Za-z][A-Za-z0-9\s\-']+", v or "")
    }
    for kt, th_k in _build_katakana_proper_noun_glossary_for_thai(flat_bubbles).items():
        if len(kt) >= 4 and re.fullmatch(r"[A-Za-z][A-Za-z0-9\s\-']+", th_k or ""):
            kata_jp_to_en.setdefault(kt, th_k)
            kata_jp_to_th.pop(kt, None)
        elif THAI_CHAR_REGEX.search(th_k) and not re.search(r"[A-Za-z]", th_k):
            if kt not in kata_jp_to_en:
                kata_jp_to_th.setdefault(kt, th_k)
                canonical_jp_to_th.setdefault(kt, th_k)
    if not canonical_jp_to_th and not kata_jp_to_th and not kata_jp_to_en:
        return batch_results

    english_codename_tokens: set[str] = set()
    for _v in list((external_glossary or {}).values()) + list(_build_katakana_proper_noun_glossary_for_thai(flat_bubbles).values()):
        if _v and re.fullmatch(r"[A-Za-z][A-Za-z0-9\s\-']+", _v):
            for _tok in re.findall(r"[A-Za-z]{2,}", _v):
                english_codename_tokens.add(_tok.lower())
    speaker_romaji = {
        r for r in _extract_speaker_romaji_names(flat_bubbles)
        if r.lower() not in english_codename_tokens
    }
    romaji_to_th: dict[str, str] = {}
    hon_dict = dict(_JP_HONORIFIC_MAP)

    # First pass: learn explicit Romaji -> Thai links ONLY from `<Romaji> <ThaiHonorific>` pairs
    for b in flat_bubbles:
        src_t = (b.get("source_text") or "").strip()
        tr_t = (b.get("translated_text") or "").strip()
        if not src_t or not tr_t:
            continue
        for jp_stem, jp_hon in _JP_HONORIFIC_NAME_RE.findall(src_t):
            canon_th = canonical_jp_to_th.get(jp_stem)
            th_hon = hon_dict.get(jp_hon, "")
            if not canon_th or not th_hon:
                continue
            rom_found = _extract_romaji_name_before_honorific(tr_t, th_hon, src_t)
            if rom_found and rom_found.lower() not in english_codename_tokens:
                romaji_to_th[rom_found] = canon_th

    # Second pass: apply deterministic replacements cleanly
    fixed_samples: list[str] = []
    fixed_count = 0
    for b in flat_bubbles:
        src_t = (b.get("source_text") or "").strip()
        tr_t = (b.get("translated_text") or "").strip()
        if not src_t or not tr_t:
            continue
        new_tr = tr_t

        # 2a. Fix honorific occurrences (Romaji + honorific OR inconsistent Thai variant)
        for jp_stem, jp_hon in _JP_HONORIFIC_NAME_RE.findall(src_t):
            canon_th = canonical_jp_to_th.get(jp_stem)
            th_hon = hon_dict.get(jp_hon, "")
            if not canon_th or not th_hon:
                continue
            rom_found = _extract_romaji_name_before_honorific(new_tr, th_hon, src_t)
            if rom_found:
                pat_rom = re.compile(
                    rf"(?<![A-Za-z]){re.escape(rom_found)}\s*{re.escape(th_hon)}(?={_BOUNDARY_AFTER_CLASS}|$)"
                )
                repl_str = f"{canon_th}{th_hon}"
                if pat_rom.search(new_tr):
                    new_tr = pat_rom.sub(repl_str, new_tr, count=1)
                    if len(fixed_samples) < 4:
                        fixed_samples.append(f"{rom_found} {th_hon}->{repl_str}")
                    continue
            th_found = _extract_thai_name_before_honorific(new_tr, th_hon)
            if th_found and th_found != canon_th and len(th_found) >= 2:
                shared_chars = len(set(th_found) & set(canon_th))
                if (jp_stem in furi_confirmed_stems) or (shared_chars >= max(2, int(min(len(th_found), len(canon_th)) * 0.55))):
                    pat_th = re.compile(
                        rf"(^|{_BOUNDARY_BEFORE_CLASS}){re.escape(th_found)}\s*{re.escape(th_hon)}(?![\u0E30-\u0E3A\u0E47-\u0E4E]|หวัด)"
                    )
                    updated_th = pat_th.sub(lambda m: f"{m.group(1)}{canon_th}{th_hon}", new_tr, count=1)
                    if updated_th != new_tr:
                        new_tr = updated_th
                        if len(fixed_samples) < 4:
                            fixed_samples.append(f"{th_found}{th_hon}->{canon_th}{th_hon}")

        # 2a-kin. Normalize duplicated Thai kinship suffixes (`พี่<name>เน่`/`พี่<name>นี่`) & vowel drift
        _allow_kin_pron = not bool(_JP_FIRST_PERSON_POSS_RE.search(src_t))
        for jp_stem, _kf, _ks in _JP_KINSHIP_NAME_RE.findall(src_t):
            if jp_stem in _JP_GENERIC_HONORIFIC_STEMS or jp_stem in _JP_NON_PERSON_STEMS or jp_stem in _JP_KINSHIP_NON_NAME_KANJI:
                continue
            canon_th = canonical_jp_to_th.get(jp_stem)
            if not canon_th:
                continue
            upd_kin = _normalize_thai_kinship_phrase(new_tr, canon_th, allow_pron_corrupt=_allow_kin_pron)
            if upd_kin != new_tr:
                if len(fixed_samples) < 4:
                    fixed_samples.append(f"kin:{jp_stem}->พี่{canon_th}")
                new_tr = upd_kin

        # 2b. Fix bare Romaji character names (without honorific) when mapped and absent from `src_t`
        for rom_name, canon_th in romaji_to_th.items():
            if rom_name.lower() in src_t.lower():
                continue
            pat_bare = re.compile(rf"(?<![A-Za-z]){re.escape(rom_name)}(?![A-Za-z])")
            if pat_bare.search(new_tr):
                new_tr = re.sub(
                    rf"(?<![A-Za-z]){re.escape(rom_name)}\s+({_THAI_HONORIFIC_ALT})(?={_BOUNDARY_AFTER_CLASS}|$)",
                    lambda m: f"{canon_th}{m.group(1)}",
                    new_tr,
                )
                new_tr = pat_bare.sub(canon_th, new_tr)
                if len(fixed_samples) < 4:
                    fixed_samples.append(f"{rom_name}->{canon_th}")

        # 2c. Fix recurring Katakana proper-noun transliteration drift across batches/chapters
        for kt, canon_th in kata_jp_to_th.items():
            if kt in src_t and canon_th not in new_tr:
                upd_k, old_seg = _replace_thai_phonetic_variant_in_text(new_tr, canon_th)
                if old_seg and upd_k != new_tr:
                    new_tr = upd_k
                    if len(fixed_samples) < 4:
                        fixed_samples.append(f"{old_seg}->{canon_th}")
        # 2c-en. Unify Thai phonetic drift of locked English Katakana codenames (`<ThaiTranslit>` -> `<EnglishCodename>`)
        src_no_dots = re.sub(r"[\s…\.\-—―・]+", "", src_t)
        for kt, canon_en in kata_jp_to_en.items():
            if (kt in src_t or kt in src_no_dots) and canon_en not in new_tr:
                upd_ke, old_ke = _replace_thai_katakana_with_en_codename(new_tr, kt, canon_en)
                if old_ke and upd_ke != new_tr:
                    new_tr = upd_ke
                    if len(fixed_samples) < 4:
                        fixed_samples.append(f"{old_ke}->{canon_en}")
            else:
                # v17.41: Preserve shortened Katakana alias (e.g. `ブレイド` -> `Blade`, NEVER force full `Star Blade`!)
                _skt, _sen = _match_short_katakana_alias_for_en_codename(src_t, kt, canon_en)
                if _skt and _sen:
                    if canon_en in new_tr:
                        new_tr = new_tr.replace(canon_en, _sen, 1)
                        if len(fixed_samples) < 4:
                            fixed_samples.append(f"{canon_en}->{_sen}")
                    elif _sen not in new_tr:
                        upd_sa, old_sa = _replace_thai_katakana_with_en_codename(new_tr, _skt, _sen, min_sim=0.80)
                        if old_sa and upd_sa != new_tr:
                            new_tr = upd_sa
                            if len(fixed_samples) < 4:
                                fixed_samples.append(f"{old_sa}->{_sen}")

        if new_tr != tr_t:
            b["translated_text"] = new_tr
            fixed_count += 1

    # 2d. Also unify Katakana proper-noun drift inside per-page summaries when that term appears on the page
    if kata_jp_to_th or kata_jp_to_en:
        synced_pages: list[tuple[list[dict], str]] = []
        for p_bubs, p_sum in batch_results:
            new_sum = p_sum
            if new_sum:
                for kt, canon_th in kata_jp_to_th.items():
                    if canon_th not in new_sum and any(kt in (pb.get('source_text') or '') for pb in p_bubs):
                        upd_s, old_s = _replace_thai_phonetic_variant_in_text(new_sum, canon_th)
                        if old_s and upd_s != new_sum:
                            new_sum = upd_s
                            fixed_count += 1
                            if len(fixed_samples) < 4:
                                fixed_samples.append(f"sum:{old_s}->{canon_th}")
                for kt, canon_en in kata_jp_to_en.items():
                    if canon_en not in new_sum:
                        _has_exact_kt = any(kt in re.sub(r'[\s…\.\-—―・]+', '', (pb.get('source_text') or '')) for pb in p_bubs)
                        _has_stutter_kt = (not _has_exact_kt) and len(kt) >= 5 and any(kt[0] in (pb.get('source_text') or '') for pb in p_bubs)
                        if not (_has_exact_kt or _has_stutter_kt):
                            continue
                        upd_se, old_se = _replace_thai_katakana_with_en_codename(
                            new_sum,
                            kt,
                            canon_en,
                            min_sim=(0.82 if _has_exact_kt else 0.90),
                            strict_boundary=(not _has_exact_kt),
                        )
                        if old_se and upd_se != new_sum:
                            new_sum = upd_se
                            fixed_count += 1
                            if len(fixed_samples) < 4:
                                fixed_samples.append(f"sum:{old_se}->{canon_en}")
            synced_pages.append((p_bubs, new_sum))
        batch_results = synced_pages

    if fixed_count:
        api_log(
            f"MangaNameSync [req={req_id}] -> unified character name(s) in {fixed_count} bubble(s) "
            f"[{', '.join(fixed_samples)}]"
        )
    return batch_results


def _split_polish_pages_into_chunks(
    compact_pages: list[dict],
    max_bubbles_per_chunk: int = 22,
) -> list[list[dict]]:
    """
    Groups sequential manga pages into balanced chunks of <= `max_bubbles_per_chunk` bubbles
    so no trailing tiny chunk stalls a wave and every chunk stays <= ~750-850 Thai output tokens
    (~8-12s on Cloudflare Gemma 4, comfortably under `llm.py`'s 28s HTTP timeout).
    """
    total_b = sum(len(p.get("b") or []) for p in compact_pages)
    if total_b <= max_bubbles_per_chunk:
        return [compact_pages] if compact_pages else []

    # Target balanced chunk size so e.g. 47 bubbles splits ~[14, 15, 18] instead of [21, 22, 4]
    num_target = max(2, (total_b + max_bubbles_per_chunk - 1) // max_bubbles_per_chunk)
    soft_cap = max(12, min(max_bubbles_per_chunk, (total_b + num_target - 1) // num_target + 2))

    chunks: list[list[dict]] = []
    cur_chunk: list[dict] = []
    cur_cnt = 0

    for page_obj in compact_pages:
        p_bubbles = page_obj.get("b") or []
        p_cnt = len(p_bubbles)

        # Rare edge case: a single dense page with > max_bubbles_per_chunk bubbles
        if p_cnt > max_bubbles_per_chunk:
            if cur_chunk:
                chunks.append(cur_chunk)
                cur_chunk = []
                cur_cnt = 0
            for start_i in range(0, p_cnt, max_bubbles_per_chunk):
                sub_p = {
                    "p": page_obj["p"],
                    "sum": page_obj.get("sum", "") if start_i == 0 else "",
                    "b": p_bubbles[start_i : start_i + max_bubbles_per_chunk],
                }
                chunks.append([sub_p])
            continue

        cap_now = max_bubbles_per_chunk if len(chunks) >= (num_target - 1) else soft_cap
        if cur_chunk and (cur_cnt + p_cnt) > cap_now:
            chunks.append(cur_chunk)
            cur_chunk = [page_obj]
            cur_cnt = p_cnt
        else:
            cur_chunk.append(page_obj)
            cur_cnt += p_cnt

    if cur_chunk:
        chunks.append(cur_chunk)
    return chunks


def _scope_polish_map(result: dict[int, str], allowed: set[int], first_key: int) -> dict[int, str]:
    """
    Keeps only keys that belong to this chunk. A later chunk answering with any foreign key has
    most likely renumbered from the start, so its whole map is rejected.
    """
    if not allowed:
        return {}
    if min(allowed) > first_key and any(k not in allowed for k in result):
        return {}
    return {k: v for k, v in result.items() if k in allowed}


async def _polish_single_chunk_gemma_async(
    chunk_idx: int,
    total_chunks: int,
    chunk_pages: list[dict],
    story_overview: str,
    target_lang_name: str,
    series_context_hint: str,
    req_id: str,
    ai_sem: asyncio.Semaphore,
    cf_sem: asyncio.Semaphore,
) -> tuple[dict[int, str], dict[int, str], str, float]:
    """
    Polishes one <=22-bubble chunk using:
      1) Google AI Studio `gemma-4-26b-a4b-it` (fast 4B-active MoE; saves Gemini/CF quota,
         15s timeout, fails in ~0.27s on HTTP 503).
      2) Text-only Gemini Flash-Lite (`gemini-3.5-flash-lite` / `gemini-3.1-flash-lite`, LOW thinking) —
         preserves high Japanese Kanji/grammar nuance when AI Studio Gemma hits 503.
      3) Cloudflare Workers AI `@cf/google/gemma-4-26b-a4b-it` (independent provider failover).
      4) Google AI Studio dense `gemma-4-31b-it` (last-resort 35s fallback).
    """
    chunk_bubble_cnt = sum(len(p.get("b") or []) for p in chunk_pages)
    if chunk_bubble_cnt == 0:
        return {}, {}, "", 0.0

    chunk_tag = f"{req_id}-c{chunk_idx}/{total_chunks}" if total_chunks > 1 else req_id
    own_bubbles = {b["i"] for p in chunk_pages for b in (p.get("b") or [])}
    own_pages = {p.get("p", 1) for p in chunk_pages if p.get("sum")}

    def _parse_own(raw: str) -> tuple[dict[int, str], dict[int, str]]:
        s_map, b_map = _parse_polish_json_response(raw)
        return _scope_polish_map(s_map, own_pages, 1), _scope_polish_map(b_map, own_bubbles, 0)

    ctx_parts = []
    if series_context_hint:
        ctx_parts.append(f"Series context: {series_context_hint[:450]}")
    if story_overview:
        ctx_parts.append(f"Verified names, codenames & continuity: {story_overview[:950]}")
    ctx_block = ("\n".join(ctx_parts) + "\n\n") if ctx_parts else ""

    if target_lang_name.lower() == "thai":
        lang_guidance = (
            "- แปลและเกลาทุกช่องให้เป็นภาษาไทยธรรมชาติ ลื่นไหล สะกดถูกต้อง 100% (ไม่มีคำสะกดผิด ไม่มีสระ/วรรณยุกต์สลับตำแหน่ง และห้ามตัดพยางค์สำคัญของคำไทยขาด)\n"
            "- ยึดเสียงอ่านฟูริคานะเฉพาะกับ **ชื่อตัวละคร/ชื่อเฉพาะ** เท่านั้น (`<ชื่อคันจิ>(<ฟูริคานะ>)` -> `<ชื่อภาษาไทยตามเสียงฟูริคานะ>`) ห้ามแปลความหมายคันจิของชื่อตัวละครเป็นคำสามัญ แต่สำหรับ **คำนามสามัญหรือคำศัพท์ทั่วไป** ที่มีฟูริคานะกำกับ ให้แปลความหมายเป็นภาษาไทยตามปกติ ห้ามทับศัพท์เสียงอ่านภาษาญี่ปุ่นเด็ดขาด\n"
            "- เฉพาะกรณีที่เสียงคานะใน `src` เป็นการพูดติดอ่าง 1-3 พยางค์แรกที่ตรงกับเสียงขึ้นต้น `(ฟูริคานะ)` ของชื่อตัวละครหรือโค้ดเนมที่มีอยู่จริงในรายชื่อตัวละครของตอนนี้เท่านั้น ให้แปลเป็นเสียงเรียกชื่อย่อของตัวละคร/โค้ดเนมนั้นตามบริบท (หากเสียงคานะใน `src` ไม่ตรงกับเสียงขึ้นต้นของชื่อใดในรายชื่อ ห้ามเปลี่ยนเสียงอุทาน/ตกใจนั้นเป็นชื่อตัวละครเด็ดขาด ให้แปลตามความหมายปกติ)\n"
            "- คำเรียกญาติ/พี่ภาษาญี่ปุ่น (`<ชื่อ>姉` / `<ชื่อ>兄`) ในภาษาไทยต้องวางคำว่า `พี่` ไว้หน้าชื่อเสมอ (`พี่<ชื่อ>` — ห้ามเขียน `<ชื่อ>พี่` และห้ามเขียนซ้ำซ้อนทั้ง `พี่` และ `เน่/เนะ/นี` ในคำเดียวกัน)\n"
            "- ใช้เฉพาะอักษรไทยและเครื่องหมาย ASCII มาตรฐาน (`...`, `~`, `-`, `!`, `?`, `\"`, `'`, `(`, `)`) — แปลงวงเล็บญี่ปุ่น `「」『』` เป็น `\"...\"` เสมอ ห้ามใส่อีโมจิ สัญลักษณ์หัวใจ/โน้ตเพลง หรือภาษาเกาหลี/จีน/อาหรับ\n"
            "- หากในต้นฉบับ `src` มีคำภาษาอังกฤษ/ชื่อองค์กรหรือชื่อตัวละครแบบ Romaji อยู่แล้ว (เช่น `OK`, `HP`, `Character Profile`, `170cm`) ให้คงคำภาษาอังกฤษเหล่านั้นไว้ตามเดิมพร้อมเว้นวรรคให้สวยงาม ห้ามแปลหรือทับศัพท์คำอังกฤษที่มีอยู่ในต้นฉบับเป็นไทย\n"
            "- แยกแยะคำคาตาคานะตามบริบทของทั้งเรื่อง/ทั้งแผ่นอย่างแม่นยำ:\n"
            "  1) ชื่อคน/ชื่อตัวละคร/ชื่อสัตว์เลี้ยงภาษาญี่ปุ่นแท้ (ทั้งคันจิ ฮิรางานะ และชื่อญี่ปุ่นที่เขียนด้วยคาตาคานะที่ไม่ใช่คำภาษาอังกฤษ) ต้องทับศัพท์เป็นอักษรไทยล้วนให้สม่ำเสมอทุกช่องและทุกหน้า ห้ามเขียนชื่อญี่ปุ่นเป็นอักษรโรมัน (Romaji) ในคำแปลภาษาไทยเด็ดขาด (แม้ฟิลด์ `spk` จะระบุเป็นภาษาอังกฤษ เช่น ห้ามเขียน `<Romaji> จัง` ให้เขียนเป็น `<ชื่อภาษาไทย>จัง` แทน) โดยเสียงขึ้นต้น `た・て・と` (ta/te/to) ใช้ **ท** (`ทะ/ทา`, `เท`, `โทะ/โท` — ห้ามใช้ ต ยกเว้นชื่อสถานที่อย่าง โตเกียว) และ `つ` (tsu) ใช้ `สึ/ซึ`, เสียงท้าย `-ei` ในชื่อญี่ปุ่นใช้ `-เย์` (เช่น `れい` -> `เรย์`, `けい` -> `เคย์` ไม่ตัดสั้นเป็น `เร`/`เค`) และห้ามแปลชื่อ/นามสกุลตัวละครเป็นคำสามัญตรงตัวเด็ดขาด\n"
            "  2) สำหรับโค้ดเนม/ฉายา/ชื่อระบบ/ชื่อร่าง/ชื่ออาวุธ/ชื่อสกิลที่มาจากคำคาตาคานะภาษาอังกฤษแท้ (เช่น `Boost`, `Overdrive`, `Mode`, `Blade`, `Mana ...`) ให้เขียนเป็นคำภาษาอังกฤษที่ถูกต้องและสม่ำเสมอเหมือนกันทุกช่อง ทุกแบนเนอร์ และทุกหน้า (หาก `draft` ทับศัพท์คำคาตาคานะภาษาอังกฤษเหล่านี้เป็นไทยเพี้ยนๆ ให้แก้เป็นคำภาษาอังกฤษที่ถูกต้องได้ทันที แต่หากต้นฉบับ `src` เรียกเพียงคำย่อสั้นๆ ของโค้ดเนม ให้คงเฉพาะคำย่อภาษาอังกฤษนั้น ห้ามขยายเป็นชื่อเต็ม!) แต่ห้ามถอดเสียงคำภาษาญี่ปุ่นแท้ คำประสมคันจิ หรือชื่อการละเล่น/กิจกรรมญี่ปุ่นเป็นอักษรโรมัน (Romaji) ในคำแปลภาษาไทยเด็ดขาด — ให้แปลเป็นภาษาไทยที่เข้าใจได้ทันที\n"
            "  3) คำคุณศัพท์/สแลงคาตาคานะทั่วไป (เช่น `デカい`, `ハイテンション`, `バイト`, `ヒーロー`) คำคันจิ/ภาษาญี่ปุ่นแท้ (เช่น `基本情報` = `ข้อมูลพื้นฐาน`, `固有武器` = `อาวุธเฉพาะตัว`) และเสียงอุทานญี่ปุ่น (เช่น `えへへ` = `เอะเฮะ`, `…っ!!` = `...อ๊ะ!!`, `コイツ` = `ไอ้หมอนี่`) ให้แปลเป็นภาษาไทยที่ลื่นไหล ห้ามแปลชื่อท่าคันจิเป็นภาษาอังกฤษ\n"
            "- ยึดบริบทภาพจากฟิลด์ `spk` อย่างเคร่งครัด: หาก `spk` ระบุรายละเอียดของภาพที่ซูม/ชี้ให้ดู (เช่น `Detail: chest/bust close-up`, `Detail: right eye`, `Expression`) ให้แปลคำสั้นๆ ให้ตรงกับสิ่งที่ภาพแสดง (เช่น `デカい` ใต้ภาพซูมหน้าอก ต้องแปลว่า `ใหญ่` หรือ `หน้าอกใหญ่` ห้ามแก้เป็น `ตัวใหญ่` เด็ดขาด!)\n"
            "- รักษาความหมายของการกระทำทางกายภาพและน้ำเสียง/มาลาของกริยาจากต้นฉบับ `src` และ `draft` (เพราะ `draft` เห็นภาพจริงโดยตรง): ห้ามเปลี่ยนการกระทำที่มองเห็นได้ในภาพ (เช่น ก้มตัว ย่อตัว ชี้ มอง แอบดู) ให้กลายเป็นความหมายนามธรรมอื่นที่ไม่ตรงภาพ คงน้ำเสียงคำสั่ง/วิงวอน/ลุ้น (เช่น `〜ろ`/`〜てくれ`) ไว้ตามต้นฉบับ ห้ามลดทอนเป็นประโยคบอกเล่าธรรมดา และห้ามเติมคำเกินหรือหมายเหตุไวยากรณ์ต่อท้ายประโยคเด็ดขาด\n"
            "- สำหรับหัวข้อแบนเนอร์ ป้ายตาราง หรือป้ายสีหน้าสั้นๆ (เช่น `基本情報`, `年齢`, `通常`, `嬉`, `怒`, `能力`, `必殺技`) ให้แปลเป็นภาษาไทยที่สั้น กระชับที่สุด (1-3 คำ) เพื่อไม่ให้ล้นกรอบป้าย\n"
            "- ใช้คำลงท้ายและสรรพนามให้ตรงเพศ บุคลิก และอารมณ์ฉากอย่างเคร่งครัด: ดูแท็กเพศใน `spk` (เช่น `Clerk (female)` ต้องใช้ `ค่ะ`/`คะ`/`นะคะ` ห้ามใช้ `ครับ`/`ผม`; `Store Owner (male)` ใช้ `ครับ`/กันเอง) ห้ามเปลี่ยนคำลงท้ายเพศหญิง (`ค่ะ`/`คะ`/`นะคะ`) ใน `draft` เป็นเพศชาย และสำหรับสรรพนาม `お前`/`てめぇ`/`アンタ` ในฉากตกใจ ทะเลาะ หรือต่อสู้ ให้ใช้ `แก` หรือ `นาย` ตามความห้วน/สนิท ห้ามอ่อนลงเป็น `เธอ` เด็ดขาด! นอกจากนี้ คำเปรียบเปรยอย่าง `メス` ที่ใช้กับคนให้แปลเป็นภาษาไทยธรรมชาติ (`ความเป็นหญิง`/`ผู้หญิง`/`เพศหญิง`) ห้ามแปลตรงตัวว่า `ตัวเมีย`/`เพศเมีย`\n"
            "- คงชื่อศิลปิน/ผู้วาดตามต้นฉบับทุกตัวอักษรโดยห้ามแปลหรือทับศัพท์เป็นไทย ส่วนชื่อและนามสกุลตัวละครภาษาญี่ปุ่นทุกคนต้องสะกดด้วยพยัญชนะไทยชุดเดียวกันทุกหน้า (ห้ามสลับพยัญชนะไปมา เช่น ค/ก ระหว่างหน้า ห้ามสลับไปใช้ Romaji/อังกฤษ และห้ามตัดหางเสียงติดปากของตัวละคร/มาสคอตให้สั้นลง เช่น คำลงท้าย 2 พยางค์ต้องคงครบทั้ง 2 พยางค์ทุกช่อง)\n"
            "- หากต้นฉบับ `src` มีอักษรญี่ปุ่น OCR เพี้ยนเล็กน้อย หรือ `draft` ขาดหายกลางประโยค ให้แปลให้ครบเฉพาะสิ่งที่มีใน `src` ห้ามเติมข้อเท็จจริง ชื่อ หรืออนุประโยคที่ไม่มีใน `src` หรือ `draft` (ถ้าไม่แน่ใจให้คง `draft` ไว้)\n"
            "- เกลา `sum` (บริบทของฉาก) ของแต่ละหน้าในชุดนี้ให้สั้น กระชับ เป็นภาษาไทยสะอาดตาด้วย"
        )
    else:
        lang_guidance = (
            f"- Proofread and polish every bubble into natural, idiomatic, accurately spelled {target_lang_name} manga dialogue.\n"
            f"- Use ONLY pure {target_lang_name} script and standard ASCII punctuation (`...`, `~`, `-`, `!`, `?`, `\"`, `'`) — convert Japanese brackets `「」『』` to standard quotes `\"...\"`, with no emojis or heart/music symbols.\n"
            "- Keep character names (including Katakana names inferred from page context — never translate a proper name into an unrelated dictionary word) and in-world technical/system/weapon/skill terms consistent across EVERY banner, label, and page.\n"
            "- Respect visual cues in `spk` strictly: if `spk` describes a detail zoom/crop (e.g. `Detail: chest/bust close-up`, `Detail: right eye`), translate short ambiguous words (`デカい`, `小さい`) to match what is actually shown (e.g. `Huge` / `Large`, NEVER `Tall` for a bust close-up!).\n"
            "- Preserve visually grounded physical actions and grammatical mood from `src` and `draft` (since `draft` saw the artwork directly): NEVER rewrite concrete physical actions (e.g. bending down, crouching, leaning, peeking) into unrelated abstract meanings, and preserve imperative/wishful forms rather than flattening them into plain statements.\n"
            "- Keep section banners, table labels, and expression tags concise (1-3 words) so they fit cleanly inside compact label boxes.\n"
            "- Preserve Japanese honorifics directly attached with a hyphen (`-san`, `-kun`, `-chan`, `-sama`, `-sensei`, `-senpai`).\n"
            "- If `src` has a minor OCR typo or `draft` is truncated/mistranslated, fix it only from what `src` says. NEVER add facts, names or clauses that are in neither `src` nor `draft`; when unsure keep `draft`.\n"
            f"- Also polish each page's 1-sentence `sum` into clean {target_lang_name}."
        )

    system_rules = (
        f"You are a careful Manga Copy-Editor ({target_lang_name}).\n"
        "Lightly proofread EVERY bubble `i` (`src` = Original comic OCR, `draft` = vision-grounded translation) and EVERY page `sum` in the JSON input, "
        f"preserving Stage 1's meaning, character names, surnames, and sentence completeness while fixing typos, grammar, or wrong gender particles into natural {target_lang_name}. "
        "CRITICAL: NEVER delete a character/hero name from a sentence, NEVER replace a character's surname with their given name, NEVER cut a sentence short, if `src` prints ruby furigana `<Kanji>(<furigana>)` on a PROPER NAME, use that furigana reading (NEVER transliterate common nouns with furigana!), and preserve Japanese past tense (`〜た`/`〜てしまった`/`〜じまった`) across page-turn continuations!\n"
        f"RULES:\n{lang_guidance}\n"
        "- Keep lines concise enough to fit cleanly inside manga speech bubbles and compact UI banners.\n"
        "- Return ONLY valid JSON with this exact compact flat-string schema (include EVERY bubble index `i` and page number `p` present in INPUT; values MUST be plain strings, NEVER nested objects):\n"
        '{"s": {"1": "polished summary"}, "b": {"0": "polished bubble 0"}}'
    )
    compact_json_input = json.dumps({"pages": chunk_pages}, ensure_ascii=False, separators=(",", ":"))
    user_payload = f"{ctx_block}INPUT:\n{compact_json_input}"
    combined_prompt = f"{system_rules}\n\n{user_payload}"

    min_accept = max(1, int(chunk_bubble_cnt * 0.5))

    # Tier 1 (v17.44): Text-only Gemini Flash-Lite (LOW thinking) — highest TPM, ~1-2s per chunk,
    # and strongest Japanese Kanji nuance & Thai verb mood (avoids 15s AI Studio Gemma 503/timeout stalls).
    if GEMINI_API_KEY:
        async with cf_sem:
            t_fb = time.monotonic()
            fb_payload = {
                "systemInstruction": {"parts": [{"text": system_rules}]},
                "contents": [{"role": "user", "parts": [{"text": user_payload}]}],
                "generationConfig": {
                    "temperature": 0.0,
                    "maxOutputTokens": 8192,
                    "responseMimeType": "application/json",
                    "thinkingConfig": {"thinkingLevel": "LOW"},
                },
            }
            try:
                data = await call_gemini_generate_content_self_healing(
                    fb_payload,
                    timeout_sec=18,
                    purpose=f"MangaPolishFL[{chunk_tag}]",
                    max_models=2,
                    max_wall_sec=24.0,
                    preferred_models=["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
                )
                if data:
                    r_parts = ((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
                    raw_out_fl = "".join(
                        p.get("text", "") for p in r_parts
                        if p.get("text") and not p.get("thought", False)
                    ).strip()
                    s_m, b_m = _parse_own(raw_out_fl)
                    if len(b_m) >= min_accept:
                        return s_m, b_m, "gemini-flash-lite-polish", time.monotonic() - t_fb
                    api_log(
                        f"MangaPolish [req={chunk_tag}] -> gemini-flash-lite-polish incomplete "
                        f"({len(b_m)}/{chunk_bubble_cnt}); trying AI Studio Gemma fallback"
                    )
            except Exception as e:
                api_log(f"MangaPolish [req={chunk_tag}] Flash-Lite note ({type(e).__name__})")

    # Tier 2: Google AI Studio `gemma-4-26b-a4b-it` (4B-active MoE fallback when Flash-Lite is unavailable).
    async with ai_sem:
        raw_out, el = await _call_gemma_ai_studio_polish_json(
            "gemma-4-26b-a4b-it", combined_prompt, req_id=chunk_tag, timeout_sec=12.0
        )
    if raw_out:
        s_m, b_m = _parse_own(raw_out)
        if len(b_m) >= min_accept:
            return s_m, b_m, "gemma-4-26b-a4b-it", el
        api_log(
            f"MangaPolish [req={chunk_tag}] -> gemma-4-26b-a4b-it incomplete "
            f"({len(b_m)}/{chunk_bubble_cnt}); trying Cloudflare Gemma fallback"
        )

    # Tier 3: Cloudflare Workers AI Gemma 4 (`@cf/google/gemma-4-26b-a4b-it`, independent provider failover)
    # Passing an explicit `system` role activates `llm.py`'s anti-thinking directive.
    async with cf_sem:
        t_cf = time.monotonic()
        try:
            cf_out = await call_cloudflare_gemma_chat(
                [
                    {"role": "system", "content": system_rules},
                    {"role": "user", "content": user_payload},
                ],
                temperature=0.0,
                max_tokens=4096,
                purpose=f"MangaPolish[{chunk_tag}]",
            )
            if cf_out:
                s_m, b_m = _parse_own(cf_out)
                if len(b_m) >= min_accept:
                    return s_m, b_m, "cf-gemma-4-26b", time.monotonic() - t_cf
                api_log(
                    f"MangaPolish [req={chunk_tag}] -> cf-gemma-4-26b incomplete "
                    f"({len(b_m)}/{chunk_bubble_cnt}); trying AI Studio 31B fallback"
                )
        except Exception as e:
            api_log(f"MangaPolish [req={chunk_tag}] Cloudflare Gemma note ({type(e).__name__})")

    # Tier 4: Google AI Studio dense `gemma-4-31b-it` last-resort fallback (35s timeout)
    async with ai_sem:
        raw_out_31, el_31 = await _call_gemma_ai_studio_polish_json(
            "gemma-4-31b-it", combined_prompt, req_id=chunk_tag, timeout_sec=35.0
        )
    if raw_out_31:
        s_m, b_m = _parse_own(raw_out_31)
        if len(b_m) >= min_accept:
            return s_m, b_m, "gemma-4-31b-it", el_31

    return {}, {}, "", 0.0


_SAFE_THAI_POST_ELLIPSIS_PARTICLES = frozenset({
    "นะ", "สิ", "ล่ะ", "ละ", "ค่ะ", "คะ", "นะคะ", "ครับ", "นะครับ",
    "จัง", "เลย", "ด้วย", "เถอะ", "นี่", "หรอก", "มั้ย", "ไหม", "เนอะ",
    "เหรอ", "หรอ", "จ๊ะ", "จ้ะ", "จ้า", "อ่ะ", "อะ", "น่ะ", "หน่า", "น่า", "ค่า",
})


_TH_LITERAL_KOKO_START_RE = re.compile(r"^([\s\-—―]*)(?:ที่นี่|ตรงนี้)(?=[…\.\s!?]|$)")


def _stage2_hallucinated_kinship_or_dropped_name(
    src_txt: str,
    draft_txt: str,
    polished_txt: str,
    target_lang_name: str,
    known_thai_names: set[str] | None = None,
) -> bool:
    """Blocks Stage 2 from flipping `ちゃん` into `พี่<Name>` or deleting a character name/surname present in `draft`."""
    if target_lang_name.lower() != "thai" or not draft_txt or not polished_txt:
        return False
    s_src = (src_txt or "").strip()
    d_clean = _sanitize_text_for_manga_font(draft_txt)
    p_clean = polished_txt.strip()
    # 1) Block `ちゃん` -> `พี่` hallucination when source has NO kinship kanji (`姉`/`兄`)
    if "ちゃん" in s_src and ("姉" not in s_src) and ("兄" not in s_src):
        if "จัง" in d_clean and "จัง" not in p_clean and "พี่" in p_clean and "พี่" not in d_clean:
            return True
    # 2) Block dropping a known Thai name/surname already present in `draft`
    if known_thai_names:
        for _kn in known_thai_names:
            if len(_kn) >= 3 and _kn in d_clean and _kn not in p_clean:
                return True
    # 3) Block dropping a trailing Thai surname/name from a short exclamation when `src` ends with 2+ Kanji (`ちび赤井！`)
    if re.search(r"[\u4E00-\u9FFF]{2,4}[！!？?…\.]*$", s_src):
        if len(d_clean) >= 12 and len(p_clean) <= len(d_clean) - 4:
            _d_words = re.findall(r"[\u0E00-\u0E5B]{3,}", d_clean)
            _p_words = set(re.findall(r"[\u0E00-\u0E5B]{3,}", p_clean))
            if _d_words and _d_words[-1] not in _p_words and not any(_d_words[-1] in pw for pw in _p_words):
                return True
    # 4) v17.40: Block overwriting a Thai abstract-noun translation (`จิตวิญญาณ`/`จิตใจ`/`หัวใจ`) with a character name
    #    when `src` uses abstract attribute grammar (`のデカさ`/`の大きさ`/`の力`/etc.) and Stage 1 did not use the name!
    if (
        known_thai_names
        and re.search(r"[\u4E00-\u9FFF](?:\s*[（(][\u3041-\u3096]{2,6}[）)])?[”\"』」]?\s*の\s*(?:デカさ|大きさ|強さ|力|中|奥|問題|話|こと|事)", s_src)
        and re.search(r"(?:จิตวิญญาณ|จิตใจ|หัวใจ|วิญญาณ)", d_clean)
        and not re.search(r"(?:จิตวิญญาณ|จิตใจ|หัวใจ|วิญญาณ)", p_clean)
    ):
        for _kn in known_thai_names:
            if len(_kn) >= 3 and _kn not in d_clean and _kn in p_clean:
                return True
    return False


def _enforce_confirmed_kana_stammer_thai(
    src_txt: str,
    polished_txt: str,
    stammer_enforce_map: dict[str, str] | None,
) -> str:
    """Deterministically enforces confirmed kana-name stammers (e.g. `ここ…` -> `โคโค...`) if Stage 2 fell back to a literal demonstrative."""
    if not src_txt or not polished_txt or not stammer_enforce_map:
        return polished_txt
    m_st = re.match(r"^[—―\-…\.\s]*([\u3041-\u3096]{2,3})[…\.]+", src_txt.strip())
    if not m_st:
        return polished_txt
    pref = m_st.group(1)
    th_pref = stammer_enforce_map.get(pref)
    if not th_pref or th_pref in polished_txt:
        return polished_txt
    if pref == "ここ" and _TH_LITERAL_KOKO_START_RE.match(polished_txt):
        return _TH_LITERAL_KOKO_START_RE.sub(rf"\g<1>{th_pref}", polished_txt, count=1)
    return polished_txt


_TH_QUESTION_WORD_REGEX = re.compile(
    r"ไหม|มั้ย|มั๊ย|เหรอ|หรอ|หรือ|รึ|อะไร|ทำไม|ยังไง|อย่างไร|ใคร|ไหน|เท่าไ|กี่|เปล่า|ป่าว|บ้าง|หรือยัง"
)
# Casual questions often carry only a closing particle, e.g. จริงดิ, แน่นะ, ใช่ปะ
_TH_QUESTION_ENDING_REGEX = re.compile(
    r"(?:ดิ|ปะ|ป่ะ|ปล่ะ|ป้ะ|นะ|เนอะ|ล่ะ|อะ|อ่ะ|ง่ะ|มะ|ยัง)(?:คะ|ครับ|ค่ะ|จ๊ะ)?[\s!.…~ๆ\"'”)\]]*$"
)


def _is_stage1_severely_truncated_draft(src_txt: str, tr_txt: str, target_lang_name: str) -> bool:
    """Detects when Stage 1 dropped the main clause of a substantial Japanese question (e.g. Page 11 `#1`)."""
    if not src_txt or not tr_txt:
        return False
    s = src_txt.strip()
    t = tr_txt.strip()
    if target_lang_name.lower() == "thai" and (_TH_QUESTION_WORD_REGEX.search(t) or _TH_QUESTION_ENDING_REGEX.search(t)):
        return False
    jp_chars = len(re.findall(r"[\u3041-\u3096\u30A1-\u30FA\u4E00-\u9FFF]", s))
    if jp_chars >= 14 and s.endswith(("？", "?")) and ("?" not in t) and ("？" not in t) and len(t) <= max(16, int(jp_chars * 0.95)):
        return True
    return False


def _strip_raw_social_captions_from_hint(meta_text: str) -> str:
    """Strips raw X/social thread `Caption:` lines from `series_context_hint` so weak fallbacks never copy captions into speech bubbles."""
    if not meta_text:
        return ""
    kept = []
    for ln in meta_text.splitlines():
        ls = ln.strip()
        if ls.startswith(("Caption:", "Post Caption / Title Text:", "[Part ", "Notice:", "Total Collected Images", "Platform:")):
            continue
        kept.append(ln)
    return "\n".join(kept).strip()


def _stage2_corrupted_or_truncated_draft(draft_txt: str, polished_txt: str, target_lang_name: str) -> bool:
    """Blocks Stage 2 from deleting names/clauses (<55% length collapse) or leaving dangling mid-word fragments."""
    if not draft_txt or not polished_txt:
        return False
    d_clean = _sanitize_text_for_manga_font(draft_txt)
    p_clean = polished_txt.strip()
    if len(d_clean) >= 14 and len(p_clean) < int(len(d_clean) * 0.55):
        return True
    if target_lang_name.lower() == "thai" and re.search(r'["\')\]]\s+[ก-ฮ]\s*$', p_clean):
        return True
    return False


def _stage2_introduced_unexpected_latin(src_txt: str, draft_txt: str, polished_txt: str, target_lang_name: str) -> bool:
    """
    Deterministic Stage 2 guardrail (Thai): blocks Stage 2 from flipping native Japanese Kanji/Hiragana
    character names or native Japanese vocabulary into Romaji/English when `src_txt` has NO English
    words and NO >=4-char Katakana loanword/codename. Allows Stage 2 to repair garbled Thai
    transliterations of English-origin Katakana codenames/technical terms into clean English!
    """
    if target_lang_name.lower() != "thai" or not polished_txt:
        return False
    # Permit English renderings when `src_txt` contains a >=4-char Katakana loanword/codename
    if _JP_KATA_PROPER_RE.search(src_txt or ""):
        return False
    src_l = (src_txt or "").lower()
    draft_l = (draft_txt or "").lower()
    draft_latin = {
        tok.lower()
        for tok in _ASCII_LATIN_WORD_REGEX.findall(draft_l)
        if tok.lower() not in _COMMON_SAFE_THAI_LOAN_ABBREVS
    }
    if draft_latin:
        return False
    for tok in _ASCII_LATIN_WORD_REGEX.findall(polished_txt):
        tl = tok.lower()
        if tl in _COMMON_SAFE_THAI_LOAN_ABBREVS:
            continue
        if tl not in src_l:
            return True
    return False

def _strip_stray_post_ellipsis_artifact(src_txt: str, draft_txt: str, polished_txt: str, target_lang_name: str) -> str:
    """
    Guards against Stage 2 prompt-bleed suffixes glued right after a trailing ellipsis
    (e.g. `src` ends with `…`, Stage 1 `draft` ends with `...`, and Stage 2 appends a
    non-particle stray token like `...รูป`). Preserves valid Thai trailing particles.
    """
    if target_lang_name.lower() != "thai" or not polished_txt:
        return polished_txt
    s_src = (src_txt or "").rstrip()
    s_draft = _sanitize_text_for_manga_font(draft_txt or "").rstrip()
    s_pol = polished_txt.rstrip()
    # v17.40: Strip 1-2 stray Thai artifact letters glued right after trailing `!?`/`?!`/`!!`/`??` (e.g. `...!?ย`)!
    if s_draft.endswith(("!", "?")):
        m_pq = re.search(r"([!?]{2,4})([\u0E00-\u0E5B]{1,2})$", s_pol)
        if m_pq and m_pq.group(2) not in _SAFE_THAI_POST_ELLIPSIS_PARTICLES:
            return s_pol[: m_pq.start(2)]
    if not s_src.endswith(("…", "⋯", "...")):
        return polished_txt
    if not s_draft.endswith("..."):
        return polished_txt
    s_pol = polished_txt.rstrip()
    if s_pol.endswith(("...", "!", "?", "~", '"', "'", ")")):
        return polished_txt
    # Case 1: Stage 2 kept Stage 1's entire draft verbatim through `...` and glued a stray token after it
    if s_pol.startswith(s_draft):
        tail = s_pol[len(s_draft):].strip()
        if tail and len(tail) <= 12 and tail not in _SAFE_THAI_POST_ELLIPSIS_PARTICLES:
            return s_draft
    # Case 2: Stage 2 reworded slightly before `...` and glued a non-particle word directly with zero space
    m_glued = re.search(r"\.\.\.([\u0E00-\u0E5B]{1,8})$", s_pol)
    if m_glued and m_glued.group(1) not in _SAFE_THAI_POST_ELLIPSIS_PARTICLES:
        return s_pol[: m_glued.start() + 3]
    return polished_txt


_TH_STAMMER_CONS = frozenset("กขฃคฅฆงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮ")
_TH_STAMMER_LEAD = frozenset("เแโใไ")
_TH_STAMMER_FOLLOW = frozenset("\u0e30\u0e31\u0e32\u0e33\u0e34\u0e35\u0e36\u0e37\u0e38\u0e39\u0e47\u0e48\u0e49\u0e4a\u0e4b\u0e4c\u0e4d")
_JP_STAMMER_NON_SYL = frozenset("ゃゅょぁぃぅぇぉんャュョァィゥェォンー")


def _thai_stammer_prefix_for_kana(th_name: str, full_kana: str, prefix_kana: str) -> str:
    """Dynamically extracts the exact Thai syllable prefix matching a Japanese kana stammer (0 hardcoded names)."""
    s = (th_name or "").strip()
    if not s or not full_kana or not prefix_kana:
        return ""
    full_m = sum(1 for ch in full_kana if ch not in _JP_STAMMER_NON_SYL and ("\u3041" <= ch <= "\u3096" or "\u30A1" <= ch <= "\u30FA"))
    pref_m = sum(1 for ch in prefix_kana if ch not in _JP_STAMMER_NON_SYL and ("\u3041" <= ch <= "\u3096" or "\u30A1" <= ch <= "\u30FA"))
    if full_m < 2 or pref_m < 1 or pref_m >= full_m:
        return ""
    syls: list[str] = []
    i, n = 0, len(s)
    while i < n:
        start = i
        if s[i] in _TH_STAMMER_LEAD:
            i += 1
            if i < n and s[i] in _TH_STAMMER_CONS:
                i += 1
        elif s[i] in _TH_STAMMER_CONS:
            i += 1
        else:
            i += 1
            syls.append(s[start:i])
            continue
        while i < n and s[i] in _TH_STAMMER_FOLLOW:
            i += 1
        if i < n and s[i] in _TH_STAMMER_CONS:
            nxt = s[i + 1] if (i + 1) < n else ""
            if nxt == "" and any(c in "\u0e31\u0e34\u0e35\u0e36\u0e37\u0e38\u0e39\u0e47\u0e32" or c in _TH_STAMMER_LEAD for c in s[start:i]) and s[start] not in ("ไ", "ใ") and s[i - 1] != "\u0e30":
                i += 1
            elif nxt in _TH_STAMMER_LEAD or (nxt in _TH_STAMMER_CONS and (i + 2) < n and s[i + 2] in _TH_STAMMER_FOLLOW):
                if s[i - 1] != "\u0e30" and s[start] not in ("ไ", "ใ"):
                    i += 1
        syls.append(s[start:i])
    if len(syls) >= full_m:
        return "".join(syls[:pref_m])
    if len(syls) >= 2:
        take = max(1, min(len(syls) - 1, int(round(len(syls) * (pref_m / float(full_m))))))
        return "".join(syls[:take])
    return ""


def _rescue_stuttered_katakana_codename(
    src_text: str,
    glossary: dict[str, str] | None,
    target_lang_name: str,
) -> str:
    """Rescues broken stuttered Katakana codename bubbles (e.g. `――ピュア… シルバー…が`) using known English codenames before Google NMT."""
    if not src_text or not glossary:
        return ""
    src_kata = "".join(_KATAKANA_REGEX.findall(src_text))
    if len(src_kata) < 4:
        return ""
    for jp_k, en_v in glossary.items():
        if not en_v or not re.fullmatch(r"[A-Za-z][A-Za-z0-9\s\-']+", en_v):
            continue
        k_norm = "".join(_KATAKANA_REGEX.findall(jp_k))
        if len(k_norm) >= 4 and (k_norm == src_kata or k_norm in src_kata):
            non_kata = re.sub(r"[\u30A0-\u30FF\s\u3000…\.!！?？—―–\-ー]+", "", src_text)
            if len(non_kata) <= 2:
                lead = "--" if re.match(r"^[—―–\-]+", src_text.strip()) else ""
                trail = "..." if re.search(r"[…\.がはをのも]$", src_text.strip()) else ""
                return f"{lead}{en_v}{trail}"
    return ""


async def _polish_manga_translations_gemma_async(
    batch_results: list[tuple[list[dict], str]],
    target_lang_name: str,
    series_context_hint: str = "",
    req_id: str = "",
    progress_cb=None,
    external_glossary: dict[str, str] | None = None,
    external_kana_readings: dict[str, str] | None = None,
    degraded_pages: list[bool] | None = None,
) -> list[tuple[list[dict], str]]:
    """
    Adaptive Stage 2 Text-Only Proofreading & Localization Polish (Parallel-Chunked Gemma 4):
    - Auto-skips cleanly on tiny 1-page strips (`<= 4` bubbles) when every bubble already passes
      strict script, cleanliness, and zero-leak checks (saves ~6-12s on quick single-panel strips).
    - Always runs on multi-page batches (`> 1` page) and denser 1-page strips (`> 4` bubbles),
      splitting >22 bubbles into balanced concurrent chunks with cross-page `story_overview`.
    - Per-chunk priority: Gemini Flash-Lite text-only -> AI Studio Gemma 4 26B -> Cloudflare Gemma 4 -> AI Studio Gemma 4 31B.
    """
    if _should_skip_gemma_polish_for_simple_page(batch_results, target_lang_name):
        bubbles_p0, sum_p0 = batch_results[0]
        for b in bubbles_p0:
            b["translated_text"] = _sanitize_text_for_manga_font(b.get("translated_text") or "")
            b.pop("_raw_translated_text", None)
            b.pop("_suffix_trimmed", None)
        clean_sum = _sanitize_text_for_manga_font(sum_p0 or "")
        api_log(
            f"MangaPolish [req={req_id}] ADAPTIVE_SKIP -> 1p ({len(bubbles_p0)} clean bubble(s)) "
            f"passed script/leak checks; skipped Gemma 4 pass ({target_lang_name})"
        )
        return [(bubbles_p0, clean_sum)]

    flat_bubbles: list[dict] = []
    trusted_gloss_bubbles: list[dict] = []
    compact_pages: list[dict] = []
    overview_lines: list[str] = []

    for p_idx, (bubbles, summary) in enumerate(batch_results, 1):
        _pg_is_deg = bool(degraded_pages and (p_idx - 1) < len(degraded_pages) and degraded_pages[p_idx - 1])
        p_items = []
        for b in bubbles:
            g_idx = len(flat_bubbles)
            flat_bubbles.append(b)
            if not _pg_is_deg:
                trusted_gloss_bubbles.append(b)
            draft_val = b.get("_raw_translated_text") or b.get("translated_text") or ""
            p_items.append({
                "i": g_idx,
                "spk": b.get("speaker_or_note") or "",
                "src": b.get("source_text") or "",
                "draft": draft_val,
            })
        if summary:
            overview_lines.append(f"P{p_idx}: {summary.strip()}")
        if p_items or summary:
            compact_pages.append({"p": p_idx, "sum": summary or "", "b": p_items})

    if not flat_bubbles:
        return batch_results

    num_pages = len(batch_results)
    chunks = _split_polish_pages_into_chunks(compact_pages, max_bubbles_per_chunk=22)
    total_chunks = len(chunks)
    # Build compact cross-chunk terminology & character-name anchor from Stage 1 drafts
    # so parallel Stage 2 chunks keep every technical term AND character name spelling 100% consistent!
    term_pairs: list[str] = []
    name_pairs: list[str] = []
    seen_terms: set[str] = set()
    seen_names: set[str] = set()
    for b in trusted_gloss_bubbles:
        s_t = (b.get("source_text") or "").strip()
        d_t = (b.get("_raw_translated_text") or b.get("translated_text") or "").strip()
        spk_l = (b.get("speaker_or_note") or "").lower()
        if not (s_t and d_t and len(s_t) <= 32 and len(d_t) <= 40):
            continue
        is_name_like = (
            any(k in spk_l for k in ("nameplate", "name label", "character name", "ป้ายชื่อ", "ชื่อตัวละคร", "ฟูริคานะ", "furigana"))
            or bool(re.search(r"\bname\b", spk_l))
        )
        _has_sent_punct = bool(re.search(r"[…\.!！?？♡♥。、「」『』《》“”\x22\x27\s]", s_t))
        if is_name_like and len(s_t) <= 14 and len(d_t) <= 24 and (not _has_sent_punct):
            nk = s_t.lower()
            if nk not in seen_names and len(name_pairs) < 8:
                seen_names.add(nk)
                name_pairs.append(f"{s_t}={d_t}")
        elif (
            _KATAKANA_REGEX.search(s_t)
            and not _HIRAGANA_OR_KANJI_REGEX.search(s_t)
            and not re.fullmatch(r"([\u30A1-\u30FA]{1,2})\1{2,}[ッー]*", re.sub(r'[\s『』「」“”"\'・!！?？…—–\-]+', "", s_t))
            and re.fullmatch(r"[A-Za-z][A-Za-z0-9\s\-']{2,27}", d_t.strip(" \"'!?.,…-"))
        ):
            tk = s_t.lower()
            d_en_clean = d_t.strip(" \"'!?.,…-")
            if tk not in seen_terms and len(term_pairs) < 12:
                seen_terms.add(tk)
                term_pairs.append(f"{s_t}={d_en_clean}")

    # v17.21: Also extract Japanese dialogue honorific names across ALL pages so parallel Stage 2
    # chunks (even on different fallback models) keep every name in consistent Thai script!
    furi_override_notes: list[str] = []
    wrong_furi_guesses: list[str] = []
    kata_advisory_pairs: list[str] = []
    stammer_hint_notes: list[str] = []
    stammer_enforce_map: dict[str, str] = {}
    if target_lang_name.lower() == "thai":
        combined_pol_gloss = dict(external_glossary or {})
        pol_kana_map = dict(external_kana_readings or {})
        furi_here, kana_here = _extract_furigana_confirmed_names_for_thai(trusted_gloss_bubbles, return_kana_readings=True)
        pol_kana_map.update(kana_here)
        for jp_s, th_n in furi_here.items():
            combined_pol_gloss[jp_s] = th_n
        for jp_s, th_n in _build_dialogue_name_glossary_for_thai(trusted_gloss_bubbles).items():
            combined_pol_gloss.setdefault(jp_s, th_n)
        for kt, th_k in _build_katakana_proper_noun_glossary_for_thai(trusted_gloss_bubbles).items():
            combined_pol_gloss.setdefault(kt, th_k)
        # v17.33: Eject any un-furigana'd guess contradicted by printed inline `<Kanji>(<kana>)` in this chapter!
        for _ks, _fr, _wrong_th in _detect_furigana_contradictions_for_thai(trusted_gloss_bubbles, combined_pol_gloss):
            furi_override_notes.append(f"{_ks}({_fr}): MUST transcribe strictly from {_fr}, NEVER {_wrong_th}")
            wrong_furi_guesses.append(_wrong_th)
        # v17.42: Detect literalized 2-Kanji furigana surnames strictly after diminutive nickname prefixes (`ちび`/`チビ`) — never generic demonstratives (`あの`/`この`)!
        _pref_surname_furi_re = re.compile(r"(?:ちび|チビ)([\u4E00-\u9FFF]{2})\s*[（(]([\u3041-\u3096]{3,6})[）)]")
        _seen_lit_sn: set[str] = set()
        for _b_sn in trusted_gloss_bubbles:
            _src_sn = (_b_sn.get("source_text") or "").strip()
            _tr_sn = (_b_sn.get("_raw_translated_text") or _b_sn.get("translated_text") or "").strip()
            if not _src_sn or not _tr_sn:
                continue
            for _sn_k, _sn_f in _pref_surname_furi_re.findall(_src_sn):
                if _sn_k in _seen_lit_sn or _sn_k in _JP_NON_PERSON_STEMS:
                    continue
                if not _match_thai_name_for_kana_reading(_tr_sn, _sn_f, allow_short=False):
                    _seen_lit_sn.add(_sn_k)
                    furi_override_notes.append(f"{_sn_k}({_sn_f}): surname — transcribe phonetically in Thai strictly from {_sn_f}, NEVER translate kanji literally!")
        kata_advisory_pairs: list[str] = []
        for jp_s, val_n in combined_pol_gloss.items():
            nk = jp_s.lower()
            if re.fullmatch(r"[A-Za-z][A-Za-z0-9\s\-']+", val_n):
                if nk not in seen_terms and len(term_pairs) < 14:
                    seen_terms.add(nk)
                    term_pairs.append(f"{jp_s}={val_n}")
            elif _JP_KATA_PROPER_RE.fullmatch(jp_s):
                # v17.34: Never force pure-Katakana Thai drafts into 'ALWAYS write in Thai script';
                # keep advisory so Stage 2 converts English-origin Katakana codenames to clean English!
                if nk not in seen_terms and len(kata_advisory_pairs) < 8:
                    seen_terms.add(nk)
                    kata_advisory_pairs.append(f"{jp_s} (draft={val_n})")
            elif nk not in seen_names and len(name_pairs) < 16:
                seen_names.add(nk)
                pair_s = f"{jp_s}({pol_kana_map[jp_s]})={val_n}" if jp_s in pol_kana_map else f"{jp_s}={val_n}"
                name_pairs.append(pair_s)
        # v17.34: Dynamic runtime kana-stammer matcher (0 hardcoded names/examples):
        # When a bubble starts with a 2-3 hiragana stammer (`<kana>…`) that is a strict prefix of
        # a confirmed character reading in `pol_kana_map`, emit a runtime-only continuity hint so
        # Stage 2 resolves truncated name calls instead of falling back to literal dictionary words!
        _stammer_pref_re = re.compile(r"^[—―\-…\.\s]*([\u3041-\u3096]{2,3})[…\.]+")
        stammer_hint_notes: list[str] = []
        stammer_enforce_map: dict[str, str] = {}
        seen_stammers: set[tuple[str, str]] = set()
        for _b_st in flat_bubbles:
            _m_st = _stammer_pref_re.match((_b_st.get("source_text") or "").strip())
            if not _m_st:
                continue
            _pref = _m_st.group(1)
            for _ks_st, _kr_st in pol_kana_map.items():
                if (
                    _ks_st in combined_pol_gloss
                    and len(_kr_st) > len(_pref)
                    and _kr_st.startswith(_pref)
                    and (_pref, _ks_st) not in seen_stammers
                ):
                    seen_stammers.add((_pref, _ks_st))
                    _th_full_st = combined_pol_gloss[_ks_st]
                    _th_pref_st = _thai_stammer_prefix_for_kana(_th_full_st, _kr_st, _pref)
                    if _th_pref_st:
                        stammer_enforce_map.setdefault(_pref, _th_pref_st)
                        stammer_hint_notes.append(
                            f"'{_pref}...' is a stammer of {_ks_st}({_kr_st})={_th_full_st} -> render '{_pref}...' as '{_th_pref_st}...' (keep ALL syllables, do NOT cut short!)"
                        )
                    else:
                        stammer_hint_notes.append(
                            f"'{_pref}...' matches opening moras of {_ks_st}({_kr_st})={_th_full_st}"
                        )

    extra_notes: list[str] = []
    if furi_override_notes:
        extra_notes.append("FURIGANA OVERRIDE (fix across ALL pages): " + "; ".join(furi_override_notes))
    if name_pairs:
        name_note_prefix = (
            "Consistent character names (ALWAYS write in Thai script, NEVER Romaji): "
            if target_lang_name.lower() == "thai"
            else "Consistent character names: "
        )
        extra_notes.append(name_note_prefix + ", ".join(name_pairs))
    if term_pairs:
        extra_notes.append("Consistent Katakana->English terms: " + ", ".join(term_pairs))
    if kata_advisory_pairs:
        extra_notes.append("Katakana codenames/names (render English-origin codenames/aliases/system terms in clean English; keep non-English names in consistent Thai): " + ", ".join(kata_advisory_pairs))
    if stammer_hint_notes:
        extra_notes.append("Truncated kana stammer match: " + "; ".join(stammer_hint_notes[:4]))
    overview_base = " | ".join(overview_lines)[:400]
    for _wg in wrong_furi_guesses:
        if _wg and _wg in overview_base:
            overview_base = overview_base.replace(_wg, "[see FURIGANA OVERRIDE]")
    if extra_notes:
        glossary_block = " | ".join(extra_notes)
        story_overview = f"{glossary_block} || {overview_base}" if overview_base else glossary_block
    else:
        story_overview = overview_base

    if extra_notes:
        debug_log(
            "manga",
            "Stage2Context",
            f"req={req_id} names={len(name_pairs)} terms={len(term_pairs)} furi_overrides={len(furi_override_notes)} stammers={len(stammer_hint_notes)}",
            preview=" | ".join(extra_notes),
        )
    api_log(
        f"MangaPolish [req={req_id}] START -> polishing {len(flat_bubbles)} bubble(s) "
        f"across {num_pages} page(s) in {total_chunks} parallel chunk(s) via Gemini Flash-Lite ({target_lang_name})"
    )
    if progress_cb is not None:
        try:
            await progress_cb("✨ **2/3** กำลังเกลาสำนวนคำแปลให้เนียนขึ้นนะคะ...")
        except Exception:
            pass

    wall_t0 = time.monotonic()
    # Cap concurrent AI Studio Gemma calls to 2 (respects free-tier burst RPM) and Cloudflare fallback to 4
    ai_sem = asyncio.Semaphore(2)
    cf_sem = asyncio.Semaphore(4)
    chunk_tasks = [
        _polish_single_chunk_gemma_async(
            c_idx,
            total_chunks,
            c_pages,
            story_overview,
            target_lang_name,
            series_context_hint,
            req_id,
            ai_sem,
            cf_sem,
        )
        for c_idx, c_pages in enumerate(chunks, 1)
    ]
    chunk_outputs = await asyncio.gather(*chunk_tasks, return_exceptions=True)

    summary_map: dict[int, str] = {}
    bubble_map: dict[int, str] = {}
    used_models: list[str] = []

    for out in chunk_outputs:
        if isinstance(out, Exception) or not isinstance(out, tuple):
            continue
        s_m, b_m, m_name, _ = out
        if s_m:
            summary_map.update(s_m)
        if b_m:
            bubble_map.update(b_m)
        if m_name and m_name not in used_models:
            used_models.append(m_name)

    wall_elapsed = time.monotonic() - wall_t0
    if used_models and len(bubble_map) < len(flat_bubbles):
        api_log(
            f"MangaPolish [req={req_id}] -> {len(flat_bubbles) - len(bubble_map)} bubble(s) not returned; keeping Stage 1 drafts"
        )

    # Apply polished results with per-bubble safety validation
    updated_bubbles = 0
    still_broken: list[dict] = []
    polish_changed_diffs: list[str] = []
    total_changed_bubbles = 0
    _verbose_manga_dbg = is_debug_verbose("manga")
    _max_polish_diffs = 20 if _verbose_manga_dbg else 5
    _max_polish_snip = 120 if _verbose_manga_dbg else 48

    _TH_FEMALE_PARTICLE_RE = re.compile(r'(?:ค่ะ|นะคะ|นะค่ะ|คะ(?=[\s!?.~"\x27]|$))')
    _TH_MALE_PARTICLE_RE = re.compile(r'(?:นะครับ|ครับ|คร้าบ|นะฮะ|ฮะ(?=[\s!?.~"\x27…\-]|$))')
    _known_th_names = {v for v in (combined_pol_gloss.values() if target_lang_name.lower() == "thai" else ()) if v and THAI_CHAR_REGEX.search(v)}

    for g_idx, b in enumerate(flat_bubbles):
        src_txt = b.get("source_text") or ""
        draft_vis = b.get("_raw_translated_text") or b.get("translated_text") or ""
        spk_l = (b.get("speaker_or_note") or "").lower()
        cand_raw = bubble_map.get(g_idx)
        if cand_raw and _is_valid_target_script(cand_raw, src_txt, target_lang_name):
            polished_txt = _sanitize_text_for_manga_font(cand_raw)
            polished_txt = _strip_stray_post_ellipsis_artifact(src_txt, draft_vis, polished_txt, target_lang_name)
            if (
                _stage2_introduced_unexpected_latin(src_txt, draft_vis, polished_txt, target_lang_name)
                or ((not b.get("_suffix_trimmed")) and _stage2_corrupted_or_truncated_draft(draft_vis, polished_txt, target_lang_name))
                or _stage2_hallucinated_kinship_or_dropped_name(src_txt, draft_vis, polished_txt, target_lang_name, known_thai_names=_known_th_names)
            ):
                polished_txt = _sanitize_text_for_manga_font(draft_vis)
            if target_lang_name.lower() == "thai" and stammer_enforce_map:
                polished_txt = _enforce_confirmed_kana_stammer_thai(src_txt, polished_txt, stammer_enforce_map)
            # v17.18 / v17.37: Deterministic Thai gender-particle guardrail (includes `ฮะ`/`นะฮะ`)!
            if target_lang_name.lower() == "thai" and _TH_MALE_PARTICLE_RE.search(polished_txt):
                is_explicit_male = any(tok in spk_l for tok in ("(male)", "ชาย", "master", "owner", "father", "dad", "brother", "boy", "man", "uncle", "sensei"))
                is_explicit_female = any(tok in spk_l for tok in ("(female)", "หญิง", "girl", "woman", "sister", "mother", "mom", "maid"))
                draft_was_female = bool(_TH_FEMALE_PARTICLE_RE.search(draft_vis)) and not bool(_TH_MALE_PARTICLE_RE.search(draft_vis))
                if is_explicit_female or (draft_was_female and not is_explicit_male):
                    polished_txt = polished_txt.replace("นะครับ", "นะคะ").replace("นะฮะ", "นะคะ").replace("คร้าบ", "ค่า").replace("ครับ", "ค่ะ")
                    polished_txt = re.sub(r'ฮะ(?=[\s!?.~"\x27…\-]|$)', 'นะ', polished_txt)
            _draft_cmp = _sanitize_text_for_manga_font(draft_vis)
            if polished_txt != _draft_cmp:
                total_changed_bubbles += 1
                if len(polish_changed_diffs) < _max_polish_diffs:
                    _d_s = (_draft_cmp[:_max_polish_snip] + "...") if len(_draft_cmp) > _max_polish_snip else _draft_cmp
                    _p_s = (polished_txt[:_max_polish_snip] + "...") if len(polished_txt) > _max_polish_snip else polished_txt
                    polish_changed_diffs.append(f"#{g_idx + 1}: '{_d_s}' -> '{_p_s}'")
            b["translated_text"] = polished_txt
            updated_bubbles += 1
        else:
            b["translated_text"] = _sanitize_text_for_manga_font(b.get("translated_text") or "")

        b.pop("_raw_translated_text", None)
        b.pop("_suffix_trimmed", None)

        _cur_tr_v = b.get("translated_text") or ""
        if (
            (not _is_valid_target_script(_cur_tr_v, src_txt, target_lang_name))
            or _is_stage1_severely_truncated_draft(src_txt, _cur_tr_v, target_lang_name)
        ):
            still_broken.append(b)

    # Emergency per-bubble Google NMT rescue ONLY if a bubble still failed basic script validation
    if still_broken:
        tl_code = "th" if target_lang_name.lower() == "thai" else "en"
        session = get_http_session()
        rescued = 0
        _rescue_gloss = dict(external_glossary or {})
        if target_lang_name.lower() == "thai":
            for _rk, _rv in _build_katakana_proper_noun_glossary_for_thai(flat_bubbles).items():
                _rescue_gloss.setdefault(_rk, _rv)
        nmt_slots = asyncio.Semaphore(4)

        async def _rescue_one(b: dict) -> None:
            nonlocal rescued
            src_q = (b.get("source_text") or "").strip()
            if not src_q:
                return
            _kata_codename_fix = _rescue_stuttered_katakana_codename(src_q, _rescue_gloss, target_lang_name)
            if _kata_codename_fix:
                b["translated_text"] = _kata_codename_fix
                rescued += 1
                return
            try:
                gtrans_host = "translate." + "googleapis.com"
                gt_url = (
                    f"{HTTPS}{gtrans_host}/translate_a/single"
                    f"?client=gtx&sl=auto&tl={tl_code}&dt=t&q={quote_plus(src_q)}"
                )
                async with session.get(
                    gt_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=aiohttp.ClientTimeout(total=6)
                ) as resp:
                    if resp.status == 200:
                        gt_data = await resp.json(content_type=None)
                        segs = [seg[0] for seg in (gt_data[0] or []) if seg and seg[0]]
                        cand = _sanitize_text_for_manga_font("".join(segs))
                        if cand and _is_valid_target_script(cand, src_q, target_lang_name):
                            b["translated_text"] = cand
                            rescued += 1
            except Exception:
                return

        async def _rescue_limited(b: dict) -> None:
            async with nmt_slots:
                await _rescue_one(b)

        await asyncio.gather(*(_rescue_limited(b) for b in still_broken))

        if rescued:
            sample_dbg = "; ".join(
                f"{(x.get('source_text') or '')[:24]}->{((x.get('translated_text') or ''))[:24]}"
                for x in still_broken[:3]
            )
            api_log(
                f"MangaPolish [req={req_id}] -> NMT emergency rescue fixed {rescued}/{len(still_broken)} bubble(s) [{sample_dbg}]"
            )

    updated_summaries = 0
    polished_batch: list[tuple[list[dict], str]] = []
    for p_idx, (bubbles, summary) in enumerate(batch_results, 1):
        cand_sum = summary_map.get(p_idx)
        if cand_sum and _is_valid_target_script(cand_sum, "", target_lang_name):
            final_sum = _sanitize_text_for_manga_font(cand_sum)
            updated_summaries += 1
        else:
            final_sum = _sanitize_text_for_manga_font(summary or "")
        polished_batch.append((bubbles, final_sum))

    polished_batch = _unify_thai_character_names_across_batch(
        polished_batch, target_lang_name, req_id=req_id, external_glossary=external_glossary
    )

    if used_models:
        api_log(
            f"MangaPolish [req={req_id}] DONE -> model={'+'.join(used_models)} "
            f"({wall_elapsed:.2f}s wall, {total_chunks} chunk(s), updated {updated_bubbles}/{len(flat_bubbles)} bubble(s), "
            f"{updated_summaries}/{num_pages} summaries)"
        )
    else:
        api_log(f"MangaPolish [req={req_id}] SKIPPED -> kept Stage 1 drafts ({len(flat_bubbles)} bubbles)")

    debug_log("manga", "Stage2Polish", f"req={req_id} model={'+'.join(used_models) or 'none'} updated={updated_bubbles}/{len(flat_bubbles)} changed={total_changed_bubbles} shown={len(polish_changed_diffs)}", preview=" | ".join(polish_changed_diffs))
    return polished_batch


def _normalize_and_validate_bubbles(
    raw_bubbles: list,
    target_lang_name: str = "",
) -> list[dict]:
    valid = []
    preserve_english_only = bool(target_lang_name)
    if preserve_english_only and target_lang_name.lower() != "english":
        # An all-English page is a comic to translate, not a label to leave untouched
        preserve_english_only = any(
            isinstance(it, dict)
            and it.get("should_translate") is not False
            and _SOURCE_EAST_ASIAN_REGEX.search(str(
                it.get("source_text") or it.get("original_text") or it.get("japanese_text") or it.get("source") or ""
            ))
            for it in raw_bubbles
        )

    for idx, item in enumerate(raw_bubbles, 1):
        if not isinstance(item, dict):
            continue

        flag_val = item.get("should_translate")
        if flag_val is None:
            flag_val = item.get("is_dialogue")
        _tmp_src = str(
            item.get("source_text")
            or item.get("original_text")
            or item.get("japanese_text")
            or item.get("source")
            or ""
        ).strip()

        # Keep standalone pure-English/Latin banners, names, and unit labels (e.g. `Character Profile`,
        # `HP 100`, `170cm`) untouched on the image instead of erasing & re-drawing original English typography!
        if preserve_english_only and _is_pure_english_or_latin_source(_tmp_src):
            continue

        if flag_val is False:
            # Safety guard: only skip if there is truly no translated sentence OR explicitly marked SFX/blank/English!
            _tmp_spk = str(item.get("speaker_or_note") or item.get("speaker") or "").lower()
            _tmp_tr = str(item.get("translated_text") or item.get("translation") or "").strip()
            _is_explicit_non_speech = any(
                k in _tmp_spk
                for k in ("sfx", "sound", "blank", "empty", "background", "artwork", "sleeve", "english", "เอฟเฟกต์")
            )
            if _is_explicit_non_speech or not _tmp_tr or not _tmp_src:
                continue

        speaker = (
            item.get("speaker_or_note")
            or item.get("speaker")
            or item.get("character")
            or f"Bubble {idx}"
        )
        src_txt = _tmp_src
        tr_txt = (
            item.get("translated_text")
            or item.get("translation")
            or item.get("translated")
            or item.get("english_text")
            or item.get("target_text")
            or item.get("text")
            or ""
        )
        raw_tr_before_sanitize = str(tr_txt).strip()
        tr_txt = _sanitize_text_for_manga_font(raw_tr_before_sanitize)
        tr_txt = re.sub(
            r"-\s+(san|kun|chan|sama|sensei|senpai|dono|shi)\b",
            r"-\1",
            tr_txt,
            flags=re.IGNORECASE,
        )
        src_txt = re.sub(r"\s+", " ", str(src_txt)).strip()
        if not tr_txt and not (raw_tr_before_sanitize and src_txt):
            continue

        spk_lower = str(speaker).strip().lower()
        is_sfx = any(k in spk_lower for k in ("sfx", "sound effect", "onomatopoeia", "เอฟเฟกต์"))
        src_compact = re.sub(r'[\s…\.!！?？~〜～♡♥♪・]+', '', src_txt)
        is_pure_kana_short = (1 <= len(src_compact) <= 6 and not re.search(r'[\u4E00-\u9FFF]', src_compact))
        is_pure_kata_twitch = bool(re.fullmatch(r"[\u30A0-\u30FFーッ]+", src_compact) and "ッ" in src_compact)
        if is_pure_kana_short and (is_sfx or (spk_lower.startswith('detail:') and is_pure_kata_twitch)):
            continue

        raw_bid = item.get("bubble_id")
        bubble_id = None
        # v17.18: If Gemini explicitly set should_translate != False AND anchored a valid CV bubble_id
        # with real translated text (e.g. Page 2 `#6 まずっ -> แย่แล้ว` mistakenly tagged `SFX`),
        # preserve `bubble_id` so it renders cleanly instead of becoming an unrendered ghost line!
        has_hiragana_or_kanji = bool(_HIRAGANA_OR_KANJI_REGEX.search(src_txt))
        if raw_bid is not None and ((not is_sfx) or (flag_val is not False and bool(tr_txt))):
            try:
                bid_int = int(raw_bid)
                if bid_int >= 1:
                    bubble_id = bid_int
            except Exception:
                bubble_id = None
        # Reject fallback hallucinations where model echoed the red CV badge number itself (e.g. src='3', tr='3')
        if bubble_id is not None and re.fullmatch(r"\d{1,2}", src_txt) and int(src_txt) == bubble_id:
            if re.fullmatch(r"\d{1,2}", tr_txt):
                continue

        raw_box = (
            item.get("box_2d")
            or item.get("bbox")
            or item.get("bbox_2d")
            or item.get("bounding_box")
            or item.get("box")
        )
        norm_box = None if (is_sfx and not (flag_val is not False and has_hiragana_or_kanji and bool(tr_txt))) else _extract_norm_box_2d(raw_box)

        entry = {
            "id": item.get("id", idx),
            "bubble_id": bubble_id,
            "speaker_or_note": str(speaker).strip(),
            "source_text": src_txt,
            "translated_text": tr_txt,
            "box_2d": norm_box,
        }
        if raw_tr_before_sanitize and raw_tr_before_sanitize != tr_txt:
            entry["_raw_translated_text"] = raw_tr_before_sanitize
        valid.append(entry)
    return valid


def _repair_truncated_manga_batch_json(raw_target: str) -> dict | None:
    if '"pages"' not in raw_target:
        return None
    last_close_brace = raw_target.rfind("}")
    while last_close_brace > 20:
        candidate = raw_target[: last_close_brace + 1]
        for suffix in ("]}", "]}\n]}", "]}"):
            try:
                obj = json.loads(candidate + suffix)
                if isinstance(obj, dict) and isinstance(obj.get("pages"), list) and obj["pages"]:
                    return obj
            except Exception:
                pass
        last_close_brace = raw_target.rfind("}", 0, last_close_brace)
    return None


def _parse_manga_pages_batch_json(
    raw_text: str,
    expected_pages: int,
    target_lang_name: str = "",
    req_id: str = "",
) -> list[tuple[list[dict], str]]:
    if not raw_text:
        return [([], "") for _ in range(expected_pages)]

    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw_text).strip()
    cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned).strip()
    json_match = re.search(r"\{[\s\S]*", cleaned)
    target = json_match.group(0) if json_match else cleaned
    target = re.sub(r"```\s*$", "", target).strip()

    parsed = None
    for candidate_str in (
        target,
        re.sub(
            r",\s*([}\]])",
            r"\1",
            re.sub(r'(["\d\]}])\s*\n(\s*["{])', r"\1,\n\2", target),
        ),
    ):
        try:
            parsed = json.loads(candidate_str)
            break
        except Exception:
            continue

    if parsed is None:
        parsed = _repair_truncated_manga_batch_json(target)

    if isinstance(parsed, dict):
        raw_pages = parsed.get("pages")
        if isinstance(raw_pages, list) and raw_pages:
            results = [([], "") for _ in range(expected_pages)]
            acc_per_page: list[set[int]] = [set() for _ in range(expected_pages)]
            entries = [p for p in raw_pages if isinstance(p, dict)]
            page_nums: list[int] = []
            for idx, p_obj in enumerate(entries):
                try:
                    page_nums.append(int(p_obj.get("page_index") or (idx + 1)))
                except (TypeError, ValueError, OverflowError):
                    page_nums.append(idx + 1)
            # Right count but odd numbering (0-based, global): trust the order
            positional = len(entries) == expected_pages and sorted(page_nums) != list(range(1, expected_pages + 1))
            filled: set[int] = set()
            for idx, p_obj in enumerate(entries):
                p_idx = idx if positional else page_nums[idx] - 1
                # Extra or repeated pages are invented; never let them replace a real page
                if not (0 <= p_idx < expected_pages) or p_idx in filled:
                    continue
                filled.add(p_idx)
                raw_p_bubs = p_obj.get("bubbles") or []
                for rb in raw_p_bubs:
                    if isinstance(rb, dict) and rb.get("bubble_id") is not None:
                        # An empty translation is an answer only when the model said not to translate
                        if rb.get("should_translate") not in (False, "false") and not str(rb.get("translated_text") or "").strip():
                            continue
                        try:
                            acc_per_page[p_idx].add(int(rb["bubble_id"]))
                        except Exception:
                            pass
                bubbles = _normalize_and_validate_bubbles(
                    raw_p_bubs, target_lang_name=target_lang_name
                )
                summary = _sanitize_text_for_manga_font(str(p_obj.get("summary") or "").strip())
                results[p_idx] = (bubbles, summary)
            if any(b or s for b, s in results):
                if req_id:
                    _LAST_BATCH_ACCOUNTED_BIDS[req_id] = acc_per_page
                return results

    if expected_pages == 1 and isinstance(parsed, dict) and "bubbles" in parsed:
        bubbles = _normalize_and_validate_bubbles(
            parsed.get("bubbles") or [], target_lang_name=target_lang_name
        )
        summary = _sanitize_text_for_manga_font(str(parsed.get("summary") or "").strip())
        return [(bubbles, summary)]

    if expected_pages == 1:
        b, s = _parse_manga_bubbles_json(raw_text, target_lang_name=target_lang_name)
        return [(b, s)]

    return [([], "") for _ in range(expected_pages)]


def _parse_manga_bubbles_json(
    raw_text: str,
    target_lang_name: str = "",
) -> tuple[list[dict], str]:
    if not raw_text:
        return [], ""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw_text).strip()
    cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned).strip()
    json_match = re.search(r"\{[\s\S]*\}", cleaned)
    target = json_match.group(0) if json_match else cleaned

    try:
        parsed = json.loads(target)
        bubbles = _normalize_and_validate_bubbles(
            parsed.get("bubbles") or [], target_lang_name=target_lang_name
        )
        summary = _sanitize_text_for_manga_font(str(parsed.get("summary") or "").strip())
        if bubbles:
            return bubbles, summary
    except Exception:
        pass

    try:
        repaired = target
        repaired = re.sub(r'(["\d\]}])\s*\n(\s*["{])', r"\1,\n\2", repaired)
        repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
        parsed = json.loads(repaired)
        bubbles = _normalize_and_validate_bubbles(
            parsed.get("bubbles") or [], target_lang_name=target_lang_name
        )
        summary = _sanitize_text_for_manga_font(str(parsed.get("summary") or "").strip())
        if bubbles:
            return bubbles, summary
    except Exception:
        pass

    summary_m = re.search(r'"summary"\s*:\s*"([^"\n]+)"', target)
    summary = _sanitize_text_for_manga_font(summary_m.group(1).strip()) if summary_m else ""

    extracted_bubbles = []
    for idx, obj_m in enumerate(re.finditer(r"\{[^{}]*?\}", target), 1):
        block = obj_m.group(0)
        tr_m = re.search(
            r'"(?:translated_text|translation|translated|text)"\s*:\s*"(.+?)"\s*(?:,\s*"|\n|\})',
            block,
            re.DOTALL,
        )
        if not tr_m:
            continue
        src_m = re.search(
            r'"(?:source_text|original_text|source)"\s*:\s*"(.+?)"\s*(?:,\s*"|\n|\})',
            block,
            re.DOTALL,
        )
        spk_m = re.search(
            r'"(?:speaker_or_note|speaker|character)"\s*:\s*"(.+?)"\s*(?:,\s*"|\n|\})',
            block,
            re.DOTALL,
        )
        bid_m = re.search(r'"bubble_id"\s*:\s*(\d+)', block)
        box_m = re.search(r'"(?:box_2d|bbox|bbox_2d|bounding_box|box)"\s*:\s*\[([^\]]+)\]', block)
        norm_box = _extract_norm_box_2d(box_m.group(1)) if box_m else None

        raw_tr_val = tr_m.group(1).replace('\\"', '"').strip()
        extracted_bubbles.append({
            "id": idx,
            "bubble_id": int(bid_m.group(1)) if bid_m else None,
            "should_translate": True,
            "speaker_or_note": spk_m.group(1).strip() if spk_m else f"Bubble {idx}",
            "source_text": src_m.group(1).strip() if src_m else "",
            "translated_text": raw_tr_val,
            "box_2d": norm_box,
        })

    valid_extracted = _normalize_and_validate_bubbles(
        extracted_bubbles, target_lang_name=target_lang_name
    )
    return valid_extracted, summary


async def _waiting_heartbeat_logger(
    req_id: str,
    label: str,
    model_id: str,
    interval_sec: float = 15.0,
    on_tick=None,
):
    start_t = time.monotonic()
    try:
        while True:
            await asyncio.sleep(interval_sec)
            elapsed = time.monotonic() - start_t
            api_log(f"{label} [req={req_id}] WAITING -> model={model_id} still running ({elapsed:.1f}s elapsed...)")
            if on_tick is not None:
                try:
                    await on_tick(model_id, elapsed)
                except Exception:
                    pass
    except asyncio.CancelledError:
        return


async def _invoke_manga_batch_single_model(
    model_id: str,
    is_gemma: bool,
    parts: list[dict],
    req_id: str,
    num_pages: int,
    batch_dim: int,
    per_call_timeout: float,
    wall_start: float,
    max_wall_budget: float,
    target_lang_name: str = "",
    total_cv: int = 0,
    notify_fn=None,
) -> tuple[list[tuple[list[dict], str]] | None, list[tuple[list[dict], str]] | None]:
    """
    Executes one model from the `MangaBatch` chain with shared Gemini cooldown tracking,
    provider/cache telemetry recording, and throttled live Discord progress heartbeats.
    Returns `(anchored_results, text_only_fallback)`.
    """
    session = get_http_session()
    label_prefix = f"MangaBatch({num_pages}p)"
    url = clean_url(
        f"{HTTPS}generativelanguage.googleapis.com/v1beta/models/"
        f"{model_id}:generateContent"
    )
    gen_cfg = {
        "temperature": 0.0,
        "maxOutputTokens": 24576 if is_gemma else 32768,
        "responseMimeType": "application/json",
    }
    if not is_gemma:
        gen_cfg["thinkingConfig"] = {"thinkingLevel": "LOW"}
        gen_cfg["responseSchema"] = MANGA_BATCH_SOM_SCHEMA
    else:
        gen_cfg["thinkingConfig"] = {"thinkingLevel": "MINIMAL"}

    payload = {"contents": [{"parts": parts}], "generationConfig": gen_cfg}
    max_attempts = 1 if is_gemma else 2
    text_only_fb = None

    for attempt in range(max_attempts):
        rem_now = max_wall_budget - (time.monotonic() - wall_start)
        if rem_now <= 8.0:
            break
        req_t = min(32.0 if is_gemma else per_call_timeout, rem_now)
        t0 = time.monotonic()

        api_log(
            f"{label_prefix} [req={req_id}] REQUEST -> model={model_id} "
            f"(attempt {attempt + 1}/{max_attempts}, timeout={req_t:.0f}s, dim={batch_dim}px)"
        )

        async def _on_hb_tick(m_id: str, el: float):
            if notify_fn is not None:
                await notify_fn(
                    f"🌐 **2/3** กำลังแปล `{total_cv}` ช่องคำพูดอยู่ค่ะ (`{el:.0f}s`)..."
                )

        hb_task = asyncio.create_task(
            _waiting_heartbeat_logger(
                req_id, label_prefix, model_id, interval_sec=15.0, on_tick=_on_hb_tick
            )
        )
        try:
            async with session.post(
                url, headers={"x-goog-api-key": GEMINI_API_KEY}, json=payload, timeout=aiohttp.ClientTimeout(total=req_t)
            ) as resp:
                status = resp.status
                body_text = await resp.text()
                elapsed = time.monotonic() - t0
        except asyncio.CancelledError:
            hb_task.cancel()
            raise
        except Exception as e:
            hb_task.cancel()
            elapsed = time.monotonic() - t0
            _mark_gemini_model_cooldown(model_id, 60.0)
            api_log(
                f"{label_prefix} [req={req_id}] RESPONSE -> model={model_id} "
                f"FAILED ({type(e).__name__}, {elapsed:.2f}s); cooldown 60s"
            )
            break
        finally:
            hb_task.cancel()
            try:
                await hb_task
            except Exception:
                pass

        if status == 200:
            try:
                data = json.loads(body_text)
            except ValueError:
                api_log(f"{label_prefix} [req={req_id}] RESPONSE -> model={model_id} HTTP 200 invalid JSON body; trying next model")
                break
            state.record_provider_call("gemma_ai_studio" if is_gemma else "gemini_flash")
            usage = data.get("usageMetadata") if isinstance(data, dict) else None
            cache_note = ""
            if isinstance(usage, dict):
                cached_cnt = int(usage.get("cachedContentTokenCount") or 0)
                if cached_cnt > 0:
                    state.record_gemini_cache_hit(cached_cnt)
                    cache_note = f", cache_hit={cached_cnt}"

            resp_parts = (
                ((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
            )
            raw_json_str = "".join(
                p.get("text", "") for p in resp_parts
                if p.get("text") and not p.get("thought", False)
            ).strip()
            batch_results = _parse_manga_pages_batch_json(
                raw_json_str, num_pages, target_lang_name=target_lang_name, req_id=req_id
            )
            total_b = sum(len(b) for b, _ in batch_results)
            total_anchored = sum(
                1 for b_list, _ in batch_results for b in b_list
                if (b.get("bubble_id") is not None)
                or (isinstance(b.get("box_2d"), list) and len(b["box_2d"]) == 4)
            )
            if total_b > 0 and total_anchored > 0:
                matched_som = sum(
                    1 for b_list, _ in batch_results for b in b_list
                    if b.get("bubble_id") is not None
                )
                per_page_llm = [len(b_list) for b_list, _ in batch_results]
                api_log(
                    f"{label_prefix}/{MANGA_TRANSLATOR_VERSION} [req={req_id}] RESPONSE -> model={model_id} HTTP 200 OK "
                    f"({elapsed:.2f}s{cache_note}, {total_b} bubbles: {matched_som} SoM-anchored, {total_anchored - matched_som} box_2d, per_page={per_page_llm})"
                )
                return batch_results, None

            if total_b > 0 and total_anchored == 0:
                text_only_fb = batch_results
                api_log(
                    f"{label_prefix} [req={req_id}] RESPONSE -> model={model_id} HTTP 200 "
                    f"but 0/{total_b} anchored bubbles ({elapsed:.2f}s); trying next model"
                )
                break

            if total_b == 0 and total_cv == 0 and any(summ for _, summ in batch_results):
                return batch_results, None

            api_log(
                f"{label_prefix} [req={req_id}] RESPONSE -> model={model_id} HTTP 200 "
                f"empty JSON ({elapsed:.2f}s); trying next model"
            )
            break

        if status == 400 and attempt == 0:
            changed = False
            if "responseSchema" in payload["generationConfig"] and (
                "schema" in body_text.lower() or "propertyOrdering" in body_text or "responseSchema" in body_text
            ):
                payload["generationConfig"].pop("responseSchema", None)
                changed = True
            if "thinkingConfig" in payload["generationConfig"] and "thinkingConfig" in body_text:
                payload["generationConfig"].pop("thinkingConfig", None)
                changed = True
            if is_gemma and "responseMimeType" in payload["generationConfig"]:
                payload["generationConfig"].pop("responseMimeType", None)
                changed = True
            if changed:
                api_log(
                    f"{label_prefix} [req={req_id}] RESPONSE -> model={model_id} HTTP 400 ({elapsed:.2f}s); retrying without schema/thinking"
                )
                continue

        if status == 503 and (attempt + 1) < max_attempts and elapsed < 12.0 and (max_wall_budget - (time.monotonic() - wall_start)) > 25.0:
            api_log(
                f"{label_prefix} [req={req_id}] RESPONSE -> model={model_id} fast HTTP 503 ({elapsed:.2f}s); retrying once in 1.5s"
            )
            await asyncio.sleep(1.5)
            continue

        if status == 429:
            _mark_gemini_model_cooldown(model_id, 60.0)
        elif status in (500, 503):
            _mark_gemini_model_cooldown(model_id, 75.0)
        elif status == 404:
            _mark_gemini_model_cooldown(model_id, 3600.0)

        api_log(
            f"{label_prefix} [req={req_id}] RESPONSE -> model={model_id} HTTP {status} ({elapsed:.2f}s); trying next model"
        )
        break

    return None, text_only_fb


def _build_english_preservation_prompt_rule(target_lang_name: str) -> str:
    if target_lang_name.lower() == "english":
        return (
            "  - FURIGANA / RUBY READING PRIORITY: Whenever small ruby kana (furigana) is printed beside/above a character's Kanji name "
            "(`<Kanji>(<furigana>)`), ALWAYS use the exact printed furigana pronunciation — "
            "NEVER translate the Kanji's literal dictionary meaning into an English word and NEVER guess a different Kanji reading!\n"
            "  - PRESERVE EXISTING ENGLISH TEXT: If a badge contains ONLY English/Latin text, numbers, or Latin units "
            "(e.g. `Character Profile`, `170cm`, `HP 100`, or a standalone Romaji name) with NO Japanese/East Asian text, set `\"should_translate\": false`, "
            "`\"source_text\": \"<exact English text>\"`, `\"translated_text\": \"\"` so the original crisp English typography stays untouched on the image! "
            "If a single badge mixes Japanese + English (e.g. `<Japanese text> <English subtitle>`), translate ONLY the Japanese part and keep the English part verbatim with a clean space.\n"
            "  - CONTEXT-AWARE KATAKANA NAMES & TERMS (READ THE WHOLE PAGE/SHEET FIRST!):\n"
            "    * CHARACTER / PERSON / PET NAMES IN KATAKANA: If whole-page context shows a Katakana word is a character's name (e.g. named by someone, referred to with `彼`/`彼女`, or listed as a person in Likes/Relationships), render it consistently as a proper name across EVERY bubble and page — NEVER turn a character's name into an unrelated common dictionary word!\n"
            "    * TECHNICAL / IN-WORLD TERMS: Keep English-origin Katakana technical/system/form/weapon/skill terms consistent across EVERY banner, label, and paragraph on ALL pages.\n"
            "  - VISUAL CONTEXT GROUNDING FOR SHORT CAPTIONS: For detail zoom panels, callouts, or short ambiguous words/adjectives (e.g. `デカい`, `小さい`, `ここ`, `柔らかい`), ALWAYS inspect the artwork/crop directly above or next to the text first so your translation reflects what is actually drawn (e.g. `デカい` beneath a chest/bust close-up means `Huge` or `Large`, NEVER `Tall`!). Put a brief visual cue in `speaker_or_note` for detail zooms OR dialogue reacting to a visible physical pose/action (e.g. `Detail: chest/bust close-up`, `Friend (male, watching character bend down)`) so downstream proofreading preserves the exact visual meaning and grammatical mood!\n"
        )
    return (
        "  - FURIGANA / RUBY READING PRIORITY: Whenever small ruby kana (furigana) is printed beside/above a character's Kanji name or surname, "
        "ALWAYS transcribe it inline in `source_text` as `<คันจิ>(<ฟูริคานะ>)` FIRST, and read the character's name STRICTLY from that printed ruby kana (transcribing EVERY mora accurately into phonetic Thai matching your `speaker_or_note` — NEVER dropping syllables, NEVER using the Kanji's standalone dictionary reading, and NEVER translating the Kanji into a common noun/English word)!\n"
        "  - SHORTENED NICKNAME / KANA STAMMER REACTIONS: ONLY when a character reacts in shock or stammers with a `<1-3 kana prefix>…` that matches the opening moras of a character reading or codename listed in the CURRENT chapter roster, translate it as that name/codename's truncated stammer rather than an unrelated literal word; if NO active roster name starts with that prefix, translate the kana normally by its literal meaning!\n"
        "  - PRESERVE EXISTING ENGLISH TEXT: On a page that ALSO has Japanese/Chinese/Korean text, if a badge contains ONLY English/Latin text, numbers, or Latin units "
        "(e.g. `Character Profile`, `170cm`, `HP 100`, or a standalone Romaji name) with NO Japanese/East Asian text, set `\"should_translate\": false`, "
        "`\"source_text\": \"<exact English text>\"`, `\"translated_text\": \"\"` so the original crisp English typography stays untouched on the image! "
        "If a single badge mixes Japanese + English (e.g. `<Japanese text> <English subtitle>`), translate ONLY the Japanese part and keep the English part verbatim with a clean space. "
        "If the whole page is English (an English comic), translate its dialogue into Thai normally.\n"
        "  - CONTEXT-AWARE KATAKANA RULES (READ THE WHOLE PAGE/SHEET FIRST!):\n"
        "    * ENGLISH-ORIGIN KATAKANA CODENAMES, ALIASES & TECHNICAL TERMS -> CLEAN ENGLISH: Whenever a Katakana word/phrase is an English-origin codename, alias, title, or system/form/weapon/skill term (e.g. `ブースト` -> `Boost`, `オーバードライブ` -> `Overdrive`), ALWAYS render it as its clean, accurate English word consistently across EVERY bubble, banner, and page — NEVER garble multi-word English Katakana codenames into awkward Thai approximations! When a bubble uses only a shortened single-word Katakana alias of a multi-word codename, render ONLY that shortened English word rather than expanding it to the full codename! For native Japanese names ending in `-ei`, use smooth Thai `-เย์` (e.g. れい -> เรย์, けい -> เคย์, never truncated เร/เค). For mixed Kanji+Katakana compounds where the Katakana part is a TRUE English loanword, translate the Kanji part into Thai and keep ONLY that English loanword in English.\n"
        "    * NATIVE JAPANESE / NON-ENGLISH CHARACTER & PET NAMES IN KATAKANA -> CONSISTENT THAI: If a Katakana name is a native Japanese or non-English personal/pet name (NOT an English word), render it in CONSISTENT Thai phonetic spelling across EVERY bubble and page — NEVER romanize native Japanese names/words into Romaji inside Thai and NEVER turn a character's name into an unrelated common noun!\n"
        "    * EVERYDAY KATAKANA & NATIVE KANJI TERMS -> NATURAL THAI: Ordinary Katakana adjectives/slang/everyday nouns (`デカい`, `ハイテンション`, `バイト`, `ヒーロー`) and native Kanji skill/header names (`基本情報`, `固有武器`, `必殺技`) must be translated into natural Thai (`ใหญ่`/`หน้าอกใหญ่`, `ข้อมูลพื้นฐาน`, `อาวุธเฉพาะตัว`, `ท่าไม้ตาย`) — do NOT turn Kanji skill names into English.\n"
        "  - VISUAL CONTEXT GROUNDING FOR SHORT CAPTIONS: For detail zoom panels, callouts, or short ambiguous words/adjectives (e.g. `デカい`, `小さい`, `ここ`, `柔らかい`), ALWAYS inspect the artwork/crop directly above or next to the text first so your translation reflects what is actually drawn (e.g. `デカい` beneath a chest/bust close-up means `หน้าอกใหญ่` or `ใหญ่`, NEVER `ตัวใหญ่`!). Put a brief visual cue in `speaker_or_note` for detail zooms OR dialogue reacting to a visible physical pose/action (e.g. `Detail: chest/bust close-up`, `Friend (male, watching character bend down)`) so downstream proofreading preserves the exact visual meaning and grammatical mood!\n"
    )


def _split_pages_into_balanced_vision_batches(
    pages_list: list,
    max_per_batch: int = MAX_MANGA_VISION_BATCH_PAGES,
) -> list[list]:
    """Splits pages into balanced Vision batches (`<=6` stays 1 batch; `10` -> `[5, 5]`)."""
    n = len(pages_list)
    if n == 0:
        return []
    cap = max(1, int(max_per_batch))
    if n <= cap:
        return [list(pages_list)]
    num_batches = (n + cap - 1) // cap
    base_sz, extra = divmod(n, num_batches)
    chunks: list[list] = []
    idx = 0
    for b_i in range(num_batches):
        sz = base_sz + (1 if b_i < extra else 0)
        chunks.append(list(pages_list[idx : idx + sz]))
        idx += sz
    return chunks


def _build_cross_batch_manga_carryover_hint(
    completed_results: list[tuple[list[dict], str]],
    target_lang_name: str,
    degraded_flags: list[bool] | None = None,
) -> str:
    """
    Extracts verified character & codename glossary (including inline `<Kanji>(<kana>)` readings
    so shortened kana stammers like `ここ…` or `ぴ…` resolve accurately) + recent story arc.
    """
    if not completed_results:
        return ""
    notes: list[str] = []
    trusted_results = [
        item for idx, item in enumerate(completed_results)
        if not (degraded_flags and idx < len(degraded_flags) and degraded_flags[idx])
    ]
    flat_b = [b for bubs, _ in trusted_results for b in bubs]
    confirmed_furi: dict[str, str] = {}
    kana_readings: dict[str, str] = {}
    unconfirmed_single_kanji_th: dict[str, str] = {}
    if target_lang_name.lower() == "thai" and flat_b:
        confirmed_furi, kana_readings = _extract_furigana_confirmed_names_for_thai(flat_b, return_kana_readings=True)
        raw_dlg = _build_dialogue_name_glossary_for_thai(flat_b)
        for jp_s, th_n in raw_dlg.items():
            if len(jp_s) == 1 and "\u4E00" <= jp_s <= "\u9FFF" and jp_s in confirmed_furi and confirmed_furi[jp_s] != th_n:
                unconfirmed_single_kanji_th[th_n] = confirmed_furi[jp_s]
        gloss = _build_combined_thai_glossary(completed_results, degraded_flags=degraded_flags)
        if gloss:
            locked_pairs: list[str] = []
            kata_thai_advisory: list[str] = []
            for k, v in list(gloss.items())[:14]:
                is_pure_kata_key = bool(_JP_KATA_PROPER_RE.fullmatch(k))
                is_en_val = bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9\s\-']+", v or ""))
                if is_pure_kata_key and not is_en_val:
                    kata_thai_advisory.append(f"{k} (draft={v})")
                else:
                    locked_pairs.append(f"{k}({kana_readings[k]})={v}" if k in kana_readings else f"{k}={v}")
            if locked_pairs:
                notes.append(
                    "Character names & codenames seen in earlier pages (keep spelling consistent, and resolve truncated "
                    "kana stammers only when they match the start of a name/codename listed here; if printed ruby "
                    "furigana on a new page shows a different reading, follow the printed ruby furigana): "
                    + ", ".join(locked_pairs[:12])
                )
            if kata_thai_advisory:
                notes.append(
                    "Katakana codenames (prefer clean English if it is an English-origin codename/alias; otherwise keep consistent Thai): "
                    + ", ".join(kata_thai_advisory[:6])
                )
    recent_sums = []
    for _, s in completed_results[-2:]:
        sc = (s or "").strip()
        if not sc:
            continue
        for old_guess, canon_furi in unconfirmed_single_kanji_th.items():
            if old_guess and old_guess in sc:
                sc = sc.replace(old_guess, canon_furi)
        recent_sums.append(sc)
    if recent_sums:
        notes.append("Previous pages story context: " + " | ".join(recent_sums))
    return "\n".join(notes)[:850]

async def extract_and_translate_manga_pages_batch(
    pages_input: list[tuple[bytes | str, str]],
    target_lang_name: str,
    series_context_hint: str = "",
    req_id: str = "",
    progress_cb=None,
    prefer_anchor_model: bool = False,
    prior_chapter_results: list[tuple[list[dict], str]] | None = None,
    prior_chapter_degraded: list[bool] | None = None,
) -> tuple[list[tuple[list[dict], str]], list[list[dict]], bool]:
    """
    Auto Multi-Batch Manga Translation Orchestrator:
    - `1..6` pages: runs `_extract_and_translate_manga_single_batch` directly (0 overhead).
    - 7+ pages: splits into balanced `<=6`-page Vision chunks (e.g. 10p -> 5 + 5),
      carrying forward character names & story summaries between batches and reclaiming RAM.
    """
    num_pages = len(pages_input)
    if num_pages == 0:
        return [], [], False
    req_id = req_id or f"mb-{uuid.uuid4().hex[:6]}"
    if num_pages <= MAX_MANGA_VISION_BATCH_PAGES:
        _fast_kw = {"prefer_anchor_model": True} if prefer_anchor_model else {}
        return await _extract_and_translate_manga_single_batch(
            pages_input,
            target_lang_name,
            series_context_hint=series_context_hint,
            req_id=req_id,
            progress_cb=progress_cb,
            **_fast_kw,
        )

    chunks = _split_pages_into_balanced_vision_batches(pages_input, MAX_MANGA_VISION_BATCH_PAGES)
    total_batches = len(chunks)
    api_log(
        f"MangaBatch({num_pages}p/{MANGA_TRANSLATOR_VERSION}) [req={req_id}] AUTO_MULTIBATCH -> "f"splitting into {total_batches} balanced batch(es): {[len(c) for c in chunks]}"
    )
    all_results: list[tuple[list[dict], str]] = []
    all_cv: list[list[dict]] = []
    merged_acc: list[set[int]] = [set() for _ in range(num_pages)]
    merged_degraded: list[bool] = [False] * num_pages
    has_any_acc = False
    any_succeeded = False
    page_offset = 0
    for b_idx, chunk_pages in enumerate(chunks, 1):
        p_start = page_offset + 1
        p_end = page_offset + len(chunk_pages)
        b_label = f"ชุดที่ {b_idx}/{total_batches} (หน้า {p_start}-{p_end})"
        if progress_cb is not None:
            try:
                await progress_cb(f"🔍 **1/3** กำลังหาช่องคำพูด ({b_label})...")
            except Exception:
                pass
        combined_prior_res = list(prior_chapter_results or []) + all_results
        combined_prior_deg = list(prior_chapter_degraded or []) + merged_degraded[:len(all_results)]
        carry_hint = _build_cross_batch_manga_carryover_hint(
            combined_prior_res, target_lang_name, degraded_flags=combined_prior_deg
        )
        base_ctx_no_dup = (
            re.split(r"(?:\A|\n\n)(?:Character names & codenames seen in earlier pages|Previous pages story context:)", series_context_hint, maxsplit=1)[0].strip()
            if prior_chapter_results
            else series_context_hint
        )
        chunk_ctx = (
            f"{base_ctx_no_dup[:1100]}\n\n{carry_hint}".strip()[:2000]
            if carry_hint
            else base_ctx_no_dup
        )
        async def _chunk_progress(txt: str, _lbl=b_label):
            if progress_cb is not None:
                await progress_cb(f"{_lbl}: {txt}")
        sub_req_id = f"{req_id}-b{b_idx}"
        _sub_kw = {"prefer_anchor_model": True} if (prefer_anchor_model and b_idx == 1) else {}
        c_res, c_cv, c_unavail = await _extract_and_translate_manga_single_batch(
            chunk_pages,
            target_lang_name,
            series_context_hint=chunk_ctx,
            req_id=sub_req_id,
            progress_cb=_chunk_progress,
            batch_label=b_label,
            **_sub_kw,
        )
        if not c_unavail and any(b or s for b, s in c_res):
            any_succeeded = True
        all_results.extend(c_res)
        all_cv.extend(c_cv)
        sub_acc = _LAST_BATCH_ACCOUNTED_BIDS.pop(sub_req_id, None)
        if sub_acc is not None:
            has_any_acc = True
            for loc_j, s_set in enumerate(sub_acc):
                if (page_offset + loc_j) < num_pages:
                    merged_acc[page_offset + loc_j] = s_set
        sub_deg = _LAST_BATCH_DEGRADED_PAGES.pop(sub_req_id, None)
        if sub_deg is not None:
            for loc_j, d_flag in enumerate(sub_deg):
                if (page_offset + loc_j) < num_pages:
                    merged_degraded[page_offset + loc_j] = bool(d_flag)
        page_offset += len(chunk_pages)
        if b_idx < total_batches:
            release_unused_memory()
    if has_any_acc:
        _LAST_BATCH_ACCOUNTED_BIDS[req_id] = merged_acc
    _LAST_BATCH_DEGRADED_PAGES[req_id] = merged_degraded
    return all_results, all_cv, (not any_succeeded)


async def _extract_and_translate_manga_single_batch(
    pages_input: list[tuple[bytes | str, str]],
    target_lang_name: str,
    series_context_hint: str = "",
    req_id: str = "",
    progress_cb=None,
    batch_label: str = "",
    prefer_anchor_model: bool = False,
) -> tuple[list[tuple[list[dict], str]], list[list[dict]], bool]:
    """
    Set-of-Mark (SoM) CV-Anchored Multi-Page Manga Batch Pipeline:
    1) Streams each page from `/tmp` (or raw `bytes`) 1-at-a-time to detect enclosed speech bubbles,
       border-gapped narration boxes, radial-line flash bubbles, colored UI section banners, pastel
       table row labels, and dark/light text blocks via vectorized OpenCV+NumPy and stamps
       high-contrast RED/WHITE/BLACK badges without keeping raw page buffers in RAM.
    2) Calls `MangaBatch` across:
       `gemini-3.5-flash-lite` -> `gemini-3.1-flash-lite` -> (newer >3.5 `flash-lite`)
       -> `gemma-4-31b-it` -> `gemma-4-26b-a4b-it`
       using shared `llm.py` catalog/cooldowns AND dynamic parallel hedging.
    3) Returns `(batch_results, cv_bubbles_per_page, is_service_unavailable)`.
    """
    num_pages = len(pages_input)
    if num_pages == 0:
        return [], [], False

    req_id = req_id or f"mb-{uuid.uuid4().hex[:6]}"

    async def _notify(stage_text: str):
        if progress_cb is not None:
            try:
                await progress_cb(stage_text)
            except Exception:
                pass

    if num_pages == 1:
        b, s, cv_list = await extract_and_translate_manga_bubbles(
            pages_input[0][0],
            pages_input[0][1],
            target_lang_name,
            series_context_hint=series_context_hint,
            req_id=req_id,
            progress_cb=progress_cb,
        )
        if _LAST_SINGLE_DEGRADED.pop(req_id, False):
            _LAST_BATCH_DEGRADED_PAGES[req_id] = [True]
        unavailable = req_id in _LAST_SINGLE_UNAVAILABLE
        _LAST_SINGLE_UNAVAILABLE.discard(req_id)
        return [(b, s)], [cv_list], unavailable

    from config import CF_ACCOUNT_ID, CF_API_TOKEN
    if not GEMINI_API_KEY and not OPENROUTER_API_KEY and not (CF_ACCOUNT_ID and CF_API_TOKEN):
        return [([], "") for _ in range(num_pages)], [[] for _ in range(num_pages)], True

    if num_pages >= 9:
        batch_dim, batch_q = 1024, 84
    elif num_pages >= 5:
        batch_dim, batch_q = 1280, 88
    else:
        batch_dim, batch_q = 1280, 90

    som_t0 = time.monotonic()
    b64_pages: list[tuple[str, str, int]] = []
    cv_bubbles_per_page: list[list[dict]] = []
    for page_src, fname in pages_input:
        b64_str, cv_bubbles = await asyncio.to_thread(
            _detect_page_bubbles_from_source_sync, page_src, batch_dim, batch_q
        )
        b64_pages.append((b64_str, fname, len(cv_bubbles)))
        cv_bubbles_per_page.append(cv_bubbles)

    total_cv = sum(len(c) for c in cv_bubbles_per_page)
    cv_elapsed = time.monotonic() - som_t0
    engine_tag = "cv2" if HAS_CV2 else "pil"
    per_page_cv_counts = [len(c) for c in cv_bubbles_per_page]
    api_log(
        f"MangaBatch({num_pages}p/{MANGA_TRANSLATOR_VERSION}) [req={req_id}] CV_DETECT ({engine_tag}/{MANGA_CV_VER}) -> "
        f"found {total_cv} enclosed bubble(s) across {num_pages} page(s) per_page={per_page_cv_counts} in {cv_elapsed:.2f}s"
    )
    await _notify(
        f"🌐 **2/3** เจอ `{total_cv}` ช่องคำพูด กำลังแปลอยู่นะคะ..."
    )

    mime_type = "image/jpeg"
    context_block = (
        f"\nSeries / Post Context & Character Roster (use accurate names & terms):\n{series_context_hint[:2000]}\n"
        if series_context_hint else ""
    )
    en_preserve_rule = _build_english_preservation_prompt_rule(target_lang_name)

    thai_batch_name_rule = (
        'When translating to Thai, ALWAYS write native Japanese character names (Kanji, Hiragana, and non-English Katakana) in Thai phonetic script inside `translated_text` (NEVER write native Japanese names in Romaji inside Thai dialogue, even if `speaker_or_note` uses Romaji!; render word-initial Japanese た・て・と [ta/te/to] with aspirated ท [ทะ/ทา, เท, โทะ/โท], NEVER ต, and つ [tsu] as สึ/ซึ), while English-origin Katakana codenames and aliases & system terms stay in clean English; place Thai kinship prefixes BEFORE the name (`<Name>姉`/`<Name>兄` -> `พี่<Name>`, NEVER `<Name>พี่`, NEVER duplicating both `พี่` and `เน่/เนะ`, and NEVER fusing `姉`/`兄` into `speaker_or_note` as part of the name!); '
        if target_lang_name.lower() == "thai" else ""
    )

    def _batch_instruction(page_total: int) -> str:
        return f"""
You are a professional Manga, Manhwa, and Comic Localizer.
You are given {page_total} sequential manga / character-profile page image(s) (labeled PAGE 1 to PAGE {page_total}).
Every enclosed speech bubble, rectangular narration/caption box, colored section banner, and table label has ALREADY been outlined in RED with a high-contrast RED/WHITE/BLACK NUMBERED BADGE (`1`, `2`, `3`, ...) at its top-right rim!
{context_block}
Analyze all {page_total} page(s) in sequence so character names, titles/ranks, pronouns, and ongoing story stay consistent across every page,
and translate EVERY SINGLE foreign-language (Japanese, Chinese, Korean, or English) speech bubble, narration/caption box, section banner, table header, and expression label on EVERY page into natural, idiomatic {target_lang_name}.

CRITICAL SET-OF-MARK (NUMBERED BADGE) & TRANSLATION RULES:
1. MANDATORY 1-TO-1 NUMBERED BADGE CHECKLIST (`bubble_id`):
  - Each page header lists the exact numbered badge IDs present on that page (`[1, 2, ..., K]`).
  - You MUST inspect and output an entry for EVERY SINGLE badge ID `1..K` on that page — NEVER skip a badge ID, NEVER merge two separate badges into one entry, and NEVER put text from a DIFFERENT bubble into another bubble's badge ID!
  - Double-check which exact RED/WHITE NUMBERED badge touches the bubble, banner, table label, or caption whose Japanese text you are reading before assigning `"bubble_id"`. White text inside a dark/black cloud or dark box belongs STRICTLY to that dark bubble's own badge ID — NEVER assign it to an adjacent white artwork, clothing, or object badge!
  - MANDATORY: Translate spoken speech bubbles, rectangular narration/caption boxes, AND EVERY badged Japanese section banner, table row header, and expression/detail label (e.g. `基本情報`, `年齢`, `身長`, `誕生日`, `所属`, `表情差分`, `通常`, `嬉`, `怒`, `哀`, `楽`, `照`, `能力`, `固有武器`, `必殺技`, `弱点・制約`, `武器・装備`, `デカい`)! Keep compact banner/table/expression labels concise (1-3 short words) so they fit cleanly inside the pill.
{en_preserve_rule}  - CRITICAL ANTI-DUPLICATE & ANTI-SFX BADGE RULE: If badge `k` outlines a character face, dark hair/head, body, clothing, hand, background art, OR pure decorative/motion sound-effect SFX (e.g. `ホワン`, `もぐ`, `ドス`, `バタ`, `ガサ`, `ムチッ`, `ザッ`, `シュゥゥ`, `グゥゥ`) with NO spoken dialogue or narration inside badge `k`, you MUST set `"should_translate": false`, `"source_text": ""`, `"translated_text": ""` — NEVER label SFX as `Narration` and NEVER copy or duplicate text from a neighboring bubble onto an empty face/body badge!
2. MANDATORY SECOND SWEEP FOR UNMARKED / UNBADGED DIALOGUE (`bubble_id: null`):
  - DO NOT stop after completing the numbered badge list `[1..K]`! CV detection only marks some bubbles — you MUST perform a second sweep across EVERY panel on EVERY page specifically looking for UNBADGED Japanese dialogue:
    * **Radial-line / spiky flash bubbles (`フラッシュ吹き出し`)** with open radiating lines and no closed oval rim;
    * **Border-gapped or overhanging rectangular narration/caption boxes** (e.g. `太った。`, time-skip or location captions);
    * **Tiny 1-2 character exclamation ovals** (e.g. `くっ`, `あっ`, `ん？`, `はっ`);
    * **Borderless spoken mumbles, white-outlined side-whispers, narration captions, or vocalized panting/sighs** written in clean dialogue font (e.g. `まずっ`, `パトロール中`, `たはは…`, `いらっしゃいませー`, `ハァ…`, `はぁー…っ`, `ぜぇ〜…`, `ふーっ` — translate panting/sighs crisply like `แฮ่ก...`, `เฮ้อ...`; make sure `box_2d` covers EVERY single character from the very first top character to the very last bottom character!).
  - For EACH unbadged Japanese dialogue/narration/whisper block found, add a SEPARATE entry with `"bubble_id": null`, `"should_translate": true`, transcribe `"source_text"`, and provide `"box_2d": [ymin, xmin, ymax, xmax]` (4 INTEGERS in `0..1000` tightly enclosing ONLY that Japanese text in its OWN panel — NEVER over faces, hands, or artwork!).
  - NEVER merge unbadged text from another panel into an earlier panel's badge, and NEVER repeat text that already belongs to a numbered badge into an extra `bubble_id: null` entry!
  - NEVER output non-vocal motion, impact, or background SFX / sound effects (e.g. ドーン, ザッ, シュゥゥ, モァァ, もぐ, ホワン, ガサ, グゥゥ, ドス, バタ, ガク, ムワァ, タプン, トスッ, ポスン, ムチッ, カチャッ, ガチャ, ぎゅっ, にま, べた, もじっ) as `box_2d`.
3. Accurate Speaker Attribution, Names & Visual Gender:
  - Identify the actual character speaking each bubble visually (follow the tail; never copy one character's name onto every bubble).
  - NEVER invent, guess, or borrow a character name from unrelated series or prompt examples! Only use a proper character name if it is explicitly written on the page (e.g. a nameplate/introduction box or spoken dialogue) or provided in Series / Post Context; otherwise label the speaker by visual role + gender (e.g. `Girl (female)`, `Boy (male)`, `Villain (male)`, `Talking Pig (male)`). Also note that a standalone nameplate box (e.g. a small vertical box next to a character showing their name + furigana) introduces THAT character — translate the nameplate as its own entry rather than attributing another character's speech bubble to it!
  - For generic/unnamed roles (e.g. Clerk, Store Owner, Student, Guard, Customer), ALWAYS tag their visually observed gender in `speaker_or_note` — e.g. `Clerk (female)`, `Store Owner (male)`, `Student (female)` — so downstream text proofreading NEVER flips their gender particle!
  - Spoken exclamations, mumbles, and whispers (`まずっ`, `くっ`, `あっ`, `ハァ…`, `ありゃ`) are DIALOGUE — attribute them to the speaking character (NEVER label spoken words as `SFX`).
  - Keep character names, titles/ranks, and faction names 100% consistent across ALL pages using accurate Japanese phonetics. {thai_batch_name_rule}preserve Japanese past tense (`〜た`/`〜てしまった`/`〜じまった`) strictly across page-turn flashback continuations.
  - Match pronouns and politeness particles strictly to each speaker's visual gender and setting: in Thai, visually female characters (including female clerks, subordinates, guards, and attendants) must use female/neutral endings (`ค่ะ`, `คะ`, `นะคะ`, `นะ`, `ล่ะ`, `สิ`) — NEVER use male `ครับ`/`ผม` unless the speaker is clearly drawn as male!
  - NEVER GUESS: if text is too small, blurred or cut off to read, set `"should_translate": false` with empty `source_text` and `translated_text`. Never invent words, names or plot. Copy artist and author names verbatim.
  - PURE TARGET LANGUAGE & FONT-SAFE OUTPUT: Write EVERY `translated_text` and `summary` purely in natural, correctly spelled {target_lang_name} using ONLY standard {target_lang_name} script and ASCII punctuation (`...`, `~`, `-`, `"`, `'`, `!`, `?`) — convert Japanese brackets `「」『』` into standard `"..."` quotes, with no emojis or heart/music symbols, and no mixed romanized syllables for Japanese interjections inside Thai (e.g. render `えへへ` as `เอะเฮะ`, `…っ!!` as `...อ๊ะ!!`, `コイツ` as `ไอ้หมอนี่`).
  - When translating to English, preserve Japanese honorifics attached directly with a hyphen and NO space (`-san`, `-kun`, `-chan`, `-sama`, `-sensei`, `-senpai`).
4. Return ONLY valid JSON matching this exact structure for all {page_total} page(s) (write `summary` in {target_lang_name}):
{{
  "pages": [
    {{
      "page_index": 1,
      "summary": "Brief 1-sentence scene context for Page 1 in {target_lang_name}",
      "bubbles": [
        {{
          "id": 1,
          "bubble_id": 1,
          "should_translate": true,
          "speaker_or_note": "Actual speaker name / Section Banner / Narration",
          "source_text": "Original Japanese text inside badge 1",
          "box_2d": null,
          "translated_text": "Natural {target_lang_name} translation"
        }}
      ]
    }}
  ]
}}
""".strip()

    manga_batch_instruction = _batch_instruction(num_pages)

    fallback_text_only_results = None

    try:
        parts = [{"text": manga_batch_instruction}]
        for idx, (b64_img, fname, cv_cnt) in enumerate(b64_pages, 1):
            if cv_cnt > 0:
                badge_ids_str = ", ".join(str(i) for i in range(1, cv_cnt + 1))
                badge_note = (
                    f"NUMBERED BADGES ON THIS PAGE: [{badge_ids_str}] "
                    "(account for EVERY badge ID strictly inside its own red outline; do NOT stop after the badges — "
                    "also scan every panel for unbadged radial flash bubbles, tiny exclamation ovals, gapped caption boxes, "
                    "or spoken side-whispers and emit them with bubble_id=null + box_2d)"
                )
            else:
                badge_note = "no numbered badges (scan every panel and use bubble_id=null + box_2d for all dialogue/captions/whispers)"
            parts.append({"text": f"=== PAGE {idx} ({fname} | {badge_note}) ==="})
            parts.append({"inlineData": {"mimeType": mime_type, "data": b64_img}})

        full_chain = (await _discover_manga_batch_models()) if GEMINI_API_KEY else []
        active_chain = [m for m in full_chain if not _is_gemini_model_on_cooldown(m[0])]
        if not active_chain and full_chain:
            active_chain = full_chain
        # Anchor Batch (Chapter 1, Pages 1-5): promote ALL healthy full-tier Flash models (3-flash-preview,
        # 3.8-flash, 3.6-flash) ahead of flash-lite so a 503 on preview still reads sharp ruby furigana!
        if prefer_anchor_model:
            _anchor_order = [m for m in (GEMINI_PREVIEW_MODEL, GEMINI_CODE_FLASH_MODEL, "gemini-3.6-flash") if m and not _is_gemini_model_on_cooldown(m)]
            if _anchor_order:
                _anchor_set = set(_anchor_order)
                _by_name = {m[0]: m for m in active_chain}
                _promoted = [_by_name[m] for m in _anchor_order if m in _by_name]
                if _promoted:
                    active_chain = _promoted + [m for m in active_chain if m[0] not in _anchor_set]

        per_call_timeout = min(85.0, 40.0 + (4.5 * num_pages))
        max_wall_budget = 180.0
        wall_start = time.monotonic()
        label_prefix = f"MangaBatch({num_pages}p)"
        hedge_delay_sec = (
            MANGA_BATCH_HEDGE_DELAY_SMALL_SEC
            if num_pages <= 4
            else MANGA_BATCH_HEDGE_DELAY_LARGE_SEC
        )

        start_idx = 0
        # Dynamic parallel hedge: race the first two models of the active chain
        if (
            len(active_chain) >= 2
            and not active_chain[0][1]
            and not active_chain[1][1]
        ):
            m1_id, m1_gemma = active_chain[0]
            m2_id, m2_gemma = active_chain[1]
            t1 = asyncio.create_task(
                _invoke_manga_batch_single_model(
                    m1_id, m1_gemma, parts, req_id, num_pages, batch_dim,
                    per_call_timeout, wall_start, max_wall_budget,
                    target_lang_name=target_lang_name,
                    total_cv=total_cv, notify_fn=_notify,
                )
            )
            done, _ = await asyncio.wait({t1}, timeout=hedge_delay_sec)
            if t1 in done:
                try:
                    res1, fb1 = t1.result()
                except Exception:
                    res1, fb1 = None, None
                if res1 is not None:
                    return res1, cv_bubbles_per_page, False
                if fb1 is not None and fallback_text_only_results is None:
                    fallback_text_only_results = fb1
                start_idx = 1
            else:
                api_log(
                    f"{label_prefix} [req={req_id}] HEDGE -> model={m1_id} >{hedge_delay_sec:.0f}s; "
                    f"racing {m2_id} in parallel"
                )
                await _notify("🌐 **2/3** ตอบช้าไปหน่อย กำลังเร่งแปลให้อีกทางนะคะ...")
                t2 = asyncio.create_task(
                    _invoke_manga_batch_single_model(
                        m2_id, m2_gemma, parts, req_id, num_pages, batch_dim,
                        per_call_timeout, wall_start, max_wall_budget,
                        target_lang_name=target_lang_name,
                        total_cv=total_cv, notify_fn=_notify,
                    )
                )
                tasks = {t1, t2}
                try:
                    while tasks:
                        done_set, pending_set = await asyncio.wait(
                            tasks, return_when=asyncio.FIRST_COMPLETED
                        )
                        for finished in done_set:
                            tasks.discard(finished)
                            try:
                                res_h, fb_h = finished.result()
                            except Exception:
                                res_h, fb_h = None, None
                            if res_h is not None:
                                for p_task in pending_set:
                                    p_task.cancel()
                                if pending_set:
                                    await asyncio.gather(*pending_set, return_exceptions=True)
                                return res_h, cv_bubbles_per_page, False
                            if fb_h is not None and fallback_text_only_results is None:
                                fallback_text_only_results = fb_h
                finally:
                    for p_task in tasks:
                        if not p_task.done():
                            p_task.cancel()
                    if tasks:
                        await asyncio.gather(*tasks, return_exceptions=True)
                start_idx = 2

        for offset_i, (model_id, is_gemma) in enumerate(active_chain[start_idx:]):
            if (max_wall_budget - (time.monotonic() - wall_start)) <= 10.0:
                break
            if start_idx > 0 or offset_i > 0:
                await _notify("🌐 **2/3** กำลังลองเปลี่ยนฝั่งแปลให้ใหม่นะคะ...")
            res_m, fb_m = await _invoke_manga_batch_single_model(
                model_id, is_gemma, parts, req_id, num_pages, batch_dim,
                per_call_timeout, wall_start, max_wall_budget,
                target_lang_name=target_lang_name,
                total_cv=total_cv, notify_fn=_notify,
            )
            if res_m is not None:
                return res_m, cv_bubbles_per_page, False
            if fb_m is not None and fallback_text_only_results is None:
                fallback_text_only_results = fb_m

        # Tier 2.5: Cloudflare Workers AI Gemma 4 (`@cf/google/gemma-4-26b-a4b-it`) Multi-Image Batch Failover
        # Runs before OpenRouter Nemotron because Gemma 4 26B reads Japanese Kanji/Furigana far more accurately.
        # Downscales SoM JPEGs to 960px (q=80) and splits >3 pages into 2-3 page sub-chunks so CF never times out!
        try:
            from config import CF_ACCOUNT_ID, CF_API_TOKEN, CF_VISION_MODEL
            if CF_ACCOUNT_ID and CF_API_TOKEN and num_pages <= 6:
                await _notify("🌐 **2/3** ฝั่ง Google ขัดข้องชั่วคราว กำลังสลับไปแปลผ่าน Cloudflare Gemma 4 ให้นะคะ...")
                cf_url = f"{HTTPS}api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/v1/chat/completions"
                cf_sub_chunks = _split_pages_into_balanced_vision_batches(
                    list(enumerate(b64_pages)), max_per_batch=3
                )
                cf_merged_results: list[tuple[list[dict], str]] = [([], "") for _ in range(num_pages)]
                cf_merged_acc: list[set[int]] = [set() for _ in range(num_pages)]
                cf_t0 = time.monotonic()
                sess_cf = get_http_session()
                cf_any_ok = False

                async def _run_cf_sub(sub_i: int, sub_entries: list) -> None:
                    nonlocal cf_any_ok
                    sub_n = len(sub_entries)
                    cf_content: list[dict] = []
                    for local_p, (orig_idx, (b64_i, fn_i, cv_c)) in enumerate(sub_entries, 1):
                        small_b64 = await asyncio.to_thread(_downscale_b64_jpeg_sync, b64_i, 960, 80)
                        cf_content.append({"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{small_b64}"}})
                        cf_content.append({"type": "text", "text": f"[Above: PAGE {local_p}/{sub_n} ({fn_i}, badges=1..{cv_c})]"})
                    sub_inst = _batch_instruction(sub_n)
                    cf_content.append({"type": "text", "text": sub_inst})
                    cf_payload = {
                        "model": CF_VISION_MODEL,
                        "messages": [
                            {"role": "system", "content": "Respond ONLY with the requested valid JSON object. Do NOT output thinking steps."},
                            {"role": "user", "content": cf_content},
                        ],
                        "temperature": 0.0,
                        "max_tokens": min(4096, max(2048, 1200 * sub_n)),
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                    sub_req_id = f"{req_id}-cf{sub_i}"
                    try:
                        async with sess_cf.post(
                            cf_url,
                            headers={"Authorization": f"Bearer {CF_API_TOKEN}", "Content-Type": "application/json"},
                            json=cf_payload,
                            timeout=aiohttp.ClientTimeout(total=45.0),
                        ) as cf_resp:
                            if cf_resp.status == 200:
                                cf_data = await cf_resp.json()
                                cf_raw = (((cf_data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                                if cf_raw:
                                    state.record_provider_call("cloudflare")
                                    sub_res = _parse_manga_pages_batch_json(
                                        cf_raw, sub_n, target_lang_name=target_lang_name, req_id=sub_req_id
                                    )
                                    sub_acc = _LAST_BATCH_ACCOUNTED_BIDS.pop(sub_req_id, None) or [set() for _ in range(sub_n)]
                                    for local_j, (orig_idx, _) in enumerate(sub_entries):
                                        if local_j < len(sub_res):
                                            cf_merged_results[orig_idx] = sub_res[local_j]
                                        if local_j < len(sub_acc):
                                            cf_merged_acc[orig_idx] = sub_acc[local_j]
                                    if any(b for b, _ in sub_res):
                                        cf_any_ok = True
                    except Exception as sub_err:
                        api_log(f"{label_prefix} [req={req_id}] Cloudflare sub-chunk {sub_i}/{len(cf_sub_chunks)} note ({type(sub_err).__name__})")

                await asyncio.gather(*(_run_cf_sub(i, e) for i, e in enumerate(cf_sub_chunks, 1)))

                if cf_any_ok:
                    cf_b = sum(len(b) for b, _ in cf_merged_results)
                    cf_anc = sum(
                        1 for bl, _ in cf_merged_results for b in bl
                        if b.get("bubble_id") is not None or (isinstance(b.get("box_2d"), list) and len(b["box_2d"]) == 4)
                    )
                    if cf_b > 0 and cf_anc > 0:
                        if req_id:
                            _LAST_BATCH_ACCOUNTED_BIDS[req_id] = cf_merged_acc
                            _LAST_BATCH_DEGRADED_PAGES[req_id] = [False] * num_pages
                        api_log(
                            f"{label_prefix}/{MANGA_TRANSLATOR_VERSION} [req={req_id}] RESPONSE -> "
                            f"model=cf/{CF_VISION_MODEL} HTTP 200 OK ({time.monotonic() - cf_t0:.2f}s, "
                            f"{cf_b} bubbles, sub_chunks={len(cf_sub_chunks)})"
                        )
                        return cf_merged_results, cv_bubbles_per_page, False
        except Exception as cf_err:
            api_log(f"{label_prefix} [req={req_id}] Cloudflare batch fallback note ({type(cf_err).__name__})")

        # Emergency Multi-Page Fallback via OpenRouter (`nvidia/nemotron-3.5-super-vl:free`, 1M ctx)
        # Fires ONLY when Google AI Studio AND Cloudflare Gemma 4 fail/timeout
        if (
            OPENROUTER_API_KEY
            and OPENROUTER_MANGA_MODEL
            and time.time() >= getattr(state, "openrouter_manga_cooldown_until", 0.0)
        ):
            await _notify("🌐 **2/3** ฝั่ง Google ขัดข้องชั่วคราว กำลังสลับไปแปลผ่าน OpenRouter ให้แทนนะคะ...")
            or_timeout = min(85.0, max(45.0, per_call_timeout))
            or_max_tokens = min(16384, max(4096, 1600 * num_pages))
            api_log(
                f"{label_prefix} [req={req_id}] REQUEST -> OpenRouter model={OPENROUTER_MANGA_MODEL} "
                f"(timeout={int(or_timeout)}s, dim={batch_dim}px)"
            )
            or_t0 = time.monotonic()

            async def _on_or_hb_tick(m_id: str, el: float):
                await _notify(
                    f"🌐 **2/3** กำลังแปลผ่าน OpenRouter (`{el:.0f}s`)..."
                )

            hb_or = asyncio.create_task(
                _waiting_heartbeat_logger(
                    req_id,
                    label_prefix,
                    OPENROUTER_MANGA_MODEL,
                    interval_sec=15.0,
                    on_tick=_on_or_hb_tick,
                )
            )
            try:
                raw_or_json = await call_openrouter_multi_image_manga_batch(
                    b64_pages,
                    manga_batch_instruction,
                    mime_type=mime_type,
                    timeout_sec=or_timeout,
                    max_tokens=or_max_tokens,
                    purpose=f"{label_prefix} [req={req_id}]",
                )
            finally:
                hb_or.cancel()
                try:
                    await hb_or
                except Exception:
                    pass

            if raw_or_json:
                or_elapsed = time.monotonic() - or_t0
                or_results = _parse_manga_pages_batch_json(
                    raw_or_json, num_pages, target_lang_name=target_lang_name, req_id=req_id
                )
                total_b = sum(len(b) for b, _ in or_results)
                total_anchored = sum(
                    1 for b_list, _ in or_results for b in b_list
                    if (b.get("bubble_id") is not None)
                    or (isinstance(b.get("box_2d"), list) and len(b["box_2d"]) == 4)
                )
                if total_b > 0 and total_anchored > 0:
                    matched_som = sum(
                        1 for b_list, _ in or_results for b in b_list
                        if b.get("bubble_id") is not None
                    )
                    per_page_llm = [len(b_list) for b_list, _ in or_results]
                    api_log(
                        f"{label_prefix}/{MANGA_TRANSLATOR_VERSION} [req={req_id}] RESPONSE -> "
                        f"model={OPENROUTER_MANGA_MODEL} HTTP 200 OK ({or_elapsed:.2f}s, "
                        f"{total_b} bubbles: {matched_som} SoM-anchored, {total_anchored - matched_som} box_2d, per_page={per_page_llm})"
                    )
                    if req_id:
                        _LAST_BATCH_DEGRADED_PAGES[req_id] = [True] * num_pages
                    return or_results, cv_bubbles_per_page, False
                if total_b > 0 and fallback_text_only_results is None:
                    fallback_text_only_results = or_results
    finally:
        b64_pages.clear()

    if fallback_text_only_results is not None:
        return fallback_text_only_results, cv_bubbles_per_page, False

    api_log(f"MangaBatch({num_pages}p) [req={req_id}] EXHAUSTED -> all models unavailable/timed out")
    return [([], "") for _ in range(num_pages)], cv_bubbles_per_page, True


async def extract_and_translate_manga_bubbles(
    page_source: bytes | str,
    filename: str,
    target_lang_name: str,
    series_context_hint: str = "",
    req_id: str = "",
    progress_cb=None,
) -> tuple[list[dict], str, list[dict]]:
    req_id = req_id or f"ms-{uuid.uuid4().hex[:6]}"
    cv_t0 = time.monotonic()
    b64_img, cv_bubbles = await asyncio.to_thread(
        _detect_page_bubbles_from_source_sync, page_source, 1280, 90
    )
    cv_el = time.monotonic() - cv_t0
    if not b64_img:
        return [], "", cv_bubbles

    if progress_cb is not None:
        try:
            await progress_cb(
                f"🌐 **2/3** เจอ `{len(cv_bubbles)}` ช่องคำพูด กำลังแปลอยู่นะคะ..."
            )
        except Exception:
            pass

    mime_type = "image/jpeg"
    context_block = (
        f"\nSeries / Post Context & Character Roster:\n{series_context_hint[:2000]}\n"
        if series_context_hint else ""
    )
    if cv_bubbles:
        badge_ids_str = ", ".join(str(i) for i in range(1, len(cv_bubbles) + 1))
        badge_note = (
            f"RED/WHITE NUMBERED BADGES ON THIS PAGE: [{badge_ids_str}] "
            "(account for EVERY badge ID strictly inside its own red outline; do NOT stop after the badges — "
            "also scan every panel for unbadged radial flash bubbles, tiny exclamation ovals, gapped caption boxes, "
            "or spoken side-whispers and emit them with bubble_id=null + box_2d!)"
        )
    else:
        badge_note = "no numbered badges (scan every panel and use bubble_id=null + box_2d for all dialogue/captions/whispers)"

    en_preserve_rule = _build_english_preservation_prompt_rule(target_lang_name)

    thai_single_name_rule = (
        " (when translating to Thai, ALWAYS write native Japanese character names in Thai phonetic script inside `translated_text`, NEVER in Romaji even if `speaker_or_note` uses Romaji, while keeping English-origin Katakana codenames and aliases in clean English; render word-initial Japanese た・て・と [ta/te/to] with aspirated ท [ทะ/ทา, เท, โทะ/โท], NEVER ต, and つ [tsu] as สึ/ซึ); match Thai politeness/gender particles strictly to each speaker's visual gender (`ค่ะ`/`คะ`/`นะคะ` for visually female characters, never `ครับ`/`ผม` unless visually male)."
        if target_lang_name.lower() == "thai" else "."
    )

    manga_system_instruction = f"""
You are a professional Manga, Manhwa, and Comic Localizer.
This page has {badge_note}.
{context_block}
Translate EVERY SINGLE foreign-language (Japanese, Chinese, Korean, or English) speech bubble, narration/caption box, section banner, table header, and expression label on this page into natural, idiomatic {target_lang_name}.

CRITICAL SET-OF-MARK (NUMBERED BADGE) & TRANSLATION RULES:
1. MANDATORY 1-TO-1 NUMBERED BADGE CHECKLIST (`bubble_id`):
  - Output an entry for EVERY SINGLE badge ID listed above — NEVER skip a badge ID, NEVER merge two separate badges, and NEVER put text from a different bubble into another bubble's badge ID! White text inside a dark/black cloud or dark box belongs STRICTLY to that dark bubble's own badge ID — NEVER assign it to an adjacent white artwork, clothing, or object badge!
  - MANDATORY: Translate spoken speech bubbles, rectangular narration/caption boxes, AND EVERY badged Japanese section banner, table row header, and expression/detail label (e.g. `基本情報`, `年齢`, `身長`, `誕生日`, `所属`, `表情差分`, `通常`, `嬉`, `怒`, `哀`, `楽`, `照`, `能力`, `固有武器`, `必殺技`, `弱点・制約`, `武器・装備`, `デカい`)! Keep compact banner/table/expression labels concise (1-3 short words) so they fit cleanly inside the pill.
{en_preserve_rule}  - CRITICAL ANTI-DUPLICATE & ANTI-SFX BADGE RULE: If badge `k` outlines a character face, dark hair/head, body, clothing, hand, background art, OR pure decorative/motion sound-effect SFX (e.g. `ホワン`, `もぐ`, `ドス`, `バタ`, `ガサ`, `ムチッ`, `ザッ`, `シュゥゥ`, `グゥゥ`) with NO spoken dialogue or narration inside it, set `"should_translate": false`, `"source_text": ""`, `"translated_text": ""` — NEVER label SFX as `Narration` and NEVER copy text from a nearby bubble onto an empty face/body badge!
2. MANDATORY SECOND SWEEP FOR UNMARKED / UNBADGED DIALOGUE (`bubble_id: null`):
  - DO NOT stop after completing the numbered badge list! Perform a second sweep across EVERY panel specifically looking for UNBADGED Japanese dialogue:
    * **Radial-line / spiky flash bubbles (`フラッシュ吹き出し`)** with open radiating lines and no closed oval rim;
    * **Border-gapped or overhanging rectangular narration/caption boxes** (e.g. `太った。`, time-skip or location captions);
    * **Tiny 1-2 character exclamation ovals** (e.g. `くっ`, `あっ`, `ん？`, `はっ`);
    * **Borderless spoken mumbles, white-outlined side-whispers, narration captions, or vocalized panting/sighs** written in clean dialogue font (e.g. `まずっ`, `パトロール中`, `たはは…`, `いらっしゃいませー`, `ハァ…`, `はぁー…っ`, `ぜぇ〜…`, `ふーっ` — translate panting/sighs crisply like `แฮ่ก...`, `เฮ้อ...`; make sure `box_2d` covers EVERY single character from the very first top character to the very last bottom character!).
  - For EACH unbadged Japanese dialogue/narration/whisper/profile block found, output a SEPARATE entry with `"bubble_id": null`, `"should_translate": true`, `"source_text"`, and `"box_2d": [ymin, xmin, ymax, xmax]` (4 INTEGERS in `0..1000` tightly enclosing ONLY the Japanese text in its own panel — NEVER over faces, hands, or artwork!).
  - NEVER concatenate or repeat text that already belongs to numbered badges into an extra `bubble_id: null` summary entry, and NEVER shift a banner/title onto an adjacent paragraph's badge ID.
  - NEVER output non-vocal motion, impact, or background SFX / sound effects (e.g. ドーン, ザッ, シュゥゥ, モァァ, もぐ, ホワン, ガサ, グゥゥ, ドス, バタ, ガク, ムワァ, タプン, トスッ, ポスン, ムチッ, カチャッ, ガチャ, ぎゅっ, にま, べた, もじっ) as `box_2d`.
3. Accurate Speaker Attribution, Names & Visual Gender:
  - Identify the actual speaker visually; NEVER invent or borrow a character name from unrelated series or prompt examples (only use a proper name if explicitly written on the page or provided in Series / Post Context; otherwise use visual role + gender such as `Girl (female)`, `Clerk (female)`, `Store Owner (male)`, `Villain (male)`); attribute spoken whispers/exclamations (`まずっ`, `くっ`, `あっ`, `ハァ…`) to the speaking character (NEVER label them `SFX`); keep character names and franchise-specific terms consistent using accurate Japanese phonetics{thai_single_name_rule}
  - NEVER GUESS: if text is too small, blurred or cut off to read, set `"should_translate": false` with empty `source_text` and `translated_text`. Never invent words, names or plot. Copy artist and author names verbatim.
  - PURE TARGET LANGUAGE & FONT-SAFE OUTPUT: Write EVERY `translated_text` and `summary` purely in natural, correctly spelled {target_lang_name} using ONLY standard {target_lang_name} script and ASCII punctuation (`...`, `~`, `-`, `"`, `'`, `!`, `?`) — convert Japanese brackets `「」『』` into standard `"..."` quotes, with no emojis or heart/music symbols, and no mixed romanized syllables for Japanese interjections inside Thai (e.g. render `えへへ` as `เอะเฮะ`, `…っ!!` as `...อ๊ะ!!`, `コイツ` as `ไอ้หมอนี่`).
4. Return ONLY valid JSON matching this exact structure (write `summary` in {target_lang_name}):
{{
  "summary": "Brief 1-sentence scene context in {target_lang_name}",
  "bubbles": [
    {{
      "id": 1,
      "bubble_id": 1,
      "should_translate": true,
      "speaker_or_note": "Actual speaker name / Section Banner / Narration",
      "source_text": "Original Japanese text inside badge 1",
      "box_2d": null,
      "translated_text": "Natural {target_lang_name} translation"
    }}
  ]
}}
""".strip()

    valid_cv_ids = {int(c["bubble_id"]) for c in cv_bubbles if c.get("bubble_id") is not None}

    def _evaluate_grounding_quality(cand_bubbles: list[dict]) -> tuple[int, float, float]:
        """
        Scores how well `cand_bubbles` can actually be rendered onto the image:
        Returns `(anchored_count, anchored_char_ratio, composite_score)`.
        Prevents accepting a fallback output where a long bio paragraph was dumped into an
        unanchored `bubble_id: null` + `box_2d: null` entry (which prints in chat but drops from image!).
        """
        if not cand_bubbles:
            return 0, 0.0, 0.0
        total_chars = 0
        anchored_chars = 0
        anchored_cnt = 0
        used_bids: set[int] = set()
        for b in cand_bubbles:
            tr = (b.get("translated_text") or "").strip()
            ch_len = max(1, len(tr))
            total_chars += ch_len
            bid = b.get("bubble_id")
            box = b.get("box_2d")
            has_valid_bid = (bid is not None) and (int(bid) in valid_cv_ids) and (int(bid) not in used_bids)
            has_valid_box = isinstance(box, list) and len(box) == 4
            if has_valid_bid:
                used_bids.add(int(bid))
                anchored_cnt += 1
                anchored_chars += ch_len
            elif has_valid_box:
                anchored_cnt += 1
                anchored_chars += ch_len
        char_ratio = anchored_chars / float(max(1, total_chars))
        count_ratio = anchored_cnt / float(max(1, len(cand_bubbles)))
        score = (char_ratio * 0.70) + (count_ratio * 0.30)
        return anchored_cnt, char_ratio, score

    best_candidate: tuple[float, list[dict], str, str] | None = None

    def _consider_candidate(tier_label: str, cand_bubbles: list[dict], cand_summary: str) -> bool:
        nonlocal best_candidate
        anc_cnt, char_ratio, score = _evaluate_grounding_quality(cand_bubbles)
        if best_candidate is None or score > best_candidate[0]:
            best_candidate = (score, cand_bubbles, cand_summary, tier_label)
        # Accept immediately when anchored text covers >= 70% of all translated characters
        if anc_cnt > 0 and char_ratio >= 0.70:
            api_log(
                f"MangaSingle [req={req_id}] RESPONSE -> {tier_label} OK "
                f"({anc_cnt}/{len(cand_bubbles)} anchored, {int(round(char_ratio * 100))}% text grounded)"
            )
            return True
        if cand_bubbles:
            api_log(
                f"MangaSingle [req={req_id}] {tier_label} partial grounding "
                f"({anc_cnt}/{len(cand_bubbles)} anchored, {int(round(char_ratio * 100))}% text); trying next tier"
            )
        return False

    splash_summary: str | None = None
    if GEMINI_API_KEY:
        api_log(
            f"MangaSingle/{MANGA_TRANSLATOR_VERSION} [req={req_id}] REQUEST -> Tier 1 Gemini ({filename}, {len(cv_bubbles)} CV bubbles, "
            f"engine={'cv2' if HAS_CV2 else 'pil'}, cv={cv_el:.2f}s)"
        )
        gemini_payload = {
            "contents": [
                {
                    "parts": [
                        {"text": manga_system_instruction},
                        {"inlineData": {"mimeType": mime_type, "data": b64_img}},
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
                "responseSchema": MANGA_SINGLE_SOM_SCHEMA,
                "thinkingConfig": {"thinkingLevel": "LOW"},
            },
        }
        try:
            data = await call_gemini_generate_content_self_healing(
                gemini_payload,
                timeout_sec=35,
                purpose=f"MangaSingle[{req_id}]",
                max_models=4,
                preferred_models=["gemini-3.5-flash-lite", "gemini-3-flash-preview", "gemini-3.6-flash", "gemini-3.1-flash-lite"],
            )
            if data:
                parts = (
                    ((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
                )
                raw_json_str = "".join(
                    p.get("text", "") for p in parts if p.get("text") and not p.get("thought", False)
                ).strip()
                bubbles, summary = _parse_manga_bubbles_json(
                    raw_json_str, target_lang_name=target_lang_name
                )
                if bubbles and _consider_candidate("Tier 1 Gemini", bubbles, summary):
                    return bubbles, summary, cv_bubbles
                if (not bubbles) and raw_json_str and '"bubbles"' in raw_json_str:
                    try:
                        _raw_obj = json.loads(raw_json_str)
                        if isinstance(_raw_obj, dict) and isinstance(_raw_obj.get("bubbles"), list):
                            api_log(f"MangaSingle [req={req_id}] RESPONSE -> Tier 1 Gemini confirmed 0 dialogue bubbles (splash/art page)")
                            if len(cv_bubbles) < 3:
                                return [], summary, cv_bubbles
                            splash_summary = summary
                    except Exception:
                        pass
        except Exception as e:
            api_log(f"MangaSingle [req={req_id}] Tier 1 Gemini warning ({type(e).__name__}): {e}")

    try:
        gemma_content = await call_gemma_ai_studio_vision(
            manga_system_instruction,
            mime_type,
            b64_img,
            response_mime_type="application/json",
            max_output_tokens=8192,
            timeout_sec=35,
            purpose=f"MangaSingle[{req_id}]",
        )
        if gemma_content:
            bubbles, summary = _parse_manga_bubbles_json(
                gemma_content, target_lang_name=target_lang_name
            )
            if bubbles and _consider_candidate("Tier 2 AI Studio Gemma 4", bubbles, summary):
                return bubbles, summary, cv_bubbles
    except Exception as e:
        api_log(f"MangaSingle [req={req_id}] Tier 2 AI Studio Gemma 4 warning: {e}")

    # Several badges but Gemini saw no dialogue: one more tier had its say, accept the splash page
    if splash_summary is not None and best_candidate is None:
        return [], splash_summary, cv_bubbles

    # Tier 3: Cloudflare Gemma 4 Vision (fast & reliable single-page failover ahead of OpenRouter)
    try:
        cf_content = await call_cloudflare_vision_chat(
            manga_system_instruction,
            mime_type,
            b64_img,
            max_tokens=4096,
            purpose=f"MangaSingleCF[{req_id}]",
        )
        if cf_content:
            bubbles, summary = _parse_manga_bubbles_json(
                cf_content, target_lang_name=target_lang_name
            )
            if bubbles and _consider_candidate("Tier 3 Cloudflare Gemma 4", bubbles, summary):
                return bubbles, summary, cv_bubbles
    except Exception as e:
        api_log(f"MangaSingle [req={req_id}] Tier 3 Cloudflare Gemma 4 warning: {e}")

    # Tier 3.5: OpenRouter Vision Fallback (`nvidia/nemotron-3.5-super-vl:free`)
    if (
        OPENROUTER_API_KEY
        and OPENROUTER_MANGA_MODEL
        and time.time() >= getattr(state, "openrouter_manga_cooldown_until", 0.0)
    ):
        try:
            or_content = await call_openrouter_multi_image_manga_batch(
                [(b64_img, filename, len(cv_bubbles))],
                manga_system_instruction,
                mime_type=mime_type,
                timeout_sec=45.0,
                max_tokens=4096,
                purpose=f"MangaSingleOpenRouter[{req_id}]",
            )
            if or_content:
                bubbles, summary = _parse_manga_bubbles_json(
                    or_content, target_lang_name=target_lang_name
                )
                if bubbles and cv_bubbles:
                    # v17.37: Dedupe & cap Nemotron fallback strictly to valid CV badges when CV detected bubbles
                    _or_seen_src: set[str] = set()
                    _or_clean: list[dict] = []
                    for _ob in bubbles:
                        _ob_bid = _ob.get("bubble_id")
                        if _ob_bid is None or int(_ob_bid) not in valid_cv_ids:
                            continue
                        _ob_sk = re.sub(r"[\s…\.!！?？—―\-]+", "", (_ob.get("source_text") or "").strip())
                        if len(_ob_sk) >= 4 and _ob_sk in _or_seen_src:
                            continue
                        if _ob_sk:
                            _or_seen_src.add(_ob_sk)
                        _or_clean.append(_ob)
                    bubbles = _or_clean
                if bubbles and _consider_candidate("Tier 3.5 OpenRouter Nemotron", bubbles, summary):
                    if req_id:
                        if len(_LAST_SINGLE_DEGRADED) > 64:
                            _LAST_SINGLE_DEGRADED.clear()
                        _LAST_SINGLE_DEGRADED[req_id] = True
                    return bubbles, summary, cv_bubbles
        except Exception as e:
            api_log(f"MangaSingle [req={req_id}] Tier 3.5 OpenRouter warning: {e}")

    # Tier 4: Groq Qwen 3.8 27B Vision (`qwen/qwen3.8-27b`)
    if GROQ_API_KEY:
        try:
            gq_content = await call_groq_vision_chat(
                manga_system_instruction,
                mime_type,
                b64_img,
                max_tokens=4096,
                timeout_sec=25,
                purpose=f"MangaSingle[{req_id}]",
            )
            if gq_content:
                bubbles, summary = _parse_manga_bubbles_json(
                    gq_content, target_lang_name=target_lang_name
                )
                if bubbles and _consider_candidate("Tier 4 Groq Qwen", bubbles, summary):
                    return bubbles, summary, cv_bubbles
        except Exception as e:
            api_log(f"MangaSingle [req={req_id}] Tier 4 Groq Qwen warning: {e}")

    # Tier 5: Cloudflare Qwen 3.8 27B Vision (`@cf/qwen/qwen3.8-27b`, `reasoning_effort="low"`)
    try:
        cfq_content = await call_cloudflare_vision_fallback_qwen(
            manga_system_instruction,
            mime_type,
            b64_img,
            max_tokens=4096,
            purpose=f"MangaSingleCFQwen[{req_id}]",
            timeout_sec=30,
        )
        if cfq_content:
            bubbles, summary = _parse_manga_bubbles_json(
                cfq_content, target_lang_name=target_lang_name
            )
            if bubbles and _consider_candidate("Tier 5 Cloudflare Qwen", bubbles, summary):
                return bubbles, summary, cv_bubbles
    except Exception as e:
        api_log(f"MangaSingle [req={req_id}] Tier 5 Cloudflare Qwen warning: {e}")

    if best_candidate is not None:
        b_score, b_bubs, b_sum, b_tier = best_candidate
        if req_id and any(k in b_tier for k in ("OpenRouter", "Nemotron", "Qwen")):
            if len(_LAST_SINGLE_DEGRADED) > 64:
                _LAST_SINGLE_DEGRADED.clear()
            _LAST_SINGLE_DEGRADED[req_id] = True
        api_log(
            f"MangaSingle [req={req_id}] RESPONSE -> Best available fallback ({b_tier}, "
            f"{len(b_bubs)} bubbles, grounding={b_score:.2f})"
        )
        return b_bubs, b_sum, cv_bubbles

    if len(_LAST_SINGLE_UNAVAILABLE) > 64:
        _LAST_SINGLE_UNAVAILABLE.clear()
    _LAST_SINGLE_UNAVAILABLE.add(req_id)
    return [], "", cv_bubbles


async def _extract_tail_tweet_from_embed_meta(
    embed_meta_sections: list[str],
    msg,
    ref_msg,
) -> tuple[str, str]:
    """
    Extracts `(screen_name, tail_tweet_id)` when an X/Twitter thread hit the 6-part
    summary cap (`[Part 6/6 — https://x.com/<user>/status/<id> ...]`), so manga translation
    can seamlessly continue fetching Parts 7..12 without re-downloading Parts 1..6.
    """
    joined = "\n".join(embed_meta_sections or [])
    part_matches = re.findall(
        r"\[Part\s+(\d+)/(\d+)\s+—\s+https?://(?:www\.|mobile\.)?(?:x\.com|twitter\.com)/([^/\s]+)/status/(\d+)",
        joined,
        flags=re.IGNORECASE,
    )
    if part_matches:
        last_num, total_num, handle, tid = part_matches[-1]
        if int(last_num) >= 6:
            return handle, tid
    return "", ""


def _extract_root_tweet_id_from_embed_meta(embed_meta_sections: list[str]) -> str:
    """Extracts Part 1's root status ID from cached thread metadata as a conversation_id fallback."""
    joined = "\n".join(embed_meta_sections or [])
    m = re.search(
        r"https?://(?:www\.|mobile\.)?(?:x\.com|twitter\.com)/[^/\s]+/status/(\d+)",
        joined,
        flags=re.IGNORECASE,
    )
    return m.group(1) if m else ""


_VERIFIED_ROSTER_FURI_RE = re.compile(r"[\u4E00-\u9FFF]{1,4}\s*[（(][\u3041-\u3096\u30A1-\u30FAー]{2,10}[）)]")


def _extract_verified_visual_roster_from_cached_ocr(cached_ocr: str) -> str:
    """Extracts a verified Gemini Tier 1 `[Verified Full-Thread Character Roster]` strictly when it has >=1 confirmed `<Kanji>(<kana>)` furigana pair."""
    if not cached_ocr or "[VisionFallback: non_gemini]" in cached_ocr:
        return ""
    m_verified = re.search(
        r"\[Verified Full-Thread Character Roster[^\]]*\]:\s*([\s\S]{0,950}?)(?=\n\n---|\Z)",
        cached_ocr,
    )
    if not m_verified:
        return ""
    roster_txt = m_verified.group(1).strip()
    if not _VERIFIED_ROSTER_FURI_RE.search(roster_txt):
        return ""
    return roster_txt[:820]


_ROSTER_KATA_EN_PAIR_RE = re.compile(
    r"([\u30A1-\u30FA\u30FC]{4,16})\s*/\s*([A-Z][A-Za-z0-9\s\-']{2,26})(?=[\s*:/|\n]|$)"
)
_ROSTER_EN_NON_CODENAME = frozenset({"unknown", "unconfirmed", "series", "title", "author", "artist", "character", "protagonist", "narration", "none"})


def _extract_verified_en_codenames_from_roster(roster_txt: str) -> dict[str, str]:
    """Extracts verified `Katakana / English` codename pairs from a Gemini Tier 1 character roster."""
    if not roster_txt:
        return {}
    out: dict[str, str] = {}
    for kt, en in _ROSTER_KATA_EN_PAIR_RE.findall(roster_txt):
        en_c = en.strip(" *:-'\"").strip()
        if len(en_c) >= 4 and en_c.lower() not in _ROSTER_EN_NON_CODENAME and not any(w.lower() in _ROSTER_EN_NON_CODENAME for w in en_c.split()):
            out.setdefault(kt, en_c)
    return out


async def process_manga_translation_request(ctx_or_message, user_prompt: str):
    """
    Translates 1 to 48 manga pages (up to 12-part X threads; 6-page Vision batches at
    1120px/1280px; progressive 10-page Discord delivery with cross-chapter glossary carryover
    and per-chapter `/tmp` + RAM cleanup).
    """
    from media_context import (
        _normalize_image_dedup_key,
        resolve_referenced_message,
        collect_embedded_images_and_metadata,
        fetch_x_thread_continuation_after_part_async,
    )
    from image_engine import _send_or_reply, send_chunked_response

    msg = ctx_or_message.message if hasattr(ctx_or_message, "message") else ctx_or_message
    channel = ctx_or_message.channel
    if not has_active_turn_trace():
        _trace_hint = (user_prompt or getattr(msg, "content", "") or "manga_translate").strip()
        begin_turn_trace(getattr(channel, "id", None), _trace_hint[:240], kind="manga")
    ref_msg = await resolve_referenced_message(msg) if getattr(msg, "reference", None) else None

    job_dir = ""
    req_id = ""
    disk_pages: list[tuple[str, str]] = []
    embed_meta_sections: list[str] = []
    cv_bubbles_per_page: list[list[dict]] = []
    discord_files: list[discord.File] = []

    try:
        job_seed_id = f"mjob-{uuid.uuid4().hex[:6]}"
        cached_hit = None
        for candidate_m in (msg, ref_msg):
            m_id = getattr(candidate_m, "id", 0) if candidate_m is not None else 0
            if m_id:
                cached_hit = await asyncio.to_thread(load_temp_image_cache, m_id)
                if cached_hit:
                    break

        if cached_hit:
            raw_pages, embed_meta_sections = cached_hit
            raw_pages = raw_pages[:MAX_MANGA_BATCH_PAGES]
            job_dir, disk_pages = await asyncio.to_thread(_spill_pages_to_job_dir_sync, raw_pages, job_seed_id)
            raw_pages.clear()
            api_log(f"MangaCache HIT -> streamed {len(disk_pages)} page(s) to job /tmp (skipped re-download)")

            tail_handle, tail_tid = await _extract_tail_tweet_from_embed_meta(embed_meta_sections, msg, ref_msg)
            if tail_tid and len(disk_pages) < MAX_MANGA_BATCH_PAGES:
                existing_keys: set[str] = set()
                for _, fn in disk_pages:
                    stem = os.path.splitext(fn)[0]
                    if stem:
                        existing_keys.add(f"twimg:{stem}")
                        existing_keys.add(_normalize_image_dedup_key(fn))
                root_tid = _extract_root_tweet_id_from_embed_meta(embed_meta_sections)
                extra_imgs, extra_meta = await fetch_x_thread_continuation_after_part_async(
                    tail_handle,
                    tail_tid,
                    existing_dedup_keys=existing_keys,
                    max_extra_parts=6,
                    max_extra_images=MAX_MANGA_BATCH_PAGES - len(disk_pages),
                    root_tweet_id=root_tid,
                )
                if extra_imgs:
                    start_idx = len(disk_pages) + 1
                    for offset_i, (eb, efn, _) in enumerate(extra_imgs):
                        p_path = await asyncio.to_thread(
                            _write_manga_page_to_job_dir_sync, job_dir, start_idx + offset_i, eb
                        )
                        disk_pages.append((p_path, efn))
                    extra_imgs.clear()
                    if extra_meta:
                        embed_meta_sections = list(embed_meta_sections) + extra_meta
                    api_log(
                        f"MangaThreadExtend -> appended {len(disk_pages) - start_idx + 1} extra page(s) "
                        f"from Parts 7..12 (total={len(disk_pages)} pages)"
                    )
        else:
            image_attachments = [
                a for a in (getattr(msg, "attachments", None) or [])
                if a.filename.lower().endswith(IMAGE_EXTENSIONS)
            ]
            if not image_attachments and ref_msg:
                image_attachments = [
                    a for a in ref_msg.attachments
                    if a.filename.lower().endswith(IMAGE_EXTENSIONS)
                ]

            if image_attachments:
                job_dir = await asyncio.to_thread(_create_manga_job_dir_sync, job_seed_id)
                for p_i, att in enumerate(image_attachments[:MAX_MANGA_BATCH_PAGES], 1):
                    raw_b = await att.read()
                    p_path = await asyncio.to_thread(_write_manga_page_to_job_dir_sync, job_dir, p_i, raw_b)
                    disk_pages.append((p_path, att.filename))
                    raw_b = None
                image_attachments.clear()

            if not disk_pages:
                embedded_imgs, embed_meta_sections, _ = await collect_embedded_images_and_metadata(
                    msg, ref_msg=ref_msg, max_images=MAX_MANGA_BATCH_PAGES, max_parts=12
                )
                if embedded_imgs:
                    raw_embed_pairs = [(emb_bytes, emb_fname) for emb_bytes, emb_fname, _ in embedded_imgs[:MAX_MANGA_BATCH_PAGES]]
                    embedded_imgs.clear()
                    job_dir, disk_pages = await asyncio.to_thread(_spill_pages_to_job_dir_sync, raw_embed_pairs, job_seed_id)
                    raw_embed_pairs.clear()

        if not disk_pages:
            await channel.send(
                "ถ้าไม่แนบรูปหน้ามังงะหรือวางลิงก์ (X/Twitter, Pixiv/phixiv หรือลิงก์รูปภาพ) มาด้วย ฉันก็ช่วยแปลให้ไม่ได้นะคะ "
                "แนบหลายหน้าพร้อมกันได้เลย เช่น พิมพ์ `!manga en` หรือ `!manga th` ค่ะ"
            )
            return

        release_unused_memory()

        context_hints = []
        _roster_en_codename_seed: dict[str, str] = {}
        if embed_meta_sections:
            _clean_meta_h = _strip_raw_social_captions_from_hint("\n".join(embed_meta_sections))
            if _clean_meta_h:
                context_hints.append(_clean_meta_h[:600])
        if cached_hit and channel and getattr(channel, "id", None):
            cached_ocr = get_cached_channel_attachments(channel.id, ttl_sec=1800, max_total_chars=5000)
            # v17.39: Pass cached Gemini `[Verified Full-Thread Character Roster]` ONLY when it already has
            # confirmed `<Kanji>(<kana>)` furigana readings (provides hair/glasses/outfit anchors for accurate
            # `speaker_or_note` across chapters & recoveries while still blocking unverified pre-OCR guesses!).
            _verified_vis_roster = _extract_verified_visual_roster_from_cached_ocr(cached_ocr or "")
            _skip_pre_ocr_names = bool(
                embed_meta_sections
                and cached_ocr
                and "type=manga_comic" in cached_ocr
                and "has_japanese_dialogue=True" in cached_ocr
                and not _verified_vis_roster
            )
            if _verified_vis_roster:
                _roster_en_codename_seed = _extract_verified_en_codenames_from_roster(_verified_vis_roster)
                context_hints.append(
                    _verified_vis_roster
                    + "\n[Visual Character Reference — match speaker_or_note by hair/glasses/outfit; printed ruby furigana on full-res pages always overrides pre-OCR name guesses.]"
                )
            elif cached_ocr and (not _skip_pre_ocr_names) and "[VisionFallback: non_gemini]" not in cached_ocr:
                m_verified = re.search(
                    r"\[Verified Full-Thread Character Roster[^\]]*\]:\s*([\s\S]{0,750}?)(?=\n\n---|\Z)",
                    cached_ocr,
                )
                if m_verified:
                    context_hints.append(m_verified.group(1).strip()[:720] + "\n[Note: printed ruby furigana on full-res pages always overrides pre-OCR name guesses.]")
                else:
                    id_matches = re.findall(
                        r"((?:1\.\s*\[(?:Series\s*/\s*Franchise|Identification\s*&\s*Visual\s*Context)|2\.\s*\[Deduced\s*Character\s*/\s*Franchise)[\s\S]{0,800}?(?=\n(?:2\.\s*\[Ordered|3\.\s*\[Verbatim|2\.\s*\[Page-by-Page|===)|\Z))",
                        cached_ocr,
                    )
                    if id_matches:
                        context_hints.append(id_matches[-1].strip()[:720] + "\n[Note: printed ruby furigana on full-res pages always overrides pre-OCR name guesses.]")
        series_context_hint = "\n\n".join(context_hints)[:1400]

        _, target_lang_name = _detect_target_translation_lang(user_prompt)
        disk_pages = disk_pages[:MAX_MANGA_BATCH_PAGES]
        num_pages = len(disk_pages)
        req_id = f"mb-{uuid.uuid4().hex[:6]}" if num_pages > 1 else f"ms-{uuid.uuid4().hex[:6]}"

        queue_notice_msg = None
        if manga_semaphore.locked():
            api_log(f"MangaQueue [req={req_id}] -> waiting for active manga job to finish (OOM protection)")
            try:
                queue_notice_msg = await _send_or_reply(
                    channel,
                    msg,
                    content="-# ⏳ ตอนนี้ฉันติดแปลอีกชุดอยู่นะคะ เสร็จแล้วจะรีบจัดการหน้านี้ให้ต่อเลยค่ะ",
                )
            except Exception:
                queue_notice_msg = None

        progress_prefix = f"❄️ **[แปลมังงะ {num_pages} หน้า → {target_lang_name}]**"
        status_msg: discord.Message | None = None
        last_edit_ts = 0.0

        async def _update_progress(detail_text: str, force: bool = False):
            nonlocal status_msg, last_edit_ts
            now = time.monotonic()
            if not force and status_msg is not None and (now - last_edit_ts) < 2.2:
                return
            full_text = f"{progress_prefix} {detail_text}"
            try:
                if status_msg is None:
                    status_msg = await _send_or_reply(channel, msg, content=full_text)
                else:
                    await status_msg.edit(content=full_text)
                last_edit_ts = time.monotonic()
            except Exception:
                pass

        async def _cleanup_status(replace_with: str | None = None):
            nonlocal status_msg
            if status_msg is None:
                return
            try:
                if replace_with:
                    await status_msg.edit(content=replace_with)
                else:
                    await status_msg.delete()
            except Exception:
                if replace_with:
                    await _send_or_reply(channel, msg, content=replace_with)
            finally:
                status_msg = None

        async with manga_semaphore:
            if queue_notice_msg is not None:
                try:
                    await queue_notice_msg.delete()
                except Exception:
                    pass
                queue_notice_msg = None

            async with channel.typing():
                try:
                    await _update_progress("🔍 **1/3** กำลังหาช่องคำพูด...", force=True)

                    delivery_chapters = [
                        disk_pages[i : i + 10] for i in range(0, num_pages, 10)
                    ]
                    total_chapters = len(delivery_chapters)
                    prior_results: list[tuple[list[dict], str]] = []
                    prior_degraded: list[bool] = []
                    any_chapter_succeeded = False
                    global_page_offset = 0

                    for ch_idx, ch_pages in enumerate(delivery_chapters, 1):
                        ch_len = len(ch_pages)
                        ch_req_id = f"{req_id}-ch{ch_idx}" if total_chapters > 1 else req_id
                        ch_prefix_note = (
                            f"(ช่วงที่ {ch_idx}/{total_chapters}: หน้า {global_page_offset + 1}-{global_page_offset + ch_len}) "
                            if total_chapters > 1
                            else ""
                        )
                        prior_glossary = (
                            _build_combined_thai_glossary(prior_results, degraded_flags=prior_degraded)
                            if target_lang_name.lower() == "thai"
                            else None
                        )
                        if target_lang_name.lower() == "thai" and _roster_en_codename_seed:
                            prior_glossary = dict(prior_glossary or {})
                            for _rk_e, _rv_e in _roster_en_codename_seed.items():
                                if _rk_e not in prior_glossary or not re.fullmatch(r"[A-Za-z][A-Za-z0-9\s\-']+", prior_glossary[_rk_e] or ""):
                                    prior_glossary[_rk_e] = _rv_e
                        _, prior_kana_readings = (
                            _extract_furigana_confirmed_names_for_thai(
                                [b for idx_pr, (bubs_pr, _) in enumerate(prior_results) if not (idx_pr < len(prior_degraded) and prior_degraded[idx_pr]) for b in bubs_pr],
                                return_kana_readings=True,
                            )
                            if (prior_results and target_lang_name.lower() == "thai")
                            else ({}, {})
                        )
                        carry_hint = _build_cross_batch_manga_carryover_hint(
                            prior_results, target_lang_name, degraded_flags=prior_degraded
                        )
                        ch_ctx = (
                            f"{series_context_hint[:1100]}\n\n{carry_hint}".strip()[:2000]
                            if carry_hint
                            else series_context_hint
                        )

                        async def _ch_prog(txt: str, _p=ch_prefix_note):
                            await _update_progress(f"{_p}{txt}", force=False)

                        try:
                            batch_results, cv_bubbles_per_page, is_unavailable = await extract_and_translate_manga_pages_batch(
                                ch_pages,
                                target_lang_name,
                                series_context_hint=ch_ctx,
                                req_id=ch_req_id,
                                progress_cb=_ch_prog,
                                prefer_anchor_model=(ch_idx == 1 and num_pages > 1),
                                prior_chapter_results=prior_results,
                                prior_chapter_degraded=prior_degraded,
                            )

                            batch_results = _dedupe_hallucinated_page_bubbles(
                                batch_results, cv_bubbles_per_page, req_id=ch_req_id
                            )
                            if any(cv_bubbles_per_page):
                                batch_results, cv_bubbles_per_page = await _recover_omitted_pages_async(
                                    ch_pages,
                                    batch_results,
                                    cv_bubbles_per_page,
                                    target_lang_name,
                                    series_context_hint=ch_ctx,
                                    req_id=ch_req_id,
                                    **({"service_unavailable": True} if is_unavailable else {}),
                                )
                        finally:
                            _LAST_BATCH_ACCOUNTED_BIDS.pop(ch_req_id, None)
                            ch_deg = _LAST_BATCH_DEGRADED_PAGES.pop(ch_req_id, None) or ([False] * ch_len)

                        if not any(bubbles or summary for bubbles, summary in batch_results):
                            if not any_chapter_succeeded and total_chapters == 1:
                                all_too_large = True
                                for page_path, _fn in ch_pages:
                                    if not await asyncio.to_thread(_page_source_too_large_sync, page_path):
                                        all_too_large = False
                                        break
                                await _cleanup_status(
                                    replace_with=(
                                        _PAGE_TOO_LARGE_NOTE
                                        if all_too_large
                                        else "ตอนนี้ฝั่งแปลหลายหน้าขัดข้องชั่วคราวค่ะ ลองใหม่อีกสักครู่นะคะ"
                                        if is_unavailable
                                        else "อ่านข้อความในภาพไม่ได้เลยค่ะ ลองเช็คดูหน่อยนะคะว่าภาพชัดพอไหม"
                                    )
                                )
                                return
                            await _send_or_reply(
                                channel,
                                None,
                                content=f"⚠️ ช่วงหน้า {global_page_offset + 1}-{global_page_offset + ch_len} ฝั่งแปลขัดข้องชั่วคราว ข้ามไปช่วงถัดไปให้นะคะ",
                            )
                            for p_cv in cv_bubbles_per_page:
                                _release_cv_page_masks(p_cv)
                            cv_bubbles_per_page.clear()
                            global_page_offset += ch_len
                            continue

                        any_chapter_succeeded = True
                        batch_results = await _polish_manga_translations_gemma_async(
                            batch_results,
                            target_lang_name,
                            series_context_hint=ch_ctx,
                            req_id=ch_req_id,
                            progress_cb=lambda txt, _p=ch_prefix_note: _update_progress(f"{_p}{txt}", force=True),
                            external_glossary=prior_glossary,
                            external_kana_readings=prior_kana_readings,
                            degraded_pages=ch_deg,
                        )
                        prior_results.extend(batch_results)
                        prior_degraded.extend(ch_deg[:ch_len])

                        if ch_idx == 1:
                            header_title = (
                                f"**📖 คำแปลมังงะ {num_pages} หน้า ตามลำดับช่องอ่าน ขวาไปซ้าย ({target_lang_name}):**"
                                if num_pages > 1
                                else f"**📖 คำแปลมังงะตามลำดับช่องอ่าน ขวาไปซ้าย ({target_lang_name}):**"
                            )
                            transcript_lines = [header_title]
                        else:
                            transcript_lines = [
                                f"**📖 คำแปลมังงะต่อ (หน้าที่ {global_page_offset + 1}-{global_page_offset + ch_len}/{num_pages} · {target_lang_name}):**"
                            ]

                        render_t0 = time.monotonic()
                        api_log(
                            f"MangaRender [req={ch_req_id}] START ({'cv2' if HAS_CV2 else 'pil'}/{MANGA_CV_VER}, disk-stream) -> rendering {ch_len} page(s)..."
                        )
                        await _update_progress(
                            f"{ch_prefix_note}🎨 **3/3** กำลังใส่คำแปลลงภาพ (`0/{ch_len}` หน้า)...",
                            force=True,
                        )

                        for local_idx in range(1, ch_len + 1):
                            global_idx = global_page_offset + local_idx
                            page_path, fname = ch_pages[local_idx - 1]
                            bubbles, scene_summary = batch_results[local_idx - 1]
                            page_cv = cv_bubbles_per_page[local_idx - 1] if (local_idx - 1) < len(cv_bubbles_per_page) else []

                            if num_pages > 1:
                                transcript_lines.append(f"\n__**📄 หน้าที่ {global_idx}/{num_pages} (`{fname}`)**__")
                            if scene_summary:
                                clean_sum = re.sub(r"\s+", " ", scene_summary).strip()
                                transcript_lines.append(f"-# *บริบทของฉาก: {clean_sum}*")

                            if not bubbles:
                                too_large = await asyncio.to_thread(_page_source_too_large_sync, page_path)
                                transcript_lines.append(
                                    f"*({_PAGE_TOO_LARGE_NOTE})*" if too_large else "*(ไม่พบช่องคำพูดในหน้านี้)*"
                                )
                                try:
                                    out_jpg_path = os.path.join(job_dir, f"out_p{global_idx:02d}.jpg")
                                    if await asyncio.to_thread(_copy_original_page_to_jpg_sync, page_path, out_jpg_path):
                                        base_name = os.path.splitext(fname)[0]
                                        discord_files.append(
                                            discord.File(out_jpg_path, filename=f"translated_p{global_idx}_{base_name}.jpg")
                                        )
                                except Exception:
                                    pass
                                _release_cv_page_masks(page_cv)
                                continue

                            for idx, b in enumerate(bubbles, 1):
                                speaker = re.sub(r"\s+", " ", (b.get("speaker_or_note") or f"ช่องคำพูด {idx}")).replace("`", "").replace("**", "").strip()
                                src_txt = re.sub(r"\s+", " ", (b.get("source_text") or "")).replace("`", "").strip()
                                tr_txt = re.sub(r"\s+", " ", (b.get("translated_text") or "")).replace("`", "").replace("**", "").strip()
                                if tr_txt:
                                    src_disp = f"`{src_txt}`" if src_txt else ""
                                    hdr_sp = f" {src_disp}" if src_disp else ""
                                    transcript_lines.append(f"**[#{idx} | {speaker}]**{hdr_sp}\n ↳ **{tr_txt}**")

                            try:
                                out_jpg_path = os.path.join(job_dir, f"out_p{global_idx:02d}.jpg")
                                page_rstats: dict = {}
                                rendered_ok = await asyncio.to_thread(
                                    _render_manga_page_to_disk_sync,
                                    page_path,
                                    bubbles,
                                    page_cv,
                                    out_jpg_path,
                                    page_rstats,
                                )
                                if rendered_ok:
                                    base_name = os.path.splitext(fname)[0]
                                    discord_files.append(
                                        discord.File(
                                            out_jpg_path,
                                            filename=f"translated_p{global_idx}_{base_name}.jpg",
                                        )
                                    )
                                    r_cnt = page_rstats.get("rendered_bubbles")
                                    t_cnt = page_rstats.get("total_bubbles")
                                    if r_cnt is not None and t_cnt is not None and r_cnt < t_cnt:
                                        api_log(
                                            f"MangaRender [req={ch_req_id}] page {global_idx}/{num_pages} ({fname}) "
                                            f"rendered {r_cnt}/{t_cnt} bubble(s) (cv={len(page_cv)})"
                                        )
                                else:
                                    api_log(
                                        f"MangaRender [req={ch_req_id}] page {global_idx}/{num_pages} ({fname}) returned None "
                                        f"(cv={len(page_cv)}, llm={len(bubbles)})"
                                    )
                            except Exception as e:
                                api_log(f"MangaRender [req={ch_req_id}] page {global_idx} fallback to text-only: {e}")
                            finally:
                                _release_cv_page_masks(page_cv)

                            if ch_len > 1 and local_idx < ch_len:
                                await _update_progress(
                                    f"{ch_prefix_note}🎨 **3/3** กำลังใส่คำแปลลงภาพ (`{local_idx}/{ch_len}` หน้า)...",
                                    force=False,
                                )
                            await asyncio.sleep(0.05)

                        render_elapsed = time.monotonic() - render_t0
                        api_log(
                            f"MangaRender [req={ch_req_id}] DONE ({'cv2' if HAS_CV2 else 'pil'}) -> "
                            f"rendered {len(discord_files)}/{ch_len} page(s) in {render_elapsed:.2f}s"
                        )
                        transcript_text = "\n".join(transcript_lines)

                        if ch_idx == total_chapters:
                            await _cleanup_status()

                        reply_target = msg if ch_idx == 1 else None
                        if discord_files:
                            file_groups = _group_files_by_upload_size(discord_files)
                            if len(file_groups) == 1 and len(transcript_text) <= 1950:
                                await _send_or_reply(channel, reply_target, content=transcript_text, files=discord_files)
                            else:
                                for g_i, group in enumerate(file_groups):
                                    await _send_or_reply(channel, reply_target if g_i == 0 else None, files=group)
                                await send_chunked_response(channel, transcript_text, reply_to=None)
                        else:
                            await send_chunked_response(channel, transcript_text, reply_to=reply_target)

                        for df in discord_files:
                            try:
                                fp_df = getattr(df.fp, "name", "")
                                df.close()
                                if fp_df and os.path.exists(fp_df):
                                    os.remove(fp_df)
                            except Exception:
                                pass
                        discord_files.clear()
                        for p_cv in cv_bubbles_per_page:
                            _release_cv_page_masks(p_cv)
                        cv_bubbles_per_page.clear()
                        global_page_offset += ch_len
                        if ch_idx < total_chapters:
                            release_unused_memory()
                finally:
                    await _cleanup_status()
    except Exception as e:
        api_log(f"MangaJob [req={req_id or 'pre'}] FAILED ({type(e).__name__}): {str(e)[:200]}")
        if is_discord_cloudflare_1015(e):
            raise
        try:
            await _send_or_reply(
                channel,
                msg,
                content="ขอโทษนะคะ การแปลมังงะชุดนี้ติดขัดกลางทาง ลองส่งใหม่อีกครั้งได้เลยค่ะ",
            )
        except Exception:
            pass
    finally:
        for df in discord_files:
            try:
                df.close()
            except Exception:
                pass
        discord_files.clear()
        for page_cv in cv_bubbles_per_page:
            _release_cv_page_masks(page_cv)
        cv_bubbles_per_page.clear()
        disk_pages.clear()
        if job_dir:
            await asyncio.to_thread(_cleanup_manga_job_dir_sync, job_dir)
        if req_id or job_dir:
            before_mb, after_mb = release_unused_memory()
            freed_mb = round(max(0.0, before_mb - after_mb), 1)
            api_log(
                f"MangaCleanup [req={req_id or 'pre'}] -> RAM {before_mb} MB -> {after_mb} MB"
                + (f" (freed {freed_mb} MB)" if freed_mb > 0 else "")
            )
