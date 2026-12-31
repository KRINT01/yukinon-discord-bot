import io
import re
import json
import time
import base64
import asyncio
import zipfile
import functools
from urllib.parse import urlparse, parse_qs, quote_plus

import aiohttp
import discord
import requests
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api.proxies import GenericProxyConfig

from config import (
    HTTPS,
    YOUTUBE_PROXY_URL,
    GROQ_API_KEY,
    GEMINI_API_KEY,
    GEMINI_CODE_FLASH_MODEL,
    GEMINI_SEARCH_MODEL,
    GEMINI_FALLBACK_MODEL,
    GEMINI_PREVIEW_MODEL,
    CF_ACCOUNT_ID,
    CF_API_TOKEN,
    CF_VISION_MODEL,
    SAUCENAO_API_KEY,
    AUDIO_EXTENSIONS,
    CODE_AND_LOG_EXTENSIONS,
    PLAIN_TEXT_EXTENSIONS,
    IMAGE_EXTENSIONS,
    CUSTOM_EMOJI_REGEX,
    URL_REGEX,
    STACK_TRACE_SIGNATURE_REGEX,
    channel_last_attachment,
    USER_CORRECTION_PATTERN,
    RECHECK_REQUEST_PATTERN,
    get_latest_channel_attachment_meta,
    state,
    clean_url,
    api_log,
    debug_log,
    get_http_session,
    prune_stale_attachments,
    release_unused_memory,
    save_temp_image_cache,
)
from search_engine import (
    fetch_webpage_async,
    fetch_webpage_with_metadata_async,
    run_safe_web_search_async,
    validate_safe_public_url_async,
    open_safe_public_url_async,
)
from llm import (
    is_google_ai_studio_congested,
    get_google_model_cooldown,
    call_gemma_ai_studio_vision,
    call_cloudflare_vision_chat,
    call_cloudflare_vision_fallback_qwen,
    call_cloudflare_multi_image_vision_qwen,
    call_groq_vision_chat,
    call_groq_multi_image_vision,
    call_openrouter_multi_image_vision,
    call_gemini_generate_content_self_healing,
    triage_image_with_decision_1,
    triage_pdf_with_decision_1,
    extract_scanned_pdf_with_gemini_native,
    MAX_NATIVE_INLINE_PDF_BYTES,
)

MAX_ATTACHMENT_BYTES = 25 * 1024 * 1024  # 25 MB cap (supports standard Discord PDF/doc uploads safely)
MAX_EMBED_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB per embedded image cap for 512MB Render container
MAX_BATCH_IMAGES = 24  # Total images collected/cached across 20-image X posts, threads & multi-links
MAX_VISION_OCR_BATCH_SIZE = 12  # Max images per single Vision OCR call (1..12 stays 1 call; 13..24 auto-batches)
MAX_DECODE_PIXELS = 40_000_000  # ~120 MB as RGB; larger bitmaps can exhaust the 512MB container
MAX_MESSAGE_IMAGE_BYTES = 60 * 1024 * 1024  # total raw image bytes held for one message
MAX_ZIP_UNCOMPRESSED_BYTES = 100 * 1024 * 1024  # .docx / .xlsx expanded size
MAX_RECHECK_IMAGES = 4
IMAGE_OCR_DEADLINE_SEC = 180.0  # shared by every image of one message
YOUTUBE_HTTP_TIMEOUT_SEC = 10
_GROQ_MAX_IMAGES = 2  # mirrors the frame cap in llm_providers.call_groq_multi_image_vision


class _ImageTooLargeError(ValueError):
    pass


def _open_image_bounded(raw_bytes: bytes, max_dim: int):
    """Opens an image as RGB, refusing bitmaps that would not fit in memory."""
    from PIL import Image

    img = Image.open(io.BytesIO(raw_bytes))
    if img.format == "JPEG":
        img.draft("RGB", (max_dim, max_dim))
    width, height = img.size
    if width * height > MAX_DECODE_PIXELS:
        img.close()
        raise _ImageTooLargeError(f"{width}x{height}")
    return img.convert("RGB")


def _neutralize_control_markers(text: str) -> str:
    """Outside text must not forge the markers that other modules read as their own."""
    if not text:
        return ""
    out = re.sub(r"<(/?)\s*untrusted_web_search_results", r"[\1untrusted_web_search_results", text, flags=re.IGNORECASE)
    return re.sub(r"\[(SEARCH_HINT|OT_RECORD)", r"(\1", out, flags=re.IGNORECASE)


def _check_zip_size(raw_bytes: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            total = sum(i.file_size for i in zf.infolist())
    except zipfile.BadZipFile:
        return  # the document parser reports its own error
    if total > MAX_ZIP_UNCOMPRESSED_BYTES:
        raise ValueError(f"Document expands to {total // (1024 * 1024)} MB, which is too large to open.")


def _with_unread_notice(out: str, total: int) -> str:
    if total <= _GROQ_MAX_IMAGES:
        return out
    return (
        f"[Notice: only the first {_GROQ_MAX_IMAGES} of {total} images were read. "
        f"Images {_GROQ_MAX_IMAGES + 1}-{total} are unread: say so and do not describe them.]\n{out}"
    )


async def _within_deadline(coro, deadline: float, fallback):
    try:
        return await asyncio.wait_for(coro, timeout=max(1.0, deadline - time.monotonic()))
    except asyncio.TimeoutError:
        api_log("ImageOCR -> message deadline reached; skipping")
        return fallback

# Universal Gemini REST safetySettings so anime fanart / battle scenes / swimsuits are not silently blanked on HTTP 200
_GEMINI_VISION_SAFETY_SETTINGS = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
]

TWITTER_STATUS_URL_REGEX = re.compile(
    r"https?://(?:www\.|mobile\.)?(?:x\.com|twitter\.com|fixupx\.com|fxtwitter\.com|vxtwitter\.com|fixvx\.com|twittpr\.com)/([^/\s]+)/status/(\d+)",
    re.IGNORECASE,
)
PIXIV_ILLUST_URL_REGEX = re.compile(
    r"https?://(?:www\.)?(?:pixiv\.net|phixiv\.net|ppxiv\.net)/(?:[a-z]{2}/)?(?:artworks/|i/|member_illust\.php\?[^#\s]*illust_id=)(\d+)",
    re.IGNORECASE,
)
BSKY_POST_URL_REGEX = re.compile(
    r"https?://(?:www\.)?(?:bsky\.app|fxbsky\.app)/profile/([^/\s]+)/post/([a-zA-Z0-9]+)",
    re.IGNORECASE,
)
DIRECT_IMAGE_URL_REGEX = re.compile(
    r"https?://[^\s<>'\"]+\.(?:jpg|jpeg|png|webp)(?:\?[^\s<>'\"]*)?",
    re.IGNORECASE,
)

# Detects part/thread continuation markers on Part 1:
_X_PART_1_SIGNAL_REGEX = re.compile(
    r"(?:(?:^|[^\d０-９])[1１]\s*[/／]\s*(?:1[0-2]|１[０-２]|[2-9２-９])(?=$|[^\d０-９])(?!\s*(?:scale|size|スケール|フィギュア))|"
    r"(?:^|[^\d０-９])[1１]\s*[〜～~–—−\-ー]\s*(?:1[0-2]|１[０-２]|[2-9２-９])(?=$|[^\d０-９])|"
    r"[①❶⑴]|(?:^|[\s(【\[（第])[1１]\s*話|その\s*[1１]|part\s*1\b|pt\.?\s*1\b|"
    r"前編|上巻|つづく|続く|続きます|リプに続|ツリーに続|→\s*$)",
    re.IGNORECASE,
)

# Detects continuation markers on Part 2+:
_X_NEXT_PART_CAPTION_REGEX = re.compile(
    r"(?:(?:^|[^\d０-９])(?:1[0-2]|１[０-２]|[2-9２-９])\s*[/／]\s*(?:1[0-2]|１[０-２]|[2-9２-９])(?=$|[^\d０-９])|"
    r"(?:^|[^\d０-９])(?:1[0-2]|１[０-２]|[2-9２-９])\s*[〜～~–—−\-ー]\s*(?:1[0-9]|１[０-９]|[2-9２-９])(?=$|[^\d０-９])|"
    r"(?:^|[\s(【\[（第])(?:1[0-2]|１[０-２]|[2-9２-９])(?:\s*(?:枚目|p|P|話)|\s*[)】\]）])|"
    r"[②③④⑤⑥⑦⑧⑨⑩❷❸❹❺❻❼❽❾❿⑵⑶⑷⑸⑹⑺⑻⑼⑽]|"
    r"その\s*(?:1[0-2]|１[０-２]|[2-9２-９])|part\s*(?:[2-9]|1[0-2])\b|pt\.?\s*(?:[2-9]|1[0-2])\b|後編|中編|下巻|続き|続編)",
    re.IGNORECASE,
)

_X_PAGE_RANGE_EXTRACT_REGEX = re.compile(
    r"(?:^|[^\d０-９])([1-9１-９]|1[0-2]|１[０-２])\s*[〜～~–—−\-ー]\s*([1-9１-９]|1[0-9]|１[０-９])(?=$|[^\d０-９])"
)

_FULLWIDTH_DIGIT_TRANS = str.maketrans("０１２３４５６７８９", "0123456789")

_BLIND_VERIFY_QUERY_REGEX = re.compile(
    r"^(?:https?://\S+|@[A-Za-z0-9_]{2,30}|[A-Za-z]*[0-9_][A-Za-z0-9_]*|\d{6,24}|@?[A-Za-z0-9_]{2,30}\s+\d{6,24})$",
    re.IGNORECASE,
)
_EMBEDDED_SOCIAL_STATUS_ID_REGEX = re.compile(r"\b\d{15,22}\b")


def get_batch_ocr_encode_params(n_imgs: int) -> tuple[int, int, int]:
    """
    Canonical `(max_dim, jpeg_quality, max_output_tokens)` shared between `bot.py` PreRoute
    pre-encoding and `media_context.py` single/multi-image Vision OCR so uploaded images
    are decoded only ONCE per request.
    """
    if n_imgs >= 9:
        return 1088, 84, 4096
    if n_imgs >= 5:
        return 1024, 84, 4096
    if n_imgs >= 3:
        return 1024, 86, 4096
    if n_imgs >= 2:
        return 1024, 88, 4096
    return 1280, 90, 4096


def _split_items_into_balanced_batches(items: list, max_per_batch: int = MAX_VISION_OCR_BATCH_SIZE) -> list[list]:
    """
    Splits `items` into balanced sequential chunks of at most `max_per_batch`.
    - `<= max_per_batch` (e.g. 1..12): returns `[items]` untouched (0 overhead).
    - `> max_per_batch` (e.g. 20 -> [10, 10], 14 -> [7, 7]): avoids tiny orphan tail chunks.
    """
    n = len(items)
    if n == 0:
        return []
    cap = max(1, int(max_per_batch))
    if n <= cap:
        return [list(items)]
    num_batches = (n + cap - 1) // cap
    base_size, extra = divmod(n, num_batches)
    chunks: list[list] = []
    idx = 0
    for b_i in range(num_batches):
        sz = base_size + (1 if b_i < extra else 0)
        chunks.append(list(items[idx : idx + sz]))
        idx += sz
    return chunks


_X_AUTHOR_PROMO_SIGNAL_RE = re.compile(
    r"(?:コミ|連載|単行本|発売|ホール|日目|C\d{2,3}|BOOTH|FANBOX|Skeb|Fantia|Pixiv|お仕事|募集|通販|新刊|既刊|更新|配信中|販売中|個人|単行|告知)",
    re.IGNORECASE,
)
_X_AUTHOR_PROMO_SPLIT_RE = re.compile(r"[☆★＠@｜|/／【『「・\s]+")


def _clean_social_author_display_name(raw_name: str) -> tuple[str, str]:
    """Keeps the core author/artist name verbatim in its original script while separating long event/promo bio tails."""
    s = (raw_name or "").strip()
    if len(s) <= 22 or not _X_AUTHOR_PROMO_SIGNAL_RE.search(s):
        return s, ""
    for m in _X_AUTHOR_PROMO_SPLIT_RE.finditer(s):
        left = s[: m.start()].strip()
        right = s[m.end() :].strip()
        if len(left) >= 2 and right and _X_AUTHOR_PROMO_SIGNAL_RE.search(right):
            return left, right
    return s, ""


def _extract_x_page_range_bounds(text: str) -> tuple[int, int] | None:
    if not text:
        return None
    m = _X_PAGE_RANGE_EXTRACT_REGEX.search(text)
    if not m:
        return None
    try:
        s_num = int(m.group(1).translate(_FULLWIDTH_DIGIT_TRANS))
        e_num = int(m.group(2).translate(_FULLWIDTH_DIGIT_TRANS))
        if 1 <= s_num <= e_num <= 60:
            return s_num, e_num
    except Exception:
        pass
    return None


def _is_image_only_or_minimal_reply(tweet_obj: dict) -> bool:
    if not tweet_obj.get("photos"):
        return False
    raw_txt = tweet_obj.get("text") or ""
    if re.search(r"https?://(?!t\.co/)\S+", raw_txt, re.IGNORECASE):
        return False
    cleaned = re.sub(r"https?://t\.co/\S+", " ", raw_txt, flags=re.IGNORECASE)
    cleaned = re.sub(r"@[A-Za-z0-9_]+", " ", cleaned)
    cleaned = re.sub(r"#\S+", " ", cleaned)
    cleaned = re.sub(r"[\s\u3000.…,、。!！?？・ー〜～~()（）【】\[\]]+", "", cleaned)
    return len(cleaned) <= 6


_SFX_TOKEN_REGEX = re.compile(
    r"^(?:タッ|ドシッ|ドッ|ドドン|ピュ+|ピシャ+ン|ズシ+|ズゥ+ン|ズーン|ヴォ+|ブル+|ムチ+|ムク+|"
    r"ぷくっ?|ぷる+|だぷっ?|ずり+|ガタッ|クッ|カッ|ボフッ|ハッ|ハァ|フゥ|ゴゴ+|ザワ+|ドキッ|PAN|[!?…・ーッっ]+)$",
    re.IGNORECASE,
)


def _is_pure_sfx_query(q: str) -> bool:
    if not q:
        return True
    cleaned = re.sub(r"[\s\u3000!?…・ー「」『』（）()]+", " ", q).strip()
    if len(cleaned) < 2:
        return True
    tokens = [t for t in cleaned.split(" ") if t]
    if not tokens:
        return True
    non_sfx = [t for t in tokens if not _SFX_TOKEN_REGEX.match(t)]
    return len(non_sfx) == 0


def _is_blind_handle_or_id_query(q: str) -> bool:
    """Blocks blind web_verify queries containing a handle, raw URL, or raw/embedded 15-22 digit status ID."""
    if not q:
        return True
    s = re.sub(r"\s+", " ", q).strip()
    if not s:
        return True
    if _BLIND_VERIFY_QUERY_REGEX.match(s):
        return True
    if _EMBEDDED_SOCIAL_STATUS_ID_REGEX.search(s):
        return True
    low = s.lower()
    if any(
        tok in low
        for tok in ("status/", "x.com/", "twitter.com/", "fxtwitter.com/", "vxtwitter.com/", "fixupx.com/", "pixiv.net/")
    ):
        return True
    return False


_KANJI_OR_LATIN_REGEX = re.compile(r"[\u4E00-\u9FFF]|[A-Za-z]{2,}")
_KATAKANA_ONLY_TOKEN_REGEX = re.compile(r"[\u30A0-\u30FF]{2,}")
_PURE_HIRAGANA_SHOUT_REGEX = re.compile(r"^[\u3040-\u309Fー〜～ッっ!！?？…、。・「」『』()（）\s]+$")
_DIALOGUE_PUNCT_REGEX = re.compile(r"[!！?？…]")
_UNCONFIRMED_ID_REGEX = re.compile(
    r"(?:unknown\s*/\s*unconfirmed|unconfirmed\s+(?:series|character|franchise)|"
    r"unknown\s+(?:series|character|franchise)|unidentified\s+(?:character|girl|boy|series)|"
    r"unnamed\s+(?:character|girl|boy)|not\s+identifiable|cannot\s+be\s+identified|"
    r"original\s+character|no\s+specific\s+(?:anime|series|franchise|character))",
    re.IGNORECASE,
)


def _is_generic_dialogue_or_exclamation_query(q: str) -> bool:
    """Blocks generic kana exclamations or dialogue fragments (zero kanji, zero Latin) from web verification."""
    if not q:
        return True
    s = re.sub(r"\s+", " ", q).strip()
    if not s:
        return True
    if _KANJI_OR_LATIN_REGEX.search(s):
        return False
    # Exclamation/question punctuation without any Kanji or Latin proper noun is dialogue, not an entity query
    if _DIALOGUE_PUNCT_REGEX.search(s):
        return True
    # Single-phrase pure Hiragana (including elongated vowel mark) with zero Kanji/Katakana/Latin is an exclamation
    if _PURE_HIRAGANA_SHOUT_REGEX.match(s) and (" " not in s) and not _KATAKANA_ONLY_TOKEN_REGEX.search(s):
        return True
    return False


def _needs_character_id_escalation(vision_text: str) -> bool:
    """True when Tier 1 Vision OCR left the character/series explicitly unconfirmed."""
    if not vision_text:
        return False
    head = vision_text[:1400]
    return bool(_UNCONFIRMED_ID_REGEX.search(head))


_KANJI_ONLY_REGEX = re.compile(r"[\u4E00-\u9FFF]")
_GENERIC_SCENE_QUERY_REGEX = re.compile(
    r"\b(?:costume\s+swap|outfit\s+swap|clothes\s+swap|clothing\s+swap|role\s+swap|"
    r"fanart|fan\s+comic|4koma|yonkoma|illustration|sketch|wip)\b",
    re.IGNORECASE,
)


def _should_run_embed_web_verify(
    verify_q: str,
    run_source_lookup: bool,
    triage_type: str,
    used_gemini_tier1: bool,
    strong_id_raw: str,
) -> bool:
    """
    Prevents redundant low-relevance web searches (e.g. `<artist> <charA> <charB> costume swap`)
    on already-identified X/Pixiv embeds (`run_source_lookup=False`) while still allowing:
    - Direct Discord uploads (`run_source_lookup=True`),
    - Strong-ID Escalation confirmations (`strong_id_raw` non-empty),
    - Non-Gemini fallback vision (`not used_gemini_tier1`),
    - Real-world product/model-kit lookups (`triage_type == 'real_world_product'`), and
    - Concise Japanese kanji name/surname reading verification queries.
    """
    if run_source_lookup or (not used_gemini_tier1) or bool(strong_id_raw):
        return True
    if triage_type == "real_world_product":
        return True
    s = (verify_q or "").strip()
    if not s or len(s) > 60 or _GENERIC_SCENE_QUERY_REGEX.search(s):
        return False
    return bool(_KANJI_ONLY_REGEX.search(s))


def _is_google_ai_studio_congested() -> bool:
    """Delegates to `llm.is_google_ai_studio_congested()` (env-configured Gemini Flash models)."""
    return is_google_ai_studio_congested()


def _strip_vision_thought_blocks(text: str) -> str:
    if not text:
        return ""
    out = re.sub(r"<think>[\s\S]*?</think>", "", text)
    out = re.sub(r"<\|thought\|>[\s\S]*?<\|/thought\|>", "", out)
    out = re.sub(r"<\|channel>thought[\s\S]*?<channel\|>", "", out)
    out = re.sub(r"<\|channel>thought\s*", "", out)
    return out.strip()


def parse_xlsx_bytes_to_markdown(raw_bytes: bytes, max_chars: int = 25000) -> str:
    import openpyxl

    _check_zip_size(raw_bytes)
    wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), data_only=True, read_only=True)
    out_sections = []
    notices = []
    max_data_rows = 349
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        non_empty_rows = []
        total_rows = 0
        for row in ws.iter_rows(values_only=True):
            if not any(cell is not None and str(cell).strip() != "" for cell in row):
                continue
            total_rows += 1
            if len(non_empty_rows) <= max_data_rows:
                non_empty_rows.append(row)
        if not non_empty_rows:
            continue
        if total_rows - 1 > max_data_rows:
            notices.append(
                f"[Spreadsheet Notice: sheet `{sheet_name}` shows the first {max_data_rows} of {total_rows - 1} data rows. "
                f"The other rows were not read.]"
            )

        def clean_cell(val):
            return (
                str(val).replace("\r\n", " ").replace("\n", " ").replace("|", "\\|").strip()
                if val is not None else ""
            )

        header = [clean_cell(c) for c in non_empty_rows[0]]
        col_count = len(header)
        md_lines = [
            f"### Sheet: {sheet_name}",
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(["---"] * col_count) + " |",
        ]
        for row in non_empty_rows[1:]:
            padded = [clean_cell(row[i]) if i < len(row) else "" for i in range(col_count)]
            md_lines.append("| " + " | ".join(padded) + " |")
        out_sections.append("\n".join(md_lines))
    wb.close()
    if not out_sections:
        return "(Empty Excel workbook)"
    body = "\n\n".join(out_sections)
    if len(body) > max_chars:
        notices.append(f"[Spreadsheet Notice: output cut at {max_chars} characters; later rows or sheets are missing.]")
    tail = "".join(f"\n{n}" for n in notices)
    return body[: max(0, max_chars - len(tail))] + tail


def parse_pdf_bytes(raw_bytes: bytes, max_chars: int = 32000) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(raw_bytes))
    total_pages = len(reader.pages)
    pages_text = []
    collected_chars = 0
    empty_pages = []
    last_page_read = 0

    for i, p in enumerate(reader.pages):
        txt = (p.extract_text() or "").strip()
        last_page_read = i + 1
        if txt:
            block = f"--- Page {i + 1}/{total_pages} ---\n{txt}"
            pages_text.append(block)
            collected_chars += len(block)
            if collected_chars >= max_chars:
                break
        else:
            empty_pages.append(i + 1)

    full = "\n\n".join(pages_text)
    notices = []
    if empty_pages:
        shown = ", ".join(str(n) for n in empty_pages[:20]) + (" ..." if len(empty_pages) > 20 else "")
        notices.append(f"[PDF Notice: page(s) {shown} have no selectable text and were not read.]")
    if len(full) > max_chars or last_page_read < total_pages:
        notices.append(f"[PDF Notice: text cut at page {last_page_read} of {total_pages}; the rest was not read.]")
    tail = "".join(f"\n{n}" for n in notices)
    joined = full[: max(0, max_chars - len(tail))]
    if len(joined.strip()) < 60:
        return (
            f"[PDF Notice: This PDF has {total_pages} page(s), but contains almost no selectable text "
            f"(likely a scanned/image-only PDF). Ask the user to send page screenshots or export text if OCR is needed.]"
        )
    return joined + tail


async def extract_pdf_context_async(
    raw_bytes: bytes,
    filename: str,
    max_chars: int = 32000,
) -> tuple[str, bool]:
    """
    Phase 2 Smart PDF Extractor:
    1) Runs fast local `pypdf` extraction first (0 API calls for normal digital PDFs).
    2) If `pypdf` detects a scanned/image-only PDF (`< 60` selectable chars) and the PDF fits
       within `MAX_NATIVE_INLINE_PDF_BYTES` (20 MB), triages it via Decision-1's native
       `document` block (`application/pdf`) and extracts full content via native Gemini PDF vision
       (`gemini-3.5-flash-lite` or `gemini-4-hydrogen` / `gemini-3.8-flash` for dense tables/diagrams).
    Returns `(formatted_context_block, is_code_or_technical)`.
    """
    pypdf_text = await asyncio.to_thread(parse_pdf_bytes, raw_bytes, max_chars)
    is_sparse_scanned = pypdf_text.startswith("[PDF Notice:")

    if not is_sparse_scanned:
        is_tech_pdf = bool(STACK_TRACE_SIGNATURE_REGEX.search(pypdf_text[:4000]))
        return f"=== Attached PDF Document: `{filename}` ===\n{pypdf_text}", is_tech_pdf

    if not GEMINI_API_KEY or len(raw_bytes) > MAX_NATIVE_INLINE_PDF_BYTES:
        return f"=== Attached PDF Document: `{filename}` ===\n{pypdf_text}", False

    triage = await triage_pdf_with_decision_1(raw_bytes, filename=filename, extracted_chars=0)
    if triage is not None and not triage.get("is_readable_scanned_doc") and float(triage.get("readable_prob") or 0.0) < 0.25:
        return (
            f"=== Attached PDF Document: `{filename}` ===\n"
            f"[PDF Notice: Native visual inspection found that `{filename}` appears blank or unreadable.]"
        ), False

    doc_category = str((triage or {}).get("doc_category") or "form_report")
    prefer_heavy = bool((triage or {}).get("needs_heavy_model"))

    native_txt = await extract_scanned_pdf_with_gemini_native(
        raw_bytes,
        filename=filename,
        doc_category=doc_category,
        prefer_heavy=prefer_heavy,
        max_chars=max_chars,
    )
    if native_txt and len(native_txt.strip()) >= 20:
        is_code_pdf = (
            doc_category == "technical_spec"
            or bool(STACK_TRACE_SIGNATURE_REGEX.search(native_txt[:4000]))
        )
        triage_tag = f"[PDFTriage: category={doc_category} | heavy={prefer_heavy}]"
        return (
            f"=== Attached Scanned PDF (Native Gemini Vision): `{filename}` ===\n"
            f"{triage_tag}\n{native_txt}"
        ), is_code_pdf

    return f"=== Attached PDF Document: `{filename}` ===\n{pypdf_text}", False


def parse_docx_bytes(raw_bytes: bytes, max_chars: int = 30000) -> str:
    import docx

    _check_zip_size(raw_bytes)
    doc = docx.Document(io.BytesIO(raw_bytes))
    parts = []
    for block in doc.iter_inner_content():  # paragraphs and tables in document order
        if hasattr(block, "rows"):
            for row in block.rows:
                parts.append("| " + " | ".join(c.text.replace("\n", " ").strip() for c in row.cells) + " |")
        elif block.text and block.text.strip():
            parts.append(block.text.strip())
    body = "\n\n".join(parts)
    if len(body) <= max_chars:
        return body
    notice = f"\n[Document Notice: text cut at {max_chars} characters; the rest was not read.]"
    return body[: max(0, max_chars - len(notice))] + notice


def extract_key_stack_trace_windows(log_text: str, max_chars: int = 28000) -> str:
    if len(log_text) <= max_chars:
        return log_text

    lines = log_text.splitlines()
    total_lines = len(lines)
    keep_indices: set[int] = set()

    for i in range(min(45, total_lines)):
        keep_indices.add(i)
    for i in range(max(0, total_lines - 180), total_lines):
        keep_indices.add(i)

    for idx, line in enumerate(lines):
        if STACK_TRACE_SIGNATURE_REGEX.search(line) or re.search(r"\b(ERROR|FATAL|SEVERE|PANIC)\b", line):
            start_w = max(0, idx - 6)
            end_w = min(total_lines, idx + 28)
            for j in range(start_w, end_w):
                keep_indices.add(j)

    sorted_idx = sorted(keep_indices)
    out_lines = []
    prev_i = None
    for i in sorted_idx:
        if prev_i is not None and i > prev_i + 1:
            skipped = i - prev_i - 1
            out_lines.append(f"... [ omitted {skipped} routine log line(s) ] ...")
        out_lines.append(f"{i + 1:5d} | {lines[i]}")
        prev_i = i

    assembled = "\n".join(out_lines)
    if len(assembled) <= max_chars:
        return assembled
    head = assembled[:4500]
    tail = assembled[-(max_chars - 4600):]
    return f"{head}\n\n... [ truncated intermediate trace frames ] ...\n\n{tail}"


def format_code_or_log_attachment(text: str, is_log: bool, max_chars: int = 120000, is_source: bool = False) -> str:
    # A source file that merely mentions `TypeError:` is still source code, not a log
    if is_log or (not is_source and STACK_TRACE_SIGNATURE_REGEX.search(text[:8000])):
        return extract_key_stack_trace_windows(text, max_chars=28000)

    lines = text.splitlines()
    numbered_lines = [f"{idx:4d} | {line}" for idx, line in enumerate(lines, 1)]
    numbered_text = "\n".join(numbered_lines)

    if len(numbered_text) <= max_chars:
        return numbered_text
    half = max_chars // 2
    return (
        f"{numbered_text[:half]}\n\n"
        f"... [ file exceeds {max_chars} chars; middle section omitted ] ...\n\n"
        f"{numbered_text[-half:]}"
    )


def extract_youtube_id(url: str):
    try:
        parsed = urlparse(clean_url(url))
        host = (parsed.hostname or "").lower()
        if host in ("youtu.be", "www.youtu.be"):
            return parsed.path.lstrip("/").split("?")[0][:11]
        if host in ("youtube.com", "www.youtube.com", "m.youtube.com"):
            if parsed.path == "/watch":
                vid = parse_qs(parsed.query).get("v", [None])[0]
                return vid[:11] if vid else None
            for prefix in ("/shorts/", "/embed/", "/live/", "/v/"):
                if parsed.path.startswith(prefix):
                    return parsed.path[len(prefix):].split("/")[0].split("?")[0][:11]
    except Exception:
        pass
    return None


def _normalize_image_dedup_key(url: str) -> str:
    cu = clean_url(url)
    tw_media_m = re.search(r"pbs\.twimg\.com/media/([A-Za-z0-9_-]+)", cu)
    if tw_media_m:
        return f"twimg:{tw_media_m.group(1)}"
    px_img_m = re.search(r"i\.pximg\.net/.+?/(\d+_p\d+)", cu)
    if px_img_m:
        return f"pximg:{px_img_m.group(1)}"
    parsed = urlparse(cu)
    key = f"{parsed.netloc}{parsed.path}".lower()
    # The query can select a different image (`img.php?id=2`); Discord CDN queries are only expiry signatures
    if parsed.query and not parsed.netloc.lower().endswith(("discordapp.com", "discordapp.net")):
        key = f"{key}?{parsed.query}"
    return key


def _guess_image_filename_from_url(url: str, fallback_prefix: str = "embed_img") -> str:
    try:
        path = urlparse(url).path
        base = path.rsplit("/", 1)[-1].split("?")[0]
        if base and any(base.lower().endswith(ext) for ext in IMAGE_EXTENSIONS):
            return base[:80]
    except Exception:
        pass
    return f"{fallback_prefix}.jpg"


async def _download_remote_image_safe(url: str, referer: str = "") -> tuple[bytes, str] | None:
    try:
        safe_url = await validate_safe_public_url_async(url)
    except Exception as e:
        api_log(f"Embed Image SSRF/URL skip ({url[:60]}): {e}")
        return None
    # `safe_url` validated above only decides headers/filename; the fetch below re-validates every redirect hop

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    }
    lower_u = safe_url.lower()
    if referer:
        headers["Referer"] = referer
    elif "pximg.net" in lower_u or "pixiv.net" in lower_u:
        headers["Referer"] = f"{HTTPS}www.pixiv.net/"

    try:
        session = get_http_session()
        async with await open_safe_public_url_async(
            session, safe_url, headers=headers, timeout=aiohttp.ClientTimeout(total=12)
        ) as resp:
            if resp.status != 200:
                api_log(f"Embed Image HTTP {resp.status} -> {safe_url[:70]}")
                return None
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if ctype and not (ctype.startswith("image/") or "octet-stream" in ctype):
                return None
            c_len = int(resp.headers.get("Content-Length") or 0)
            if c_len > MAX_EMBED_IMAGE_BYTES:
                return None

            buf = bytearray()
            async for chunk in resp.content.iter_chunked(65536):
                buf.extend(chunk)
                if len(buf) > MAX_EMBED_IMAGE_BYTES:
                    return None
            if len(buf) < 512:
                return None
            fname = _guess_image_filename_from_url(safe_url)
            return bytes(buf), fname
    except Exception as e:
        api_log(f"Embed Image download note ({safe_url[:60]}): {type(e).__name__}")
        return None


def _normalize_fxtwitter_tweet_obj(tweet: dict, fallback_screen_name: str = "", fallback_id: str = "") -> dict:
    if isinstance(tweet.get("status"), dict) and "id" not in tweet:
        tweet = tweet["status"]

    author = tweet.get("author") or {}
    if not isinstance(author, dict):
        author = {}
    a_name = str(author.get("name") or "").strip()
    a_handle = str(author.get("screen_name") or fallback_screen_name or "").strip()
    tid = str(tweet.get("id") or fallback_id or "").strip()
    t_text = str(tweet.get("text") or "").strip()
    t_url = str(tweet.get("url") or f"{HTTPS}x.com/{a_handle or 'i'}/status/{tid}").strip()

    raw_rep_to = tweet.get("replying_to")
    rep_to_handle = ""
    rep_to_status = str(
        tweet.get("replying_to_status")
        or tweet.get("replying_to_status_id")
        or tweet.get("in_reply_to_status_id")
        or tweet.get("in_reply_to_status_id_str")
        or tweet.get("parent_id")
        or ""
    ).strip()

    if isinstance(raw_rep_to, dict):
        rep_to_handle = str(raw_rep_to.get("screen_name") or raw_rep_to.get("handle") or "").strip()
        if not rep_to_status:
            rep_to_status = str(
                raw_rep_to.get("status") or raw_rep_to.get("status_id") or raw_rep_to.get("id") or ""
            ).strip()
    elif isinstance(raw_rep_to, str):
        rep_to_handle = raw_rep_to.strip()

    if not rep_to_handle:
        rep_to_handle = str(tweet.get("in_reply_to_screen_name") or "").strip()

    conv_id = str(tweet.get("conversation_id") or tweet.get("conversation_id_str") or "").strip()

    photo_urls = []
    media = tweet.get("media") or {}
    if isinstance(media, dict):
        for ph in media.get("photos") or []:
            if isinstance(ph, dict) and ph.get("url"):
                photo_urls.append(ph["url"])
        if not photo_urls:
            for m_item in media.get("all") or []:
                if isinstance(m_item, dict):
                    u = m_item.get("url") or m_item.get("thumbnail_url")
                    if u and m_item.get("type") in ("photo", "image", "gif", "video"):
                        photo_urls.append(u)
    elif isinstance(media, list):
        for m_item in media:
            if isinstance(m_item, dict):
                u = m_item.get("url") or m_item.get("thumbnail_url")
                if u:
                    photo_urls.append(u)

    quote_info = None
    quote = tweet.get("quote")
    if isinstance(quote, dict):
        q_auth = quote.get("author") or {}
        q_handle = str(q_auth.get("screen_name") or "").strip() if isinstance(q_auth, dict) else ""
        q_text = str(quote.get("text") or "").strip()
        q_photos = []
        q_media = quote.get("media") or {}
        if isinstance(q_media, dict):
            for qph in q_media.get("photos") or []:
                if isinstance(qph, dict) and qph.get("url"):
                    q_photos.append(qph["url"])
        quote_info = {"handle": q_handle, "text": q_text, "photos": q_photos}

    return {
        "id": tid,
        "conversation_id": conv_id,
        "author_name": a_name,
        "author_handle": a_handle,
        "text": t_text,
        "url": t_url,
        "created_at": str(tweet.get("created_at") or "").strip(),
        "created_timestamp": int(tweet.get("created_timestamp") or 0),
        "likes": tweet.get("likes"),
        "retweets": tweet.get("retweets"),
        "replies_count": int(tweet.get("replies") or 0),
        "replying_to": rep_to_handle,
        "replying_to_status": rep_to_status,
        "photos": photo_urls,
        "quote": quote_info,
    }


async def _fetch_single_x_tweet_normalized(screen_name: str, tweet_id: str) -> dict | None:
    session = get_http_session()
    user_seg = screen_name or "i"
    endpoints = (
        f"{HTTPS}api.fxtwitter.com/{user_seg}/status/{tweet_id}",
        f"{HTTPS}api.fxtwitter.com/2/status/{tweet_id}",
        f"{HTTPS}api.vxtwitter.com/{user_seg}/status/{tweet_id}",
    )
    req_headers = {
        "User-Agent": "YukinonDiscordBot/2.0 (FxEmbed Client)",
        "Accept": "application/json",
    }
    for ep in endpoints:
        try:
            async with session.get(
                ep,
                headers=req_headers,
                timeout=aiohttp.ClientTimeout(total=6),
            ) as resp:
                if resp.status != 200:
                    continue
                data = await resp.json(content_type=None)
                if not isinstance(data, dict):
                    continue
                tweet = data.get("tweet") or data.get("status")
                if isinstance(tweet, dict):
                    return _normalize_fxtwitter_tweet_obj(
                        tweet, fallback_screen_name=screen_name, fallback_id=tweet_id
                    )
                if "text" in data or "mediaURLs" in data:
                    u_name = (data.get("user_name") or "").strip()
                    u_screen = (data.get("user_screen_name") or screen_name or "").strip()
                    t_text = (data.get("text") or "").strip()
                    media_urls = [
                        u for u in (data.get("mediaURLs") or [])
                        if isinstance(u, str) and any(
                            ext in u.lower() for ext in (".jpg", ".jpeg", ".png", ".webp", "pbs.twimg.com/media")
                        )
                    ]
                    return {
                        "id": str(tweet_id),
                        "conversation_id": str(data.get("conversationID") or ""),
                        "author_name": u_name,
                        "author_handle": u_screen,
                        "text": t_text,
                        "url": f"{HTTPS}x.com/{u_screen or 'i'}/status/{tweet_id}",
                        "created_at": "",
                        "created_timestamp": 0,
                        "likes": data.get("likes"),
                        "retweets": data.get("retweets"),
                        "replies_count": int(data.get("replies") or 0),
                        "replying_to": (data.get("replyingTo") or "").strip(),
                        "replying_to_status": str(data.get("replyingToID") or "").strip(),
                        "photos": media_urls,
                        "quote": None,
                    }
        except Exception:
            continue
    return None


def _collect_tweet_dicts_from_fxembed_v2_payload(payload, depth: int = 0) -> list[dict]:
    if depth > 6:
        return []
    found: list[dict] = []
    if isinstance(payload, list):
        for item in payload:
            found.extend(_collect_tweet_dicts_from_fxembed_v2_payload(item, depth + 1))
    elif isinstance(payload, dict):
        if isinstance(payload.get("status"), dict):
            found.append(payload["status"])
        elif isinstance(payload.get("tweet"), dict):
            found.append(payload["tweet"])
        elif "id" in payload and any(k in payload for k in ("text", "author", "media", "url")):
            found.append(payload)

        for key in ("thread", "statuses", "tweets", "conversation", "replies", "children", "items", "results", "data"):
            val = payload.get(key)
            if isinstance(val, (list, dict)):
                found.extend(_collect_tweet_dicts_from_fxembed_v2_payload(val, depth + 1))
    return found


async def _fetch_fxembed_v2_endpoints(endpoints: list[str], author_handle: str) -> list[dict]:
    if not endpoints:
        return []
    session = get_http_session()
    req_headers = {
        "User-Agent": "YukinonDiscordBot/2.0 (FxEmbed Client)",
        "Accept": "application/json",
    }

    async def _fetch_ep(url: str) -> list[dict]:
        try:
            async with session.get(
                url, headers=req_headers, timeout=aiohttp.ClientTimeout(total=6)
            ) as resp:
                if resp.status != 200:
                    return []
                data = await resp.json(content_type=None)
                return _collect_tweet_dicts_from_fxembed_v2_payload(data)
        except Exception:
            return []

    batches = await asyncio.gather(*[_fetch_ep(ep) for ep in endpoints], return_exceptions=True)
    normalized_by_id: dict[str, dict] = {}
    for batch in batches:
        if not isinstance(batch, list):
            continue
        for rt in batch:
            try:
                nt = _normalize_fxtwitter_tweet_obj(rt, fallback_screen_name=author_handle)
                if nt["id"] and nt["id"] not in normalized_by_id:
                    normalized_by_id[nt["id"]] = nt
            except Exception:
                continue
    return list(normalized_by_id.values())


async def _fetch_x_thread_candidates_from_fxembed_v2(
    tweet_id: str,
    author_handle: str,
    include_profile_scan: bool = False,
) -> list[dict]:
    """
    Fetches thread/conversation candidates for `tweet_id`.
    Heavy `/profile/{handle}/statuses` and `/media` endpoints are strictly opt-in
    (`include_profile_scan=True`) so ordinary single-image tweets with replies never
    trigger wasted author-timeline scrapes.
    """
    if not tweet_id:
        return []
    endpoints = [
        f"{HTTPS}api.fxtwitter.com/2/thread/{tweet_id}",
        f"{HTTPS}api.fxtwitter.com/2/conversation/{tweet_id}",
    ]
    if include_profile_scan and author_handle:
        endpoints.append(f"{HTTPS}api.fxtwitter.com/2/profile/{author_handle}/statuses")
        endpoints.append(f"{HTTPS}api.fxtwitter.com/2/profile/{author_handle}/media")
    return await _fetch_fxembed_v2_endpoints(endpoints, author_handle)


async def _fetch_x_author_profile_candidates_from_fxembed_v2(author_handle: str) -> list[dict]:
    if not author_handle:
        return []
    endpoints = [
        f"{HTTPS}api.fxtwitter.com/2/profile/{author_handle}/statuses",
        f"{HTTPS}api.fxtwitter.com/2/profile/{author_handle}/media",
    ]
    return await _fetch_fxembed_v2_endpoints(endpoints, author_handle)


def _find_next_x_thread_children(
    thread_pool: list[dict],
    curr_tail: dict,
    visited_ids: set[str],
    author_handle: str,
    root_conv_id: str,
) -> list[dict]:
    direct_children = [
        cand for cand in thread_pool
        if cand["id"] not in visited_ids
        and (not author_handle or cand["author_handle"].lower() == author_handle.lower())
        and cand.get("replying_to_status") == curr_tail["id"]
        and (len(cand["photos"]) >= 1 or _X_NEXT_PART_CAPTION_REGEX.search(cand["text"]))
    ]
    if direct_children:
        return direct_children

    curr_ts = curr_tail.get("created_timestamp") or 0
    for cand in thread_pool:
        if cand["id"] in visited_ids:
            continue
        if author_handle and cand["author_handle"].lower() != author_handle.lower():
            continue
        cand_parent = cand.get("replying_to_status") or ""
        if cand_parent and cand_parent not in visited_ids:
            continue

        same_conv_self_reply = bool(
            root_conv_id
            and cand.get("conversation_id") == root_conv_id
            and (not cand.get("replying_to") or cand.get("replying_to", "").lower() == author_handle.lower())
            and (len(cand["photos"]) >= 1 or _X_NEXT_PART_CAPTION_REGEX.search(cand["text"]))
        )
        cand_has_marker = bool(_X_NEXT_PART_CAPTION_REGEX.search(cand["text"]))
        cand_is_img_only = _is_image_only_or_minimal_reply(cand)

        # An unmarked photo post must be linked to the thread; time and author alone glue unrelated posts on
        cand_linked_img = cand_is_img_only and bool(
            cand_parent or (root_conv_id and cand.get("conversation_id") == root_conv_id)
        )
        if not (same_conv_self_reply or cand_has_marker or cand_linked_img):
            continue

        cand_ts = cand.get("created_timestamp") or 0
        if curr_ts and cand_ts and not (0 <= cand_ts - curr_ts <= 86400):
            continue
        direct_children.append(cand)
    return direct_children


async def _fetch_x_twitter_post_info(
    screen_name: str,
    tweet_id: str,
    max_parts: int = 6,
    max_images: int = MAX_BATCH_IMAGES,
) -> tuple[str, list[str]]:
    t0 = time.monotonic()
    anchor_tweet = await _fetch_single_x_tweet_normalized(screen_name, tweet_id)
    if not anchor_tweet:
        api_log(f"Embed Link (X/Twitter API) -> fallback to Discord native embed for tweet={tweet_id}")
        return "", []

    author_handle = anchor_tweet["author_handle"] or screen_name
    visited_ids: set[str] = {anchor_tweet["id"]}

    parent_chain: list[dict] = []
    curr = anchor_tweet
    for _ in range(4):
        p_id = curr.get("replying_to_status") or ""
        p_to = (curr.get("replying_to") or "").lower()
        if not p_id or p_id in visited_ids or (author_handle and p_to and p_to != author_handle.lower()):
            break
        parent_tweet = await _fetch_single_x_tweet_normalized(author_handle, p_id)
        if not parent_tweet:
            break
        if author_handle and parent_tweet["author_handle"].lower() != author_handle.lower():
            break
        visited_ids.add(parent_tweet["id"])
        parent_chain.append(parent_tweet)
        curr = parent_tweet

    parent_chain.reverse()
    ordered_tweets: list[dict] = parent_chain + [anchor_tweet]

    tail_tweet = ordered_tweets[-1]
    has_explicit_part_marker = any(_X_PART_1_SIGNAL_REGEX.search(t["text"]) for t in ordered_tweets)
    has_4_photo_manga_cue = (len(tail_tweet["photos"]) >= 4 and tail_tweet["replies_count"] > 0)
    has_forward_signal = bool(
        has_explicit_part_marker
        or (tail_tweet["replies_count"] > 0 and len(tail_tweet["photos"]) >= 1)
    )
    did_profile_scan = False

    effective_max_parts = max(1, int(max_parts or 6))
    effective_max_imgs = max(1, int(max_images or MAX_BATCH_IMAGES))
    if has_forward_signal and len(ordered_tweets) < effective_max_parts:
        # Stage 1: Lightweight thread + conversation lookup ONLY (never hits author /profile yet!)
        thread_pool = await _fetch_x_thread_candidates_from_fxembed_v2(
            tail_tweet["id"], author_handle, include_profile_scan=False
        )
        if ordered_tweets[0]["id"] != tail_tweet["id"] and len(thread_pool) <= 1:
            root_pool = await _fetch_x_thread_candidates_from_fxembed_v2(
                ordered_tweets[0]["id"], author_handle, include_profile_scan=False
            )
            existing_ids = {x["id"] for x in thread_pool}
            for item in root_pool:
                if item["id"] not in existing_ids:
                    thread_pool.append(item)

        root_conv_id = ordered_tweets[0].get("conversation_id") or ordered_tweets[0]["id"]

        # Stage 2: Targeted profile scan ONLY when explicit continuation markers (1/N, 1~3, つづく)
        # or a 4-photo manga post had zero continuation children in the thread/conversation endpoints.
        if (has_explicit_part_marker or has_4_photo_manga_cue) and author_handle:
            if not _find_next_x_thread_children(
                thread_pool, ordered_tweets[-1], visited_ids, author_handle, root_conv_id
            ):
                did_profile_scan = True
                profile_pool = await _fetch_x_author_profile_candidates_from_fxembed_v2(author_handle)
                existing_ids = {x["id"] for x in thread_pool}
                for item in profile_pool:
                    if item["id"] not in existing_ids:
                        thread_pool.append(item)

        for _ in range(max(5, effective_max_parts - 1)):
            if len(ordered_tweets) >= effective_max_parts:
                break
            curr_tail = ordered_tweets[-1]
            curr_range = _extract_x_page_range_bounds(curr_tail["text"])
            direct_children = _find_next_x_thread_children(
                thread_pool, curr_tail, visited_ids, author_handle, root_conv_id
            )
            if not direct_children and effective_max_parts > 6 and author_handle:
                hop_pool = await _fetch_x_thread_candidates_from_fxembed_v2(
                    curr_tail["id"], author_handle, include_profile_scan=False
                )
                existing_ids = {x["id"] for x in thread_pool}
                for item in hop_pool:
                    if item["id"] not in existing_ids:
                        thread_pool.append(item)
                direct_children = _find_next_x_thread_children(
                    thread_pool, curr_tail, visited_ids, author_handle, root_conv_id
                )
            if not direct_children:
                break

            def _child_sort_key(c: dict):
                range_bonus = 1
                if curr_range:
                    c_range = _extract_x_page_range_bounds(c["text"])
                    if c_range and c_range[0] == curr_range[1] + 1:
                        range_bonus = 0
                img_bonus = 0 if c.get("photos") else 1
                return (
                    range_bonus,
                    img_bonus,
                    c.get("created_timestamp") or 0,
                    int(c["id"]) if c["id"].isdigit() else 0,
                )

            direct_children.sort(key=_child_sort_key)
            next_part = direct_children[0]
            visited_ids.add(next_part["id"])
            ordered_tweets.append(next_part)

    merged_photo_urls: list[str] = []
    seen_photo_keys: set[str] = set()
    total_unique_photos = 0
    for tw in ordered_tweets:
        p_list = list(tw["photos"])
        if not p_list and tw.get("quote") and tw["quote"].get("photos"):
            p_list = list(tw["quote"]["photos"])
        for pu in p_list:
            dkey = _normalize_image_dedup_key(pu)
            if pu and dkey not in seen_photo_keys:
                seen_photo_keys.add(dkey)
                total_unique_photos += 1
                if len(merged_photo_urls) < effective_max_imgs:
                    merged_photo_urls.append(pu)

    primary = ordered_tweets[0]
    _core_author, _author_promo = _clean_social_author_display_name(primary["author_name"])
    a_disp = (
        f"{_core_author} (@{primary['author_handle']})"
        if primary["author_handle"]
        else _core_author
    )

    if len(ordered_tweets) == 1:
        lines = [
            f"Platform: X (Twitter) | Post URL: {primary['url']}",
            f"Author / Artist: {a_disp}",
            *( [f"Author Profile Tag: {_author_promo}"] if _author_promo else [] ),
            f"Post Caption / Title Text: {primary['text'] or '(No text caption)'}",
        ]
        if primary["created_at"]:
            lines.append(f"Posted At: {primary['created_at']}")
        if primary["likes"] is not None or primary["retweets"] is not None:
            lines.append(f"Engagement: {primary['likes'] or 0} Likes | {primary['retweets'] or 0} Reposts")
        q_obj = primary.get("quote")
        if q_obj and q_obj.get("text"):
            lines.append(f"Quoted Post (@{q_obj['handle']}):\n{q_obj['text']}")
    else:
        lines = [
            f"Platform: X (Twitter) Multi-Part Thread ({len(ordered_tweets)} Connected Parts) | Root URL: {primary['url']}",
            f"Author / Artist: {a_disp}",
            *( [f"Author Profile Tag: {_author_promo}"] if _author_promo else [] ),
            f"Total Collected Images Across Thread: {len(merged_photo_urls)} (capped at {effective_max_imgs})",
        ]
        for idx, tw in enumerate(ordered_tweets, 1):
            cap_disp = tw["text"] or "(Image-only continuation reply — no text caption)"
            lines.append(
                f"\n[Part {idx}/{len(ordered_tweets)} — {tw['url']} ({len(tw['photos'])} photo(s))]\n"
                f"Caption: {cap_disp}"
            )
            q_obj = tw.get("quote")
            if q_obj and q_obj.get("text"):
                lines.append(f"Quoted Post (@{q_obj['handle']}): {q_obj['text']}")

    if total_unique_photos > len(merged_photo_urls):
        lines.append(f"Notice: Collected first {len(merged_photo_urls)} of {total_unique_photos} photo(s) (max {MAX_BATCH_IMAGES} per request).")
    api_log(
        f"Embed Link (FxTwitter) -> tweet={tweet_id}, parts={len(ordered_tweets)}, "
        f"photos={len(merged_photo_urls)}, profile_scan={did_profile_scan} ({time.monotonic() - t0:.2f}s)"
    )
    return "\n".join(lines), merged_photo_urls


async def fetch_x_thread_continuation_after_part_async(
    screen_name: str,
    tail_tweet_id: str,
    existing_dedup_keys: set[str] | None = None,
    max_extra_parts: int = 6,
    max_extra_images: int = 24,
    root_tweet_id: str = "",
) -> tuple[list[tuple[bytes, str, str]], list[str]]:
    """
    Fetches ONLY the remaining X/Twitter thread parts after `tail_tweet_id` (e.g. Parts 7..12)
    when in-bubble manga translation runs on a 6-part-capped thread, skipping any image URLs
    already present in `existing_dedup_keys` so Parts 1..6 are never re-downloaded.
    Returns `(new_downloaded_images, extra_meta_sections)`.
    """
    if not tail_tweet_id or max_extra_parts <= 0 or max_extra_images <= 0:
        return [], []
    t0 = time.monotonic()
    seen_img_keys: set[str] = set(existing_dedup_keys or set())
    visited_ids: set[str] = {str(tail_tweet_id).strip()}
    anchor = await _fetch_single_x_tweet_normalized(screen_name or "i", str(tail_tweet_id).strip())
    if not anchor:
        return [], []

    author_handle = anchor["author_handle"] or screen_name
    thread_pool = await _fetch_x_thread_candidates_from_fxembed_v2(
        anchor["id"], author_handle, include_profile_scan=False
    )
    root_conv_id = anchor.get("conversation_id") or str(root_tweet_id or "").strip() or anchor["id"]
    if author_handle and not _find_next_x_thread_children(
        thread_pool, anchor, visited_ids, author_handle, root_conv_id
    ):
        profile_pool = await _fetch_x_author_profile_candidates_from_fxembed_v2(author_handle)
        existing_ids = {x["id"] for x in thread_pool}
        for item in profile_pool:
            if item["id"] not in existing_ids:
                thread_pool.append(item)

    extra_tweets: list[dict] = []
    curr_tail = anchor
    for _ in range(max_extra_parts):
        curr_range = _extract_x_page_range_bounds(curr_tail["text"])
        direct_children = _find_next_x_thread_children(
            thread_pool, curr_tail, visited_ids, author_handle, root_conv_id
        )
        if not direct_children and author_handle:
            more_pool = await _fetch_x_thread_candidates_from_fxembed_v2(
                curr_tail["id"], author_handle, include_profile_scan=False
            )
            existing_ids = {x["id"] for x in thread_pool}
            for item in more_pool:
                if item["id"] not in existing_ids:
                    thread_pool.append(item)
            direct_children = _find_next_x_thread_children(
                thread_pool, curr_tail, visited_ids, author_handle, root_conv_id
            )
        if not direct_children:
            break

        def _child_sort_key(c: dict):
            range_bonus = 1
            if curr_range:
                c_range = _extract_x_page_range_bounds(c["text"])
                if c_range and c_range[0] == curr_range[1] + 1:
                    range_bonus = 0
            img_bonus = 0 if c.get("photos") else 1
            return (
                range_bonus,
                img_bonus,
                c.get("created_timestamp") or 0,
                int(c["id"]) if c["id"].isdigit() else 0,
            )

        direct_children.sort(key=_child_sort_key)
        next_part = direct_children[0]
        visited_ids.add(next_part["id"])
        extra_tweets.append(next_part)
        curr_tail = next_part

    if not extra_tweets:
        return [], []

    candidate_urls: list[str] = []
    meta_lines: list[str] = [
        f"=== Extended X (Twitter) Thread Continuation (+{len(extra_tweets)} Additional Part(s)) ==="
    ]
    for idx, tw in enumerate(extra_tweets, 1):
        cap_disp = tw["text"] or "(Image-only continuation reply — no text caption)"
        meta_lines.append(
            f"[Extra Part +{idx} — {tw['url']} ({len(tw['photos'])} photo(s))]\nCaption: {cap_disp}"
        )
        p_list = list(tw["photos"])
        if not p_list and tw.get("quote") and tw["quote"].get("photos"):
            p_list = list(tw["quote"]["photos"])
        for pu in p_list:
            dkey = _normalize_image_dedup_key(pu)
            if pu and dkey not in seen_img_keys and len(candidate_urls) < max_extra_images:
                seen_img_keys.add(dkey)
                candidate_urls.append(pu)

    downloaded_extra: list[tuple[bytes, str, str]] = []
    if candidate_urls:
        dl_sem = asyncio.Semaphore(6)

        async def _bounded_dl(img_u: str):
            async with dl_sem:
                return await _download_remote_image_safe(img_u)

        results = await asyncio.gather(*[_bounded_dl(u) for u in candidate_urls], return_exceptions=True)
        for img_u, res in zip(candidate_urls, results):
            if isinstance(res, tuple) and len(res) == 2:
                downloaded_extra.append((res[0], res[1], img_u))

    api_log(
        f"Embed Link (FxTwitter Continuation) -> tail={tail_tweet_id}, "
        f"extra_parts={len(extra_tweets)}, extra_photos={len(downloaded_extra)} ({time.monotonic() - t0:.2f}s)"
    )
    return downloaded_extra, ["\n".join(meta_lines)]


async def _fetch_pixiv_artwork_info(illust_id: str) -> tuple[str, list[str]]:
    t0 = time.monotonic()
    session = get_http_session()
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Referer": f"{HTTPS}www.pixiv.net/artworks/{illust_id}",
        "Accept": "application/json",
    }
    meta_url = f"{HTTPS}www.pixiv.net/ajax/illust/{illust_id}?lang=en"
    pages_url = f"{HTTPS}www.pixiv.net/ajax/illust/{illust_id}/pages?lang=en"

    try:
        async with session.get(meta_url, headers=headers, timeout=aiohttp.ClientTimeout(total=8)) as resp:
            if resp.status != 200:
                return "", []
            payload = await resp.json(content_type=None)
            if payload.get("error"):
                return "", []
            body = payload.get("body") or {}

            title = (body.get("title") or "").strip()
            user_name = (body.get("userName") or "").strip()
            user_id = str(body.get("userId") or "").strip()
            page_count = int(body.get("pageCount") or 1)
            desc_raw = re.sub(r"<[^>]+>", " ", body.get("description") or "").strip()
            desc_clean = re.sub(r"\s+", " ", desc_raw)[:600]

            tags_list = []
            for t_obj in ((body.get("tags") or {}).get("tags") or [])[:15]:
                if isinstance(t_obj, dict):
                    t_jp = t_obj.get("tag") or ""
                    t_en = ((t_obj.get("translation") or {}).get("en")) or ""
                    tags_list.append(f"{t_jp} ({t_en})" if t_en else t_jp)

            image_urls = []
            urls_obj = body.get("urls") or {}
            primary_u = urls_obj.get("regular") or urls_obj.get("small") or urls_obj.get("original")
            if primary_u:
                image_urls.append(primary_u)

            if page_count > 1:
                try:
                    async with session.get(pages_url, headers=headers, timeout=aiohttp.ClientTimeout(total=8)) as p_resp:
                        if p_resp.status == 200:
                            p_data = await p_resp.json(content_type=None)
                            p_items = p_data.get("body") or []
                            extracted_pages = []
                            for item in p_items[:MAX_BATCH_IMAGES]:
                                u_map = (item.get("urls") or {}) if isinstance(item, dict) else {}
                                pu = u_map.get("regular") or u_map.get("small")
                                if pu:
                                    extracted_pages.append(pu)
                            if extracted_pages:
                                image_urls = extracted_pages
                except Exception:
                    pass

            lines = [
                f"Platform: Pixiv | Artwork URL: {HTTPS}www.pixiv.net/artworks/{illust_id}",
                f"Artwork Title / Caption: {title}",
                f"Artist / Illustrator: {user_name} (Pixiv User ID: {user_id})",
                f"Total Pages: {page_count}",
            ]
            if tags_list:
                lines.append(f"Tags: {', '.join(tags_list)}")
            if desc_clean:
                lines.append(f"Artist Caption: {desc_clean}")

            api_log(
                f"Embed Link (Pixiv AJAX) -> illust={illust_id}, pages={len(image_urls)} ({time.monotonic() - t0:.2f}s)"
            )
            return "\n".join(lines), image_urls[:MAX_BATCH_IMAGES]
    except Exception as e:
        api_log(f"Embed Link (Pixiv AJAX) -> skipped ({type(e).__name__})")
        return "", []


async def _fetch_bsky_post_info(handle: str, rkey: str) -> tuple[str, list[str]]:
    session = get_http_session()
    try:
        resolve_url = f"{HTTPS}public.api.bsky.app/xrpc/com.atproto.identity.resolveHandle?handle={quote_plus(handle)}"
        async with session.get(resolve_url, timeout=aiohttp.ClientTimeout(total=6)) as r1:
            if r1.status != 200:
                return "", []
            did = (await r1.json()).get("did")
            if not did:
                return "", []

        uri = f"at://{did}/app.bsky.feed.post/{rkey}"
        thread_url = f"{HTTPS}public.api.bsky.app/xrpc/app.bsky.feed.getPostThread?uri={quote_plus(uri)}&depth=0"
        async with session.get(thread_url, timeout=aiohttp.ClientTimeout(total=6)) as r2:
            if r2.status != 200:
                return "", []
            post = ((await r2.json()).get("thread") or {}).get("post") or {}
            author = post.get("author") or {}
            record = post.get("record") or {}
            embed = post.get("embed") or {}
            img_urls = []
            # A quote post with media nests the images one level down (app.bsky.embed.recordWithMedia)
            for img_obj in embed.get("images") or (embed.get("media") or {}).get("images") or []:
                if isinstance(img_obj, dict) and img_obj.get("fullsize"):
                    img_urls.append(img_obj["fullsize"])

            lines = [
                f"Platform: Bluesky | Post URL: {HTTPS}bsky.app/profile/{handle}/post/{rkey}",
                f"Author: {author.get('displayName') or handle} (@{handle})",
                f"Post Caption / Content:\n{record.get('text') or '(No text caption)'}",
            ]
            return "\n".join(lines), img_urls
    except Exception:
        return "", []


def _extract_native_discord_embeds_data(embeds: list[discord.Embed]) -> tuple[list[str], list[str]]:
    meta_blocks = []
    image_urls = []
    seen_dedup_keys = set()

    for idx, emb in enumerate(embeds, 1):
        parts = []
        if emb.provider and emb.provider.name:
            parts.append(f"Provider: {emb.provider.name}")
        if emb.author and emb.author.name:
            a_str = f"Author / Artist: {emb.author.name}"
            if emb.author.url:
                a_str += f" ({emb.author.url})"
            parts.append(a_str)
        if emb.title:
            parts.append(f"Embed Title: {emb.title}")
        if emb.url:
            parts.append(f"URL: {emb.url}")
        if emb.description:
            parts.append(f"Post Caption / Description:\n{emb.description[:3000]}")
        for fld in emb.fields:
            if fld.name or fld.value:
                parts.append(f"- {fld.name}: {fld.value}")
        if emb.footer and emb.footer.text:
            parts.append(f"Footer: {emb.footer.text}")

        for img_candidate in (
            getattr(emb.image, "url", None),
            getattr(emb.image, "proxy_url", None),
            getattr(emb.thumbnail, "url", None),
            getattr(emb.thumbnail, "proxy_url", None),
        ):
            if img_candidate and isinstance(img_candidate, str):
                clean_img = clean_url(img_candidate)
                dkey = _normalize_image_dedup_key(clean_img)
                if clean_img and dkey not in seen_dedup_keys:
                    seen_dedup_keys.add(dkey)
                    image_urls.append(clean_img)
                break

        if parts:
            meta_blocks.append(f"[Discord Embed #{idx}]\n" + "\n".join(parts))

    return meta_blocks, image_urls


async def collect_embedded_images_and_metadata(
    message: discord.Message,
    ref_msg: discord.Message | None = None,
    max_images: int = MAX_BATCH_IMAGES,
    max_parts: int = 6,
) -> tuple[list[tuple[bytes, str, str]], list[str], set[str]]:
    """
    Resolves X/Twitter (with multi-part thread continuation), Pixiv, Bluesky, direct image URLs,
    and Discord native embeds with ZERO unnecessary 1.0s embed sleep on API-handled social links.
    """
    ceiling_cap = max(MAX_BATCH_IMAGES, int(max_images or MAX_BATCH_IMAGES))
    effective_cap = min(ceiling_cap, max(1, int(max_images or MAX_BATCH_IMAGES)))
    downloaded_images: list[tuple[bytes, str, str]] = []
    metadata_sections: list[str] = []
    handled_urls: set[str] = set()
    candidate_image_urls: list[tuple[str, str]] = []
    seen_dedup_keys: set[str] = set()
    resolved_social_api_post = False

    skipped_over_cap = 0
    failed_urls: list[str] = []
    downloaded_bytes = 0
    skipped_over_budget = 0

    def _queue_img(u: str, referer: str = ""):
        nonlocal skipped_over_cap
        cu = clean_url(u)
        dkey = _normalize_image_dedup_key(cu)
        if cu and dkey not in seen_dedup_keys:
            seen_dedup_keys.add(dkey)
            if len(candidate_image_urls) >= effective_cap:
                skipped_over_cap += 1
                return
            candidate_image_urls.append((cu, referer))

    target_msgs = [message]
    if ref_msg is not None:
        target_msgs.append(ref_msg)

    all_urls: list[str] = []
    for m in target_msgs:
        for u in URL_REGEX.findall(m.content or ""):
            cu = clean_url(u)
            if cu and cu not in all_urls:
                all_urls.append(cu)

    # First resolve all direct social/image APIs (instant — zero Discord embed sleep!)
    for url in all_urls[:6]:
        tw_m = TWITTER_STATUS_URL_REGEX.search(url)
        if tw_m:
            handled_urls.add(url)
            screen_name, tweet_id = tw_m.group(1), tw_m.group(2)
            tw_meta, tw_photos = await _fetch_x_twitter_post_info(
                screen_name, tweet_id, max_parts=max_parts, max_images=effective_cap
            )
            if tw_meta:
                resolved_social_api_post = True
                metadata_sections.append(f"=== Embedded X (Twitter) Post Metadata & Caption ===\n{tw_meta}")
            for p_url in tw_photos:
                _queue_img(p_url)
            if not tw_meta and not tw_photos:
                failed_urls.append(url)
            continue

        px_m = PIXIV_ILLUST_URL_REGEX.search(url)
        if px_m:
            handled_urls.add(url)
            illust_id = px_m.group(1)
            px_meta, px_photos = await _fetch_pixiv_artwork_info(illust_id)
            if px_meta:
                resolved_social_api_post = True
                metadata_sections.append(f"=== Embedded Pixiv Artwork Metadata & Caption ===\n{px_meta}")
            for p_url in px_photos:
                _queue_img(p_url, referer=f"{HTTPS}www.pixiv.net/artworks/{illust_id}")
            if not px_meta and not px_photos:
                failed_urls.append(url)
            continue

        bsky_m = BSKY_POST_URL_REGEX.search(url)
        if bsky_m:
            handled_urls.add(url)
            b_meta, b_photos = await _fetch_bsky_post_info(bsky_m.group(1), bsky_m.group(2))
            if b_meta:
                resolved_social_api_post = True
                metadata_sections.append(f"=== Embedded Bluesky Post Metadata & Caption ===\n{b_meta}")
            for p_url in b_photos:
                _queue_img(p_url)
            if not b_meta and not b_photos:
                failed_urls.append(url)
            continue

        if DIRECT_IMAGE_URL_REGEX.match(url):
            handled_urls.add(url)
            _queue_img(url)

    # Only wait briefly for Discord native embeds if we still have no API-resolved images/meta and an unhandled URL exists
    if (not resolved_social_api_post and not candidate_image_urls) and all_urls and not message.embeds:
        has_non_yt_unhandled = any(
            (u not in handled_urls or u in failed_urls) and not extract_youtube_id(u) for u in all_urls
        )
        if has_non_yt_unhandled and getattr(message, "id", 0):
            for _wait_sec in (0.8, 0.9):
                try:
                    await asyncio.sleep(_wait_sec)
                    refetched = await message.channel.fetch_message(message.id)
                    target_msgs[0] = refetched
                    if getattr(refetched, "embeds", None):
                        break
                except Exception:
                    break

    if not resolved_social_api_post or not candidate_image_urls:
        for m in target_msgs:
            if not m.embeds:
                continue
            non_yt_embeds = [
                e for e in m.embeds
                if not (e.url and extract_youtube_id(e.url))
            ]
            if not non_yt_embeds:
                continue
            emb_meta_list, emb_img_urls = _extract_native_discord_embeds_data(non_yt_embeds)
            for idx, e_meta in enumerate(emb_meta_list):
                if not metadata_sections or idx > 0:
                    metadata_sections.append(f"=== Discord Link Embed Metadata & Caption ===\n{e_meta}")
            for e_img in emb_img_urls:
                _queue_img(e_img)

    if skipped_over_cap > 0:
        metadata_sections.append(f"[Image Limit Notice: Found {effective_cap + skipped_over_cap} unique image(s) across link(s); processing first {effective_cap} image(s).]")

    if candidate_image_urls:
        dl_sem = asyncio.Semaphore(6)

        async def _bounded_dl(img_u: str, ref: str):
            nonlocal downloaded_bytes, skipped_over_budget
            async with dl_sem:
                if downloaded_bytes >= MAX_MESSAGE_IMAGE_BYTES:
                    skipped_over_budget += 1
                    return None
                got = await _download_remote_image_safe(img_u, referer=ref)
                if got:
                    if downloaded_bytes + len(got[0]) > MAX_MESSAGE_IMAGE_BYTES:
                        skipped_over_budget += 1
                        return None
                    downloaded_bytes += len(got[0])
                return got

        tasks = [
            _bounded_dl(img_u, ref)
            for img_u, ref in candidate_image_urls[:effective_cap]
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for (img_u, _), res in zip(candidate_image_urls[:effective_cap], results):
            if isinstance(res, tuple) and len(res) == 2:
                raw_b, fname = res
                downloaded_images.append((raw_b, fname, img_u))
            elif DIRECT_IMAGE_URL_REGEX.match(img_u) and img_u in handled_urls:
                failed_urls.append(img_u)

    if skipped_over_budget:
        metadata_sections.append(f"[Image Limit Notice: {skipped_over_budget} image(s) were skipped to save memory and were not read.]")
    # Say so when a link gave nothing at all, so the reply cannot invent what was behind it
    if failed_urls:
        nothing_loaded = not downloaded_images and not metadata_sections
        embedded = {clean_url(e.url) for tm in target_msgs for e in (getattr(tm, "embeds", None) or []) if e.url}
        for bad_url in failed_urls:
            # A link that Discord embedded was still read, unless nothing at all came through
            if not nothing_loaded and bad_url in embedded:
                continue
            metadata_sections.append(f"[Link Notice: could not load `{bad_url}`. Say so and do not guess its content.]")

    metadata_sections = [_neutralize_control_markers(s) for s in metadata_sections]
    debug_log("web", "EmbedCollect", f"urls={len(all_urls)} social_api={resolved_social_api_post} embeds={len(getattr(target_msgs[0], 'embeds', None) or [])} meta={len(metadata_sections)} imgs={len(downloaded_images)} handled={len(handled_urls)}", preview="\n".join(metadata_sections))
    return downloaded_images, metadata_sections, handled_urls


def _fetch_youtube_transcript_only_sync(video_id: str) -> str:
    proxy_cfg = (
        GenericProxyConfig(http_url=YOUTUBE_PROXY_URL, https_url=YOUTUBE_PROXY_URL)
        if YOUTUBE_PROXY_URL else None
    )
    try:
        # requests has no default timeout; without one a stalled YouTube call hangs the whole reply
        http_client = requests.Session()
        http_client.request = functools.partial(http_client.request, timeout=YOUTUBE_HTTP_TIMEOUT_SEC)
        ytt_api = YouTubeTranscriptApi(proxy_config=proxy_cfg, http_client=http_client)
        preferred_langs = ["th", "ja", "en", "en-US", "en-GB"]
        try:
            fetched = ytt_api.fetch(video_id, languages=preferred_langs)
            return " ".join(s.text for s in fetched).strip()
        except Exception:
            transcript_list = ytt_api.list(video_id)
            for lang_code in preferred_langs:
                try:
                    tr_obj = transcript_list.find_transcript([lang_code])
                    fetched = tr_obj.fetch()
                    txt = " ".join(s.text for s in fetched).strip()
                    if txt:
                        return txt
                except Exception:
                    continue
    except Exception:
        pass
    return ""


async def fetch_youtube_context_async(
    video_id: str, discord_embed_info: dict | None = None, max_chars: int = 20000
) -> str:
    """
    Async YouTube inspector: runs oEmbed/watch-page HTML scraping via pooled `aiohttp`
    concurrently with `YouTubeTranscriptApi`, then enriches sparse trailers via async web search.
    """
    t0 = time.monotonic()
    watch_url = clean_url(f"{HTTPS}www.youtube.com/watch?v={video_id}")
    title = (discord_embed_info or {}).get("title", "").strip()
    author = (discord_embed_info or {}).get("author", "").strip()
    description = (discord_embed_info or {}).get("description", "").strip()
    session = get_http_session()

    async def _fetch_meta() -> tuple[str, str, str]:
        loc_title, loc_author, loc_desc = title, author, description
        if not loc_title or not loc_author:
            for oe_endpoint in (
                clean_url(f"{HTTPS}noembed.com/embed?url={quote_plus(watch_url)}"),
                clean_url(f"{HTTPS}www.youtube.com/oembed?url={quote_plus(watch_url)}&format=json"),
            ):
                try:
                    async with session.get(
                        oe_endpoint,
                        headers={"User-Agent": "Mozilla/5.0"},
                        timeout=aiohttp.ClientTimeout(total=6),
                    ) as resp:
                        if resp.status == 200:
                            oe_data = await resp.json(content_type=None)
                            loc_title = loc_title or (oe_data.get("title") or "").strip()
                            loc_author = loc_author or (oe_data.get("author_name") or "").strip()
                            if loc_title and loc_author:
                                break
                except Exception:
                    continue

        if len(loc_desc) < 200 or not loc_title:
            try:
                async with session.get(
                    watch_url,
                    headers={
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                        "Accept-Language": "ja,th;q=0.9,en-US;q=0.8,en;q=0.7",
                    },
                    timeout=aiohttp.ClientTimeout(total=8),
                ) as resp:
                    if resp.status == 200:
                        html_str = await resp.text(errors="replace")
                        if not loc_title:
                            t_m = re.search(r'<meta\s+name="title"\s+content="([^"]+)"', html_str)
                            if t_m:
                                loc_title = t_m.group(1).strip()
                        desc_m = re.search(r'"shortDescription"\s*:\s*"((?:\\.|[^"\\])*)"', html_str)
                        if desc_m:
                            try:
                                full_d = json.loads(f'"{desc_m.group(1)}"').strip()
                            except Exception:
                                full_d = desc_m.group(1).replace("\\n", "\n").strip()
                            if len(full_d) > len(loc_desc):
                                loc_desc = full_d
            except Exception as e:
                api_log(f"YouTube HTML metadata note ({video_id}): {type(e).__name__}")
        return loc_title, loc_author, loc_desc

    async def _fetch_transcript() -> str:
        try:
            return await asyncio.wait_for(asyncio.to_thread(_fetch_youtube_transcript_only_sync, video_id), timeout=25)
        except asyncio.TimeoutError:
            api_log(f"YouTube transcript -> timed out ({video_id})")
            return ""

    (title, author, description), transcript_text = await asyncio.gather(_fetch_meta(), _fetch_transcript())
    title, author, description, transcript_text = (
        _neutralize_control_markers(s) for s in (title, author, description, transcript_text)
    )

    search_enrichment = ""
    if len(transcript_text) < 120 and title:
        clean_title_for_search = re.sub(
            r"[|_—–-]\s*(?:Release Date Trailer|Official Trailer|Trailer|PV|Teaser).*",
            "",
            title,
            flags=re.IGNORECASE,
        ).strip()
        try:
            search_enrichment = await run_safe_web_search_async(
                f"{clean_title_for_search or title} {author}".strip(), max_results=4
            )
        except Exception:
            pass

    api_log(
        f"YouTube -> id={video_id} (title={'yes' if title else 'no'}, "
        f"desc={len(description)}c, transcript={len(transcript_text)}c, {time.monotonic() - t0:.2f}s)"
    )

    sections = [f"YouTube Video ID: {video_id}"]
    if title:
        sections.append(f"Video Title: {title}")
    if author:
        sections.append(f"Channel / Uploader: {author}")
    if description:
        sections.append(f"Official Video Description:\n{description[:6000]}")
    if transcript_text:
        sections.append(f"Video Subtitles / Transcript:\n{transcript_text[:14000]}")
    if search_enrichment and 'status="no_results"' not in search_enrichment:
        sections.append(f"Supplemental Web Search Context:\n{search_enrichment}")

    return "\n\n".join(sections)[:max_chars]


def fetch_youtube_context_sync(
    video_id: str, discord_embed_info: dict | None = None, max_chars: int = 20000
) -> str:
    """Backward-compatible synchronous wrapper around `fetch_youtube_context_async`."""
    return asyncio.run(fetch_youtube_context_async(video_id, discord_embed_info=discord_embed_info, max_chars=max_chars))


async def _search_saucenao_async(raw_bytes: bytes, filename: str) -> str:
    if not SAUCENAO_API_KEY:
        return ""
    t0 = time.monotonic()
    saucenao_url = clean_url(
        f"{HTTPS}saucenao.com/search.php?output_type=2&numres=4&api_key={SAUCENAO_API_KEY}"
    )
    try:
        form = aiohttp.FormData()
        form.add_field("file", raw_bytes, filename=filename, content_type="application/octet-stream")
        session = get_http_session()
        async with session.post(
            saucenao_url, data=form, timeout=aiohttp.ClientTimeout(total=6)
        ) as resp:
            if resp.status != 200:
                return ""
            data = await resp.json(content_type=None)

            results = data.get("results") or []
            matches = []
            for item in results:
                hdr = item.get("header") or {}
                sim = float(hdr.get("similarity") or 0.0)
                if sim < 68.0:
                    continue
                d = item.get("data") or {}
                title = d.get("title") or d.get("source") or d.get("eng_name") or d.get("jp_name") or ""
                part = d.get("part") or ""
                author = d.get("member_name") or d.get("author") or d.get("creator") or ""
                if isinstance(author, list):
                    author = ", ".join(str(x) for x in author)
                characters = d.get("characters") or ""
                material = d.get("material") or ""
                pixiv_id = d.get("pixiv_id")
                ext_urls = d.get("ext_urls") or []
                if pixiv_id and not any("pixiv.net" in u for u in ext_urls):
                    ext_urls.insert(0, f"{HTTPS}www.pixiv.net/artworks/{pixiv_id}")

                info_parts = [f"Similarity: {sim:.1f}%" + (" (low: possible match only, do not state as fact)" if sim < 80 else "")]
                if title:
                    info_parts.append(f"Title/Source: {title}{f' ({part})' if part else ''}")
                if material:
                    info_parts.append(f"Series/Material: {material}")
                if characters:
                    info_parts.append(f"Character(s): {characters}")
                if author:
                    info_parts.append(f"Artist/Author: {author}")
                if ext_urls:
                    info_parts.append(f"URLs: {' | '.join(ext_urls[:2])}")
                matches.append("- " + " | ".join(info_parts))

            if matches:
                api_log(f"ReverseImage (SauceNAO) -> {len(matches)} match(es) ({time.monotonic() - t0:.2f}s)")
                return "=== SauceNAO Reverse Image Matches (Pixiv / Manga / Art) ===\n" + "\n".join(matches[:3])
    except Exception as e:
        api_log(f"ReverseImage (SauceNAO) -> skipped ({type(e).__name__})")
    return ""


async def _search_iqdb_keyless_async(raw_bytes: bytes, filename: str) -> str:
    t0 = time.monotonic()
    iqdb_url = f"{HTTPS}iqdb.org/"
    try:
        def _make_thumb(b: bytes) -> bytes:
            from PIL import Image
            img = _open_image_bounded(b, 600)
            img.thumbnail((600, 600), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            img.close()
            return buf.getvalue()

        thumb_bytes = await asyncio.to_thread(_make_thumb, raw_bytes)
        form = aiohttp.FormData()
        form.add_field("file", thumb_bytes, filename="query.jpg", content_type="image/jpeg")
        session = get_http_session()
        async with session.post(
            iqdb_url,
            data=form,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=aiohttp.ClientTimeout(total=6),
        ) as resp:
            if resp.status != 200:
                return ""
            html_text = await resp.text()

            if "Best match" not in html_text:
                return ""
            sim_m = re.search(r"(\d+)%\s*similarity", html_text)
            if not sim_m or int(sim_m.group(1)) < 72:
                return ""
            sim_pct = int(sim_m.group(1))

            link_m = re.search(
                r'Best match.*?href=["\']((?:https?:)?//[^"\']+)["\'][^>]*>\s*<img[^>]*alt=["\']([^"\']*)["\']',
                html_text,
                re.DOTALL | re.IGNORECASE,
            )
            if not link_m:
                return ""
            match_url = link_m.group(1)
            if match_url.startswith("//"):
                match_url = "https:" + match_url
            alt_tags = link_m.group(2).strip()

            api_log(f"ReverseImage (IQDB Keyless) -> {sim_pct}% match ({time.monotonic() - t0:.2f}s)")
            return (
                f"=== IQDB Reverse Illustration Match ===\n"
                f"- Similarity: {sim_pct}%{' (low: possible match only, do not state as fact)' if sim_pct < 85 else ''} | Source Archive URL: {match_url}\n"
                f"- Detected Tags / Character / Series: {alt_tags}"
            )
    except Exception:
        return ""


async def _search_tracemoe_async(raw_bytes: bytes, mime_type: str) -> str:
    t0 = time.monotonic()
    trace_url = f"{HTTPS}api.trace.moe/search?anilistInfo&cutBorders"
    try:
        session = get_http_session()
        async with session.post(
            trace_url,
            data=raw_bytes,
            headers={"Content-Type": mime_type},
            timeout=aiohttp.ClientTimeout(total=6),
        ) as resp:
            if resp.status != 200:
                return ""
            data = await resp.json()

            docs = data.get("result") or []
            if not docs:
                return ""
            top = docs[0]
            sim = float(top.get("similarity") or 0.0) * 100.0
            if sim < 87.0:
                return ""

            anilist = top.get("anilist") or {}
            title_obj = anilist.get("title") if isinstance(anilist, dict) else {}
            romaji = (title_obj or {}).get("romaji") or ""
            english = (title_obj or {}).get("english") or ""
            native = (title_obj or {}).get("native") or ""
            mal_id = anilist.get("idMal") if isinstance(anilist, dict) else None
            ani_id = anilist.get("id") if isinstance(anilist, dict) else None

            ep = top.get("episode") or "Movie/OVA"
            from_sec = int(float(top.get("from") or 0))
            mm, ss = divmod(from_sec, 60)
            hh, mm = divmod(mm, 60)
            ts_str = f"{hh:02d}:{mm:02d}:{ss:02d}" if hh > 0 else f"{mm:02d}:{ss:02d}"

            mal_link = f"{HTTPS}myanimelist.net/anime/{mal_id}" if mal_id else (
                f"{HTTPS}anilist.co/anime/{ani_id}" if ani_id else ""
            )
            api_log(f"ReverseImage (trace.moe) -> '{romaji or native}' Ep.{ep} at {ts_str} ({sim:.1f}%, {time.monotonic() - t0:.2f}s)")
            return (
                f"=== trace.moe Anime Screenshot Match ===\n"
                f"- Anime Title: {romaji} / {english} ({native})\n"
                f"- Episode: {ep} | Exact Scene Timestamp: {ts_str} | Similarity: {sim:.1f}%\n"
                + (f"- Reference Link: {mal_link}" if mal_link else "")
            ).strip()
    except Exception as e:
        api_log(f"ReverseImage (trace.moe) -> skipped ({type(e).__name__})")
    return ""


def _compress_image_for_vision_ocr_sync(
    raw_bytes: bytes, max_dim: int = 1280, quality: int = 90, high_sharpness: bool = False
) -> tuple[str, str, bool]:
    from PIL import Image, ImageStat
    img = _open_image_bounded(raw_bytes, max_dim)
    try:
        resampler = Image.Resampling.LANCZOS if high_sharpness else Image.Resampling.BILINEAR
        img.thumbnail((max_dim, max_dim), resampler)

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        ocr_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        if max(img.size) > 512:
            img.thumbnail((512, 512), Image.Resampling.BILINEAR)
        hsv_stat = ImageStat.Stat(img.convert("HSV"))
        mean_saturation = hsv_stat.mean[1] if len(hsv_stat.mean) > 1 else 0.0
        is_color_image = (mean_saturation >= 14.0)
        return ocr_b64, "image/jpeg", is_color_image
    finally:
        img.close()


def encode_ocr_and_decision_thumb_sync(
    raw_bytes: bytes,
    ocr_max_dim: int = 1280,
    ocr_quality: int = 90,
    thumb_max_dim: int = 512,
    thumb_quality: int = 72,
) -> tuple[str, str, bool, str]:
    """
    Single-decode Pillow helper shared by `bot.py` PreRoute and `media_context.py` OCR:
    Decodes an uploaded image ONCE to produce BOTH the OCR JPEG (`ocr_max_dim`, `ocr_quality`)
    and the 512px low-res `PreRoute` thumbnail (`thumb_max_dim`, `thumb_quality`) + `is_color_image`.
    """
    from PIL import Image, ImageStat
    img = _open_image_bounded(raw_bytes, ocr_max_dim)
    try:
        img.thumbnail((ocr_max_dim, ocr_max_dim), Image.Resampling.BILINEAR)
        ocr_buf = io.BytesIO()
        img.save(ocr_buf, format="JPEG", quality=ocr_quality)
        ocr_b64 = base64.b64encode(ocr_buf.getvalue()).decode("utf-8")

        if max(img.size) > thumb_max_dim:
            img.thumbnail((thumb_max_dim, thumb_max_dim), Image.Resampling.BILINEAR)

        hsv_stat = ImageStat.Stat(img.convert("HSV"))
        mean_saturation = hsv_stat.mean[1] if len(hsv_stat.mean) > 1 else 0.0
        is_color_image = (mean_saturation >= 14.0)

        thumb_buf = io.BytesIO()
        img.save(thumb_buf, format="JPEG", quality=thumb_quality)
        thumb_b64 = base64.b64encode(thumb_buf.getvalue()).decode("utf-8")
        return ocr_b64, "image/jpeg", is_color_image, thumb_b64
    finally:
        img.close()


def _build_tailored_single_image_ocr_prompt(
    context_header: str,
    triage_type: str | None,
) -> str:
    """
    Builds a Google Lens–style domain-specific Vision & OCR prompt based on Decision-1 ImageTriage.
    Prioritizes accurate entity/franchise/character/product identification from all visible visual
    cues (including iconic costumes/hair/accessories even when cropped), while recording crop boundaries
    cleanly so downstream turns never hallucinate off-screen faces or expressions.
    """
    if triage_type == "code_or_error":
        return (
            f"{context_header}"
            "Analyze this software/code/terminal/system screenshot with strict technical precision:\n"
            "1. [Error / Component Context]: Identify the tool/IDE/dashboard/runtime shown and summarize the exact error or state.\n"
            "2. [Verbatim Code, Logs & Error Codes]: Transcribe ALL visible code lines, SQL queries, stack trace frames, "
            "`ORA-`/`TNS-`/HTTP error codes, file paths, line numbers, and terminal commands verbatim with accurate spelling and indentation.\n"
            "Do NOT guess missing lines and do NOT output any `[WEB_VERIFY_QUERY]` tag."
        )

    if triage_type == "document_table":
        return (
            f"{context_header}"
            "Analyze this document, form, invoice, spreadsheet, slide, or table screenshot with extreme digit & text precision:\n"
            "1. [Document Overview]: Identify the document/table type, column headers, dates, and issuing organization if visible.\n"
            "2. [Row-by-Row Verbatim Data & Exact Digits]: Transcribe ALL visible table rows in exact top-to-bottom order, numbering every row explicitly (`Row 1:`, `Row 2:`, ...).\n"
            "   - [CRITICAL DIGIT ACCURACY]: Read EVERY digit of numeric IDs, account/registration codes, amounts, and dates independently character-by-character from the pixels — "
            "NEVER assume neighboring rows share the same leading digits/prefix (carefully distinguish `5` vs `6` vs `7` vs `8` vs `9` vs `0` vs `3`).\n"
            "   - If the Context Note above requests a specific column (e.g. registration/account/ID column), list EVERY row of that requested column cleanly and verbatim first, then include remaining visible columns.\n"
            "   - Pay close attention to Thai tone marks, vowels, and exact decimal points.\n"
            "Do NOT fabricate unreadable fields and do NOT output any `[WEB_VERIFY_QUERY]` tag."
        )

    if triage_type == "real_world_product":
        return (
            f"{context_header}"
            "Act like Google Lens and identify this real-world object, scale model kit, collectible figure, or product with high precision:\n"
            "1. [Subject / Franchise / Product Identification]:\n"
            " - If it is a scale model kit, plastic model, mecha, starship, statue, or anime/game figure: identify the EXACT subject name "
            "and originating franchise/series/installment (e.g., <Model / Mecha / Ship / Character Name> from <Franchise / Series>) "
            "whenever recognizable from unmistakable design cues, plus likely manufacturer (e.g., Bandai Spirits, Tamashii Nations, Good Smile, Kotobukiya).\n"
            " - If it is consumer hardware, coffee gear, audio gear, or everyday product: identify the exact Brand, Product Line, and Model Name/Number.\n"
            "2. [Visual Cues & Possible Product Lines / Scales]:\n"
            " - List the concrete distinguishing visual features (colors, hull/armor silhouette, weapons/markings, crest/emblem, display stand, paint/finish, ports).\n"
            " - If multiple releases or scales share this design (e.g., <Scale> plastic model kit vs. pre-painted collectible figure), "
            "name the top likely candidates AND note clearly if the exact scale or release cannot be confirmed from this angle alone.\n"
            "3. [Verbatim Visible Text]: Transcribe ALL visible text, decals, labels, or model stickers verbatim (if none, write 'None').\n"
            "4. [WEB_VERIFY_QUERY]: On the very last line, ONLY if you identified a concrete subject/product/model name (NEVER a Twitter @handle, account name, URL, or numeric ID!), output:\n"
            " `[WEB_VERIFY_QUERY: <exact identified subject/franchise or brand + model name>]`"
        )

    # Default / manga_comic / anime_fanart / meme_casual prompt
    return (
        f"{context_header}"
        "Act like Google Lens and analyze this image thoroughly: the exact subject, "
        "franchise/character identity, visual story, speaker attribution, and source.\n"
        "Mark every character or series name `confirmed`, `likely` or `unsure`; never present a guess as fact.\n"
        "Provide your output in 3 concise, well-structured sections:\n"
        "1. [Identification & Visual Context]:\n"
        " - First inspect persistent character design anchors closely: exact hair color/gradient/style (e.g., side ponytail, twin-tails), "
        "hair ribbons/bows/clips, collar brooches/star or crest emblems, eye color/motifs, signature outfit/costume, straps, weapons, insignia, and halos/no halos.\n"
        " - Identify the Anime/VTuber/Game/Manga Series, Character name(s), or iconic mecha/ship/item whenever recognizable from those visual features "
        "or the post caption above — EVEN IF the character's face is cropped out of frame OR the character is drawn in an alternate outfit, casual wear, or playful accessories (such as animal ears) in a fan comic. "
        "NEVER mix character names from one franchise with a different franchise title, and write 'Unknown / Unconfirmed Series' only if genuinely unrecognizable.\n"
        " - [Artist / Author Name]: Keep the artist/author display name VERBATIM in its original script exactly as shown in the post metadata "
        "(e.g., `<Original Artist Name> (@<handle>)`). NEVER translate or transliterate artist/author names into Thai.\n"
        " - [Canonical Character Names & Terms]: Whenever Japanese character names (including furigana/kana) or anime/manga-specific terms appear, "
        "record their canonical official Japanese reading + Romaji + accurate Japanese-phonetic Thai "
        "(e.g., `<Japanese Name> / <Romaji> / <Accurate Phonetic Thai>`). "
        "Use the character's official reading (not literal kanji guesses), NEVER translate character names literally, and transcribe kana mora accurately. (Thai phonetic rule: render word-initial Japanese た・て・と [ta/te/to] with aspirated ท [ทะ/ทา, เท, โทะ/โท] — NEVER unaspirated ต [ตา/เต/โต] except established place names like โตเกียว — and つ [tsu] as สึ/ซึ.)\n"
        " - For comics/manga: first state the exact panel count (`Total Panels: N` — count literally; NEVER call a 2- or 3-panel comic a 4-koma). "
        "Then describe each panel in traditional Japanese reading order (Top-to-Bottom, Right-to-Left).\n"
        " - [CRITICAL — OUTFIT-SWAP / ROLE-REVERSAL BINDING]: Whenever characters wear swapped or non-default outfits, identify each character by their "
        "hair/face and screen position (Left/Right) and explicitly bind WHO is currently wearing WHOSE outfit and how it fits "
        "(e.g., `Right: <Character A by hair/face> is wearing <Character B>'s outfit — looks baggy; Left: <Character B by hair/face> is wearing <Character A>'s outfit — looks tight`). "
        "Cross-check speech-bubble possessives directly against what is drawn and NEVER revert outfits back to each character's default prior!\n"
        " - For illustrations/fanart: note the camera framing (if the head/face is cropped out of frame, briefly state 'Head/face not in frame' and skip facial expression), "
        "and concisely describe the visible pose, outfit, accessories, lighting, props, and mood.\n"
        "2. [Ordered Dialogue & Verbatim OCR Text]:\n"
        " - For comics/manga: list the dialogue and key SFX in reading order (Right-to-Left, Top-to-Bottom) tagged with the speaker.\n"
        " - Transcribe ALL visible text (Thai, Japanese, English, code, labels) verbatim, paying close attention to Thai tone marks/vowels.\n"
        "3. [WEB_VERIFY_QUERY]: On the very last line, ONLY if a character/series/product identity or Japanese surname kanji reading is STILL UNCERTAIN "
        "(OMIT this tag completely if the character(s) and series are already confirmed from the artwork or post caption/hashtags! "
        "NEVER output generic scene/costume phrases, spoken dialogue/exclamations, pure comic SFX, a bare @handle, URL, or numeric status ID!), output:\n"
        " `[WEB_VERIFY_QUERY: <uncertain kanji name/surname OR artist + distinctive visual cues>]`"
    )


def _build_gemma_feature_first_vision_prompt(
    context_header: str,
    triage_type: str | None,
) -> str:
    """
    Feature-First Google Lens prompt optimized for Gemma 4 (26B A4B / 31B) fallback vision:
    Forces the model to inventory concrete visual anchors FIRST (logos, hair/costume design,
    stripes, lacing, accessories, decals, crop boundaries), deduce exact character/franchise/model
    identity SECOND from those combined clues, and emit a descriptive `[WEB_VERIFY_QUERY]` so
    live web verification can confirm the entity just like Google Lens.
    """
    if triage_type == "real_world_product":
        return (
            f"{context_header}"
            "Inspect this real-world photo carefully like Google Lens, listing concrete visual evidence BEFORE deducing the product or model.\n"
            "1. [Concrete Visual Clues & Framing]:\n"
            " - List ALL unmistakable physical cues: visible brand logos/decals/text, color scheme, hull/armor/body shape, "
            "weapons/markings/emblems, ports/buttons, stand/base, material finish, and scale cues.\n"
            "2. [Deduced Subject / Franchise / Product & Likely Scale]:\n"
            " - Combine the clues in Section 1 to identify the exact Subject + Franchise (for model kits/figures/mecha/starships) "
            "or exact Brand + Product Line + Model Name (for hardware/coffee/audio gear), plus likely manufacturer and scale/release candidates "
            "(state clearly if exact scale/release cannot be confirmed from this angle).\n"
            "3. [Verbatim Visible Text]: Transcribe all visible text, decals, or stickers verbatim (or 'None').\n"
            "4. [WEB_VERIFY_QUERY]: On the very last line, output a focused search query combining the deduced name OR the top distinctive visual features + visible markings "
            "(NEVER a raw URL or numeric tweet ID):\n"
            " `[WEB_VERIFY_QUERY: <deduced brand/franchise/model OR visible text + distinctive object cues>]`"
        )

    if triage_type == "anime_fanart":
        return (
            f"{context_header}"
            "Inspect this anime/VTuber/game illustration carefully like Google Lens, listing unmistakable visual anchors BEFORE naming the character.\n"
            "1. [Concrete Visual Clues & Camera Framing]:\n"
            " - First state camera framing and crop boundaries (if head/face is cropped out of frame, state 'Head/face not in frame' and NEVER invent facial expressions).\n"
            " - List EVERY distinctive character design cue visible in the pixels: exact hair color/length/tips, jacket/hoodie/top colors and stripes, "
            "ribbon/sleeve lacing/eyelets, skirt/shorts style, tights/stockings color, thigh garters/harnesses/rings, boots, weapons, insignia, or floating halos (note if NO halo).\n"
            "2. [Deduced Character / Franchise / Outfit Identification]:\n"
            " - Synthesize ALL visual clues from Section 1 together with the artist/caption context above to identify the exact Character, Franchise/Agency "
            "(when clearly recognizable from the visual cues or caption), and specific costume name EVEN IF the face is cropped out. "
            "NEVER mix characters across franchises. Write 'Unknown / Unconfirmed Series' only if genuinely unrecognizable.\n"
            " - Mark every character or series name `confirmed`, `likely` or `unsure`; never present a guess as fact.\n"
            " - [Artist / Author Name]: Keep the artist/author display name VERBATIM in its original script from metadata (NEVER translate or transliterate artist/author names into Thai).\n"
            " - [Canonical Character Names & Terms]: Record Japanese character names and franchise-specific terms in canonical official `Japanese / Romaji / accurate Japanese-phonetic Thai` form "
            "(use official character readings, transcribe kana mora accurately, and NEVER translate character names literally; (Thai phonetic rule: render word-initial Japanese た・て・と [ta/te/to] with aspirated ท [ทะ/ทา, เท, โทะ/โท] — NEVER unaspirated ต [ตา/เต/โต] except established place names like โตเกียว — and つ [tsu] as สึ/ซึ.)).\n"
            "3. [Verbatim Visible Text]: Transcribe any visible text/signatures/watermarks verbatim (or 'None').\n"
            "4. [WEB_VERIFY_QUERY]: On the very last line, output a focused search query to verify the character/costume on the web: "
            "if you deduced a character name, output `<character name> <series> <costume keywords>`; "
            "if unsure, output `<artist name/handle if in context> <3-4 most distinctive hair/outfit color cues> character` "
            "(NEVER a bare @handle alone, URL, or numeric tweet ID!):\n"
            " `[WEB_VERIFY_QUERY: <descriptive character/outfit verification query>]`"
        )

    return _build_tailored_single_image_ocr_prompt(context_header, triage_type)


def _build_visual_id_escalation_prompt(context_header: str, triage_type: str | None) -> str:
    """
    Focused Google Lens escalation prompt run on `GEMINI_PREVIEW_MODEL` ONLY when Tier 1
    `flash-lite` leaves a `manga_comic` or `anime_fanart` character unconfirmed.
    """
    return (
        f"{context_header}"
        "Act like Google Lens and focus purely on identifying the exact character(s) and franchise in this illustration/comic.\n"
        "1. [Persistent Visual Anchors]: List the character's core design traits carefully: exact hair color/gradient/style "
        "(side ponytail, twin-tails, bangs), hair bows/ribbons/clips, collar brooches/star or crest emblems, eye color/motifs, "
        "presence or absence of floating halos, and any signature props or outfit accents.\n"
        "2. [Character & Franchise Identification]: Remember that fan comics and illustrations frequently draw canonical anime/VTuber/game characters "
        "in alternate outfits, casual wear, school uniforms, or playful accessories (such as animal ears) — rely on the persistent hair, ribbon, eye, "
        "and brooch/emblem anchors in Section 1 together with the artist/caption context above to identify the exact Character and Franchise/Agency.\n"
        "   - Record canonical Japanese / Romaji / accurate Japanese-phonetic Thai name(s) using official character readings. (Thai phonetic rule: render word-initial Japanese た・て・と [ta/te/to] with aspirated ท [ทะ/ทา, เท, โทะ/โท] — NEVER unaspirated ต [ตา/เต/โต] except established place names like โตเกียว — and つ [tsu] as สึ/ซึ.)\n"
        "   - NEVER guess or mix franchises; write 'Unknown / Unconfirmed Series' ONLY if genuinely unrecognizable or clearly an original character.\n"
        "3. [WEB_VERIFY_QUERY]: On the very last line, ONLY if you deduced a concrete character/series name to confirm "
        "(NEVER generic dialogue/exclamations, NEVER pure SFX, NEVER a bare @handle, URL, or numeric ID!), output:\n"
        " `[WEB_VERIFY_QUERY: <character name> <series/franchise>]`"
    )


def _extract_gemini_vision_text_with_diag(data: dict, purpose: str) -> str:
    """Extracts non-thought text from Gemini response and logs exact diagnostics when HTTP 200 yields empty text."""
    if not isinstance(data, dict):
        return ""
    cands = data.get("candidates") or []
    cand = cands[0] if cands else {}
    parts = ((cand.get("content") or {}).get("parts")) or []
    out = "\n".join(
        p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text") and not p.get("thought", False)
    ).strip()
    out = _strip_vision_thought_blocks(out)
    if not out:
        fin = cand.get("finishReason") or "NONE"
        blk = ((data.get("promptFeedback") or {}).get("blockReason")) or "NONE"
        usage = data.get("usageMetadata") or {}
        th_tok = usage.get("thoughtsTokenCount", 0)
        out_tok = usage.get("candidatesTokenCount", 0)
        api_log(
            f"Gemini ({purpose}) -> HTTP 200 EMPTY TEXT "
            f"(finish={fin}, block={blk}, thoughts={th_tok}, out={out_tok})"
        )
    return out


async def _call_gemini_multi_image_batch(
    encoded_images: list[tuple[str, str, str]],
    batch_prompt: str,
    timeout_sec: int = 36,
    max_output_tokens: int = 4096,
    triage_header: str = "",
    thinking_level: str = "LOW",
    page_offset: int = 0,
    total_all_pages: int = 0,
    preferred_models: list[str] | None = None,
) -> str:
    if not GEMINI_API_KEY:
        return ""
    total_disp = total_all_pages or len(encoded_images)
    parts = [{"text": batch_prompt}]
    for idx, (b64_img, mime_type, fname) in enumerate(encoded_images, 1):
        parts.append({"text": f"=== Image {page_offset + idx}/{total_disp} (`{fname}`) ==="})
        parts.append({"inlineData": {"mimeType": mime_type, "data": b64_img}})

    safe_max_tokens = max(4096, int(max_output_tokens))
    payload = {
        "contents": [{"parts": parts}],
        "safetySettings": _GEMINI_VISION_SAFETY_SETTINGS,
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": safe_max_tokens,
            "thinkingConfig": {"thinkingLevel": thinking_level},
        },
    }
    purpose = f"MultiImageOCR({len(encoded_images)}p)"
    try:
        data = await call_gemini_generate_content_self_healing(
            payload,
            timeout_sec=timeout_sec,
            purpose=purpose,
            max_models=4,
            max_wall_sec=110.0,
            preferred_models=preferred_models,
        )
        out_txt = _extract_gemini_vision_text_with_diag(data, purpose) if data else ""
        # Only run Empty-200 retry when HTTP 200 actually returned empty text (NOT when all Tier-1 models hit 503/Timeout!)
        if data is not None and not out_txt:
            retry_payload = {
                "contents": [{"parts": parts}],
                "safetySettings": _GEMINI_VISION_SAFETY_SETTINGS,
                "generationConfig": {
                    "temperature": 0.1,
                    "maxOutputTokens": safe_max_tokens,
                },
            }
            data2 = await call_gemini_generate_content_self_healing(
                retry_payload,
                timeout_sec=timeout_sec,
                purpose=f"{purpose}-Retry",
                max_models=2,
                max_wall_sec=40.0,
                preferred_models=[m for m in (GEMINI_FALLBACK_MODEL, GEMINI_PREVIEW_MODEL) if m] or None,
            )
            out_txt = _extract_gemini_vision_text_with_diag(data2, f"{purpose}-Retry") if data2 else ""
        if out_txt:
            prefix = f"{triage_header}\n" if triage_header else ""
            return f"=== Unified Multi-Image Visual & OCR Analysis ({len(encoded_images)} Images) ===\n{prefix}{out_txt}"
    except asyncio.CancelledError:
        raise
    except Exception as e:
        api_log(f"MultiImageOCR Tier 1 Gemini -> error ({type(e).__name__})")
    return ""


async def _call_cf_multi_image_batch(
    encoded_images: list[tuple[str, str, str]],
    batch_prompt: str,
    timeout_sec: int = 50,
    max_tokens: int = 3072,
    triage_header: str = "",
    page_offset: int = 0,
    total_all_pages: int = 0,
) -> str:
    if not CF_ACCOUNT_ID or not CF_API_TOKEN:
        return ""
    cf_host = "api." + "cloudflare.com"
    cf_chat_url = f"{HTTPS}{cf_host}/client/v4/accounts/{CF_ACCOUNT_ID}/ai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {CF_API_TOKEN}",
        "Content-Type": "application/json",
    }

    async def _call_cf_one_sub(
        sub_imgs: list[tuple[str, str, str]],
        sub_offset: int,
        sub_timeout: float,
        sub_max_tok: int,
    ) -> str:
        user_content: list[dict] = []
        tot_d = total_all_pages or len(encoded_images)
        for idx, (b64_img, mime_type, fname) in enumerate(sub_imgs, 1):
            user_content.append({"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64_img}"}})
            user_content.append({"type": "text", "text": f"[Above: Image {sub_offset + idx}/{tot_d} (`{fname}`)]"})
        user_content.append({"type": "text", "text": batch_prompt})
        cf_payload = {
            "model": CF_VISION_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": "Respond directly and concisely with the requested analysis. Do NOT output internal thinking steps.",
                },
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.1,
            "max_tokens": sub_max_tok,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t0 = time.monotonic()
        try:
            session = get_http_session()
            async with session.post(
                cf_chat_url, headers=headers, json=cf_payload, timeout=aiohttp.ClientTimeout(total=sub_timeout)
            ) as resp:
                elapsed = time.monotonic() - t0
                if resp.status == 200:
                    data = await resp.json()
                    choices = data.get("choices") or []
                    if choices:
                        content = _strip_vision_thought_blocks((choices[0].get("message") or {}).get("content") or "")
                        if content:
                            state.record_provider_call("cloudflare")
                            api_log(f"MultiImageOCR (Tier 2 CF {len(sub_imgs)}p) -> {CF_VISION_MODEL} 200 OK ({elapsed:.2f}s)")
                            return content
                api_log(f"MultiImageOCR (Tier 2 CF {len(sub_imgs)}p) -> HTTP {resp.status} ({elapsed:.2f}s)")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            api_log(f"MultiImageOCR (Tier 2 CF {len(sub_imgs)}p) -> error ({type(e).__name__})")
        return ""

    # Sub-chunk >6 images into balanced <=6-image sub-calls so Cloudflare never times out on 10-12p OCR!
    prefix = f"{triage_header}\n" if triage_header else ""
    if len(encoded_images) <= 6:
        single_out = await _call_cf_one_sub(encoded_images, page_offset, float(timeout_sec), max_tokens)
        if single_out:
            return f"=== Unified Multi-Image Visual & OCR Analysis ({len(encoded_images)} Images) ===\n{prefix}{single_out}"
        return ""

    sub_chunks = _split_items_into_balanced_batches(encoded_images, max_per_batch=6)
    sub_outputs: list[str] = []
    sub_off = page_offset
    has_any_output = False
    for s_idx, sub_imgs in enumerate(sub_chunks, 1):
        s_out = await _call_cf_one_sub(sub_imgs, sub_off, min(45.0, float(timeout_sec)), min(2400, max_tokens))
        part_hdr = f"--- Part {s_idx}/{len(sub_chunks)} (Pages {sub_off + 1}-{sub_off + len(sub_imgs)}) ---"
        sub_outputs.append(f"{part_hdr}\n{s_out or '[Notice: these pages could not be read. Do not describe them.]'}")
        has_any_output = has_any_output or bool(s_out)
        sub_off += len(sub_imgs)
    if has_any_output:
        return f"=== Unified Multi-Image Visual & OCR Analysis ({len(encoded_images)} Images) ===\n{prefix}" + "\n\n".join(sub_outputs)
    return ""

async def _extract_multi_images_single_vision_batch(
    images_list: list[tuple[bytes, str, str]],
    post_meta_hint: str = "",
    pre_triage: dict | None = None,
    preencoded_first: tuple[str, str, bool, int, int] | None = None,
    page_offset: int = 0,
    total_all_pages: int = 0,
) -> tuple[str, dict | None]:
    target_list = images_list[:MAX_VISION_OCR_BATCH_SIZE]
    if len(target_list) < 2:
        return "", pre_triage

    target_dim, target_q, out_tokens = get_batch_ocr_encode_params(len(target_list))

    encoded_images: list[tuple[str, str, str]] = []
    for idx_i, (raw_b, fname, _) in enumerate(target_list):
        if (
            idx_i == 0
            and preencoded_first is not None
            and preencoded_first[3] == target_dim
            and preencoded_first[4] == target_q
        ):
            encoded_images.append((preencoded_first[0], preencoded_first[1], fname))
            continue
        try:
            b64_str, mime_type, _ = await asyncio.to_thread(
                _compress_image_for_vision_ocr_sync, raw_b, target_dim, target_q
            )
            encoded_images.append((b64_str, mime_type, fname))
        except Exception:
            continue

    if len(encoded_images) < 2:
        return "", pre_triage

    # Bundle 2: Reuse PreRoute's merged multimodal ImageTriage when available (eliminates redundant Decision-1 call!)
    if isinstance(pre_triage, dict) and pre_triage.get("image_type"):
        triage = pre_triage
        api_log(
            f"ImageTriage (Reused PreRoute | {encoded_images[0][2][:28]}) -> "
            f"type={triage['image_type']} ({float(triage.get('image_type_confidence') or 0.0):.2f}), "
            f"jp_dlg={bool(triage.get('has_japanese_dialogue'))}"
        )
    else:
        triage = await triage_image_with_decision_1(
            encoded_images[0][0],
            encoded_images[0][1],
            filename=encoded_images[0][2],
            post_meta_hint=post_meta_hint,
            resolution="low",
        )
    triage_type = (
        triage["image_type"]
        if (triage and float(triage.get("image_type_confidence") or 0.0) >= 0.65)
        else ""
    )
    triage_header = (
        f"[ImageTriage: type={triage_type} | conf={float(triage.get('image_type_confidence') or 0.0):.2f} | "
        f"has_japanese_dialogue={bool(triage.get('has_japanese_dialogue'))}]"
        if triage_type
        else ""
    )

    if triage_type == "code_or_error":
        batch_prompt = (
            f"You are analyzing {len(encoded_images)} sequential software/code/terminal/log screenshots.\n"
            + (f"User/Post Context:\n{post_meta_hint[:1000]}\n\n" if post_meta_hint else "")
            + "For each image (Image 1, Image 2, ...), transcribe ALL visible code, SQL queries, error messages, "
            "stack traces, config values, and terminal outputs verbatim, connecting how the screenshots relate to each other."
        )
    elif triage_type == "document_table":
        batch_prompt = (
            f"You are analyzing {len(encoded_images)} sequential document/table/slide pages.\n"
            + (f"User/Post Context:\n{post_meta_hint[:1000]}\n\n" if post_meta_hint else "")
            + "For each page (Image 1, Image 2, ...), transcribe ALL visible headings, body text, numbers, dates, "
            "and table rows verbatim in their original language (Thai/English/Japanese)."
        )
    elif triage_type == "real_world_product":
        batch_prompt = (
            f"Act like Google Lens and analyze these {len(encoded_images)} sequential real-world photos of a product, "
            "scale model kit, collectible figure, or hardware item.\n"
            + (f"User/Post Context:\n{post_meta_hint[:1000]}\n\n" if post_meta_hint else "")
            + "1. [Subject / Franchise / Product Identification]: Identify the exact subject, franchise/series, brand/manufacturer, "
            "and likely product line(s) or scale(s) across all angles (note clearly if exact scale/release cannot be confirmed).\n"
            "2. [Angle-by-Angle Details & Visible Text]: Summarize distinguishing visual details, craftsmanship/modifications, "
            "and any visible text/decals/labels across Images 1..N."
        )
    else:
        batch_prompt = (
            f"You are analyzing a sequential multi-image post/comic (Pages {page_offset + 1} to {page_offset + len(encoded_images)}" + (f" of {total_all_pages}" if total_all_pages > len(encoded_images) else "") + ").\n"
            + (f"Post Metadata / Caption Context:\n{post_meta_hint[:2200]}\n\n" if post_meta_hint else "")
            + "Examine ALL pages together in sequence so you maintain strict character & franchise consistency across every page:\n"
            "(Keep the exact English headers `1. [Series / Franchise & Character Identification]` and `2. [Page-by-Page Story]` verbatim so multi-batch continuity works reliably.)\n"
            "1. [Series / Franchise & Character Identification — STRICT EVIDENCE RULE]:\n"
            " - Verify concrete visual traits (hair/eye color, signature hair accessories/ornaments, outfits, presence or absence of floating halos) "
            "and cross-check with the post caption/tags before naming ANY franchise or character.\n"
            " - NEVER mix characters from one franchise with the title/protagonist of a different franchise! "
            "(For example: do NOT assign any franchise title or character role label unless its unmistakable canonical traits "
            "or explicit names are actually visible in the artwork or caption.)\n"
            " - If the franchise or character names are not 100% certain from the visuals or caption, write 'Unknown / Unconfirmed Series' "
            "and describe the characters strictly by appearance rather than guessing.\n"
            " - [Artist / Author Name]: Keep the artist/author display name VERBATIM in its original script from metadata (NEVER translate or transliterate artist/author names into Thai).\n"
            " - [Canonical Character Names & Terms]: Use `<Kanji>(<furigana>) / <Romaji> / <Accurate Phonetic Thai>` (all three forms!) ONLY for proper character names and unique in-world Japanese proper nouns/titles when Japanese names appear (for non-Japanese/English comics or artwork, keep names verbatim in their original script without inventing Japanese/Romaji glosses; NEVER output phonetic reading glosses for ordinary common nouns like monster, magic, or magical girl — translate common nouns directly into natural language!). Whenever small ruby furigana `<Kanji>(<furigana>)` is printed beside/above a character name, ALWAYS transcribe `<Kanji>(<furigana>)` and follow that exact printed furigana reading (NEVER guess a conflicting reading or translate a Kanji name literally; if a character is called by both surname and given name across pages, explicitly link both as ONE person so they are never split into two characters!). For English-origin Katakana hero/villain codenames, titles, and system/skill terms, ALWAYS write them cleanly in English (NEVER garbled Thai approximations!). (Thai phonetic rule for native Japanese names: render word-initial Japanese た・て・と [ta/te/to] with aspirated ท [ทะ/ทา, เท, โทะ/โท] — NEVER unaspirated ต [ตา/เต/โต] except established place names like โตเกียว; つ [tsu] as สึ/ซึ; render Japanese `-ei` name endings with smooth `-เย์` glide (e.g. れい -> เรย์, けい -> เคย์, NEVER truncated เร/เค), and keep `-ai/-ou` smooth.)\n"
            "2. [Page-by-Page Story, Framing & Panel-by-Panel Dialogue/SFX (Right-to-Left, Top-to-Bottom)]:\n"
            " - For each page (Page 1, Page 2, ...), state the exact panel count and summarize only what is literally drawn inside the frame "
            "(note if a face/head is cropped out; on outfit-swap or role-reversal scenes, explicitly bind each character by hair/face & Left/Right position to whose outfit they are currently wearing and cross-check possessives against the dialogue), "
            "and list all dialogue, thoughts, and key SFX in Japanese reading order tagged with the speaker.\n"
            "3. [WEB_VERIFY_QUERY]: On the very last line, ONLY if a character/series identity or Japanese surname kanji reading is STILL UNCERTAIN "
            "(OMIT this tag completely if the character(s), their official readings, and the series are already confirmed from the artwork or post caption/hashtags! "
            "NEVER output generic scene/costume phrases, spoken dialogue/exclamations, pure comic SFX, a bare @handle, URL, or numeric status ID!), output:\n"
            "   `[WEB_VERIFY_QUERY: <uncertain kanji surname/character name OR artist + distinctive visual cues>]`"
        )

    has_gemini = bool(GEMINI_API_KEY)
    has_cf = bool(CF_ACCOUNT_ID and CF_API_TOKEN)
    gemini_timeout = min(38, 20 + int(1.5 * len(encoded_images)))
    cf_timeout = min(55, 25 + (3 * len(encoded_images)))
    ocr_hedge_delay = 22.0 if len(encoded_images) >= 5 else 16.0
    multi_thinking_level = "MINIMAL" if triage_type in ("code_or_error", "document_table") else "LOW"
    triage_needs_lookup = bool((triage or {}).get("needs_source_lookup"))

    is_authoritative_social_meta = bool(post_meta_hint and ("=== Embedded " in post_meta_hint or "Platform: X (Twitter)" in post_meta_hint or "Platform: Pixiv" in post_meta_hint))

    async def _finalize_multi_ocr(raw_out: str, used_gemini_tier1: bool = True) -> str:
        if not raw_out:
            return ""
        q_match = re.search(r"\[WEB_VERIFY_QUERY:\s*([^\]]+?)\s*\]", raw_out, re.IGNORECASE)
        cleaned_out = re.sub(r"\[WEB_VERIFY_QUERY:\s*[^\]]+?\]", "", raw_out, flags=re.IGNORECASE).strip()
        cleaned_out = _neutralize_control_markers(cleaned_out)
        if triage_needs_lookup and triage_type not in ("code_or_error", "document_table") and q_match:
            verify_q = q_match.group(1).strip()[:120]
            has_unconfirmed_entity = _needs_character_id_escalation(cleaned_out)
            # Skip redundant web search when Gemini Tier 1 already confirmed the characters/series on a social embed
            # (still runs if identity is unconfirmed, Vision fell back off Gemini, or it's a real-world product/direct upload).
            allow_multi_verify = (
                has_unconfirmed_entity
                or (not used_gemini_tier1)
                or (not is_authoritative_social_meta)
                or triage_type == "real_world_product"
            )
            if (
                allow_multi_verify
                and verify_q
                and verify_q.lower() not in ("none", "n/a")
                and not _is_pure_sfx_query(verify_q)
                and not _is_blind_handle_or_id_query(verify_q)
                and not _is_generic_dialogue_or_exclamation_query(verify_q)
                and _should_run_embed_web_verify(verify_q, not is_authoritative_social_meta, triage_type, used_gemini_tier1, "")
            ):
                try:
                    web_verify = await run_safe_web_search_async(verify_q, max_results=3)
                    if web_verify and 'status="no_results"' not in web_verify:
                        cleaned_out = f"{cleaned_out}\n\n=== Web Verification for Multi-Image Post (`{verify_q}`) ===\n{web_verify[:2200]}"
                except Exception:
                    pass
        debug_log("ocr", "MultiImageOCR", f"pages={len(encoded_images)} triage={triage_type or 'none'} gemini_t1={used_gemini_tier1} out_len={len(cleaned_out)} web_q={q_match.group(1)[:60] if q_match else 'none'}", preview=cleaned_out)
        return cleaned_out

    async def _run_multi_vision_fallbacks() -> str:
        prefix = (f"{triage_header}\n" if triage_header else "") + "[VisionFallback: non_gemini]\n"
        # For 3+ frames, OpenRouter (`nemotron-3.5-super-vl:free`, 1M ctx, $0) sees ALL pages in one shot
        # ahead of Groq (capped at 2 frames for 8K TPM) and 10x heavier Cloudflare Qwen (~291K output N/M).
        if len(encoded_images) >= 3:
            or_out = await call_openrouter_multi_image_vision(
                encoded_images,
                batch_prompt,
                timeout_sec=min(55.0, float(cf_timeout)),
                max_tokens=min(3072, out_tokens),
                purpose=f"MultiImageOCR-OR({len(encoded_images)}p)",
            )
            if or_out:
                return f"=== Unified Multi-Image Visual & OCR Analysis ({len(encoded_images)} Images) ===\n{prefix}{or_out}"

        # Fast Groq Qwen 3.8 27B Vision (reserved strictly for Vision; capped to 2 frames inside llm_providers)
        gq_out = await call_groq_multi_image_vision(
            encoded_images,
            batch_prompt,
            max_tokens=min(2048, out_tokens),
            timeout_sec=35,
            purpose=f"MultiImageOCR({len(encoded_images)}p)",
        )
        if gq_out:
            gq_out = _with_unread_notice(gq_out, len(encoded_images))
            return f"=== Unified Multi-Image Visual & OCR Analysis ({len(encoded_images)} Images) ===\n{prefix}{gq_out}"

        if len(encoded_images) < 3:
            or_out = await call_openrouter_multi_image_vision(
                encoded_images,
                batch_prompt,
                timeout_sec=45.0,
                max_tokens=min(3072, out_tokens),
                purpose=f"MultiImageOCR-OR({len(encoded_images)}p)",
            )
            if or_out:
                return f"=== Unified Multi-Image Visual & OCR Analysis ({len(encoded_images)} Images) ===\n{prefix}{or_out}"

        # Last resort: Cloudflare Qwen 3.8 27B Vision (`@cf/qwen/qwen3.8-27b`, `reasoning_effort="low"`)
        cfq_out = await call_cloudflare_multi_image_vision_qwen(
            encoded_images,
            batch_prompt,
            timeout_sec=cf_timeout,
            max_tokens=min(3072, out_tokens),
            purpose=f"MultiImageOCR-Qwen({len(encoded_images)}p)",
        )
        if cfq_out:
            return f"=== Unified Multi-Image Visual & OCR Analysis ({len(encoded_images)} Images) ===\n{prefix}{cfq_out}"
        return ""

    # Anchor Batch (Batch 1 of manga_comic): prefer healthy full-tier Flash models ahead of flash-lite
    # so small printed ruby furigana on character introductions is read accurately!
    ocr_preferred_models: list[str] | None = None
    if triage_type == "manga_comic" and page_offset == 0:
        _full_flash = [
            m
            for m in (GEMINI_PREVIEW_MODEL, GEMINI_CODE_FLASH_MODEL, "gemini-3.6-flash")
            if m and get_google_model_cooldown(m) <= 0.0
        ]
        if _full_flash:
            ocr_preferred_models = _full_flash + [m for m in (GEMINI_SEARCH_MODEL, GEMINI_FALLBACK_MODEL) if m and m not in _full_flash]

    try:
        if (not has_gemini or _is_google_ai_studio_congested()) and has_cf:
            res = await _call_cf_multi_image_batch(
                encoded_images, batch_prompt, timeout_sec=cf_timeout, max_tokens=min(3072, out_tokens), triage_header=triage_header, page_offset=page_offset, total_all_pages=total_all_pages
            )
            return await _finalize_multi_ocr(res or await _run_multi_vision_fallbacks(), used_gemini_tier1=bool(res and has_gemini and not _is_google_ai_studio_congested())), triage
        if has_gemini and not has_cf:
            res = await _call_gemini_multi_image_batch(
                encoded_images, batch_prompt, timeout_sec=gemini_timeout, max_output_tokens=out_tokens, triage_header=triage_header, thinking_level=multi_thinking_level, page_offset=page_offset, total_all_pages=total_all_pages, preferred_models=ocr_preferred_models
            )
            return await _finalize_multi_ocr(res or await _run_multi_vision_fallbacks(), used_gemini_tier1=bool(res and has_gemini and not _is_google_ai_studio_congested())), triage
        if not has_gemini and not has_cf:
            return await _finalize_multi_ocr(await _run_multi_vision_fallbacks(), used_gemini_tier1=False), triage

        gemini_task = asyncio.create_task(
            _call_gemini_multi_image_batch(
                encoded_images, batch_prompt, timeout_sec=gemini_timeout, max_output_tokens=out_tokens, triage_header=triage_header, thinking_level=multi_thinking_level, page_offset=page_offset, total_all_pages=total_all_pages, preferred_models=ocr_preferred_models
            )
        )
        done, _ = await asyncio.wait({gemini_task}, timeout=ocr_hedge_delay)
        if gemini_task in done:
            try:
                res = gemini_task.result()
                if res:
                    return await _finalize_multi_ocr(res), triage
            except Exception:
                pass
            res_cf = await _call_cf_multi_image_batch(
                encoded_images, batch_prompt, timeout_sec=cf_timeout, max_tokens=min(3072, out_tokens), triage_header=triage_header, page_offset=page_offset, total_all_pages=total_all_pages
            )
            return await _finalize_multi_ocr(res_cf or await _run_multi_vision_fallbacks(), used_gemini_tier1=False), triage

        api_log(f"Hedge (MultiImageOCR {len(encoded_images)}p) -> Gemini >{ocr_hedge_delay:.0f}s; racing Cloudflare batch in parallel")
        cf_task = asyncio.create_task(
            _call_cf_multi_image_batch(
                encoded_images, batch_prompt, timeout_sec=cf_timeout, max_tokens=min(3072, out_tokens), triage_header=triage_header, page_offset=page_offset, total_all_pages=total_all_pages
            )
        )
        tasks = {gemini_task, cf_task}
        try:
            while tasks:
                done_set, pending_set = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for finished in done_set:
                    tasks.discard(finished)
                    try:
                        out = finished.result()
                    except Exception:
                        out = ""
                    if out:
                        for p in pending_set:
                            p.cancel()
                        if pending_set:
                            await asyncio.gather(*pending_set, return_exceptions=True)
                        return await _finalize_multi_ocr(out, used_gemini_tier1=(finished is gemini_task)), triage
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

        return await _finalize_multi_ocr(await _run_multi_vision_fallbacks(), used_gemini_tier1=False), triage
    finally:
        encoded_images.clear()


_OCR_ROSTER_GENERIC_KANA_SKIP = frozenset({"まもの", "まりょく", "まほう", "まほうしょうじょ", "マモノ", "マリョク"})
_OCR_ROSTER_FURI_PAIR_RE = re.compile(
    r"(?:[\u4E00-\u9FFF]{1,4}|[A-Za-z]{2,18})\s*(?:[（(]\s*([\u3041-\u3096\u30A1-\u30FAー]{2,12})\s*[）)]|[-–—:]\s*([\u3041-\u3096\u30A1-\u30FAー]{2,12}))"
)
_OCR_ROSTER_SECTION_PATTERNS = (
    re.compile(r"((?:#{1,4}\s*)?(?:\*\*)?1\.\s*\[(?:Series\s*/\s*Franchise|Subject\s*/\s*Franchise|การระบุชื่อซีรีส์|Character)[^\]]*\](?:\*\*)?[\s\S]{0,1000}?)(?=\n---+[ \t]*\n|\n(?:#{1,4}\s*)?(?:\*\*)?2\.\s|\n===|\Z)", re.IGNORECASE),
    re.compile(r"((?:#{1,4}\s*)(?:Series\s*/\s*Franchise|Subject\s*/\s*Franchise|การระบุชื่อซีรีส์|Character\s+Identification)[^\n]*[\s\S]{0,1000}?)(?=\n---+[ \t]*\n|\n(?:#{1,4}\s*)(?:2\.|Page-by-Page|Angle-by-Angle|รายละเอียดเนื้อเรื่อง)|\n===|\Z)", re.IGNORECASE),
)


def _extract_ocr_carryover_roster(ocr_block: str) -> str:
    """Extracts Section 1 Series/Subject & Canonical Character Roster across English/Thai/Markdown OCR formats."""
    if not ocr_block:
        return ""
    for pat in _OCR_ROSTER_SECTION_PATTERNS:
        m_id = pat.search(ocr_block)
        if m_id:
            cand = m_id.group(1).strip()
            if len(cand) >= 20:
                return cand[:1000]
    return ""


def _score_ocr_carryover_roster(roster_text: str, batch_idx: int) -> tuple[int, int, int]:
    """Scores extracted multi-batch rosters by (confirmed_furigana_pairs, confirmed_series, batch_idx)."""
    if not roster_text:
        return (0, 0, 0)
    seen_kana: set[str] = set()
    for m in _OCR_ROSTER_FURI_PAIR_RE.finditer(roster_text):
        kana = (m.group(1) or m.group(2) or "").strip()
        if kana and kana not in _OCR_ROSTER_GENERIC_KANA_SKIP:
            seen_kana.add(kana)
    low = roster_text.lower()
    confirmed_series = 0 if ("unknown / unconfirmed series" in low or "unknown series" in low) else 1
    return (len(seen_kana), confirmed_series, int(batch_idx))


async def extract_multi_images_batch_ocr(
    images_list: list[tuple[bytes, str, str]],
    post_meta_hint: str = "",
    pre_triage: dict | None = None,
    preencoded_first: tuple[str, str, bool, int, int] | None = None,
) -> str:
    target_list = images_list[:MAX_BATCH_IMAGES]
    total_imgs = len(target_list)
    if total_imgs < 2:
        return ""

    # Fast path: <= 12 images runs in 1 single Vision call (0 overhead vs previous behavior)
    if total_imgs <= MAX_VISION_OCR_BATCH_SIZE:
        out_txt, _ = await _extract_multi_images_single_vision_batch(
            target_list,
            post_meta_hint=post_meta_hint,
            pre_triage=pre_triage,
            preencoded_first=preencoded_first,
            page_offset=0,
            total_all_pages=total_imgs,
        )
        return out_txt

    # Auto Multi-Batch path (>12 images, e.g. 20-image X post -> balanced 10 + 10)
    chunks = _split_items_into_balanced_batches(target_list, MAX_VISION_OCR_BATCH_SIZE)
    api_log(
        f"MultiImageOCR (Auto Multi-Batch) -> splitting {total_imgs} image(s) into {len(chunks)} balanced batch(es): {[len(c) for c in chunks]}"
    )
    batch_outputs: list[str] = []
    failed_pages: list[str] = []
    shared_triage = pre_triage
    carryover_roster = ""
    first_triage_line = ""
    page_offset = 0
    for b_idx, chunk in enumerate(chunks, 1):
        cur_triage_type = str((shared_triage or {}).get("image_type") or "").strip().lower()
        is_tech_doc_triage = cur_triage_type in ("code_or_error", "document_table")
        is_product_triage = (cur_triage_type == "real_world_product")
        chunk_meta = post_meta_hint
        if carryover_roster and not is_tech_doc_triage:
            _prev_hdr = (
                "[Previous Batch Subject / Product Identification (keep details consistent)]:"
                if is_product_triage
                else "[Previous Batch Character Roster (keep names 100% consistent)]:"
            )
            _trimmed_meta = (post_meta_hint or "").strip()[:1000]
            chunk_meta = f"{_prev_hdr}\n{carryover_roster}\n\n{_trimmed_meta}".strip()
        c_out, c_triage = await _extract_multi_images_single_vision_batch(
            chunk,
            post_meta_hint=chunk_meta,
            pre_triage=shared_triage,
            preencoded_first=(preencoded_first if b_idx == 1 else None),
            page_offset=page_offset,
            total_all_pages=total_imgs,
        )
        if shared_triage is None and isinstance(c_triage, dict) and c_triage.get("image_type"):
            shared_triage = c_triage
        cur_triage_type = str((shared_triage or {}).get("image_type") or "").strip().lower()
        is_tech_doc_triage = cur_triage_type in ("code_or_error", "document_table")
        if c_out:
            if not first_triage_line:
                tm = re.search(r"\[ImageTriage:[^\]]+\]", c_out)
                if tm:
                    first_triage_line = tm.group(0)
            if not is_tech_doc_triage:
                cand_carry = _extract_ocr_carryover_roster(c_out)
                if cand_carry and (
                    (not carryover_roster)
                    or _score_ocr_carryover_roster(cand_carry, b_idx) > _score_ocr_carryover_roster(carryover_roster, 0)
                ):
                    carryover_roster = cand_carry
            body_clean = re.sub(r"^=== Unified Multi-Image Visual & OCR Analysis[^\n]*===\n?", "", c_out).strip()
            body_clean = re.sub(r"^\[ImageTriage:[^\]]+\]\n?", "", body_clean).strip()
            p_start = page_offset + 1
            p_end = page_offset + len(chunk)
            batch_outputs.append(f"--- Batch {b_idx}/{len(chunks)} (Pages {p_start}-{p_end} of {total_imgs}) ---\n{body_clean}")
        else:
            failed_pages.append(f"{page_offset + 1}-{page_offset + len(chunk)}")
        page_offset += len(chunk)
        if b_idx < len(chunks):
            release_unused_memory()

    if not batch_outputs:
        return ""
    final_triage_type = str((shared_triage or {}).get("image_type") or "").strip().lower()
    final_has_jp = bool((shared_triage or {}).get("has_japanese_dialogue"))
    latest_roster = ""
    best_roster_score = (-1, -1, -1)
    if final_triage_type not in ("code_or_error", "document_table"):
        for b_num, b_blk in enumerate(batch_outputs, 1):
            cand_r = _extract_ocr_carryover_roster(b_blk)
            if cand_r:
                sc = _score_ocr_carryover_roster(cand_r, b_num)
                if sc > best_roster_score:
                    best_roster_score = sc
                    latest_roster = cand_r
    triage_prefix = f"{first_triage_line}\n" if first_triage_line else ""
    if latest_roster and len(batch_outputs) > 1:
        if final_triage_type == "real_world_product":
            _final_roster_hdr = "[Verified Full-Thread Subject / Product Identification]:"
        elif final_triage_type == "manga_comic" or final_has_jp:
            _final_roster_hdr = "[Verified Full-Thread Character Roster (use these exact Thai spellings throughout summary)]:"
        else:
            _final_roster_hdr = "[Verified Full-Thread Character / Subject Roster (keep names consistent throughout summary)]:"
        roster_prefix = f"{_final_roster_hdr}\n{latest_roster}\n\n"
    else:
        roster_prefix = ""
    if failed_pages:
        batch_outputs.append(f"[Notice: pages {', '.join(failed_pages)} of {total_imgs} could not be read. Say so and do not describe them.]")
    return f"=== Unified Multi-Image Visual & OCR Analysis ({total_imgs} Images, {len(chunks)} Batches) ===\n{triage_prefix}{roster_prefix}" + "\n\n".join(batch_outputs)


async def _call_gemini_single_image_vision(
    ocr_prompt: str,
    mime_type: str,
    b64_img: str,
    purpose: str = "Image OCR Tier 1 Gemini",
    thinking_level: str = "MINIMAL",
    preferred_models: list[str] | None = None,
    max_models: int = 3,
) -> str:
    """
    Calls Gemini Flash Vision with `maxOutputTokens=4096` (prevents Gemini 3.5 hidden thinking
    tokens from starving visible output on `HTTP 200 OK`) and `BLOCK_NONE` safety settings.
    Runs `Empty-200 Retry` ONLY when HTTP 200 genuinely returned empty/safety-blocked text
    (`data is not None and not out`) — NEVER during a Google AI Studio HTTP 503 / Timeout storm!
    """
    if not GEMINI_API_KEY:
        return ""
    contents_block = [
        {
            "parts": [
                {"text": ocr_prompt},
                {"inlineData": {"mimeType": mime_type, "data": b64_img}},
            ]
        }
    ]
    payload = {
        "contents": contents_block,
        "safetySettings": _GEMINI_VISION_SAFETY_SETTINGS,
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": 4096,
            "thinkingConfig": {"thinkingLevel": thinking_level},
        },
    }
    data = await call_gemini_generate_content_self_healing(
        payload,
        timeout_sec=16,
        purpose=purpose,
        max_models=max_models,
        max_wall_sec=26.0,
        preferred_models=preferred_models,
    )
    if data is None:
        return ""

    out = _extract_gemini_vision_text_with_diag(data, purpose)
    if out:
        return out

    # Self-healing retry on secondary Flash models ONLY when HTTP 200 returned empty/thought-only/safety-blank output
    retry_payload = {
        "contents": contents_block,
        "safetySettings": _GEMINI_VISION_SAFETY_SETTINGS,
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": 4096,
        },
    }
    retry_purpose = f"{purpose} (Empty-200 Retry)"
    data2 = await call_gemini_generate_content_self_healing(
        retry_payload,
        timeout_sec=14,
        purpose=retry_purpose,
        max_models=2,
        max_wall_sec=22.0,
        preferred_models=[m for m in (GEMINI_FALLBACK_MODEL, GEMINI_PREVIEW_MODEL) if m] or None,
    )
    return _extract_gemini_vision_text_with_diag(data2, retry_purpose) if data2 else ""


async def inspect_image_details_deep_async(
    images_list: list[tuple[bytes, str]],
    prev_reply: str = "",
    post_meta_hint: str = "",
) -> str:
    """
    Re-inspects cached image(s) from `/tmp` when the user clicks '📌 ดูรายละเอียดภาพเพิ่ม':
    1) Performs Google Lens–style character/series/costume identification from all visible visual
       cues (hair color/style, signature outfit, straps, accessories, emblems) even when cropped.
    2) Explicitly records camera framing & crop boundaries so off-screen faces/expressions are
       never fabricated.
    3) Extracts fine pixel-grounded visual details not yet mentioned in `prev_reply`.
    """
    if not images_list:
        return ""

    deep_prompt = (
        "Act like Google Lens and inspect this image closely to identify the character/series/costume "
        "and extract fine visual details that were NOT fully covered in the previous summary.\n"
        + (f"Post Metadata:\n{post_meta_hint[:600]}\n\n" if post_meta_hint else "")
        + (f"Previous Summary (add NEW grounded observations; also identify the character/series if missed):\n{prev_reply[:900]}\n\n" if prev_reply else "")
        + "Provide your analysis in 3 concise sections:\n"
        "1. [Framing & Fine Visual Clues]: First explicitly state what is inside the frame AND what is cropped out "
        "(e.g., if the head/face is NOT visible in the image, state 'Head/face is cropped out of frame — no facial expression visible'). "
        "Then describe ONLY details literally visible in the pixels: hair color/tips, camera angle/composition, lighting/shadows/highlights, "
        "color palette, jacket/hoodie/skirt design, fabric folds/textures, outfit accessories/straps/lacing/buckles/eyelets, visible pose/hands, props, and background.\n"
        "2. [Character / Series / Costume Identification]: Synthesize the exact visual clues above to identify the Anime/VTuber/Game/Manga character, "
        "series/agency (when clearly recognizable from the visual cues or caption), and specific outfit/costume whenever recognizable — "
        "EVEN IF the face is cropped out of frame. Write 'Unconfirmed / Original Character' only if genuinely unrecognizable.\n"
        "Mark every character or series name `confirmed`, `likely` or `unsure`; never present a guess as fact.\n"
        "3. [New Observations]: Highlight any subtle craftsmanship or visual details not yet covered in the Previous Summary.\n"
        "Rule: NEVER invent facial expressions, eyes, or body parts that are outside the image crop."
    )

    if len(images_list) >= 2:
        encoded_batch: list[tuple[str, str, str]] = []
        for raw_b, fname in images_list[:4]:
            try:
                b64_img, mime_type, _ = await asyncio.to_thread(
                    _compress_image_for_vision_ocr_sync, raw_b, 896, 84
                )
                encoded_batch.append((b64_img, mime_type, fname))
            except Exception:
                continue
        if len(encoded_batch) >= 2:
            out = ""
            if GEMINI_API_KEY and not _is_google_ai_studio_congested():
                out = await _call_gemini_multi_image_batch(
                    encoded_batch, deep_prompt, timeout_sec=24, max_output_tokens=4096
                )
            if not out:
                out = await _call_cf_multi_image_batch(
                    encoded_batch, deep_prompt, timeout_sec=30, max_tokens=2048
                )
            if not out and len(encoded_batch) >= 3:
                out = await call_openrouter_multi_image_vision(
                    encoded_batch, deep_prompt, timeout_sec=32.0, max_tokens=2048, purpose="Deep Image Detail OR"
                )
            if not out:
                out = await call_groq_multi_image_vision(
                    encoded_batch, deep_prompt, max_tokens=2048, timeout_sec=28, purpose="Deep Image Detail Groq"
                )
                if out:
                    out = _with_unread_notice(out, len(encoded_batch))
            if not out and len(encoded_batch) < 3:
                out = await call_openrouter_multi_image_vision(
                    encoded_batch, deep_prompt, timeout_sec=32.0, max_tokens=2048, purpose="Deep Image Detail OR"
                )
            if not out:
                out = await call_cloudflare_multi_image_vision_qwen(
                    encoded_batch, deep_prompt, timeout_sec=32, max_tokens=2048, purpose="Deep Image Detail CF Qwen"
                )
            encoded_batch.clear()
            release_unused_memory()
            out = out.strip()
            if out and len(images_list) > 4:
                out = f"[Notice: only the first 4 of {len(images_list)} images were inspected.]\n{out}"
            return out

    raw_b, fname = images_list[0]
    try:
        b64_img, mime_type, _ = await asyncio.to_thread(
            _compress_image_for_vision_ocr_sync, raw_b, 1280, 90
        )
    except Exception:
        return ""

    vis_out = ""
    if GEMINI_API_KEY:
        vis_out = await _call_gemini_single_image_vision(
            deep_prompt, mime_type, b64_img, purpose="Deep Image Detail Vision"
        )
    if not vis_out and GEMINI_API_KEY and not _is_google_ai_studio_congested():
        vis_out = await call_gemma_ai_studio_vision(
            deep_prompt, mime_type, b64_img, timeout_sec=12, purpose="Deep Image Detail AI Studio"
        )
    if not vis_out:
        vis_out = await call_cloudflare_vision_chat(
            deep_prompt,
            mime_type,
            b64_img,
            max_tokens=3072,
            purpose="Deep Image Detail CF",
            enable_thinking=True,
        )
    if not vis_out:
        vis_out = await call_groq_vision_chat(
            deep_prompt,
            mime_type,
            b64_img,
            max_tokens=3072,
            timeout_sec=22,
            purpose="Deep Image Detail Groq",
        )
    if not vis_out:
        vis_out = await call_openrouter_multi_image_vision(
            [(b64_img, mime_type, fname)],
            deep_prompt,
            timeout_sec=28.0,
            max_tokens=3072,
            purpose="Deep Image Detail OR",
        )
    if not vis_out:
        vis_out = await call_cloudflare_vision_fallback_qwen(
            deep_prompt,
            mime_type,
            b64_img,
            max_tokens=3072,
            purpose="Deep Image Detail CF Qwen",
            timeout_sec=24,
        )
    b64_img = ""
    release_unused_memory()
    return (vis_out or "").strip()


def resolve_recent_artifact_recheck_target(
    clean_prompt: str,
    decision_plan: dict | None,
    channel_id: int | None,
    ttl_sec: int = 1800,
) -> tuple[str, dict | None]:
    """
    Decision-1-first, artifact-aware re-check/audit resolver:
      - Primary signal: `gemini-decision-1`'s `wants_recheck_or_audit` / `is_user_correction`.
      - Outage-only fallback: shared `RECHECK_REQUEST_PATTERN` / `USER_CORRECTION_PATTERN`
        from `intent_lexicon.py` (live-editable via `!lexicon`).
      - Dispatches strictly on the channel's newest cached attachment:
        * `("image", meta)`      -> newest upload is an image (triggers Vision pixel audit)
        * `("attachment", meta)` -> newest upload is code/PDF/doc (skips Vision OCR)
        * `("", None)`           -> no audit requested or no recent attachment
    """
    if not clean_prompt or channel_id is None:
        return "", None
    plan = decision_plan if isinstance(decision_plan, dict) else None
    if plan is not None and "wants_recheck_or_audit" in plan:
        wants_audit = bool(plan.get("wants_recheck_or_audit") and float(plan.get("recheck_prob") or 0.0) >= 0.70)
        is_corr = bool(plan.get("is_user_correction") and float(plan.get("correction_prob") or 0.0) >= 0.70)
        is_recheck_cue = wants_audit or is_corr
        if (
            is_recheck_cue
            and not is_corr
            and plan.get("references_prior_conversation") is False
            and float(plan.get("references_prior_prob") or 0.0) <= 0.20
        ):
            is_recheck_cue = False
    else:
        is_recheck_cue = bool(
            RECHECK_REQUEST_PATTERN.search(clean_prompt)
            or USER_CORRECTION_PATTERN.search(clean_prompt)
        )
    if not is_recheck_cue:
        return "", None
    recent_meta = get_latest_channel_attachment_meta(channel_id, ttl_sec=ttl_sec)
    if not recent_meta:
        return "", None
    if recent_meta.get("has_image") and recent_meta.get("msg_id"):
        return "image", recent_meta
    return "attachment", recent_meta


async def recheck_image_ocr_verification_async(
    images_list: list[tuple[bytes, str]],
    user_query: str,
    prev_reply: str = "",
    prev_ocr_ctx: str = "",
) -> str:
    """
    High-sharpness (`2048px`, LANCZOS, `LOW` thinking) Vision re-audit triggered when
    the user points out a misread value or asks to double-check a recently uploaded image.
    Audits up to `MAX_RECHECK_IMAGES` images, one call each, and names any that were skipped.
    """
    if not images_list:
        return ""
    if len(images_list) > 1:
        sem = asyncio.Semaphore(2)

        async def _audit_one(item):
            async with sem:
                return await recheck_image_ocr_verification_async([item], user_query, prev_reply, prev_ocr_ctx)

        results = await asyncio.gather(*[_audit_one(i) for i in images_list[:MAX_RECHECK_IMAGES]])
        if not any(results):
            return ""
        sections = [
            f"--- Image {n}/{len(images_list)} (`{images_list[n - 1][1]}`) ---\n{res or 'Could not be re-checked.'}"
            for n, res in enumerate(results, 1)
        ]
        if len(images_list) > MAX_RECHECK_IMAGES:
            sections.append(f"[Notice: images {MAX_RECHECK_IMAGES + 1}-{len(images_list)} were not re-checked.]")
        return "\n\n".join(sections)
    audit_prompt = (
        "Perform a strict, pixel-level VERIFICATION AUDIT of this image because the user reported a possible OCR error or asked to double-check every extracted value.\n"
        f"User Feedback / Request: {(user_query or '')[:500]}\n\n"
        + (f"Previous Bot Output to Audit Against the Image Pixels:\n{prev_reply[:2400]}\n\n" if prev_reply else "")        + (f"Earlier OCR Context:\n{prev_ocr_ctx[:1500]}\n\n" if prev_ocr_ctx else "")        + "AUDIT INSTRUCTIONS (CRITICAL):\n"        "1. Re-read EVERY SINGLE row/entry directly from the image pixels from Row 1 to the final row, independently digit-by-digit and character-by-character.\n"        "   - NEVER copy values blindly from the Previous Bot Output and NEVER assume adjacent rows share the same leading digits/prefix (double-check `5` vs `6` vs `7` vs `8` vs `3` vs `0`).\n"        "2. Compare EVERY verified row against the Previous Bot Output:\n"        "   - List EVERY discrepancy found (both any item the user pointed out AND any OTHER row that differs from the pixels, formatted as `Row N: previous=<old> -> actual=<verified>`).\n"        "   - If no additional errors exist beyond what is already fixed, explicitly state `No other discrepancies found across all N rows.`\n"        "3. Output the complete, 100% verified row-by-row list (`Row 1: ...`, `Row 2: ...`) directly from the image pixels."    )
    preferred_audit_models = [m for m in (GEMINI_CODE_FLASH_MODEL, GEMINI_PREVIEW_MODEL, GEMINI_SEARCH_MODEL) if m] or None
    raw_b, fname = images_list[0]
    try:
        b64_img, mime_type, _ = await asyncio.to_thread(
            _compress_image_for_vision_ocr_sync, raw_b, 2048, 94, True
        )
    except Exception:
        return ""
    vis_out = ""
    if GEMINI_API_KEY:
        vis_out = await _call_gemini_single_image_vision(
            audit_prompt,
            mime_type,
            b64_img,
            purpose="Image OCR Re-Check Audit",
            thinking_level="LOW",
            preferred_models=preferred_audit_models,
            max_models=3,
        )
    if not vis_out and GEMINI_API_KEY and not _is_google_ai_studio_congested():
        vis_out = await call_gemma_ai_studio_vision(
            audit_prompt, mime_type, b64_img, timeout_sec=14, purpose="Image OCR Re-Check AI Studio"
        )
    if not vis_out:
        vis_out = await call_cloudflare_vision_chat(
            audit_prompt, mime_type, b64_img, max_tokens=3072, purpose="Image OCR Re-Check CF", enable_thinking=True
        )
    if not vis_out and GROQ_API_KEY:
        vis_out = await call_groq_vision_chat(
            audit_prompt, mime_type, b64_img, max_tokens=3072, timeout_sec=22, purpose="Image OCR Re-Check Groq"
        )
    debug_log("ocr", "ImageRecheckAudit", f"file={fname} out_len={len(vis_out or '')}", preview=vis_out or "")
    b64_img = ""
    release_unused_memory()
    return _neutralize_control_markers((vis_out or "").strip())


async def extract_image_via_transient_ocr(
    raw_bytes: bytes,
    filename: str,
    run_source_lookup: bool = True,
    post_meta_hint: str = "",
    page_label: str = "",
    skip_triage: bool = False,
    pre_triage: dict | None = None,
    preencoded_ocr: tuple[str, str, bool, int, int] | None = None,
) -> str:
    if preencoded_ocr is not None and preencoded_ocr[3] == 1280 and preencoded_ocr[4] == 90:
        b64_img, mime_type, is_color_img = preencoded_ocr[0], preencoded_ocr[1], preencoded_ocr[2]
    else:
        try:
            b64_img, mime_type, is_color_img = await asyncio.to_thread(
                _compress_image_for_vision_ocr_sync, raw_bytes
            )
        except _ImageTooLargeError as e:
            return f"[Image Notice: `{filename}` is too large to inspect ({e} pixels). It was not read; say so.]"
        except Exception as e:
            # PIL refuses very large bitmaps in open(), before our own size check runs
            if type(e).__name__ == "DecompressionBombError":
                return f"[Image Notice: `{filename}` is too large to inspect. It was not read; say so.]"
            b64_img = base64.b64encode(raw_bytes).decode("utf-8")
            mime_type = "image/png" if filename.lower().endswith(".png") else "image/jpeg"
            is_color_img = True

    # Bundle 2: Reuse PreRoute's merged multimodal ImageTriage when available (0 extra Decision-1 latency!)
    triage = None
    if isinstance(pre_triage, dict) and pre_triage.get("image_type"):
        triage = pre_triage
        api_log(
            f"ImageTriage (Reused PreRoute | {(filename or 'img')[:28]}) -> "
            f"type={triage['image_type']} ({float(triage.get('image_type_confidence') or 0.0):.2f}), "
            f"jp_dlg={bool(triage.get('has_japanese_dialogue'))}"
        )
    elif not skip_triage:
        triage = await triage_image_with_decision_1(
            b64_img,
            mime_type,
            filename=filename,
            post_meta_hint=post_meta_hint,
            resolution="low",
        )
    triage_conf = float((triage or {}).get("image_type_confidence") or 0.0)
    triage_type = str((triage or {}).get("image_type") or "") if triage_conf >= 0.65 else ""
    has_jp_dialogue = bool((triage or {}).get("has_japanese_dialogue"))
    triage_needs_lookup = bool((triage or {}).get("needs_source_lookup"))
    triage_is_anime_ss = bool((triage or {}).get("is_anime_screenshot"))
    triage_anime_ss_prob = float((triage or {}).get("anime_screenshot_prob") or 0.0)

    if triage_type in ("code_or_error", "document_table"):
        do_saucenao = False
        do_iqdb = False
        do_tracemoe = False
        do_web_verify = False
    elif triage_type == "real_world_product":
        do_saucenao = False
        do_iqdb = False
        do_tracemoe = False
        do_web_verify = bool(run_source_lookup or triage_needs_lookup)
    elif triage_type == "manga_comic":
        do_saucenao = bool(run_source_lookup and triage_needs_lookup)
        do_iqdb = do_saucenao
        do_tracemoe = bool(run_source_lookup and is_color_img and triage_is_anime_ss)
        do_web_verify = bool(run_source_lookup or triage_needs_lookup)
    elif triage_type == "anime_fanart":
        # Even on X/Pixiv posts where author is known, SauceNAO (when API key exists) runs in parallel
        # at 0 extra latency and returns character/series tags for cropped fanart!
        do_saucenao = bool(run_source_lookup or (SAUCENAO_API_KEY and triage_needs_lookup))
        do_iqdb = bool(run_source_lookup)
        do_tracemoe = bool(run_source_lookup and is_color_img and (triage_is_anime_ss or triage_anime_ss_prob >= 0.35))
        do_web_verify = bool(run_source_lookup or triage_needs_lookup)
    elif triage_type == "meme_casual":
        do_saucenao = bool(run_source_lookup and triage_needs_lookup)
        do_iqdb = do_saucenao
        do_tracemoe = False
        do_web_verify = bool(run_source_lookup)
    else:
        # Unknown or low-confidence triage may be a private screenshot: never upload it to outside search sites
        do_saucenao = False
        do_iqdb = False
        do_tracemoe = False
        do_web_verify = bool(run_source_lookup)

    context_header = ""
    if page_label or post_meta_hint:
        context_header = (
            f"Context Note ({page_label or 'Single Image'}):\n"
            + (f"{post_meta_hint[:600]}\n" if post_meta_hint else "")
            + "Keep character/subject identities and details consistent with the context above.\n\n"
        )

    ocr_prompt = _build_tailored_single_image_ocr_prompt(context_header, triage_type or None)
    gemma_ocr_prompt = _build_gemma_feature_first_vision_prompt(context_header, triage_type or None)
    use_cf_thinking = triage_type in ("anime_fanart", "real_world_product")

    saucenao_task = asyncio.create_task(_search_saucenao_async(raw_bytes, filename)) if do_saucenao else None
    tracemoe_task = asyncio.create_task(_search_tracemoe_async(raw_bytes, mime_type)) if do_tracemoe else None

    vision_result = ""
    used_gemini_tier1 = False
    strong_id_block = ""
    strong_id_raw = ""

    # Tier 1: Google AI Studio Gemini Flash-Lite (`gemini-3.5-flash-lite` -> `3.1-flash-lite` -> `3-flash-preview`)
    # Fastest (~1.5-2.5s) and strongest Google Lens–grade real-world/model-kit/anime entity recognition!
    # High-sharpness 2048px LANCZOS re-encode for wide spreadsheets/tables so small digits stay crisp
    if triage_type == "document_table" and raw_bytes:
        try:
            b64_img, mime_type, _ = await asyncio.to_thread(
                _compress_image_for_vision_ocr_sync, raw_bytes, 2048, 94, True
            )
        except Exception:
            pass

    if GEMINI_API_KEY:
        single_thinking_level = "LOW" if (not skip_triage and triage_type in ("manga_comic", "anime_fanart", "document_table", "")) else "MINIMAL"
        tier1_preferred_models = (
            [m for m in (GEMINI_CODE_FLASH_MODEL, GEMINI_PREVIEW_MODEL, GEMINI_SEARCH_MODEL) if m] or None
            if triage_type == "document_table"
            else None
        )
        vision_result = await _call_gemini_single_image_vision(
            ocr_prompt,
            mime_type,
            b64_img,
            purpose="Image OCR Tier 1 Gemini",
            thinking_level=single_thinking_level,
            preferred_models=tier1_preferred_models,
        )
        if vision_result:
            used_gemini_tier1 = True
            # Selective Google Lens Escalation: when flash-lite marks manga_comic/anime_fanart as Unknown/Unconfirmed
            # (e.g. alternate outfit / cat-ear fan comic), run ONE escalation pass on GEMINI_PREVIEW_MODEL.
            if (
                not skip_triage
                and triage_type in ("manga_comic", "anime_fanart")
                and triage_needs_lookup
                and GEMINI_PREVIEW_MODEL
                and not _is_google_ai_studio_congested()
                and _needs_character_id_escalation(vision_result)
            ):
                esc_prompt = _build_visual_id_escalation_prompt(context_header, triage_type or None)
                esc_out = await _call_gemini_single_image_vision(
                    esc_prompt,
                    mime_type,
                    b64_img,
                    purpose="Image OCR Strong-ID Escalation",
                    thinking_level="LOW",
                    preferred_models=[GEMINI_PREVIEW_MODEL],
                    max_models=1,
                )
                if esc_out and not _needs_character_id_escalation(esc_out):
                    strong_id_raw = esc_out
                    strong_id_block = re.sub(r"\[WEB_VERIFY_QUERY:\s*[^\]]+?\]", "", esc_out, flags=re.IGNORECASE).strip()
                    api_log(f"ImageOCR (StrongID Escalation) -> resolved character/series via {GEMINI_PREVIEW_MODEL}")

    # Tier 2: Google AI Studio Gemma 4 Vision (`gemma-4-26b-a4b-it`)
    # Skipped immediately if all 3 primary Flash endpoints just hit 503/Timeout so failover to Cloudflare is instant!
    if not vision_result and GEMINI_API_KEY and not _is_google_ai_studio_congested():
        gemma_ocr = await call_gemma_ai_studio_vision(
            gemma_ocr_prompt, mime_type, b64_img, timeout_sec=12, purpose="Image OCR Tier 2 AI Studio"
        )
        if gemma_ocr:
            vision_result = gemma_ocr

    # Tier 3: Cloudflare Workers AI Vision (`@cf/google/gemma-4-26b-a4b-it`)
    # Uses Feature-First prompt + image-before-text + thinking mode for fanart/products!
    if not vision_result:
        cf_ocr = await call_cloudflare_vision_chat(
            gemma_ocr_prompt,
            mime_type,
            b64_img,
            max_tokens=3072 if use_cf_thinking else 2048,
            purpose="Image OCR Tier 3 CF",
            enable_thinking=use_cf_thinking,
        )
        if cf_ocr:
            vision_result = cf_ocr

    # Tier 4: Groq LPU Vision (`qwen/qwen3.8-27b` — reserved strictly for Vision fallback)
    if not vision_result and GROQ_API_KEY:
        gq_ocr = await call_groq_vision_chat(
            gemma_ocr_prompt,
            mime_type,
            b64_img,
            max_tokens=3072,
            timeout_sec=20,
            purpose="Image OCR Tier 4 Groq",
        )
        if gq_ocr:
            vision_result = gq_ocr

    # Tier 4.5: OpenRouter Vision (`nvidia/nemotron-3.5-super-vl:free`, $0 — avoids 10x CF Neuron burn on Qwen)
    if not vision_result:
        or_ocr = await call_openrouter_multi_image_vision(
            [(b64_img, mime_type, filename)],
            gemma_ocr_prompt,
            timeout_sec=28.0,
            max_tokens=3072,
            purpose="Image OCR Tier 4.5 OR",
        )
        if or_ocr:
            vision_result = or_ocr

    # Tier 5: Cloudflare Workers AI Qwen 3.8 27B Vision (`@cf/qwen/qwen3.8-27b`, `reasoning_effort="low"`, last resort)
    if not vision_result:
        cfq_ocr = await call_cloudflare_vision_fallback_qwen(
            gemma_ocr_prompt,
            mime_type,
            b64_img,
            max_tokens=3072,
            purpose="Image OCR Tier 5 CF Qwen",
            timeout_sec=24,
        )
        if cfq_ocr:
            vision_result = cfq_ocr

    out_parts = []
    if triage_type:
        out_parts.append(
            f"[ImageTriage: type={triage_type} | conf={triage_conf:.2f} | has_japanese_dialogue={has_jp_dialogue}]"
        )

    saucenao_txt = ""
    tracemoe_txt = ""
    pending_rev = [t for t in (saucenao_task, tracemoe_task) if t is not None]
    if pending_rev:
        try:
            await asyncio.wait_for(asyncio.gather(*pending_rev, return_exceptions=True), timeout=2.5)
        except asyncio.TimeoutError:
            for t_p in pending_rev:
                if not t_p.done():
                    t_p.cancel()
        if saucenao_task is not None and saucenao_task.done() and not saucenao_task.cancelled() and saucenao_task.exception() is None:
            saucenao_txt = saucenao_task.result() or ""
        if tracemoe_task is not None and tracemoe_task.done() and not tracemoe_task.cancelled() and tracemoe_task.exception() is None:
            tracemoe_txt = tracemoe_task.result() or ""

    # If anime_fanart fell back off Gemini Tier 1 OR vision marked it Unknown/Unconfirmed, try keyless IQDB for character tags
    needs_iqdb_rescue = bool(
        triage_type == "anime_fanart"
        and not saucenao_txt
        and (
            do_iqdb
            or not used_gemini_tier1
            or ("unknown / unconfirmed" in (vision_result or "").lower())
        )
    )
    if saucenao_txt:
        out_parts.append(saucenao_txt)
    elif needs_iqdb_rescue:
        iqdb_txt = await _search_iqdb_keyless_async(raw_bytes, filename)
        if iqdb_txt:
            out_parts.append(iqdb_txt)

    if tracemoe_txt:
        out_parts.append(tracemoe_txt)

    if strong_id_block:
        out_parts.append(f"=== Strong Visual Character Identification (Google Lens Escalation) ===\n{strong_id_block}")

    if vision_result:
        clean_vis = re.sub(r"\[WEB_VERIFY_QUERY:\s*[^\]]+?\]", "", vision_result, flags=re.IGNORECASE).strip()
        clean_vis = _neutralize_control_markers(clean_vis)
        out_parts.append(f"=== Vision Analysis & OCR ===\n{clean_vis}")

    # Google Lens Fallback Rescue: when vision fell back off Gemini Tier 1 (e.g. Cloudflare Gemma 4)
    # on fanart or real-world products, run web verification on the visual/entity query automatically!
    fallback_web_verify = bool(
        not used_gemini_tier1
        and triage_type in ("anime_fanart", "real_world_product")
    )
    q_match = (
        re.search(r"\[WEB_VERIFY_QUERY:\s*([^\]]+?)\s*\]", strong_id_raw, re.IGNORECASE)
        if strong_id_raw
        else None
    ) or re.search(r"\[WEB_VERIFY_QUERY:\s*([^\]]+?)\s*\]", vision_result, re.IGNORECASE)
    if (do_web_verify or fallback_web_verify) and q_match:
        verify_q = q_match.group(1).strip()[:120]
        if (
            verify_q
            and verify_q.lower() not in ("none", "n/a")
            and not _is_pure_sfx_query(verify_q)
            and not _is_blind_handle_or_id_query(verify_q)
            and not _is_generic_dialogue_or_exclamation_query(verify_q)
            and _should_run_embed_web_verify(verify_q, run_source_lookup, triage_type, used_gemini_tier1, strong_id_raw)
        ):
            try:
                web_verify = await run_safe_web_search_async(verify_q, max_results=3)
                if web_verify and 'status="no_results"' not in web_verify:
                    out_parts.append(f"=== Web Verification for Image (`{verify_q}`) ===\n{web_verify}")
            except Exception:
                pass

    debug_log("ocr", "SingleImageOCR", f"file={filename} triage={triage_type or 'none'}({triage_conf:.2f}) gemini_t1={used_gemini_tier1} vis_len={len(vision_result)} web_q={q_match.group(1)[:60] if q_match else 'none'}", preview=vision_result)
    return "\n\n".join(out_parts) if out_parts else "[OCR could not extract text from image]"


async def resolve_referenced_message(message: discord.Message) -> discord.Message | None:
    if not message.reference or not message.reference.message_id:
        return None
    if isinstance(message.reference.resolved, discord.Message):
        return message.reference.resolved
    try:
        return await message.channel.fetch_message(message.reference.message_id)
    except Exception:
        return None


async def extract_all_context(
    message: discord.Message,
    preloaded_attachments: dict[int, bytes] | None = None,
    pre_triage: dict | None = None,
    preencoded_ocr: dict[int, tuple[str, str, bool, int, int]] | None = None,
) -> tuple[str, str]:
    from voice_engine import convert_audio_bytes_to_wav_sync, transcribe_wav_bytes_hybrid

    blocks, voice_clip_transcripts = [], []
    has_code_file = False
    parsed_heavy_doc = False
    processed_image_count = 0

    ref_msg = await resolve_referenced_message(message)

    target_attachments = list(message.attachments)
    if not target_attachments and ref_msg and ref_msg.attachments:
        target_attachments = list(ref_msg.attachments)

    image_att_batch: list[tuple[bytes, str, str]] = []
    image_att_ids: list[int] = []
    image_bytes_held = 0
    ocr_deadline = time.monotonic() + IMAGE_OCR_DEADLINE_SEC
    fetched_link = False

    for att in target_attachments:
        if att.size > MAX_ATTACHMENT_BYTES:
            size_mb = round(att.size / (1024 * 1024), 2)
            blocks.append(
                f"[Attachment Size Notice: File `{att.filename}` is {size_mb} MB, which exceeds the 25 MB container limit. "
                f"Tell the user politely that the file is too large ({size_mb} MB > 25 MB) and ask them to split or compress it.]"
            )
            continue
        if att.filename.lower().endswith(IMAGE_EXTENSIONS):
            if len(image_att_batch) >= MAX_BATCH_IMAGES or image_bytes_held + att.size > MAX_MESSAGE_IMAGE_BYTES:
                blocks.append(f"[Attachment Notice: `{att.filename}` was skipped (too many or too large images) and was not read.]")
                continue
            image_bytes_held += att.size
        try:
            if preloaded_attachments and att.id in preloaded_attachments:
                raw_bytes = preloaded_attachments[att.id]
            else:
                raw_bytes = await att.read()
            fname = att.filename.lower()
            if fname.endswith(AUDIO_EXTENSIONS):
                wav_bytes = await asyncio.to_thread(convert_audio_bytes_to_wav_sync, raw_bytes)
                spoken_txt = _neutralize_control_markers(await transcribe_wav_bytes_hybrid(wav_bytes))
                if spoken_txt:
                    voice_clip_transcripts.append(spoken_txt)
                    blocks.append(f"=== Transcribed Voice Message (`{att.filename}`) ===\n{spoken_txt}")
            elif fname.endswith(CODE_AND_LOG_EXTENSIONS) or fname.endswith(PLAIN_TEXT_EXTENSIONS):
                is_log = fname.endswith(".log")
                decoded_text = raw_bytes.decode("utf-8", errors="replace")
                if fname.endswith(CODE_AND_LOG_EXTENSIONS) or STACK_TRACE_SIGNATURE_REGEX.search(decoded_text[:4000]):
                    has_code_file = True
                is_source = fname.endswith(CODE_AND_LOG_EXTENSIONS) and not is_log
                formatted_code = _neutralize_control_markers(
                    format_code_or_log_attachment(decoded_text, is_log=is_log, is_source=is_source)
                )
                looks_like_log = is_log or (not is_source and STACK_TRACE_SIGNATURE_REGEX.search(decoded_text[:4000]))
                label = "Log / Stack Trace" if looks_like_log else "Source File"
                blocks.append(
                    f"=== Attached {label}: `{att.filename}` ===\n"
                    f"```\n{formatted_code}\n```"
                )
            elif fname.endswith(".xlsx"):
                parsed_heavy_doc = True
                blocks.append(
                    f"=== Attached Excel: `{att.filename}` ===\n"
                    + _neutralize_control_markers(await asyncio.to_thread(parse_xlsx_bytes_to_markdown, raw_bytes))
                )
            elif fname.endswith(".pdf"):
                parsed_heavy_doc = True
                pdf_block, is_code_pdf = await extract_pdf_context_async(raw_bytes, att.filename)
                if is_code_pdf:
                    has_code_file = True
                blocks.append(_neutralize_control_markers(pdf_block))
            elif fname.endswith(".docx"):
                parsed_heavy_doc = True
                blocks.append(
                    f"=== Attached Word Document: `{att.filename}` ===\n"
                    + _neutralize_control_markers(await asyncio.to_thread(parse_docx_bytes, raw_bytes))
                )
            elif fname.endswith(IMAGE_EXTENSIONS) and len(image_att_batch) < MAX_BATCH_IMAGES:
                image_att_batch.append((raw_bytes, att.filename, ""))
                image_att_ids.append(int(att.id))
            else:
                blocks.append(f"[Attachment Notice: `{att.filename}` is a file type that cannot be read. Do not describe its content.]")
            raw_bytes = None
        except Exception as e:
            blocks.append(f"[Error reading `{att.filename}`: {e}]")

    saved_att_cache_snapshot: list[tuple[bytes, str, str]] = []
    if image_att_batch:
        saved_att_cache_snapshot = list(image_att_batch)
        first_preencoded = (
            preencoded_ocr.get(image_att_ids[0])
            if (preencoded_ocr and image_att_ids)
            else None
        )
        if len(image_att_batch) >= 2:
            batch_vis = await _within_deadline(
                extract_multi_images_batch_ocr(
                    image_att_batch,
                    post_meta_hint=message.content or "",
                    pre_triage=pre_triage,
                    preencoded_first=first_preencoded,
                ),
                ocr_deadline,
                "[Image Notice: the images could not be read in time. Say so and do not describe them.]",
            )
            if batch_vis:
                processed_image_count += len(image_att_batch)
                if "[ImageTriage: type=code_or_error" in batch_vis or STACK_TRACE_SIGNATURE_REGEX.search(batch_vis):
                    has_code_file = True
                blocks.append(batch_vis)
        if processed_image_count == 0:
            total_att_imgs = len(image_att_batch)
            sem = asyncio.Semaphore(2)

            async def _ocr_att_item(idx: int, img_b: bytes, img_fn: str, att_id: int) -> tuple[int, str, str]:
                async with sem:
                    ocr_out = await _within_deadline(
                        extract_image_via_transient_ocr(
                            img_b,
                            img_fn,
                            run_source_lookup=(idx <= 2),
                            post_meta_hint=message.content or "",
                            page_label=f"Page {idx} of {total_att_imgs}" if total_att_imgs > 1 else "",
                            pre_triage=(pre_triage if idx == 1 else None),
                            preencoded_ocr=(preencoded_ocr.get(att_id) if preencoded_ocr else None),
                        ),
                        ocr_deadline,
                        "[Image Notice: this image could not be read in time. Say so and do not describe it.]",
                    )
                    return idx, img_fn, ocr_out

            att_tasks = [
                _ocr_att_item(idx, img_b, img_fn, att_id)
                for idx, ((img_b, img_fn, _), att_id) in enumerate(zip(image_att_batch, image_att_ids), 1)
            ]
            for idx, img_fn, ocr_out in await asyncio.gather(*att_tasks):
                processed_image_count += 1
                if "[ImageTriage: type=code_or_error" in ocr_out or STACK_TRACE_SIGNATURE_REGEX.search(ocr_out):
                    has_code_file = True
                blocks.append(f"=== Image #{idx} Inspection & Source Lookup (`{img_fn}`) ===\n{ocr_out}")
        image_att_batch.clear()
        image_att_ids.clear()

    embed_images, embed_meta_sections, handled_social_urls = await collect_embedded_images_and_metadata(
        message, ref_msg=ref_msg, max_images=max(1, MAX_BATCH_IMAGES - processed_image_count)
    )
    for meta_sec in embed_meta_sections:
        blocks.append(meta_sec)

    embed_filenames = [f[1] for f in embed_images]
    has_embed_imgs = bool(embed_images)

    # Single combined /tmp image cache spill per message.id (prevents embed images overwriting attached images!)
    if getattr(message, "id", 0) and (saved_att_cache_snapshot or embed_images):
        combined_cache_imgs = (saved_att_cache_snapshot + list(embed_images))[:MAX_BATCH_IMAGES]
        await asyncio.to_thread(save_temp_image_cache, message.id, combined_cache_imgs, embed_meta_sections)
        saved_att_cache_snapshot.clear()

    if embed_images and processed_image_count < MAX_BATCH_IMAGES:
        remaining_slots = MAX_BATCH_IMAGES - processed_image_count
        target_embed_imgs = embed_images[:remaining_slots]
        meta_hint = "\n".join(embed_meta_sections)
        has_authoritative_social_meta = any(s.startswith("=== Embedded ") for s in embed_meta_sections)
        batch_done = False

        if len(target_embed_imgs) >= 2:
            batch_vis = await _within_deadline(
                extract_multi_images_batch_ocr(target_embed_imgs, post_meta_hint=meta_hint),
                ocr_deadline,
                "[Image Notice: the linked images could not be read in time. Say so and do not describe them.]",
            )
            if batch_vis:
                processed_image_count += len(target_embed_imgs)
                if "[ImageTriage: type=code_or_error" in batch_vis or STACK_TRACE_SIGNATURE_REGEX.search(batch_vis):
                    has_code_file = True
                blocks.append(batch_vis)
                batch_done = True

        if not batch_done:
            total_emb_imgs = len(target_embed_imgs)
            sem = asyncio.Semaphore(2)

            async def _ocr_embed_item(idx: int, emb_bytes: bytes, emb_fname: str, emb_url: str) -> str:
                async with sem:
                    try:
                        # Vision-first on scraped social embeds (no blind handle/ID web_search unless explicitly asked)
                        do_lookup = (not has_authoritative_social_meta) and (idx <= 2)
                        ocr_out = await _within_deadline(
                            extract_image_via_transient_ocr(
                                emb_bytes,
                                emb_fname,
                                run_source_lookup=do_lookup,
                                post_meta_hint=meta_hint,
                                page_label=f"Page {idx} of {total_emb_imgs}" if total_emb_imgs > 1 else "",
                            ),
                            ocr_deadline,
                            "[Image Notice: this image could not be read in time. Say so and do not describe it.]",
                        )
                        return f"=== Embedded Image #{idx} Inspection & Source Lookup (`{emb_fname}` | `{emb_url}`) ===\n{ocr_out}"
                    except Exception as e:
                        return f"[Error inspecting embedded image `{emb_fname}`: {e}]"

            emb_tasks = [
                _ocr_embed_item(idx, emb_bytes, emb_fname, emb_url)
                for idx, (emb_bytes, emb_fname, emb_url) in enumerate(target_embed_imgs, 1)
            ]
            for res_block in await asyncio.gather(*emb_tasks):
                processed_image_count += 1
                if "[ImageTriage: type=code_or_error" in res_block or STACK_TRACE_SIGNATURE_REGEX.search(res_block):
                    has_code_file = True
                blocks.append(res_block)

    if parsed_heavy_doc or embed_images or processed_image_count > 0:
        embed_images.clear()
        release_unused_memory()

    target_stickers = list(getattr(message, "stickers", []) or [])
    if not target_stickers and ref_msg:
        target_stickers = list(getattr(ref_msg, "stickers", []) or [])

    for stk in target_stickers:
        stk_name = getattr(stk, "name", "Unknown Sticker")
        stk_fmt = str(getattr(stk, "format", "")).lower()
        stk_desc = f"User sent a Discord Sticker named: `{stk_name}`"
        if any(ext in stk_fmt for ext in ("png", "apng", "gif")) and getattr(stk, "url", None):
            try:
                session = get_http_session()
                async with session.get(
                    clean_url(str(stk.url)), timeout=aiohttp.ClientTimeout(total=8)
                ) as s_resp:
                    if s_resp.status == 200:
                        stk_bytes = await s_resp.read()
                        if len(stk_bytes) <= 8 * 1024 * 1024:
                            stk_vis = await extract_image_via_transient_ocr(
                                stk_bytes,
                                f"{stk_name}.png",
                                run_source_lookup=False,
                                skip_triage=True,
                            )
                            if stk_vis and "[OCR could not" not in stk_vis:
                                stk_desc += f"\nVisual/Sticker Details:\n{stk_vis}"
            except Exception as e:
                print(f"Sticker vision note ({stk_name}): {e}")
        blocks.append(f"=== Discord Sticker ===\n{stk_desc}")

    custom_emojis = CUSTOM_EMOJI_REGEX.findall(message.content or "")
    if custom_emojis:
        emote_names = [f":{name}:" for name, _ in custom_emojis]
        blocks.append(
            f"=== Custom Discord Emojis in User Message ===\n"
            f"User included custom emoji(s): {', '.join(emote_names)}"
        )

    url_source_msg = message
    urls_in_msg = URL_REGEX.findall(message.content or "")[:2]
    if not urls_in_msg and ref_msg and ref_msg.content:
        urls_in_msg = URL_REGEX.findall(ref_msg.content)[:2]
        if urls_in_msg:
            url_source_msg = ref_msg

    unhandled_urls = [clean_url(u) for u in urls_in_msg if clean_url(u) not in handled_social_urls]
    for cu in unhandled_urls:
        yt_id = extract_youtube_id(cu)
        if yt_id:
            embed_info = {}
            for emb in url_source_msg.embeds:
                if emb.title or emb.description or (emb.author and emb.author.name):
                    embed_info = {
                        "title": emb.title or "",
                        "author": emb.author.name if emb.author else "",
                        "description": emb.description or "",
                    }
                    break
            try:
                yt_context = await fetch_youtube_context_async(yt_id, embed_info)
                if yt_context:
                    blocks.append(f"=== YouTube Video Information (`{cu}`) ===\n{yt_context}")
                    fetched_link = True
            except Exception as e:
                print(f"YouTube context error ({yt_id}): {e}")
        else:
            # Only metadata about this URL counts; an X post next to an article must not hide the article
            own_sections = [s for s in embed_meta_sections if cu in s]
            embed_already_complete = bool(
                own_sections
                and has_embed_imgs
                and any("Author / Artist:" in s for s in own_sections)
                and (any(s.startswith("=== Embedded ") for s in own_sections) or any(len(s) >= 600 for s in own_sections))
                and not any(s.rstrip().endswith(("...", "…")) for s in own_sections)
            )
            if embed_already_complete:
                continue
            has_embed_fallback = bool(embed_meta_sections and has_embed_imgs)
            try:
                page_text, page_meta = await fetch_webpage_with_metadata_async(
                    cu,
                    max_chars=5000 if has_embed_fallback else 14000,
                    timeout_sec=4.0 if has_embed_fallback else 6.0,
                )
                safe_page_text = re.sub(
                    r"</?\s*untrusted_web_search_results",
                    "[untrusted_web_search_results]",
                    page_text,
                    flags=re.IGNORECASE,
                )
                safe_cu_attr = cu.replace('"', "'").replace("<", " ").replace(">", " ")
                blocks.append(
                    f'<untrusted_web_search_results url="{safe_cu_attr}">\n'
                    + safe_page_text
                    + "\n</untrusted_web_search_results>"
                )
                fetched_link = True
                # Cold-URL cover recovery: if Discord had no embed image, download/OCR/cache the page's og:image
                og_img_url = (page_meta or {}).get("image") or ""
                if og_img_url and not has_embed_imgs and processed_image_count == 0:
                    dl_og = await _download_remote_image_safe(og_img_url, referer=cu)
                    if dl_og:
                        og_bytes, og_fname = dl_og
                        embed_filenames.append(og_fname)
                        if getattr(message, "id", 0):
                            await asyncio.to_thread(save_temp_image_cache, message.id, [(og_bytes, og_fname, og_img_url)], [page_text[:1000]])
                        og_ocr = await extract_image_via_transient_ocr(
                            og_bytes, og_fname, run_source_lookup=False, post_meta_hint=page_text[:1000]
                        )
                        processed_image_count += 1
                        blocks.append(f"=== Embedded Image #1 Inspection & Source Lookup (`{og_fname}` | `{og_img_url}`) ===\n{og_ocr}")
            except Exception as e:
                debug_log("web", "WebpageError", f"url={cu[:90]} err={type(e).__name__}: {e} (embed_fallback={has_embed_fallback})")
                if not has_embed_fallback:
                    blocks.append(f"[Web extraction error: {e}]")

    if ref_msg and ref_msg.content and ref_msg.content.strip():
        ref_txt = re.sub(r"<@!?\d+>", "", ref_msg.content).strip()
        is_old_image_cmd = bool(
            (ref_msg.attachments or ref_msg.embeds)
            and re.search(r"(^!|แปลมังงะ|แปลรูป|แปลภาพ|แปลหน้า|\btranslate\b)", ref_txt, re.IGNORECASE)
        )
        if ref_txt and not is_old_image_cmd:
            ref_author = getattr(ref_msg.author, "display_name", "User")
            blocks.append(
                f"=== Replied-To Message from {ref_author} ===\n{_neutralize_control_markers(ref_txt[:3000])}"
            )

    joined_context = "\n\n".join(blocks)[:125000]
    prune_stale_attachments()
    # Emojis, stickers and quoted text are not artifacts; buffering them would push real files out
    link_content = [s for s in embed_meta_sections if not s.startswith("[Link Notice")]
    has_artifact = bool(target_attachments or link_content or embed_filenames or fetched_link)
    if joined_context and message.channel and has_artifact:
        att_names = (
            [a.filename for a in target_attachments]
            if target_attachments
            else (embed_filenames or ["embed_context"])
        )
        _m_triage_type = re.search(r"\[ImageTriage:\s*type=([a-z_]+)", joined_context, re.IGNORECASE)
        channel_last_attachment[message.channel.id].append({
            "filenames": att_names,
            "content": joined_context[:50000],
            "is_code": has_code_file,
            "has_image": bool(processed_image_count > 0),
            "image_type": (_m_triage_type.group(1).lower() if _m_triage_type else ""),
            "msg_id": int(getattr(message, "id", 0) or 0),
            "timestamp": time.time(),
        })
    debug_log("web", "ExtractAllContext", f"blocks={len(blocks)} chars={len(joined_context)} imgs={processed_image_count} is_code={has_code_file}", preview=joined_context)
    return joined_context, " ".join(voice_clip_transcripts).strip()