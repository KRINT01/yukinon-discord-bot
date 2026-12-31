import os
import io
import re
import glob
import functools
import unicodedata

from PIL import Image, ImageDraw, ImageFont

from config import THAI_CHAR_REGEX, api_log
from thai_text_utils import (
    tokenize_thai_words,
    wrap_tokens_balanced_dp,
    split_thai_text_ratio,
)
from manga_cv_detect import (
    OPENCV_THREADS,
    HAS_CV2,
    np,
    cv2,
    MANGA_CV_RENDER_VERSION,
    SOM_CV_MAX_DIM,
    MANGA_RENDER_JPEG_QUALITY,
    _CV2_K3,
    _CV2_K5,
    _CV2_K7,
    _CV2_K9,
    _CV2_ELLIPSE_7,
    _CV2_ELLIPSE_11,
    _CV2_ELLIPSE_13,
    _CV2_ELLIPSE_17,
    _coerce_image_bytes_sync,
    _decode_page_bgr,
    _prune_nested_child_bubbles,
    _sort_bubbles_manga_reading_order,
    _release_cv_page_masks,
    _fill_mask_holes_cv2,
    _close_rim_bays_cv2,
    _collect_margin_labels_cv2,
    _extract_and_filter_white_components_cv2,
    _recover_tiny_exclamation_ovals_cv2,
    _recover_gutter_merged_white_bubbles_cv2,
    _recover_border_gapped_narration_boxes_cv2,
    _detect_uncovered_flash_and_open_text_cv2,
    _detect_uncovered_white_halo_whispers_cv2,
    _extract_bw_soft_shaded_bubbles_cv2,
    _detect_colored_ui_banners_cv2,
    _detect_pastel_table_labels_cv2,
    _detect_white_outlined_text_clusters_cv2,
    _detect_page_bubbles_and_build_som_b64_cv2_sync,
    _detect_page_bubbles_and_build_som_b64_sync,
)

# Debian `fonts-tlwg-garuda-otf` installs OpenType (.otf) under `/usr/share/fonts/opentype/tlwg/`.
# Garuda OTF/TTF MUST come first because Debian's `NotoSansThai-Bold.ttf` is Thai-only and lacks
# ASCII letters, digits (`0-9`), quotes (`'`, `"`), parentheses, colons, commas, and periods!
MANGA_THAI_FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/tlwg/Garuda-Bold.otf",
    "/usr/share/fonts/opentype/tlwg/Garuda.otf",
    "/usr/share/fonts/truetype/tlwg/Garuda-Bold.ttf",
    "/usr/share/fonts/truetype/tlwg/Garuda.ttf",
    "/usr/share/fonts/opentype/tlwg/Loma-Bold.otf",
    "/usr/share/fonts/truetype/tlwg/Loma-Bold.ttf",
    "/usr/share/fonts/opentype/tlwg/Waree-Bold.otf",
    "/usr/share/fonts/truetype/tlwg/Waree-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansThai-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)

LATIN_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/opentype/tlwg/Garuda-Bold.otf",
    "/usr/share/fonts/truetype/tlwg/Garuda-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansThai-Bold.ttf",
)

# Zero-dependency Thai syllable tokenizer constants
_THAI_CLUSTER_REGEX = re.compile(
    r"[เแโใไ]?[ก-ฮ][\u0E31\u0E34-\u0E3A\u0E47-\u0E4E]*(?:[ะาำ]|[\u0E47-\u0E4E])*|[A-Za-z0-9]+|[^\s]"
)
_THAI_LEADING_VOWELS = set("เแโใไ")
_THAI_VOWEL_SIGNALS = set("เแโใไะาำ\u0E31\u0E34\u0E35\u0E36\u0E37\u0E38\u0E39\u0E47")
_THAI_CLUSTER_FIRST = set("กขคจตทบปผพฟสศษ")
_THAI_CLUSTER_SECOND = set("รลว")
_THAI_HO_NAM_FOLLOW = set("งญนมยรลว")
_THAI_PREFIX_LEAD = set("สปกตฉผถข")
_THAI_PUNCT_ATTACH = set("ๆฯ?!.,:;'\"')]-~")
_THAI_OPEN_ENDINGS = set("าำ\u0E31\u0E34\u0E35\u0E36\u0E37\u0E38\u0E39\u0E47\u0E48\u0E49\u0E4A\u0E4Bอว")
_THAI_CAN_TAKE_CODA_VOWEL = set("เแโา\u0E31\u0E34\u0E35\u0E36\u0E37\u0E38\u0E39\u0E47อว")
_THAI_CODA_CONSONANTS = set("กขคฆงจชซฎฏฐฑฒณดตถทธนบปพฟภมยรลวศษสฬญ")
_THAI_TONE_MARKS = set("\u0E48\u0E49\u0E4A\u0E4B")
_THAI_SILENT_VOWEL_ENDINGS = frozenset({"ตุ", "ติ", "มิ", "รุ", "ธิ", "ทิ"})
_THAI_BARE_R_CLUSTERS = frozenset({"กร", "ขร", "คร", "ตร", "ปร", "พร", "ผร", "ฟร", "ทร", "สร", "ศร"})
_THAI_BARE_L_CLUSTER_WORDS = frozenset({"กลม", "กลบ", "กลด", "ปลด", "ปลง", "พลบ", "ขลบ", "ตลบ"})
_THAI_LEAD_E_ONSET_C1 = set("กขคจฉตทปผพสหอ")

# Strict font-safe whitelist (ASCII printable + Thai Unicode block + Latin-1 accented letters)
# Guarantees ZERO missing-glyph `[]` tofu boxes in Garuda-Bold / NotoSans-Bold!
_FONT_UNSAFE_CHARS_REGEX = re.compile(r"[^\x20-\x7E\u00A1-\u00AC\u00AE-\u00FF\u0E00-\u0E5B]")
# Full-width letters, digits and currency signs, folded per character (whole-string NFKC would split Thai sara am)
_FULLWIDTH_REGEX = re.compile(r"[\uFF01-\uFF5E\uFFE0-\uFFE6]")
# Unicode invariant: fix malformed Thai tone-before-vowel order (e.g. อ๊ิก -> อิ๊ก) so Garuda-Bold never collides marks
_THAI_TONE_BEFORE_VOWEL_REGEX = re.compile(r"([\u0E48-\u0E4B])([\u0E31\u0E34-\u0E3A])")
# Split lines into Thai vs non-Thai runs when dual-font fallback is active
_THAI_RUN_SPLIT_REGEX = re.compile(r"([\u0E00-\u0E7F]+)")


# ==============================================================================
# SHARED FONTS, DUAL-FONT GLYPH SAFETY, TEXT SANITIZATION & LAYOUT ENGINE
# ==============================================================================
def _font_has_glyph(font: ImageFont.FreeTypeFont, ch: str) -> bool:
    """Checks whether `font` renders `ch` as a real glyph rather than the `.notdef` tofu box."""
    try:
        m_ch = font.getmask(ch)
        if m_ch.size[0] == 0 or m_ch.size[1] == 0:
            return ch.isspace()
        m_nd = font.getmask("\uffff")
        if m_ch.size == m_nd.size and bytes(m_ch) == bytes(m_nd):
            return False
        return True
    except Exception:
        return False


@functools.lru_cache(maxsize=64)
def _font_path_supports_ascii(path: str) -> bool:
    try:
        probe_font = ImageFont.truetype(path, size=20)
        return all(_font_has_glyph(probe_font, ch) for ch in ("A", "0", '"', "'", "(", ","))
    except Exception:
        return False


@functools.lru_cache(maxsize=64)
def _font_path_supports_thai(path: str) -> bool:
    try:
        probe_font = ImageFont.truetype(path, size=20)
        return all(_font_has_glyph(probe_font, ch) for ch in ("ก", "ข", "น"))
    except Exception:
        return False


@functools.lru_cache(maxsize=1)
def _discover_extra_thai_font_paths() -> tuple[str, ...]:
    """Discovers TLWG Garuda/Loma/Waree OTF/TTF fonts anywhere under `/usr/share/fonts` if not at default paths."""
    found: list[str] = []
    for pattern in (
        "/usr/share/fonts/**/Garuda*Bold*.[ot]tf",
        "/usr/share/fonts/**/Garuda*.[ot]tf",
        "/usr/share/fonts/**/Loma*Bold*.[ot]tf",
        "/usr/share/fonts/**/Waree*Bold*.[ot]tf",
    ):
        for p in sorted(glob.glob(pattern, recursive=True)):
            if p not in found:
                found.append(p)
    return tuple(found)


@functools.lru_cache(maxsize=64)
def _load_manga_font(size: int, is_thai: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if is_thai:
        all_candidates = list(dict.fromkeys(list(MANGA_THAI_FONT_CANDIDATES) + list(_discover_extra_thai_font_paths())))
        # Pass 1: Strongly prefer a unified font with BOTH Thai AND ASCII/digits/quotes (e.g. Garuda-Bold.otf)
        for path in all_candidates:
            if os.path.exists(path) and _font_path_supports_thai(path) and _font_path_supports_ascii(path):
                try:
                    return ImageFont.truetype(path, size=size)
                except Exception:
                    continue
        # Pass 2: Fall back to any Thai font (paired with Latin fallback at draw time!)
        for path in all_candidates:
            if os.path.exists(path) and _font_path_supports_thai(path):
                try:
                    return ImageFont.truetype(path, size=size)
                except Exception:
                    continue
    else:
        for path in LATIN_FONT_CANDIDATES:
            if os.path.exists(path) and _font_path_supports_ascii(path):
                try:
                    return ImageFont.truetype(path, size=size)
                except Exception:
                    continue

    for path in (MANGA_THAI_FONT_CANDIDATES if is_thai else LATIN_FONT_CANDIDATES):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    _warn_missing_font(is_thai)
    return ImageFont.load_default(size)


@functools.lru_cache(maxsize=2)
def _warn_missing_font(is_thai: bool) -> None:
    kind = "Thai" if is_thai else "Latin"
    api_log(f"MangaRender: no {kind} font found under /usr/share/fonts, using Pillow's default (no Thai glyphs)")


def _font_needs_latin_fallback(font: ImageFont.ImageFont) -> bool:
    """True only when a Thai-only subset font (e.g. Debian NotoSansThai-Bold.ttf) is loaded without ASCII glyphs."""
    fpath = getattr(font, "path", None)
    # Pillow's built-in default font has an in-memory `path`; there is nothing to fall back from
    if not fpath or not isinstance(fpath, (str, bytes, os.PathLike)):
        return False
    return not _font_path_supports_ascii(str(fpath))


def _get_latin_companion_font(primary_font: ImageFont.ImageFont) -> ImageFont.ImageFont:
    fsize = int(getattr(primary_font, "size", 16) or 16)
    return _load_manga_font(fsize, is_thai=False)


def _measure_text_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
) -> int:
    """Measures rendered pixel width accurately, using dual-font runs only when primary font lacks ASCII glyphs."""
    if not text:
        return 0
    if not _font_needs_latin_fallback(font):
        bb = draw.textbbox((0, 0), text, font=font)
        return int(bb[2] - bb[0])
    latin_font = _get_latin_companion_font(font)
    total_w = 0.0
    for seg in _THAI_RUN_SPLIT_REGEX.split(text):
        if not seg:
            continue
        seg_font = font if THAI_CHAR_REGEX.search(seg) else latin_font
        try:
            total_w += float(draw.textlength(seg, font=seg_font))
        except Exception:
            bb = draw.textbbox((0, 0), seg, font=seg_font)
            total_w += float(bb[2] - bb[0])
    return int(round(total_w))


def _draw_text_line_safe(
    draw: ImageDraw.ImageDraw,
    pos: tuple[float, float],
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int],
    stroke_width: int,
    stroke_fill: tuple[int, int, int],
) -> None:
    """Draws a single line cleanly; automatically routes non-Thai segments to Latin font if primary lacks ASCII."""
    if not text:
        return
    if not _font_needs_latin_fallback(font):
        draw.text(
            pos,
            text,
            font=font,
            fill=fill,
            stroke_width=stroke_width,
            stroke_fill=stroke_fill,
        )
        return

    latin_font = _get_latin_companion_font(font)
    cur_x, cur_y = float(pos[0]), float(pos[1])
    for seg in _THAI_RUN_SPLIT_REGEX.split(text):
        if not seg:
            continue
        seg_font = font if THAI_CHAR_REGEX.search(seg) else latin_font
        draw.text(
            (cur_x, cur_y),
            seg,
            font=seg_font,
            fill=fill,
            stroke_width=stroke_width,
            stroke_fill=stroke_fill,
        )
        try:
            cur_x += float(draw.textlength(seg, font=seg_font))
        except Exception:
            bb = draw.textbbox((0, 0), seg, font=seg_font)
            cur_x += float(bb[2] - bb[0])


def _sanitize_text_for_manga_font(text: str) -> str:
    """
    Normalizes Japanese brackets (`「」「」『』`) & fullwidth punctuation into clean ASCII
    equivalents, inserts tidy spacing where Thai and Latin/quote/paren tokens touch directly,
    fixes Thai combining-mark order (vowel before tone), and enforces a strict font-safe
    whitelist (`ASCII + Thai + Latin-1`) so missing-glyph `[]` tofu boxes NEVER appear!
    """
    if not text:
        return ""
    s = str(text)
    s = (
        s.replace("…", "...")
        .replace("⋯", "...")
        .replace("〜", "~")
        .replace("～", "~")
        .replace("—", "-")
        .replace("–", "-")
        .replace("―", "-")
        .replace("・", " ")
        .replace("　", " ")
        .replace("“", '"')
        .replace("”", '"')
        .replace("〝", '"')
        .replace("〞", '"')
        .replace("「", '"')
        .replace("」", '"')
        .replace("『", '"')
        .replace("』", '"')
        .replace("‘", "'")
        .replace("’", "'")
        .replace("【", "[")
        .replace("】", "]")
        .replace("！", "!")
        .replace("？", "?")
        .replace("（", "(")
        .replace("）", ")")
        .replace("：", ": ")
        .replace("；", "; ")
        .replace("，", ", ")
        .replace("、", ", ")
        .replace("。", ".")
    )
    s = _FULLWIDTH_REGEX.sub(lambda m: unicodedata.normalize("NFKC", m.group()), s)
    # Remove any character outside Garuda-Bold / NotoSans-Bold glyph coverage (kills ♥/♡/♪/Hangul/Arabic/CJK/emoji tofu!)
    s = _FONT_UNSAFE_CHARS_REGEX.sub("", s)
    # Unicode combining-mark invariant: ensure Thai above/below vowels always precede tone marks
    if THAI_CHAR_REGEX.search(s):
        s = _THAI_TONE_BEFORE_VOWEL_REGEX.sub(r"\2\1", s)
    # Insert clean spacing where Thai text collides directly with Latin words, opening parens, or opening quotes
    s = re.sub(r"([\u0E00-\u0E5B])([A-Za-z(])", r"\1 \2", s)
    s = re.sub(r"([A-Za-z)])([\u0E00-\u0E5B])", r"\1 \2", s)
    # Pad paired double/single quotes cleanly when touching Thai text on either side
    # (e.g. `ฉันชื่อ"ยุย"ค่ะ` -> `ฉันชื่อ "ยุย" ค่ะ`) without misplacing spaces inside closing quotes or English contractions
    s = re.sub(r'([\u0E00-\u0E5B])"([^"\n]+)"', r'\1 "\2"', s)
    s = re.sub(r'"([^"\n]+)"([\u0E00-\u0E5B])', r'"\1" \2', s)
    s = re.sub(r"([\u0E00-\u0E5B])'([^'\n]+)'", r"\1 '\2'", s)
    s = re.sub(r"'([^'\n]+)'([\u0E00-\u0E5B])", r"'\1' \2", s)
    s = re.sub(r"\(\s*\)|\[\s*\]|'\s*'|\"\s*\"", "", s)
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _is_thai_bare_cons(tok: str) -> bool:
    return len(tok) == 1 and "\u0E01" <= tok <= "\u0E2E"


def _tok_has_thai_vowel(tok: str) -> bool:
    return any(c in _THAI_VOWEL_SIGNALS for c in tok)


def _is_thai_toned_bare_onset(tok: str) -> bool:
    """True for an OPEN toned consonant/cluster with no explicit vowel (สระโอะลดรูป e.g. `ต้` in `ต้น`, `ล่` in `ถล่ม`)."""
    return bool(tok) and (tok[-1] in _THAI_TONE_MARKS) and (not _tok_has_thai_vowel(tok)) and any("\u0E01" <= c <= "\u0E2E" for c in tok)


def _can_attach_thai_silent_vowel_ending(prev: str, tok: str) -> bool:
    """True for Pali/Sanskrit silent-vowel codas (`เหตุ`, `ชาติ`, `ญาติ`, `ธาตุ`, `สมบัติ`, `ประวัติ`, `ภูมิ`, `เมรุ`)."""
    if tok not in _THAI_SILENT_VOWEL_ENDINGS or len(prev) > 5 or not prev:
        return False
    if tok == "ตุ":
        return prev in ("เห", "ธา")
    if tok == "ติ":
        return ("\u0E31" in prev) or (prev in ("ชา", "ญา", "ศา", "สา", "ปา", "พา", "จา")) or (prev.startswith("โ") and len(prev) == 2)
    if tok == "มิ":
        return prev in ("ภู", "สู", "พู", "ภา")
    if tok == "รุ":
        return prev in ("เม", "เว", "เก")
    if tok in ("ธิ", "ทิ"):
        return ("\u0E31" in prev) or (prev in ("พญา", "พยา", "สมา", "สั", "อิ", "สุ", "พุ", "วิ"))
    return False


def _count_bare_cons_run(tokens: list[str], start: int) -> int:
    """Counts consecutive bare Thai consonants from `start`, stopping before leading prefixes or complex karan codas."""
    cnt = 0
    k = len(tokens)
    j = start
    while j < k and _is_thai_bare_cons(tokens[j]):
        if cnt >= 1 and tokens[j] in set("ขฉผถส") and (j + 1) < k and _tok_has_thai_vowel(tokens[j + 1]):
            break
        if (
            cnt >= 1
            and tokens[j] in set("ขฉผถสต")
            and (j + 2) < k
            and _is_thai_bare_cons(tokens[j + 1])
            and _is_thai_bare_cons(tokens[j + 2])
            and tokens[j + 2] in _THAI_CODA_CONSONANTS
            and (tokens[j + 1] in _THAI_HO_NAM_FOLLOW or (tokens[j] == "ผ" and tokens[j + 1] == "จ"))
            and not ((j + 3) < k and _is_thai_bare_cons(tokens[j + 3]))
        ):
            break
        if cnt >= 1 and (j + 3) < k and _is_thai_bare_cons(tokens[j + 1]) and _is_thai_bare_cons(tokens[j + 2]) and ("\u0E4C" in tokens[j + 3]):
            break
        cnt += 1
        j += 1
    return cnt


def _tokenize_thai_syllables(word: str) -> list[str]:
    raw = _THAI_CLUSTER_REGEX.findall(word)
    if len(raw) <= 1:
        return raw or [word]

    # Pass 1: Merge multi-consonant onsets (ร-หัน `รร`, ห-นำ, อ-นำ-ย, `เ`+อักษรนำ, true clusters)
    merged_onsets: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        tok = raw[i]
        nxt = raw[i + 1] if (i + 1) < n else ""
        nxt2 = raw[i + 2] if (i + 2) < n else ""

        if _is_thai_bare_cons(tok) and nxt == "ร" and nxt2 == "ร":
            merged_onsets.append(tok + "รร")
            i += 3
            continue

        if nxt:
            is_ho_nam = (
                ((tok == "ห") or (len(tok) == 2 and tok[0] in _THAI_LEADING_VOWELS and tok[1] == "ห"))
                and nxt[0] in _THAI_HO_NAM_FOLLOW
            )
            # Restrict อ-นำ-ย strictly to the 4 real Thai words (อย่า, อยู่, อย่าง, อยาก)
            is_o_nam = (
                tok == "อ"
                and (
                    nxt.startswith(("ย่า", "ยู่"))
                    or (nxt == "ยา" and nxt2 == "ก")
                )
            )
            if is_ho_nam or is_o_nam:
                merged_onsets.append(tok + nxt)
                i += 2
                continue

            # Leading `เ` + C1 + C2 + vowel (`เฉลียว`, `เฉลิม`, `เสงี่ยม`, `เสมือน`, `เจริญ`, `เผชิญ`, `เสด็จ`, `เขยิบ`)
            if len(tok) == 2 and tok[0] == "เ" and tok[1] in _THAI_LEAD_E_ONSET_C1 and ("\u0E01" <= nxt[0] <= "\u0E2E"):
                is_e_ia_onset = ("\u0E35" in nxt and nxt2.startswith("ย"))
                is_e_uea_onset = ("\u0E37" in nxt and nxt2.startswith("อ"))
                is_e_i_or_khu_onset = (
                    tok[1] in set("ฉสผจขกคปต")
                    and (("\u0E34" in nxt and _is_thai_bare_cons(nxt2)) or ("\u0E47" in nxt))
                    and nxt[0] in set("ลรชยดงมณน")
                )
                if is_e_ia_onset or is_e_uea_onset or is_e_i_or_khu_onset:
                    merged_onsets.append(tok + nxt)
                    i += 2
                    continue

            if nxt[0] in _THAI_CLUSTER_SECOND:
                is_bare_c = (_is_thai_bare_cons(tok) and tok in _THAI_CLUSTER_FIRST)
                is_lv_c = (len(tok) == 2 and tok[0] in _THAI_LEADING_VOWELS and tok[1] in _THAI_CLUSTER_FIRST)
                nxt_has_v_or_t = _tok_has_thai_vowel(nxt) or any(c in _THAI_TONE_MARKS for c in nxt) or tok.startswith("เ")
                is_bare_cluster_with_coda = (
                    is_bare_c
                    and _is_thai_bare_cons(nxt)
                    and _is_thai_bare_cons(nxt2)
                    and nxt2 in _THAI_CODA_CONSONANTS
                    and (
                        ((tok + nxt) in _THAI_BARE_R_CLUSTERS and not (i > 0 and _is_thai_bare_cons(raw[i - 1]) and (i + 3) < n and _is_thai_bare_cons(raw[i + 3])))
                        or ((tok + nxt + nxt2) in _THAI_BARE_L_CLUSTER_WORDS)
                    )
                )
                if is_lv_c or (is_bare_c and (nxt_has_v_or_t or is_bare_cluster_with_coda)):
                    merged_onsets.append(tok + nxt)
                    i += 2
                    continue

        merged_onsets.append(tok)
        i += 1

    # Pass 2: Merge vowel companions (`เ-อ/เ-ีย/เ-ือ`, open `สระอือ+อ`, `สระอัว`, `สระออ/อัวลดรูป`)
    merged_vowels: list[str] = []
    i = 0
    m = len(merged_onsets)
    while i < m:
        tok = merged_onsets[i]
        nxt = merged_onsets[i + 1] if (i + 1) < m else ""
        if nxt:
            if tok.startswith("เ"):
                if nxt in ("อะ", "อ", "าะ") or (("\u0E35" in tok) and nxt.startswith("ย")) or (("\u0E37" in tok) and nxt.startswith("อ")):
                    merged_vowels.append(tok + nxt)
                    i += 2
                    continue
            # Merge 'อ' in open สระอือ (`\u0E37` + `อ`: ซื้อ, หรือ, คือ, มือ, ถือ, ชื่อ, ดื้อ)
            if nxt == "อ" and "\u0E37" in tok and any("\u0E01" <= c <= "\u0E2E" for c in tok):
                merged_vowels.append(tok + nxt)
                i += 2
                continue
            # Merge 'ว' as part of สระอัว (`\u0E31` + `ว`: ตัว, หัว, กลัว, ด้วย, ช่วย)
            if nxt == "ว" and "\u0E31" in tok and any("\u0E01" <= c <= "\u0E2E" for c in tok):
                merged_vowels.append(tok + nxt)
                i += 2
                continue
            tok_other_v = any(c in _THAI_VOWEL_SIGNALS and c != "\u0E47" for c in tok)
            if (nxt == "อ" and not tok_other_v and any("\u0E01" <= c <= "\u0E2E" for c in tok)) or (
                nxt == "ว" and not _tok_has_thai_vowel(tok) and any("\u0E01" <= c <= "\u0E2E" for c in tok)
            ):
                merged_vowels.append(tok + nxt)
                i += 2
                continue
        merged_vowels.append(tok)
        i += 1

    # Pass 3: Assemble syllables with coda parity, toned-bare/3-char prefix words, silent vowels & karan codas
    syllables: list[str] = []
    i = 0
    k = len(merged_vowels)
    while i < k:
        tok = merged_vowels[i]
        nxt = merged_vowels[i + 1] if (i + 1) < k else ""
        nxt2 = merged_vowels[i + 2] if (i + 2) < k else ""

        if syllables and (all(c in _THAI_PUNCT_ATTACH for c in tok) or ("\u0E4C" in tok)):
            syllables[-1] += tok
            i += 1
            continue

        # Complex multi-consonant การันต์ codas (`ศาสตร์`, `จันทร์`, `มนตร์`, `ยนต์`, `พักตร์`, `อินทร์`)
        if (
            syllables
            and _is_thai_bare_cons(tok)
            and _is_thai_bare_cons(nxt)
            and ("\u0E4C" in nxt2)
            and len(syllables[-1]) <= 4
        ):
            syllables[-1] += tok + nxt + nxt2
            i += 3
            continue
        if (
            syllables
            and _is_thai_bare_cons(tok)
            and ("\u0E4C" in nxt)
            and len(syllables[-1]) <= 4
            and (any(c in _THAI_CAN_TAKE_CODA_VOWEL for c in syllables[-1]) or _is_thai_bare_cons(syllables[-1]))
        ):
            syllables[-1] += tok + nxt
            i += 2
            continue

        if syllables and _can_attach_thai_silent_vowel_ending(syllables[-1], tok):
            syllables[-1] += tok
            i += 1
            continue

        # Toned bare onset + coda (`ต้น`, `ล่ม`, `ส้ม`, `ร่ม`, `หล่น`, `บ่น`, `ก้ม`, `ส่ง`)
        if _is_thai_toned_bare_onset(tok) and _is_thai_bare_cons(nxt) and nxt in _THAI_CODA_CONSONANTS:
            syllables.append(tok + nxt)
            i += 2
            continue

        # 3-consonant `อักษรนำ` / implicit-vowel words (`ผจญ`, `ตลก`, `สลบ`, `ขนม`, `ถนน`, `สงบ`, `ถล่ม`)
        if (
            _is_thai_bare_cons(tok)
            and tok in _THAI_PREFIX_LEAD
            and (
                (_is_thai_toned_bare_onset(nxt) and _is_thai_bare_cons(nxt2) and nxt2 in _THAI_CODA_CONSONANTS)
                or (
                    _is_thai_bare_cons(nxt)
                    and _is_thai_bare_cons(nxt2)
                    and nxt2 in _THAI_CODA_CONSONANTS
                    and not (i + 3 < k and _is_thai_bare_cons(merged_vowels[i + 3]))
                    and not (syllables and _count_bare_cons_run(merged_vowels, i) == 3 and (
                        syllables[-1][-1] in ("\u0E31", "\u0E47") or _is_thai_toned_bare_onset(syllables[-1])
                        or (len(syllables[-1]) <= 4 and any(c in _THAI_CAN_TAKE_CODA_VOWEL for c in syllables[-1]) and tok in set("กขคดตบปมลรนงว"))
                    ))
                )
            )
        ):
            syllables.append(tok + nxt + nxt2)
            i += 3
            continue

        if not syllables:
            if nxt and _is_thai_bare_cons(tok) and tok in _THAI_PREFIX_LEAD and (_tok_has_thai_vowel(nxt) or nxt.endswith("รร")):
                syllables.append(tok + nxt)
                i += 2
                continue
            syllables.append(tok)
            i += 1
            continue

        is_bare_single = _is_thai_bare_cons(tok)
        prev = syllables[-1]

        prev_closed_vowel = (
            prev.endswith(("ะ", "ำ"))
            or (prev[0] in ("ใ", "ไ"))
            or (prev.endswith("อ") and "\u0E37" in prev and not prev.startswith("เ"))
        )
        prev_is_ia_vowel = (prev.startswith("เ") and "\u0E35" in prev and prev.endswith("ย"))
        prev_is_ua_vowel = ("\u0E31" in prev and prev.endswith("ว"))
        prev_is_ro_han = prev.endswith("รร")
        prev_is_bare_cluster = (
            len(prev) == 2
            and (
                prev in _THAI_BARE_R_CLUSTERS
                or prev in ("กล", "ปล", "พล", "ขล", "ตล")
                or (prev[0] == "ห" and prev[1] in _THAI_HO_NAM_FOLLOW)
            )
        )
        prev_is_bare_single = _is_thai_bare_cons(prev)
        prev_needs_coda = (
            prev_is_bare_single
            or prev_is_bare_cluster
            or _is_thai_toned_bare_onset(prev)
            or (prev[-1] in ("\u0E31", "\u0E47") and not prev_is_ua_vowel)
            or (prev.startswith("เ") and "\u0E34" in prev)
        )

        bare_run = _count_bare_cons_run(merged_vowels, i) if is_bare_single else 0
        starts_even_bare_run = (bare_run >= 2 and (bare_run % 2 == 0))

        if prev_is_ro_han:
            prev_open_for_coda = is_bare_single and (tok in _THAI_CODA_CONSONANTS) and not starts_even_bare_run
        elif prev_is_ua_vowel:
            prev_open_for_coda = (tok == "ย")
        elif prev_is_bare_single or prev_is_bare_cluster or _is_thai_toned_bare_onset(prev):
            prev_open_for_coda = is_bare_single and (tok in _THAI_CODA_CONSONANTS)
        else:
            prev_open_for_coda = (
                not prev_closed_vowel
                and len(prev) <= 6
                and (not starts_even_bare_run or prev_needs_coda)
                and (
                    prev_is_ia_vowel
                    or (len(prev) >= 2 and prev[-1] in ("อ", "ว") and not ("\u0E37" in prev and not prev.startswith("เ")))
                    or (
                        any(c in _THAI_CAN_TAKE_CODA_VOWEL for c in prev)
                        and (
                            prev[-1] in _THAI_OPEN_ENDINGS
                            or (prev[0] in ("เ", "แ", "โ") and (len(prev) == 2 or (len(prev) == 3 and prev[2] in _THAI_CLUSTER_SECOND)))
                        )
                    )
                )
            )

        if is_bare_single and tok in _THAI_CODA_CONSONANTS and prev_open_for_coda:
            syllables[-1] += tok
            i += 1
            continue

        if is_bare_single and starts_even_bare_run and nxt in _THAI_CODA_CONSONANTS:
            syllables.append(tok + nxt)
            i += 2
            continue

        if nxt and is_bare_single and tok in _THAI_PREFIX_LEAD and _tok_has_thai_vowel(nxt) and len(prev) >= 2:
            syllables.append(tok + nxt)
            i += 2
            continue

        syllables.append(tok)
        i += 1

    # Pass 4: Merge any leftover stray single consonant cleanly
    final_syls: list[str] = []
    i = 0
    fs_len = len(syllables)
    while i < fs_len:
        tok = syllables[i]
        if _is_thai_bare_cons(tok):
            if (i + 1) < fs_len:
                final_syls.append(tok + syllables[i + 1])
                i += 2
                continue
            elif final_syls:
                final_syls[-1] += tok
                i += 1
                continue
        final_syls.append(tok)
        i += 1

    return final_syls


def _split_thai_word_cleanly(
    draw: ImageDraw.ImageDraw,
    word: str,
    font: ImageFont.ImageFont,
    max_width: int,
    allow_midword_split: bool = False,
) -> list[str]:
    # Tokenize into real Thai dictionary words (`pythainlp` `newmm` via shared `thai_text_utils`),
    # falling back to syllable splitting ONLY for individual words wider than `max_width`,
    # then wrap via Knuth-Plass Balanced DP for visually even lines with zero hardcoded word lists!
    dict_words = tokenize_thai_words(word, fallback_fn=_tokenize_thai_syllables, attach_punct=True)
    units: list[str] = []
    for dw in dict_words:
        if _measure_text_width(draw, dw, font) > max_width:
            units.extend(_tokenize_thai_syllables(dw))
        else:
            units.append(dw)

    out_lines = wrap_tokens_balanced_dp(
        units,
        lambda s: _measure_text_width(draw, s, font),
        max_width,
        default_joiner="",
    )

    # Keep whole Thai syllables intact while binary-searching font sizes (`allow_midword_split=False`)
    # so `_fit_text_binary_search` shrinks the font cleanly instead of splitting `ฉัน...` -> `ฉั/น...`!
    if not allow_midword_split:
        return out_lines

    final_lines: list[str] = []
    for ln in out_lines:
        if _measure_text_width(draw, ln, font) <= max_width or len(ln) <= 3:
            final_lines.append(ln)
        else:
            chunk = ""
            for ch in ln:
                t_ch = chunk + ch
                is_comb = ("\u0E31" <= ch <= "\u0E3A") or ("\u0E47" <= ch <= "\u0E4E") or (ch in _THAI_PUNCT_ATTACH)
                # Never split open `สระอือ+อ` (`ซื้อ`, `หรือ`) or `ไม้หันอากาศ+coda` (`ฉัน`, `รัก`) even in 9px emergency split
                prev_binds_next = bool(chunk) and (
                    (ch == "อ" and ("\u0E37" in chunk[-2:]))
                    or (chunk[-1] == "\u0E31" and "\u0E01" <= ch <= "\u0E2E")
                )
                if _measure_text_width(draw, t_ch, font) > max_width and chunk and not is_comb and not prev_binds_next:
                    if len(chunk) > 2 and chunk[-1] in _THAI_LEADING_VOWELS:
                        final_lines.append(chunk[:-1])
                        chunk = chunk[-1] + ch
                    else:
                        final_lines.append(chunk)
                        chunk = ch
                else:
                    chunk = t_ch
            if chunk:
                final_lines.append(chunk)

    return final_lines


def _wrap_text_to_pixel_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
    allow_midword_split: bool = False,
) -> list[str]:
    clean_text = re.sub(r"\s+", " ", text).strip()
    if not clean_text:
        return []
    if _measure_text_width(draw, clean_text, font) <= max_width:
        return [clean_text]

    is_thai = bool(THAI_CHAR_REGEX.search(clean_text))
    words = clean_text.split(" ") if " " in clean_text else [clean_text]

    # Build `(token, space_before)` units across the whole bubble so Balanced DP balances
    # every line cleanly across BOTH explicit spaces AND `pythainlp` Thai word boundaries!
    units: list[tuple[str, bool]] = []
    for w_idx, word in enumerate(words):
        if not word:
            continue
        sp_first = w_idx > 0
        if is_thai and THAI_CHAR_REGEX.search(word):
            dict_words = tokenize_thai_words(word, fallback_fn=_tokenize_thai_syllables, attach_punct=True)
            sub_idx = 0
            for dw in dict_words:
                if _measure_text_width(draw, dw, font) > max_width:
                    for syl in _tokenize_thai_syllables(dw):
                        units.append((syl, sp_first if sub_idx == 0 else False))
                        sub_idx += 1
                else:
                    units.append((dw, sp_first if sub_idx == 0 else False))
                    sub_idx += 1
        elif (not is_thai) and allow_midword_split and _measure_text_width(draw, word, font) > max_width:
            chunk = ""
            sub_idx = 0
            for ch in word:
                test_ch = chunk + ch
                if _measure_text_width(draw, test_ch, font) > max_width and chunk:
                    units.append((chunk, sp_first if sub_idx == 0 else False))
                    sub_idx += 1
                    chunk = ch
                else:
                    chunk = test_ch
            if chunk:
                units.append((chunk, sp_first if sub_idx == 0 else False))
        else:
            units.append((word, sp_first))

    out_lines = wrap_tokens_balanced_dp(
        units,
        lambda s: _measure_text_width(draw, s, font),
        max_width,
        default_joiner="",
    )
    if not (allow_midword_split and is_thai):
        return out_lines

    final_lines: list[str] = []
    for ln in out_lines:
        if _measure_text_width(draw, ln, font) <= max_width or len(ln) <= 3:
            final_lines.append(ln)
        else:
            final_lines.extend(_split_thai_word_cleanly(draw, ln, font, max_width, allow_midword_split=True))
    return final_lines

def _split_text_for_two_lobes(text: str, ratio_first: float) -> tuple[str, str] | None:
    s = re.sub(r"\s+", " ", text).strip()
    if len(s) < 28:
        return None

    ratio_first = max(0.25, min(0.75, ratio_first))
    target = int(round(len(s) * ratio_first))

    sent_breaks = [m.end() for m in re.finditer(r"(?:\.\.\.|[.!?])\s+", s)]
    valid_sent = [idx for idx in sent_breaks if 6 <= idx <= len(s) - 6]
    if valid_sent:
        best_s = min(valid_sent, key=lambda idx: abs(idx - target))
        if abs(best_s - target) <= max(18, int(len(s) * 0.30)):
            p1, p2 = s[:best_s].strip(), s[best_s:].strip()
            if p1 and p2:
                return p1, p2

    space_breaks = [m.start() for m in re.finditer(r"\s+", s)]
    valid_sp = [idx for idx in space_breaks if 6 <= idx <= len(s) - 6]
    if valid_sp:
        best_sp = min(valid_sp, key=lambda idx: abs(idx - target))
        if abs(best_sp - target) <= max(14, int(len(s) * 0.25)):
            p1, p2 = s[:best_sp].strip(), s[best_sp:].strip()
            if p1 and p2:
                return p1, p2

    if THAI_CHAR_REGEX.search(s):
        word_split = split_thai_text_ratio(s, ratio_first, fallback_fn=_tokenize_thai_syllables)
        if word_split is not None:
            return word_split
        syls = _tokenize_thai_syllables(s)
        if len(syls) >= 4:
            acc = 0
            best_k = None
            best_diff = 10**9
            for k in range(1, len(syls)):
                acc += len(syls[k - 1])
                diff = abs(acc - target)
                if diff < best_diff:
                    best_diff = diff
                    best_k = k
            if best_k is not None:
                p1 = "".join(syls[:best_k]).strip()
                p2 = "".join(syls[best_k:]).strip()
                if len(p1) >= 4 and len(p2) >= 4:
                    return p1, p2

    return None


def _resolve_box_collisions(renders: list[list], min_gap: int = 6) -> list[list]:
    n = len(renders)
    for _ in range(3):
        for i in range(n):
            for j in range(i + 1, n):
                ax1, ay1, ax2, ay2 = renders[i][0], renders[i][1], renders[i][2], renders[i][3]
                bx1, by1, bx2, by2 = renders[j][0], renders[j][1], renders[j][2], renders[j][3]

                ov_x = min(ax2, bx2) - max(ax1, bx1)
                ov_y = min(ay2, by2) - max(ay1, by1)
                if ov_x <= -min_gap or ov_y <= -min_gap:
                    continue

                acx, acy = (ax1 + ax2) // 2, (ay1 + ay2) // 2
                bcx, bcy = (bx1 + bx2) // 2, (by1 + by2) // 2

                if abs(acy - bcy) >= abs(acx - bcx) * 0.8:
                    mid_y = (min(ay2, by2) + max(ay1, by1)) // 2
                    if acy <= bcy:
                        renders[i][3] = max(ay1 + 14, mid_y - (min_gap // 2))
                        renders[j][1] = min(by2 - 14, mid_y + (min_gap // 2))
                    else:
                        renders[j][3] = max(by1 + 14, mid_y - (min_gap // 2))
                        renders[i][1] = min(ay2 - 14, mid_y + (min_gap // 2))
                else:
                    mid_x = (min(ax2, bx2) + max(ax1, bx1)) // 2
                    if acx <= bcx:
                        renders[i][2] = max(ax1 + 18, mid_x - (min_gap // 2))
                        renders[j][0] = min(bx2 - 18, mid_x + (min_gap // 2))
                    else:
                        renders[j][2] = max(bx1 + 18, mid_x - (min_gap // 2))
                        renders[i][0] = min(ax2 - 18, mid_x + (min_gap // 2))

                for idx_k in (i, j):
                    hx1, hy1, hx2, hy2 = renders[idx_k][7]
                    renders[idx_k][0] = max(hx1, min(hx2 - 18, renders[idx_k][0]))
                    renders[idx_k][1] = max(hy1, min(hy2 - 14, renders[idx_k][1]))
                    renders[idx_k][2] = min(hx2, max(renders[idx_k][0] + 18, renders[idx_k][2]))
                    renders[idx_k][3] = min(hy2, max(renders[idx_k][1] + 14, renders[idx_k][3]))
    return renders


def _fit_text_binary_search(
    draw: ImageDraw.ImageDraw,
    trans_text: str,
    usable_w: int,
    usable_h: int,
    start_font_size: int,
    is_thai_text: bool,
) -> tuple[ImageFont.ImageFont, list[str], int, int]:
    sample_probe = "กข้ำุ" if is_thai_text else "Agjpqy!"

    def _measure(fsize: int) -> tuple[bool, ImageFont.ImageFont, list[str], int, int]:
        font = _load_manga_font(fsize, is_thai=is_thai_text)
        wrapped = _wrap_text_to_pixel_width(
            draw, trans_text, font, usable_w, allow_midword_split=(fsize <= 9)
        )
        sample_bbox = draw.textbbox((0, 0), sample_probe, font=font)
        lh = max(fsize + 3, int((sample_bbox[3] - sample_bbox[1]) * 1.16))
        total_h = lh * len(wrapped)
        max_line_w = 0
        for ln in wrapped:
            w_ln = _measure_text_width(draw, ln, font)
            if w_ln > max_line_w:
                max_line_w = w_ln
        fits = (total_h <= usable_h and max_line_w <= usable_w)
        return fits, font, wrapped, lh, sample_bbox[1]

    lo, hi = 9, max(9, start_font_size)
    _, best_font, best_lines, best_lh, best_top = _measure(lo)

    while lo <= hi:
        mid = (lo + hi) // 2
        fits, font, wrapped, lh, ref_top = _measure(mid)
        if fits:
            best_font, best_lines, best_lh, best_top = font, wrapped, lh, ref_top
            lo = mid + 1
        else:
            hi = mid - 1

    return best_font, best_lines, best_lh, best_top


# ==============================================================================
# STAGE 3A: VECTORIZED OPENCV + NUMPY RENDER MASKING & FULL-RES TYPESETTER (v30)
# ==============================================================================
def _fast_dilate_mask_cv2(mask_u8: "np.ndarray", kernel_half: int = 3) -> "np.ndarray":
    wh, ww = mask_u8.shape
    if ww < 24 or wh < 24:
        return cv2.dilate(mask_u8, _CV2_K3, iterations=1)
    sw, sh = max(8, ww // 2), max(8, wh // 2)
    small = cv2.resize(mask_u8, (sw, sh), interpolation=cv2.INTER_LINEAR)
    kern = _CV2_K3 if kernel_half <= 3 else _CV2_K5
    dil = cv2.dilate(small, kern, iterations=1)
    up = cv2.resize(dil, (ww, wh), interpolation=cv2.INTER_LINEAR)
    return np.where(up >= 64, np.uint8(255), np.uint8(0))


def _build_true_chroma_art_shield_cv2(
    sub_bgr: "np.ndarray",
    chroma_thresh: int = 34,
    is_dark: bool = False,
) -> "np.ndarray":
    """
    Returns a uint8 `non_chroma` mask (`255` = safe to erase, `0` = protected colored art).
    - Light bubbles: uses pure RGB chroma (`>= 34`) so warm-black kanji is never shielded.
    - Dark bubbles: combines HSV saturation (`>= 26`) + RGB chroma (`>= 24`) to shield pale skin/eyes/hair.
    """
    wh, ww = sub_bgr.shape[:2]
    if is_dark:
        if ww >= 24 and wh >= 24:
            sw, sh = max(8, ww // 2), max(8, wh // 2)
            small_bgr = cv2.resize(sub_bgr, (sw, sh), interpolation=cv2.INTER_LINEAR)
            small_c = small_bgr.max(axis=2) - small_bgr.min(axis=2)
            small_s = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
            bin_c = np.where((small_c >= 24) | (small_s >= 26), np.uint8(255), np.uint8(0))
            if not np.any(bin_c):
                return np.full((wh, ww), 255, dtype=np.uint8)
            opened = cv2.erode(bin_c, _CV2_K3, iterations=1)
            shield_small = cv2.dilate(opened, _CV2_K5, iterations=1)
            up = cv2.resize(shield_small, (ww, wh), interpolation=cv2.INTER_LINEAR)
            return np.where(up >= 64, np.uint8(0), np.uint8(255))
        c_band = sub_bgr.max(axis=2) - sub_bgr.min(axis=2)
        s_band = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
        bin_c = np.where((c_band >= 24) | (s_band >= 26), np.uint8(255), np.uint8(0))
        if not np.any(bin_c):
            return np.full((wh, ww), 255, dtype=np.uint8)
        shield = cv2.dilate(bin_c, _CV2_K3, iterations=1)
        return np.where(shield > 0, np.uint8(0), np.uint8(255))

    chroma_band = sub_bgr.max(axis=2) - sub_bgr.min(axis=2)
    if ww >= 24 and wh >= 24:
        sw, sh = max(8, ww // 2), max(8, wh // 2)
        small_c = cv2.resize(chroma_band, (sw, sh), interpolation=cv2.INTER_LINEAR)
        bin_c = np.where(small_c >= chroma_thresh, np.uint8(255), np.uint8(0))
        if not np.any(bin_c):
            return np.full((wh, ww), 255, dtype=np.uint8)
        opened = cv2.erode(bin_c, _CV2_K3, iterations=1)
        shield_small = cv2.dilate(opened, _CV2_K5, iterations=1)
        up = cv2.resize(shield_small, (ww, wh), interpolation=cv2.INTER_LINEAR)
        return np.where(up >= 64, np.uint8(0), np.uint8(255))

    bin_c = np.where(chroma_band >= chroma_thresh, np.uint8(255), np.uint8(0))
    if not np.any(bin_c):
        return np.full((wh, ww), 255, dtype=np.uint8)
    shield = cv2.dilate(bin_c, _CV2_K3, iterations=1)
    return np.where(shield > 0, np.uint8(0), np.uint8(255))


def _inpaint_pastel_bubble_region_cv2(
    sub_bgr: "np.ndarray",
    sub_gray: "np.ndarray",
    safe_core: "np.ndarray",
) -> tuple["np.ndarray", tuple[int, int, int]]:
    """
    Erases dark Japanese ink + any white text glow/halo inside a pastel/colored light bubble
    and fills the erased region via fast half-res TELEA inpainting (~3-10ms/bubble) so the
    bubble's pastel blue/pink/green/yellow/mint gradient stays completely seamless!
    Returns `(erase_bool, median_bg_bgr)`.
    """
    bh, bw = sub_gray.shape
    core_bool = safe_core > 0
    sub_chroma = sub_bgr.max(axis=2) - sub_bgr.min(axis=2)

    non_dark = core_bool & (sub_gray >= 165)
    if np.count_nonzero(non_dark) < 16:
        non_dark = core_bool
    bg_lum = int(np.median(sub_gray[non_dark]))
    med_bgr = np.median(sub_bgr[non_dark], axis=0)
    bg_bgr = (int(med_bgr[0]), int(med_bgr[1]), int(med_bgr[2]))
    bg_chroma = int(max(bg_bgr) - min(bg_bgr))

    ink_thresh = min(195, max(145, bg_lum - 24))
    dark_ink = np.where(
        core_bool & (sub_gray < ink_thresh) & (sub_chroma < max(42, bg_chroma + 22)),
        np.uint8(255),
        np.uint8(0),
    )

    ink_halo = _fast_dilate_mask_cv2(dark_ink, kernel_half=5)
    extra_iters = 2 if (max(bw, bh) >= 260 or (bg_lum >= 225 and bg_chroma < 10)) else 1
    ink_halo = cv2.dilate(ink_halo, _CV2_K5, iterations=extra_iters)
    if bg_lum < 242 or bg_chroma >= 10:
        near_ink = cv2.dilate(ink_halo, _CV2_K5, iterations=extra_iters + 1)
        glow_lum_thresh = min(236, max(210, bg_lum + 14))
        glow_chroma_max = max(14, int(bg_chroma * 0.72))
        white_halo = (
            (near_ink > 0)
            & core_bool
            & (sub_gray >= glow_lum_thresh)
            & (sub_chroma <= glow_chroma_max)
        )
        if np.any(white_halo):
            wh_u8 = cv2.dilate(np.where(white_halo, np.uint8(255), np.uint8(0)), _CV2_K5, iterations=1)
            erase_bool = ((ink_halo > 0) | (wh_u8 > 0)) & core_bool
        else:
            erase_bool = (ink_halo > 0) & core_bool
    else:
        erase_bool = (ink_halo > 0) & core_bool

    if not np.any(erase_bool):
        return erase_bool, bg_bgr

    erase_u8 = np.where(erase_bool, np.uint8(255), np.uint8(0))
    inp_scale = min(0.5, 180.0 / float(max(bw, bh)))
    if bw >= 32 and bh >= 32 and inp_scale < 1.0:
        iw = max(12, int(round(bw * inp_scale)))
        ih = max(12, int(round(bh * inp_scale)))
        sm_bgr = cv2.resize(sub_bgr, (iw, ih), interpolation=cv2.INTER_AREA)
        sm_mask = cv2.resize(erase_u8, (iw, ih), interpolation=cv2.INTER_LINEAR)
        sm_mask = np.where(sm_mask >= 32, np.uint8(255), np.uint8(0))
        sm_gray_tmp = cv2.cvtColor(sm_bgr, cv2.COLOR_BGR2GRAY)
        sm_dark_border = (sm_mask == 0) & (sm_gray_tmp < ink_thresh)
        if np.any(sm_dark_border):
            sm_bgr = sm_bgr.copy()
            sm_bgr[sm_dark_border] = bg_bgr
        sm_inp = cv2.inpaint(sm_bgr, sm_mask, 3, cv2.INPAINT_TELEA)
        full_inp = cv2.resize(sm_inp, (bw, bh), interpolation=cv2.INTER_LINEAR)
        sub_bgr[erase_bool] = full_inp[erase_bool]
    else:
        tmp_bgr = sub_bgr.copy()
        tmp_dark_border = (erase_u8 == 0) & (sub_gray < ink_thresh)
        if np.any(tmp_dark_border):
            tmp_bgr[tmp_dark_border] = bg_bgr
        full_inp = cv2.inpaint(tmp_bgr, erase_u8, 3, cv2.INPAINT_TELEA)
        sub_bgr[erase_bool] = full_inp[erase_bool]

    return erase_bool, bg_bgr


def _largest_inscribed_rect_in_mask_cv2(mask_u8: "np.ndarray") -> tuple[int, int, int, int] | None:
    mh, mw = mask_u8.shape
    if mw < 4 or mh < 4:
        return None

    scale = min(1.0, 96.0 / float(max(mw, mh)))
    gw = max(6, int(round(mw * scale)))
    gh = max(6, int(round(mh * scale)))
    grid = (
        cv2.resize(mask_u8, (gw, gh), interpolation=cv2.INTER_NEAREST)
        if scale < 1.0
        else mask_u8
    )
    grid_bool = grid >= 128

    heights = np.zeros(gw + 1, dtype=np.int32)
    best_score = -1.0
    best_rect = None

    for y in range(gh):
        row = grid_bool[y]
        heights[:gw] = np.where(row, heights[:gw] + 1, 0)
        heights[gw] = 0
        h_list = heights.tolist()

        stack: list[int] = []
        for x in range(gw + 1):
            cur_h = h_list[x]
            while stack and h_list[stack[-1]] > cur_h:
                h_val = h_list[stack.pop()]
                left_x = (stack[-1] + 1) if stack else 0
                w_val = x - left_x
                if w_val >= 3 and h_val >= 3:
                    area = w_val * h_val
                    min_side = min(w_val, h_val)
                    score = area * (0.75 + 0.25 * (min_side / float(max(w_val, h_val))))
                    if score > best_score:
                        best_score = score
                        best_rect = (left_x, y - h_val + 1, x, y + 1)
            stack.append(x)

    if best_rect is None:
        return None

    rx1, ry1, rx2, ry2 = best_rect
    return (
        max(0, int(round(rx1 / scale))),
        max(0, int(round(ry1 / scale))),
        min(mw, int(round(rx2 / scale))),
        min(mh, int(round(ry2 / scale))),
    )


def _detect_two_lobe_render_rects_cv2(
    place_mask: "np.ndarray",
    offset_x: int,
    offset_y: int,
) -> list[tuple[int, int, int, int]] | None:
    mh, mw = place_mask.shape
    if mw < 100 and mh < 100:
        return None

    scale = min(1.0, 96.0 / float(max(mw, mh)))
    gw = max(12, int(round(mw * scale)))
    gh = max(12, int(round(mh * scale)))
    grid = cv2.resize(place_mask, (gw, gh), interpolation=cv2.INTER_NEAREST)
    grid_bool = grid >= 128

    area = int(np.count_nonzero(grid_bool))
    if area / float(max(1, gw * gh)) >= 0.74:
        return None

    best_split = None
    if mw >= 150 and (mw / float(max(1, mh))) >= 1.05:
        col_counts = np.count_nonzero(grid_bool, axis=0)
        s_lo, s_hi = max(4, int(gw * 0.25)), min(gw - 4, int(gw * 0.75))
        if s_hi > s_lo:
            min_x = s_lo + int(np.argmin(col_counts[s_lo:s_hi]))
            min_h = int(col_counts[min_x])
            l_max = int(col_counts[:min_x].max()) if min_x > 0 else 0
            r_max = int(col_counts[min_x + 1 :].max()) if (min_x + 1) < gw else 0
            peak_min = min(l_max, r_max)
            if peak_min >= 18 and min_h <= peak_min * 0.74:
                best_split = ("v", min_x, min_h / float(peak_min))

    if mh >= 150 and (mh / float(max(1, mw))) >= 1.05:
        row_counts = np.count_nonzero(grid_bool, axis=1)
        s_lo, s_hi = max(4, int(gh * 0.25)), min(gh - 4, int(gh * 0.75))
        if s_hi > s_lo:
            min_y = s_lo + int(np.argmin(row_counts[s_lo:s_hi]))
            min_w = int(row_counts[min_y])
            t_max = int(row_counts[:min_y].max()) if min_y > 0 else 0
            b_max = int(row_counts[min_y + 1 :].max()) if (min_y + 1) < gh else 0
            peak_min = min(t_max, b_max)
            if peak_min >= 18 and min_w <= peak_min * 0.74:
                ratio = min_w / float(peak_min)
                if best_split is None or ratio < best_split[2]:
                    best_split = ("h", min_y, ratio)

    if best_split is None:
        if mw >= 140 and mh >= 140 and (area / float(max(1, gw * gh))) < 0.68:
            r_a = _largest_inscribed_rect_in_mask_cv2(place_mask)
            if r_a is not None:
                a_w, a_h = r_a[2] - r_a[0], r_a[3] - r_a[1]
                a_area = a_w * a_h
                if a_w >= 52 and a_h >= 52:
                    rem = place_mask.copy()
                    pad_c = 6
                    rem[
                        max(0, r_a[1] - pad_c) : min(mh, r_a[3] + pad_c),
                        max(0, r_a[0] - pad_c) : min(mw, r_a[2] + pad_c),
                    ] = 0
                    r_b = _largest_inscribed_rect_in_mask_cv2(rem)
                    if r_b is not None:
                        b_w, b_h = r_b[2] - r_b[0], r_b[3] - r_b[1]
                        b_area = b_w * b_h
                        if b_w >= 52 and b_h >= 52 and b_area >= a_area * 0.28:
                            acx, acy = (r_a[0] + r_a[2]) / 2.0, (r_a[1] + r_a[3]) / 2.0
                            bcx, bcy = (r_b[0] + r_b[2]) / 2.0, (r_b[1] + r_b[3]) / 2.0
                            if abs(acx - bcx) >= min(a_w, b_w) * 0.55 and abs(acy - bcy) >= min(a_h, b_h) * 0.45:
                                ra_abs = (offset_x + r_a[0] + 2, offset_y + r_a[1] + 2, offset_x + r_a[2] - 2, offset_y + r_a[3] - 2)
                                rb_abs = (offset_x + r_b[0] + 2, offset_y + r_b[1] + 2, offset_x + r_b[2] - 2, offset_y + r_b[3] - 2)
                                pair = [ra_abs, rb_abs]
                                pair.sort(key=lambda rr: (-((rr[0] + rr[2]) / 2.0), rr[1]))
                                return pair
        return None

    axis, cut_g, _ = best_split
    cut_full = int(round(cut_g / scale))

    if axis == "v":
        r_rect = _largest_inscribed_rect_in_mask_cv2(place_mask[:, cut_full:])
        l_rect = _largest_inscribed_rect_in_mask_cv2(place_mask[:, :cut_full])
        if not (r_rect and l_rect):
            return None
        r1 = (offset_x + cut_full + r_rect[0] + 2, offset_y + r_rect[1] + 2, offset_x + cut_full + r_rect[2] - 2, offset_y + r_rect[3] - 2)
        r2 = (offset_x + l_rect[0] + 2, offset_y + l_rect[1] + 2, offset_x + l_rect[2] - 2, offset_y + l_rect[3] - 2)
    else:
        t_rect = _largest_inscribed_rect_in_mask_cv2(place_mask[:cut_full, :])
        b_rect = _largest_inscribed_rect_in_mask_cv2(place_mask[cut_full:, :])
        if not (t_rect and b_rect):
            return None
        r1 = (offset_x + t_rect[0] + 2, offset_y + t_rect[1] + 2, offset_x + t_rect[2] - 2, offset_y + t_rect[3] - 2)
        r2 = (offset_x + b_rect[0] + 2, offset_y + cut_full + b_rect[1] + 2, offset_x + b_rect[2] - 2, offset_y + cut_full + b_rect[3] - 2)

    if (r1[2] - r1[0]) < 48 or (r1[3] - r1[1]) < 36 or (r2[2] - r2[0]) < 48 or (r2[3] - r2[1]) < 36:
        return None
    return [r1, r2]



def _extend_airbrush_oval_tail_cv2(
    img_bgr: "np.ndarray",
    rx1: int,
    ry1: int,
    rx2: int,
    ry2: int,
    mask_full: "np.ndarray",
    other_cv_boxes: list[tuple[int, int, int, int]] | None = None,
) -> tuple[int, int, int, int, "np.ndarray"]:
    """
    Leak-proof vertical tail-glyph extension for borderless soft-shaded airbrush ovals
    (`is_airbrush_oval=True`):
    - Scans up to 14% of image height below `ry2` (and above `ry1`) strictly within the oval's
      inner x-span (inset 8% on each side so white page margins never leak), stopping at dark
      panel borders, non-halo art, or neighboring CV bubbles (`other_cv_boxes`).
    - Requires soft-gray/darker halo surroundings on the left/right (`p25 < 225`) AND >= 2
      contiguous compact dark kanji glyphs starting within `<= max(18, 2.5% H)` of the oval
      edge so distant artwork (e.g. floating objects above an oval) is NEVER touched!
    """
    h, w = img_bgr.shape[:2]
    bw, bh = rx2 - rx1, ry2 - ry1
    if bw < 20 or bh < 32:
        return rx1, ry1, rx2, ry2, mask_full
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    max_ext = min(int(h * 0.14), max(28, int(bh * 0.45)))
    max_gap_start = max(18, int(h * 0.025))
    ix1 = rx1 + max(2, int(bw * 0.08))
    ix2 = rx2 - max(2, int(bw * 0.08))
    if (ix2 - ix1) < 12:
        return rx1, ry1, rx2, ry2, mask_full

    def _scan_dir(direction: int) -> tuple[int, np.ndarray | None]:
        step_lim = min(max_ext, (h - ry2) if direction > 0 else ry1)
        if step_lim < 10:
            return 0, None
        if other_cv_boxes:
            for ox1, oy1, ox2, oy2 in other_cv_boxes:
                if min(rx2, ox2) - max(rx1, ox1) <= 0:
                    continue
                if direction > 0 and oy1 >= ry2:
                    step_lim = min(step_lim, max(0, oy1 - ry2 - 2))
                elif direction < 0 and oy2 <= ry1:
                    step_lim = min(step_lim, max(0, ry1 - oy2 - 2))
        if step_lim < 10:
            return 0, None
        halo_reach = 0
        for dy in range(1, step_lim + 1):
            yy = (ry2 + dy - 1) if direction > 0 else (ry1 - dy)
            row = gray[yy, ix1:ix2]
            light_frac = float(np.count_nonzero(row >= 165)) / float(max(1, row.size))
            dk_frac = float(np.count_nonzero(row < 75)) / float(max(1, row.size))
            if dk_frac >= 0.65 or light_frac < 0.32:
                break
            halo_reach = dy
        if halo_reach < 8:
            return 0, None
        sy1, sy2 = (ry2, ry2 + halo_reach) if direction > 0 else (ry1 - halo_reach, ry1)
        outer_l = gray[sy1:sy2, max(0, rx1 - 6) : ix1]
        outer_r = gray[sy1:sy2, ix2 : min(w, rx2 + 6)]
        if outer_l.size or outer_r.size:
            outer_vals = np.concatenate([outer_l.ravel(), outer_r.ravel()])
            if float(np.percentile(outer_vals, 25)) >= 225.0:
                return 0, None
        full_strip = gray[sy1:sy2, rx1:rx2]
        dk_ink = np.where(full_strip < 135, np.uint8(255), np.uint8(0))
        light_halo_s = full_strip >= 165
        ncc, lbls_s, st, _ = cv2.connectedComponentsWithStats(dk_ink, connectivity=8)
        max_g = max(48, int(max(w, h) * 0.052))
        gly_items: list[tuple[int, int, int]] = []
        for k in range(1, ncc):
            gx = int(st[k, cv2.CC_STAT_LEFT])
            gy = int(st[k, cv2.CC_STAT_TOP])
            gw = int(st[k, cv2.CC_STAT_WIDTH])
            gh = int(st[k, cv2.CC_STAT_HEIGHT])
            ga = int(st[k, cv2.CC_STAT_AREA])
            if gx <= 2 or (gx + gw) >= (bw - 2):
                continue
            if not (3 <= gw <= max_g and 3 <= gh <= max_g and ga >= 8):
                continue
            if (max(gw, gh) / float(max(1, min(gw, gh)))) > 3.6 and min(gw, gh) <= 3:
                continue
            # v43: Every tail glyph MUST be surrounded by >=55% light halo pixels in its 7x7 ring
            # (blocks dark hair strands & thick SFX bars while keeping 100% of soft-oval tail kanji!)
            px1_s, py1_s = max(0, gx - 4), max(0, gy - 4)
            px2_s, py2_s = min(bw, gx + gw + 4), min(halo_reach, gy + gh + 4)
            sc_s = (lbls_s[py1_s:py2_s, px1_s:px2_s] == k).astype(np.uint8)
            ring_s = cv2.dilate(sc_s, _CV2_K7, iterations=1) - sc_s
            rc_s = float(max(1, int(np.count_nonzero(ring_s))))
            if (int(np.count_nonzero((ring_s > 0) & light_halo_s[py1_s:py2_s, px1_s:px2_s])) / rc_s) < 0.55:
                continue
            d_near = gy if direction > 0 else (halo_reach - (gy + gh))
            d_far = (gy + gh) if direction > 0 else (halo_reach - gy)
            gly_items.append((d_near, d_far, k))
        if len(gly_items) < 2:
            return 0, None
        gly_items.sort()
        if gly_items[0][0] > max_gap_start:
            return 0, None
        cur_far = gly_items[0][1]
        kept_ks = [gly_items[0][2]]
        for d_n, d_f, k_id in gly_items[1:]:
            if d_n > cur_far + max_gap_start:
                break
            cur_far = max(cur_far, d_f)
            kept_ks.append(k_id)
        if len(kept_ks) < 2:
            return 0, None
        ext_px = min(halo_reach, cur_far + 6)
        g_mask_full = np.isin(lbls_s, kept_ks).astype(np.uint8) * 255
        g_crop = g_mask_full[:ext_px, :] if direction > 0 else g_mask_full[halo_reach - ext_px :, :]
        # v43: Glyph-targeted mask ONLY (never full-width white bars over hair/body/SFX!)
        g_dil = cv2.dilate(g_crop, _CV2_K9, iterations=1)
        return ext_px, g_dil

    ext_dn, mask_dn = _scan_dir(+1)
    ext_up, mask_up = _scan_dir(-1)
    if ext_dn == 0 and ext_up == 0:
        return rx1, ry1, rx2, ry2, mask_full

    new_y1 = ry1 - ext_up
    new_y2 = ry2 + ext_dn
    new_h = new_y2 - new_y1
    new_mask = np.zeros((new_h, bw), dtype=np.uint8)
    new_mask[ext_up : ext_up + bh, :] = mask_full
    if ext_dn and mask_dn is not None:
        new_mask[ext_up + bh : new_h, :] = mask_dn
    if ext_up and mask_up is not None:
        new_mask[0:ext_up, :] = mask_up
    return rx1, new_y1, rx2, new_y2, new_mask

def _refine_cv_bubble_mask_locally_cv2(
    img_bgr: "np.ndarray",
    cv_obj: dict,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    other_cv_boxes: list[tuple[int, int, int, int]] | None = None,
    meta_out: dict | None = None,
) -> tuple[int, int, int, int, "np.ndarray", float]:
    """
    Locally refines a light white CV bubble with strict anti-leak guards:
    - Preserves thin 1px dark borders via `INTER_AREA` downscale of `gray < 185`.
    - Skips white-only chroma refinement on dark or pastel bubbles (which already have exact Pass A3/B masks).
    - Caps area growth at `1.75x`, enforces solidity retention (`>= 0.78x`),
      and rejects any expansion that spills into a neighboring CV bubble.
    """
    height, width = img_bgr.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    orig_fill = float(cv_obj.get("rect_fill") or 0.70)
    orig_mask_np = cv_obj.get("mask_np")

    is_airbrush_oval = False

    def _fallback_orig():
        m_full = np.where(
            cv2.resize(orig_mask_np, (bw, bh), interpolation=cv2.INTER_LINEAR) >= 128,
            np.uint8(255),
            np.uint8(0),
        )
        if is_airbrush_oval:
            ex1, ey1, ex2, ey2, ex_m = _extend_airbrush_oval_tail_cv2(img_bgr, x1, y1, x2, y2, m_full, other_cv_boxes=other_cv_boxes)
            if isinstance(meta_out, dict):
                meta_out["is_airbrush_oval"] = True
                meta_out["core_y_slice"] = (y1 - ey1, y2 - ey1)
            return ex1, ey1, ex2, ey2, ex_m, orig_fill
        return x1, y1, x2, y2, m_full, orig_fill

    if bool(cv_obj.get("is_dark")) or bw < 16 or bh < 14 or orig_mask_np is None:
        return _fallback_orig()
    if bool(cv_obj.get("is_pastel")):
        _sub_p = img_bgr[y1:y2, x1:x2]
        _p_ch = float((_sub_p.max(axis=2) - _sub_p.min(axis=2)).mean()) if _sub_p.size else 255.0
        if _p_ch >= 12.0:
            return _fallback_orig()
        # B&W soft-shaded airbrush oval from Pass A3-BW: extend tail cleanly without leaking!
        is_airbrush_oval = True
        return _fallback_orig()

    pad_x = min(int(width * 0.12), max(24, int(bw * 0.35)))
    pad_y = min(int(height * 0.16), max(32, int(bh * 0.65)))
    wx1 = max(0, x1 - pad_x)
    wy1 = max(0, y1 - pad_y)
    wx2 = min(width, x2 + pad_x)
    wy2 = min(height, y2 + pad_y)
    ww, wh = wx2 - wx1, wy2 - wy1

    scale = min(1.0, 220.0 / float(max(ww, wh)))
    sw = max(16, int(round(ww * scale)))
    sh = max(16, int(round(wh * scale)))

    win_full_bgr = img_bgr[wy1:wy2, wx1:wx2]
    win_full_gray = cv2.cvtColor(win_full_bgr, cv2.COLOR_BGR2GRAY)

    # Detect borderless soft-shaded airbrush flashback ovals (bright white core surrounded
    # by soft gray halo 145..231 with NO hard black outline AND darker outer scene border)
    # so top/bottom kanji in the gradient tail erase cleanly via TELEA inpainting!
    win_bgr = cv2.resize(win_full_bgr, (sw, sh), interpolation=cv2.INTER_LINEAR)
    win_gray = cv2.cvtColor(win_bgr, cv2.COLOR_BGR2GRAY)
    win_chroma = win_bgr.max(axis=2) - win_bgr.min(axis=2)
    is_airbrush_oval = False
    if orig_mask_np is not None and bw >= 20 and bh >= 32:
        om_full = np.where(cv2.resize(orig_mask_np, (bw, bh), interpolation=cv2.INTER_NEAREST) >= 128, np.uint8(255), np.uint8(0))
        rm_win = np.zeros_like(win_full_gray)
        rm_win[y1 - wy1 : y2 - wy1, x1 - wx1 : x2 - wx1] = om_full
        r_ring = cv2.dilate(rm_win, _CV2_K9, iterations=1) - rm_win
        rg_vals = win_full_gray[r_ring > 0]
        if rg_vals.size >= 16:
            hard_bdr_r = float(np.count_nonzero(rg_vals < 95)) / float(rg_vals.size)
            soft_halo_r = float(np.count_nonzero((rg_vals >= 145) & (rg_vals <= 231))) / float(rg_vals.size)
            bdr_m = np.zeros_like(win_gray, dtype=bool)
            bdr_m[:3, :] = True
            bdr_m[-3:, :] = True
            bdr_m[:, :3] = True
            bdr_m[:, -3:] = True
            win_bdr_p15 = float(np.percentile(win_gray[bdr_m], 15))
            is_airbrush_oval = (hard_bdr_r <= 0.14 and soft_halo_r >= 0.20 and win_bdr_p15 < 170.0)
    dark_floor = 155 if is_airbrush_oval else 185
    gray_floor = 205 if is_airbrush_oval else 220
    win_dark_full = np.where(win_full_gray < dark_floor, np.uint8(255), np.uint8(0))
    win_dark_box = cv2.resize(win_dark_full, (sw, sh), interpolation=cv2.INTER_AREA)
    local_bin = np.where(
        (win_gray >= gray_floor) & (win_chroma < 16) & (win_dark_box < 24),
        np.uint8(255),
        np.uint8(0),
    )
    if is_airbrush_oval:
        local_bin = cv2.morphologyEx(local_bin, cv2.MORPH_CLOSE, np.ones((7, 3), np.uint8))

    ox_s = int(round((x1 - wx1) * scale))
    oy_s = int(round((y1 - wy1) * scale))
    ow_s = max(4, int(round(bw * scale)))
    oh_s = max(4, int(round(bh * scale)))
    orig_small = cv2.resize(orig_mask_np, (ow_s, oh_s), interpolation=cv2.INTER_NEAREST)
    orig_area_s = max(1, int(np.count_nonzero(orig_small)))

    _, loc_labels = cv2.connectedComponents(local_bin, connectivity=4)
    hit_labels: set[int] = set()
    for fy in (0.50, 0.30, 0.70):
        sy_o = min(oh_s - 1, max(0, int(oh_s * fy)))
        for fx in (0.50, 0.30, 0.70):
            sx_o = min(ow_s - 1, max(0, int(ow_s * fx)))
            if orig_small[sy_o, sx_o] >= 128:
                sx_l = min(sw - 2, max(1, ox_s + sx_o))
                sy_l = min(sh - 2, max(1, oy_s + sy_o))
                lbl_val = int(loc_labels[sy_l, sx_l])
                if lbl_val > 0:
                    hit_labels.add(lbl_val)

    if not hit_labels:
        return _fallback_orig()

    comp = np.isin(loc_labels, list(hit_labels)).astype(np.uint8) * 255
    ys, xs = np.nonzero(comp)
    if ys.size == 0:
        return _fallback_orig()

    cx1, cx2 = int(xs.min()), int(xs.max()) + 1
    cy1, cy2 = int(ys.min()), int(ys.max()) + 1
    cw_s, ch_s = cx2 - cx1, cy2 - cy1

    t_l, t_t, t_r, t_b = cx1 <= 1, cy1 <= 1, cx2 >= sw - 1, cy2 >= sh - 1
    if (int(t_l) + int(t_t) + int(t_r) + int(t_b)) >= 3 or (t_l and t_r) or (t_t and t_b):
        return _fallback_orig()

    raw_filled_s = _fill_mask_holes_cv2(comp[cy1:cy2, cx1:cx2])
    orig_sol_ref = float(cv_obj.get("solidity") or 0.90)
    if orig_sol_ref >= 0.84 and orig_fill >= 0.64:
        adapt_k = min(29, max(13, int(min(cw_s, ch_s) * 0.28))) | 1
        cand_filled_s = _close_rim_bays_cv2(raw_filled_s, kernel_size=adapt_k)
        raw_a_cnt = max(1, int(np.count_nonzero(raw_filled_s)))
        filled_s = (
            cand_filled_s
            if int(np.count_nonzero(cand_filled_s)) <= int(raw_a_cnt * 1.28)
            else _close_rim_bays_cv2(raw_filled_s, gentle=True)
        )
    else:
        filled_s = _close_rim_bays_cv2(raw_filled_s, gentle=True)
    new_area_s = max(1, int(np.count_nonzero(filled_s)))
    new_rect_fill = new_area_s / float(max(1, cw_s * ch_s))
    max_grow = 2.85 if is_airbrush_oval else 1.75
    min_rf_keep = 0.68 if is_airbrush_oval else 0.78
    if (
        new_area_s > orig_area_s * max_grow
        or new_area_s < orig_area_s * 0.85
        or new_rect_fill < orig_fill * min_rf_keep
    ):
        return _fallback_orig()

    rx1 = max(0, wx1 + int(round(cx1 / scale)))
    ry1 = max(0, wy1 + int(round(cy1 / scale)))
    rx2 = min(width, wx1 + int(round(cx2 / scale)))
    ry2 = min(height, wy1 + int(round(cy2 / scale)))
    rw, rh = max(4, rx2 - rx1), max(4, ry2 - ry1)

    if other_cv_boxes:
        new_area_full = max(1, rw * rh)
        old_area_full = max(1, bw * bh)
        for ox1, oy1, ox2, oy2 in other_cv_boxes:
            other_area = max(1, (ox2 - ox1) * (oy2 - oy1))
            ov_x = max(0, min(rx2, ox2) - max(rx1, ox1))
            ov_y = max(0, min(ry2, oy2) - max(ry1, oy1))
            ov_new = (ov_x * ov_y) / float(min(new_area_full, other_area))
            if ov_new >= 0.15:
                o_ov_x = max(0, min(x2, ox2) - max(x1, ox1))
                o_ov_y = max(0, min(y2, oy2) - max(y1, oy1))
                ov_old = (o_ov_x * o_ov_y) / float(min(old_area_full, other_area))
                if ov_new > ov_old + 0.05:
                    return _fallback_orig()

    m_full = np.where(
        cv2.resize(filled_s, (rw, rh), interpolation=cv2.INTER_LINEAR) >= 128,
        np.uint8(255),
        np.uint8(0),
    )
    _core_ry1, _core_ry2 = ry1, ry2
    if is_airbrush_oval:
        rx1, ry1, rx2, ry2, m_full = _extend_airbrush_oval_tail_cv2(img_bgr, rx1, ry1, rx2, ry2, m_full, other_cv_boxes=other_cv_boxes)
    if isinstance(meta_out, dict):
        meta_out["is_airbrush_oval"] = bool(is_airbrush_oval)
        if is_airbrush_oval and (ry1 < _core_ry1 or ry2 > _core_ry2):
            meta_out["core_y_slice"] = (_core_ry1 - ry1, _core_ry2 - ry1)
    return rx1, ry1, rx2, ry2, m_full, new_rect_fill


def _sample_dark_bg_bgr_and_lum_cv2(
    img_bgr: "np.ndarray", base_gray: "np.ndarray", x1: int, y1: int, x2: int, y2: int
) -> tuple[tuple[int, int, int], int, float]:
    sub_bgr = img_bgr[y1:y2, x1:x2]
    sub_g = base_gray[y1:y2, x1:x2]
    br_mask = np.where(sub_g >= 150, np.uint8(255), np.uint8(0))
    br_fringe = cv2.dilate(br_mask, _CV2_K5, iterations=1) > 0
    bg_bool = (sub_g < 145) & (~br_fringe)
    if int(np.count_nonzero(bg_bool)) < 16:
        bg_bool = sub_g < 145
    if not np.any(bg_bool):
        bg_bool = np.ones(sub_g.shape, dtype=bool)
    med_bgr = np.median(sub_bgr[bg_bool], axis=0)
    bg_bgr = (int(med_bgr[0]), int(med_bgr[1]), int(med_bgr[2]))
    g_vals = sub_g[bg_bool]
    bg_lum = int(np.median(g_vals))
    bg_std = float(np.std(g_vals))
    return bg_bgr, bg_lum, bg_std


def _sample_light_bg_bgr_cv2(
    img_bgr: "np.ndarray", base_gray: "np.ndarray", x1: int, y1: int, x2: int, y2: int
) -> tuple[int, int, int]:
    sub_bgr = img_bgr[y1:y2, x1:x2]
    sub_g = base_gray[y1:y2, x1:x2]
    light_bool = sub_g >= 175
    if not np.any(light_bool):
        return (255, 255, 255)
    med_bgr = np.median(sub_bgr[light_bool], axis=0)
    bg_bgr = (int(med_bgr[0]), int(med_bgr[1]), int(med_bgr[2]))
    if float(np.median(sub_g[light_bool])) >= 244.0 and (max(bg_bgr) - min(bg_bgr)) <= 8:
        return (255, 255, 255)
    return bg_bgr


def _widen_between_dark_walls(
    base_gray: "np.ndarray", tx1: int, ty1: int, tx2: int, ty2: int, extra_x: int, min_w: int
) -> tuple[int, int]:
    """
    Widens `[tx1, tx2]` by up to `extra_x` per side, stopping at solid dark panel walls found
    in rows `[ty1, ty2]`. Keeps the original span if the result is not wider than `min_w`.
    """
    left = max(4, tx1 - extra_x)
    l_lim, r_lim = left, min(base_gray.shape[1] - 4, tx2 + extra_x)
    row_strip = base_gray[ty1:ty2, left:r_lim]
    if row_strip.size > 0:
        col_dk = (row_strip < 75).mean(axis=0)
        for xx in range(tx1 - left - 1, -1, -1):
            if col_dk[xx] >= 0.68:
                l_lim = left + xx + 3
                break
        for xx in range(max(0, tx2 - left), col_dk.size):
            if col_dk[xx] >= 0.68:
                r_lim = left + xx - 3
                break
    return (l_lim, r_lim) if r_lim > l_lim + min_w else (tx1, tx2)


def _clean_exact_cv_bubble_and_build_render_slots_cv2(
    img_bgr: "np.ndarray",
    base_gray: "np.ndarray",
    cv_obj: dict,
    trans_text: str,
    other_cv_boxes: list[tuple[int, int, int, int]] | None = None,
    white_exclusion_mask: "np.ndarray | None" = None,
) -> list[list]:
    height, width = img_bgr.shape[:2]
    ymin, xmin, ymax, xmax = cv_obj["bbox_norm"]
    x1 = max(0, int((xmin / 1000.0) * width))
    y1 = max(0, int((ymin / 1000.0) * height))
    x2 = min(width, int((xmax / 1000.0) * width))
    y2 = min(height, int((ymax / 1000.0) * height))
    is_halo_whisper = bool(cv_obj.get("is_halo_whisper"))
    if is_halo_whisper:
        if (x2 - x1) < 8 or (y2 - y1) < 8:
            return []
    elif (x2 - x1) < 16 or (y2 - y1) < 12:
        return []

    is_dark = bool(cv_obj.get("is_dark"))
    is_pastel = bool(cv_obj.get("is_pastel"))

    # Pass C-Banner: Colored horizontal section banner / expression caption bar (white text on solid color)
    if bool(cv_obj.get("is_ui_banner")):
        bw_b, bh_b = x2 - x1, y2 - y1
        sub_bgr = img_bgr[y1:y2, x1:x2]
        sub_g = base_gray[y1:y2, x1:x2]
        sub_ch = sub_bgr.max(axis=2) - sub_bgr.min(axis=2)

        m_src = cv_obj.get("mask_np")
        if m_src is not None:
            mask_full = np.where(
                cv2.resize(m_src, (bw_b, bh_b), interpolation=cv2.INTER_NEAREST) >= 128,
                np.uint8(255),
                np.uint8(0),
            )
        else:
            mask_full = np.full((bh_b, bw_b), 255, dtype=np.uint8)

        inner_core = cv2.erode(mask_full, _CV2_K3, iterations=1)
        if not np.any(inner_core):
            inner_core = mask_full

        # Sample pure banner fill color (excluding white text + 1px AA fringe)
        w_text_raw = np.where((inner_core > 0) & (sub_g >= 180) & (sub_ch <= 60), np.uint8(255), np.uint8(0))
        w_fringe = cv2.dilate(w_text_raw, _CV2_K3, iterations=1) > 0
        pure_bg = (inner_core > 0) & (~w_fringe) & (sub_ch >= 20)
        if int(np.count_nonzero(pure_bg)) < 12:
            pure_bg = (inner_core > 0) & (~w_fringe)
        if not np.any(pure_bg):
            pure_bg = inner_core > 0
        med_bgr = np.median(sub_bgr[pure_bg], axis=0)
        bg_bgr = (int(med_bgr[0]), int(med_bgr[1]), int(med_bgr[2]))

        # Fill eroded interior cleanly with banner color (preserves chevron/pill outer edges 100%!)
        sub_bgr[inner_core > 0] = bg_bgr
        fg_rgb = (255, 255, 255)
        stroke_rgb = (bg_bgr[2], bg_bgr[1], bg_bgr[0])

        inscribed = _largest_inscribed_rect_in_mask_cv2(inner_core)
        if inscribed and (inscribed[2] - inscribed[0]) >= max(24, int(bw_b * 0.55)):
            ix1, iy1, ix2, iy2 = inscribed
            hb = (x1 + ix1 + 2, y1 + iy1 + 1, x1 + ix2 - 2, y1 + iy2 - 1)
        else:
            pad_x = max(4, min(10, int(bw_b * 0.08)))
            hb = (x1 + pad_x, y1 + 1, x2 - pad_x, y2 - 1)
        return [[hb[0], hb[1], hb[2], hb[3], fg_rgb, stroke_rgb, trans_text, hb]]

    # Pass C-PastelLabel: Compact uniform pastel table row header (dark text on soft lavender/pastel pill)
    if bool(cv_obj.get("is_pastel_label")):
        bw_p, bh_p = x2 - x1, y2 - y1
        sub_bgr = img_bgr[y1:y2, x1:x2]
        sub_g = base_gray[y1:y2, x1:x2]

        m_src = cv_obj.get("mask_np")
        if m_src is not None:
            mask_full = np.where(
                cv2.resize(m_src, (bw_p, bh_p), interpolation=cv2.INTER_NEAREST) >= 128,
                np.uint8(255),
                np.uint8(0),
            )
        else:
            mask_full = np.full((bh_p, bw_p), 255, dtype=np.uint8)

        inner_core = cv2.erode(mask_full, _CV2_K3, iterations=1)
        if not np.any(inner_core):
            inner_core = mask_full

        d_raw = np.where((inner_core > 0) & (sub_g <= 170), np.uint8(255), np.uint8(0))
        d_fringe = cv2.dilate(d_raw, _CV2_K3, iterations=1) > 0
        pure_bg = (inner_core > 0) & (~d_fringe)
        if int(np.count_nonzero(pure_bg)) < 12:
            pure_bg = inner_core > 0
        med_bgr = np.median(sub_bgr[pure_bg], axis=0)
        bg_bgr = (int(med_bgr[0]), int(med_bgr[1]), int(med_bgr[2]))

        sub_bgr[inner_core > 0] = bg_bgr
        fg_rgb = (20, 20, 20)
        stroke_rgb = (bg_bgr[2], bg_bgr[1], bg_bgr[0])
        hb = (x1 + 3, y1 + 1, x2 - 3, y2 - 1)
        return [[hb[0], hb[1], hb[2], hb[3], fg_rgb, stroke_rgb, trans_text, hb]]

    # Pass A5 (Radial Flash / Open Text) & Pass C (White-Paper / White-Halo Outlined Text Cluster)
    if bool(cv_obj.get("is_outlined_text")):
        is_flash_open = bool(cv_obj.get("is_flash_or_open_text"))
        bw_c = x2 - x1
        bh_c = y2 - y1
        sub_bgr_raw = img_bgr[y1:y2, x1:x2]
        sub_g_raw = base_gray[y1:y2, x1:x2]
        sub_ch_raw = sub_bgr_raw.max(axis=2) - sub_bgr_raw.min(axis=2)
        p75_g = float(np.percentile(sub_g_raw, 75))
        white_bg_ratio = float(np.count_nonzero((sub_g_raw >= 235) & (sub_ch_raw <= 18))) / float(max(1, sub_g_raw.size))

        # Clean white paper / radial-flash white center: erase ONLY compact interior text glyphs
        # to pure white while shielding colored artwork, large dark art blobs, AND (for Pass A5
        # radial flash bubbles) any border-touching radiating flash spokes!
        safe_tx1, safe_ty1, safe_tx2, safe_ty2 = x1, y1, x2, y2
        if p75_g >= (235.0 if is_flash_open else 245.0) and white_bg_ratio >= (0.42 if is_flash_open else 0.52):
            pad_w = 2 if is_flash_open else 4
            ex1, ey1 = max(0, x1 - pad_w), max(0, y1 - pad_w)
            ex2, ey2 = min(width, x2 + pad_w), min(height, y2 + pad_w)
            sub_bgr = img_bgr[ey1:ey2, ex1:ex2]
            sub_g = base_gray[ey1:ey2, ex1:ex2]
            sub_ch = sub_bgr.max(axis=2) - sub_bgr.min(axis=2)
            sub_h, sub_w = sub_g.shape[:2]
            non_chroma = _build_true_chroma_art_shield_cv2(sub_bgr, chroma_thresh=30, is_dark=False)

            max_gly_dim = max(108, int(max(width, height) * 0.12)) if is_flash_open else max(44, int(max(width, height) * 0.045))
            max_gly_area = max(4200, int(max_gly_dim * max_gly_dim * 0.55)) if is_flash_open else max(650, int(max_gly_dim * max_gly_dim * 0.35))
            dark_all = np.where((sub_g < 240) & (sub_ch < 35), np.uint8(255), np.uint8(0))
            glyph_only = np.zeros_like(dark_all)
            dark_art = np.zeros_like(dark_all)
            if is_flash_open:
                # v41: Detach thin 1-2px radial flash spokes via MORPH_OPEN(3x3) on < 145 before
                # testing `touches_outer_rim` so thick shout kanji erase cleanly while spokes stay intact!
                dark_thick = cv2.morphologyEx(np.where((sub_g < 145) & (sub_ch < 35), np.uint8(255), np.uint8(0)), cv2.MORPH_OPEN, _CV2_K3)
                dn_t, d_lbl_t, d_st_t, _ = cv2.connectedComponentsWithStats(dark_thick, connectivity=8)
                for dk in range(1, dn_t):
                    dgx = int(d_st_t[dk, cv2.CC_STAT_LEFT])
                    dgy = int(d_st_t[dk, cv2.CC_STAT_TOP])
                    dgw = int(d_st_t[dk, cv2.CC_STAT_WIDTH])
                    dgh = int(d_st_t[dk, cv2.CC_STAT_HEIGHT])
                    dga = int(d_st_t[dk, cv2.CC_STAT_AREA])
                    touches_t = (dgx <= 1 or dgy <= 1 or (dgx + dgw) >= (sub_w - 1) or (dgy + dgh) >= (sub_h - 1))
                    target = dark_art if (dgw > max_gly_dim or dgh > max_gly_dim or dga > max_gly_area or touches_t) else glyph_only
                    target[dgy : dgy + dgh, dgx : dgx + dgw][d_lbl_t[dgy : dgy + dgh, dgx : dgx + dgw] == dk] = 255
            dn_cc, d_lbls, d_st, _ = cv2.connectedComponentsWithStats(dark_all, connectivity=8)
            for dk in range(1, dn_cc):
                dgx = int(d_st[dk, cv2.CC_STAT_LEFT])
                dgy = int(d_st[dk, cv2.CC_STAT_TOP])
                dgw = int(d_st[dk, cv2.CC_STAT_WIDTH])
                dgh = int(d_st[dk, cv2.CC_STAT_HEIGHT])
                dga = int(d_st[dk, cv2.CC_STAT_AREA])
                touches_outer_rim = (
                    dgx <= 1 or dgy <= 1 or (dgx + dgw) >= (sub_w - 1) or (dgy + dgh) >= (sub_h - 1)
                )
                box = (slice(dgy, dgy + dgh), slice(dgx, dgx + dgw))
                comp = d_lbls[box] == dk
                if (
                    dgw > max_gly_dim
                    or dgh > max_gly_dim
                    or dga > max_gly_area
                    or (is_flash_open and touches_outer_rim)
                ):
                    if is_flash_open:
                        dark_art[box][comp & (glyph_only[box] == 0)] = 255
                    else:
                        dark_art[box][comp] = 255
                else:
                    glyph_only[box][comp] = 255

            art_shield = np.where((non_chroma == 0) | (dark_art > 0), np.uint8(255), np.uint8(0))
            if np.any(art_shield):
                art_shield = cv2.dilate(art_shield, _CV2_K3 if is_flash_open else _CV2_K7, iterations=1)
            erase_u8 = cv2.dilate(glyph_only, _CV2_K5, iterations=1)
            if is_flash_open:
                core_gly_dil = cv2.dilate(glyph_only, _CV2_K3, iterations=1)
                sub_bgr[(erase_u8 > 0) & ((art_shield == 0) | ((core_gly_dil > 0) & (non_chroma > 0)))] = (255, 255, 255)
            else:
                sub_bgr[(erase_u8 > 0) & (art_shield == 0)] = (255, 255, 255)

            # Trim text placement box away from intruding legs/ribbons/portrait frames (or flash spokes)
            art_in_box = art_shield[y1 - ey1 : y2 - ey1, x1 - ex1 : x2 - ex1]
            if np.any(art_in_box):
                safe_place = np.where(art_in_box == 0, np.uint8(255), np.uint8(0))
                inscribed = _largest_inscribed_rect_in_mask_cv2(safe_place)
                if inscribed and (inscribed[2] - inscribed[0]) >= max(24, int(bw_c * 0.45)) and (inscribed[3] - inscribed[1]) >= max(14, int(bh_c * 0.35)):
                    safe_tx1 = x1 + inscribed[0]
                    safe_ty1 = y1 + inscribed[1]
                    safe_tx2 = x1 + inscribed[2]
                    safe_ty2 = y1 + inscribed[3]
            fg_rgb = (15, 15, 15)
            stroke_rgb = (255, 255, 255)
        else:
            p50_e = float(np.median(sub_g_raw))
            p25_e = float(np.percentile(sub_g_raw, 25))
            is_very_dark_bg = p25_e < 55.0
            is_dark_aura_cloud = bool(is_halo_whisper and p25_e <= 45.0 and p50_e < 145.0)
            pad_e = 14 if is_dark_aura_cloud else 8
            ex1, ey1 = max(0, x1 - pad_e), max(0, y1 - pad_e)
            ex2, ey2 = min(width, x2 + pad_e), min(height, y2 + pad_e)
            ebw, ebh = ex2 - ex1, ey2 - ey1
            sub_bgr = img_bgr[ey1:ey2, ex1:ex2]
            sub_g = base_gray[ey1:ey2, ex1:ex2]
            sub_ch = sub_bgr.max(axis=2) - sub_bgr.min(axis=2)
            in_sub = np.zeros((ebh, ebw), dtype=bool)
            in_sub[y1 - ey1 : y2 - ey1, x1 - ex1 : x2 - ex1] = True

            is_hi_e = max(width, height) > 1400
            k_e = _CV2_K7 if is_hi_e else _CV2_K5

            did_direct_dark_fill = False
            if is_dark_aura_cloud:
                # v40: Pitch-black cloud/aura bubble — compute `cloud_core` across the full padded
                # window so edge-touching text stays sealed while white paper in bbox corners is NEVER painted black!
                dk_cloud_seed = np.where((sub_g <= 115) & (sub_ch <= 38), np.uint8(255), np.uint8(0))
                dk_cloud_cl = cv2.morphologyEx(dk_cloud_seed, cv2.MORPH_CLOSE, _CV2_K7)
                cloud_core = (_fill_mask_holes_cv2(dk_cloud_cl) > 0) & in_sub
                wp_dk = cloud_core & (sub_g >= 145) & (sub_ch <= 38)
                e_dil = cv2.dilate(np.where(wp_dk, np.uint8(255), np.uint8(0)), _CV2_K5, iterations=1)
                erase_bool = (_fill_mask_holes_cv2(e_dil) > 0) & cloud_core
                # Absorb stray compact white punctuation/dashes floating inside the dark cloud just outside `in_sub`
                rim_white = (~in_sub) & (sub_g >= 155) & (sub_ch <= 36)
                if np.any(rim_white):
                    nrw, rw_lbl, rw_st, _ = cv2.connectedComponentsWithStats(np.where(rim_white, np.uint8(255), np.uint8(0)), connectivity=8)
                    rim_add = np.zeros((ebh, ebw), dtype=np.uint8)
                    for rk_w in range(1, nrw):
                        rx_w = int(rw_st[rk_w, cv2.CC_STAT_LEFT])
                        ry_w = int(rw_st[rk_w, cv2.CC_STAT_TOP])
                        rw_w = int(rw_st[rk_w, cv2.CC_STAT_WIDTH])
                        rh_w = int(rw_st[rk_w, cv2.CC_STAT_HEIGHT])
                        ra_w = int(rw_st[rk_w, cv2.CC_STAT_AREA])
                        if rx_w <= 1 or ry_w <= 1 or (rx_w + rw_w) >= (ebw - 1) or (ry_w + rh_w) >= (ebh - 1):
                            continue
                        if rw_w > 36 or rh_w > 110 or ra_w > 1400:
                            continue
                        cm_w = (rw_lbl == rk_w).astype(np.uint8)
                        ring_w = cv2.dilate(cm_w, _CV2_K7, iterations=1) - cm_w
                        rc_w = float(max(1, int(np.count_nonzero(ring_w))))
                        if (int(np.count_nonzero((ring_w > 0) & (sub_g <= 65))) / rc_w) >= 0.55:
                            rim_add[cm_w > 0] = 255
                    if np.any(rim_add):
                        erase_bool = erase_bool | (cv2.dilate(rim_add, _CV2_K5, iterations=1) > 0)
                if np.any(erase_bool):
                    dark_bg_m = in_sub & (~erase_bool) & (sub_g <= 90)
                    if int(np.count_nonzero(dark_bg_m)) >= 16:
                        med_dk = np.median(sub_bgr[dark_bg_m], axis=0)
                        fill_dk = (int(med_dk[0]), int(med_dk[1]), int(med_dk[2]))
                    else:
                        fill_dk = (12, 12, 12)
                    sub_bgr[erase_bool] = fill_dk
                    did_direct_dark_fill = True
            elif is_halo_whisper:
                # v28: Adaptive chroma-safe white-halo stroke-only erasure for Pass A5b whispers
                # (keeps colored polka dots, hair, and panel borders 100% untouched!)
                w_thr_e = 165.0 if is_very_dark_bg else min(215.0, max(175.0, p50_e + 28.0))
                d_thr_e = min(120.0, max(85.0, p50_e - 12.0))
                wp = in_sub & (sub_g >= w_thr_e) & (sub_ch <= 38)
                da = in_sub & (sub_g <= d_thr_e) & (sub_ch <= 46)
                dk_cand = np.where(da & (cv2.dilate(wp.astype(np.uint8), k_e, iterations=1) > 0), np.uint8(255), np.uint8(0))
                n_wc, wl, wst, _ = cv2.connectedComponentsWithStats(dk_cand, connectivity=8)
                max_wg = max(46, int(max(width, height) * 0.048))
                max_wc = max(32, int(width * 0.040))
                dk_seed = np.zeros_like(dk_cand)
                for wk in range(1, n_wc):
                    wgw, wgh, wga = int(wst[wk, cv2.CC_STAT_WIDTH]), int(wst[wk, cv2.CC_STAT_HEIGHT]), int(wst[wk, cv2.CC_STAT_AREA])
                    is_g = (2 <= wgw <= max_wg and 2 <= wgh <= max_wg)
                    is_cur = (3 <= wgw <= max_wc and wgh <= int(bh_c * 0.96) and wgh >= int(wgw * 1.8))
                    if (is_g or is_cur) and wga >= 4:
                        wgx, wgy = int(wst[wk, cv2.CC_STAT_LEFT]), int(wst[wk, cv2.CC_STAT_TOP])
                        dk_seed[wgy : wgy + wgh, wgx : wgx + wgw][wl[wgy : wgy + wgh, wgx : wgx + wgw] == wk] = 255
                dk_cl = cv2.morphologyEx(dk_seed, cv2.MORPH_CLOSE, k_e)
                dk_fl = _fill_mask_holes_cv2(dk_cl)
                h_int = (dk_fl > 0) & (dk_cl == 0) & (sub_g >= 180) & (sub_ch <= 40)
                w_rim = wp & (cv2.dilate(dk_seed, k_e, iterations=1) > 0)
                erase_u8 = cv2.dilate(
                    np.where((dk_seed > 0) | h_int | w_rim, np.uint8(255), np.uint8(0)),
                    _CV2_K5,
                    iterations=1,
                )
                erase_bool = (erase_u8 > 0) & in_sub
            else:
                w_thr_e = 165 if is_very_dark_bg else 218
                wp = (sub_g >= w_thr_e) & (sub_ch <= 36)
                da = (sub_g <= 158)
                w_near_d = wp & (cv2.dilate(da.astype(np.uint8), _CV2_K7, iterations=1) > 0)
                d_near_w = da & (cv2.dilate(wp.astype(np.uint8), _CV2_K7, iterations=1) > 0)
                erase_u8 = cv2.dilate(np.where(w_near_d | d_near_w, np.uint8(255), np.uint8(0)), _CV2_K5, iterations=1)
                erase_u8 = cv2.morphologyEx(erase_u8, cv2.MORPH_CLOSE, _CV2_K5)
                erase_bool = erase_u8 > 0

            if np.any(erase_bool) and not did_direct_dark_fill:
                inp_m = np.where(erase_bool, np.uint8(255), np.uint8(0))
                inp_scale = min(0.5, 420.0 / float(max(ebw, ebh)))
                if ebw >= 40 and ebh >= 40 and inp_scale < 1.0:
                    iw, ih = max(16, int(round(ebw * inp_scale))), max(16, int(round(ebh * inp_scale)))
                    sm_bgr = cv2.resize(sub_bgr, (iw, ih), interpolation=cv2.INTER_AREA)
                    sm_m = np.where(cv2.resize(inp_m, (iw, ih), interpolation=cv2.INTER_LINEAR) >= 32, np.uint8(255), np.uint8(0))
                    sm_inp = cv2.inpaint(sm_bgr, sm_m, 4, cv2.INPAINT_TELEA)
                    full_inp = cv2.resize(sm_inp, (ebw, ebh), interpolation=cv2.INTER_LINEAR)
                    sub_bgr[erase_bool] = full_inp[erase_bool]
                else:
                    full_inp = cv2.inpaint(sub_bgr, inp_m, 4, cv2.INPAINT_TELEA)
                    sub_bgr[erase_bool] = full_inp[erase_bool]

            bg_after = img_bgr[y1:y2, x1:x2]
            bg_lum_after = float(np.median(cv2.cvtColor(bg_after, cv2.COLOR_BGR2GRAY)))
            if bg_lum_after < 155.0:
                fg_rgb = (252, 252, 252)
                stroke_rgb = (16, 16, 16)
            else:
                fg_rgb = (15, 15, 15)
                stroke_rgb = (250, 250, 250)

        # Widen horizontally on vertical JP columns (clamped strictly inside black panel borders!);
        # for radial flash bubbles, keep widening compact so text stays cleanly inside the white center!
        box_was_trimmed = (safe_tx1, safe_ty1, safe_tx2, safe_ty2) != (x1, y1, x2, y2)
        tx1, ty1, tx2, ty2 = safe_tx1, safe_ty1, safe_tx2, safe_ty2
        if (not box_was_trimmed) and bh_c > int(bw_c * 1.15):
            if is_flash_open:
                extra_x = min(10, max(4, int(bw_c * 0.12)))
                tx1 = max(4, tx1 - extra_x)
                tx2 = min(width - 4, tx2 + extra_x)
            else:
                extra_x = max(14, min(32, max(int(bw_c * 0.35), (max(56, int(width * 0.068)) - bw_c) // 2)))
                tx1, tx2 = _widen_between_dark_walls(base_gray, tx1, ty1, tx2, ty2, extra_x, bw_c)
        elif is_halo_whisper and bh_c < max(26, int(height * 0.028)) and bw_c >= int(bh_c * 1.2):
            extra_y = max(4, (max(28, int(height * 0.030)) - bh_c) // 2)
            ty1, ty2 = max(4, ty1 - extra_y), min(height - 4, ty2 + extra_y)
        hb = (tx1, ty1, tx2, ty2)
        return [[hb[0], hb[1], hb[2], hb[3], fg_rgb, stroke_rgb, trans_text, hb]]

    _ref_meta: dict = {}
    rx1, ry1, rx2, ry2, mask_full, rect_fill = _refine_cv_bubble_mask_locally_cv2(
        img_bgr, cv_obj, x1, y1, x2, y2, other_cv_boxes=other_cv_boxes, meta_out=_ref_meta
    )
    if _ref_meta.get("is_airbrush_oval"):
        is_pastel = True
    bw, bh = rx2 - rx1, ry2 - ry1
    if bw < 16 or bh < 14:
        return []

    if is_pastel:
        outer_ring = cv2.subtract(mask_full, cv2.erode(mask_full, _CV2_K3, iterations=1))
        hard_border_px = (outer_ring > 0) & (base_gray[ry1:ry2, rx1:rx2] < 105)
        safe_core = np.where(hard_border_px, np.uint8(0), mask_full)
        if not np.any(safe_core):
            safe_core = mask_full
    else:
        safe_core = cv2.erode(mask_full, _CV2_K3, iterations=1)
        if not np.any(safe_core):
            safe_core = mask_full

    # Never let a dark bubble erase or overwrite an enclosed white/pastel speech bubble
    if is_dark and white_exclusion_mask is not None:
        safe_core = np.where(white_exclusion_mask[ry1:ry2, rx1:rx2] > 0, np.uint8(0), safe_core)
        if not np.any(safe_core):
            return []

    sub_gray = base_gray[ry1:ry2, rx1:rx2]
    sub_bgr = img_bgr[ry1:ry2, rx1:rx2]

    if is_pastel:
        erase_bool, bg_bgr = _inpaint_pastel_bubble_region_cv2(sub_bgr, sub_gray, safe_core)
        fg_rgb = (15, 15, 15)
        stroke_rgb = (bg_bgr[2], bg_bgr[1], bg_bgr[0])
        place_mask = safe_core
        _cs = _ref_meta.get("core_y_slice")
        if _cs is not None:
            _cy1, _cy2 = max(0, int(_cs[0])), min(bh, int(_cs[1]))
            if (_cy2 - _cy1) >= 24:
                _core_pm = np.zeros_like(safe_core)
                _core_pm[_cy1:_cy2, :] = safe_core[_cy1:_cy2, :]
                if np.any(_core_pm):
                    place_mask = _core_pm
    else:
        non_chroma = _build_true_chroma_art_shield_cv2(sub_bgr, chroma_thresh=34, is_dark=is_dark)
        rim_art_shield = None
        if is_dark:
            dark_bgr, bg_lum, _ = _sample_dark_bg_bgr_and_lum_cv2(img_bgr, base_gray, rx1, ry1, rx2, ry2)
            diff_ink = np.where(np.abs(sub_gray.astype(np.int16) - bg_lum) > 18, np.uint8(255), np.uint8(0))
            ink_dil = _fast_dilate_mask_cv2(diff_ink, kernel_half=3)
            erase_bool = (ink_dil > 0) & (safe_core > 0) & (non_chroma > 0)
            sub_bgr[erase_bool] = dark_bgr
            fg_rgb = (250, 250, 250)
            sc_val = max(0, bg_lum - 20)
            stroke_rgb = (sc_val, sc_val, sc_val)
        else:
            ink_mask = np.where(sub_gray < 246, np.uint8(255), np.uint8(0))
            ink_dil = _fast_dilate_mask_cv2(ink_mask, kernel_half=3)
            # v32: Shield long curved bubble rims / panel lines accidentally bridged into safe_core
            rim_art_shield = np.zeros_like(safe_core)
            max_stroke_dim = max(85, int(max(width, height) * 0.095))
            core_dark = np.where((sub_gray < 145) & (safe_core > 0) & (non_chroma > 0), np.uint8(255), np.uint8(0))
            rn_cc, r_lbls, r_st, _ = cv2.connectedComponentsWithStats(core_dark, connectivity=8)
            for rk in range(1, rn_cc):
                rgw = int(r_st[rk, cv2.CC_STAT_WIDTH])
                rgh = int(r_st[rk, cv2.CC_STAT_HEIGHT])
                if rgw > max_stroke_dim or rgh > max_stroke_dim:
                    rgx, rgy = int(r_st[rk, cv2.CC_STAT_LEFT]), int(r_st[rk, cv2.CC_STAT_TOP])
                    rim_art_shield[rgy : rgy + rgh, rgx : rgx + rgw][r_lbls[rgy : rgy + rgh, rgx : rgx + rgw] == rk] = 255
            if np.any(rim_art_shield):
                rim_art_shield = cv2.dilate(rim_art_shield, _CV2_K5, iterations=1)
            erase_bool = (ink_dil > 0) & (safe_core > 0) & (non_chroma > 0) & (rim_art_shield == 0)
            sub_bgr[erase_bool] = (255, 255, 255)
            fg_rgb = (15, 15, 15)
            stroke_rgb = (255, 255, 255)

        place_mask = np.where((safe_core > 0) & (non_chroma > 0), np.uint8(255), np.uint8(0))
        if rim_art_shield is not None and np.any(rim_art_shield):
            place_mask[rim_art_shield > 0] = 0
        if not np.any(place_mask):
            place_mask = safe_core

    eys, exs = np.nonzero(erase_bool)
    erased_bb = (int(exs.min()), int(eys.min()), int(exs.max()) + 1, int(eys.max()) + 1) if eys.size else None

    # 1. Connected figure-8 double bubble (light OR dark) -> flow text cleanly across BOTH lobes!
    if len(trans_text) >= 28:
        lobe_rects = _detect_two_lobe_render_rects_cv2(place_mask, rx1, ry1)
        if lobe_rects:
            r1, r2 = lobe_rects
            a1 = max(1, (r1[2] - r1[0]) * (r1[3] - r1[1]))
            a2 = max(1, (r2[2] - r2[0]) * (r2[3] - r2[1]))
            split_pair = _split_text_for_two_lobes(trans_text, a1 / float(a1 + a2))
            if split_pair:
                t1, t2 = split_pair
                return [
                    [r1[0], r1[1], r1[2], r1[3], fg_rgb, stroke_rgb, t1, r1],
                    [r2[0], r2[1], r2[2], r2[3], fg_rgb, stroke_rgb, t2, r2],
                ]

    # 2. Concave white panel wrapped around a hand/character
    if (not is_dark) and rect_fill < 0.60 and erased_bb is not None:
        ex1, ey1, ex2, ey2 = erased_bb
        ew, eh = ex2 - ex1, ey2 - ey1
        if ew < bw * 0.65 or eh < bh * 0.65:
            pad_ix = max(24, int(bw * 0.14))
            pad_iy = max(16, int(bh * 0.08))
            local_place = np.zeros_like(place_mask)
            ly1, ly2 = max(0, ey1 - pad_iy), min(bh, ey2 + pad_iy)
            lx1, lx2 = max(0, ex1 - pad_ix), min(bw, ex2 + pad_ix)
            local_place[ly1:ly2, lx1:lx2] = place_mask[ly1:ly2, lx1:lx2]
            inscribed = _largest_inscribed_rect_in_mask_cv2(local_place)
            if inscribed and (inscribed[2] - inscribed[0]) >= 36 and (inscribed[3] - inscribed[1]) >= 24:
                ix1, iy1, ix2, iy2 = inscribed
                hb = (rx1 + ix1 + 2, ry1 + iy1 + 2, rx1 + ix2 - 2, ry1 + iy2 - 2)
                return [[hb[0], hb[1], hb[2], hb[3], fg_rgb, stroke_rgb, trans_text, hb]]

    # 3. Standard / tilted oval: exact Largest Inscribed Rectangle
    inscribed = _largest_inscribed_rect_in_mask_cv2(place_mask)
    if inscribed and (inscribed[2] - inscribed[0]) >= 18 and (inscribed[3] - inscribed[1]) >= 14:
        ix1, iy1, ix2, iy2 = inscribed
        hb = (rx1 + ix1 + 2, ry1 + iy1 + 2, rx1 + ix2 - 2, ry1 + iy2 - 2)
        return [[hb[0], hb[1], hb[2], hb[3], fg_rgb, stroke_rgb, trans_text, hb]]

    cys, cxs = np.nonzero(safe_core)
    if cys.size:
        hb = (rx1 + int(cxs.min()) + 3, ry1 + int(cys.min()) + 3, rx1 + int(cxs.max()) - 2, ry1 + int(cys.max()) - 2)
    else:
        hb = (rx1 + 4, ry1 + 4, rx2 - 4, ry2 - 4)
    return [[hb[0], hb[1], hb[2], hb[3], fg_rgb, stroke_rgb, trans_text, hb]]


def _clean_direct_on_art_box_cv2(
    img_bgr: "np.ndarray",
    base_gray: "np.ndarray",
    raw_x1: int,
    raw_y1: int,
    raw_x2: int,
    raw_y2: int,
    has_cv_bubbles: bool = False,
) -> tuple[int, int, int, int, tuple[int, int, int], tuple[int, int, int], tuple[int, int, int, int]] | None:
    """
    Case 4 fallback for `box_2d` dialogue that has NO classic white/pastel/black enclosed bubble
    (e.g. thin white-outlined side-whispers like `まずっ` / `ゲヘナの…？` on gray/dark panels,
    full-color CG/fantasy stories with white/black outlined text, semi-transparent VN bars,
    or colored bubbles):
    1) Verifies genuine high-contrast text strokes (`p95 - p05 >= 60` + compact glyph CCs) so
       blank artwork/faces are never overwritten.
    2) On pages with CV bubbles, validates white-halo outlined glyphs using an adaptive white-halo
       threshold (`min(215, max(175, p50 + 38))`) and resolution-scaled ring (`7x7` >1400px, `5x5`
       otherwise; `w_ratio >= 0.24`, `halo_glyphs >= 3`) — catching thin 1-2px white-outlined
       whispers at full 2000px Twitter resolution while rejecting anime faces and hands!
    3) Erases the original text + outline/drop-shadow ring via fast TELEA inpainting.
    4) If the underlying art is visually busy (`bg_std > 42`), blends a subtle feathered scrim
       so the translated text remains effortlessly legible without harsh rectangular blocks.
    """
    height, width = img_bgr.shape[:2]
    bw, bh = raw_x2 - raw_x1, raw_y2 - raw_y1
    if bw < 8 or bh < 8 or max(bw, bh) < 18:
        return None
    # v27: Pad ultra-narrow single-column/single-line whispers (e.g. 14px wide `まずっ` / `ゲヘナの…？`
    # or 15px tall `ハァ…`) by a few pixels so white-halo glyph validation sees the full outline!
    if bw < 22:
        px_pad = (22 - bw + 1) // 2
        raw_x1, raw_x2 = max(0, raw_x1 - px_pad), min(width, raw_x2 + px_pad)
        bw = raw_x2 - raw_x1
    if bh < 22:
        py_pad = (22 - bh + 1) // 2
        raw_y1, raw_y2 = max(0, raw_y1 - py_pad), min(height, raw_y2 + py_pad)
        bh = raw_y2 - raw_y1

    sub_g = base_gray[raw_y1:raw_y2, raw_x1:raw_x2]
    sub_bgr = img_bgr[raw_y1:raw_y2, raw_x1:raw_x2]
    sub_ch = sub_bgr.max(axis=2) - sub_bgr.min(axis=2)
    total_px = max(1, sub_g.size)

    p05, p50, p95 = [float(v) for v in np.percentile(sub_g, (5, 50, 95))]
    if (p95 - p05) < 60.0:
        return None

    verified_white_halo = False
    w_halo_thr = min(215.0, max(175.0, p50 + 38.0))
    if has_cv_bubbles:
        # Adaptive white-halo guard with resolution-scaled ring (7x7 at ~2000px, 5x5 at ~1000px)
        is_hi_res = max(width, height) > 1400
        halo_k = _CV2_K7 if is_hi_res else _CV2_K5
        halo_pad = 4 if is_hi_res else 3
        max_hgly = max(46, int(max(width, height) * 0.045))

        w_halo_px = (sub_g >= w_halo_thr) & (sub_ch <= 38)
        d_any_px = (sub_g <= min(145.0, max(115.0, p50 - 12.0))) & (sub_ch <= 42)
        if not np.any(w_halo_px) or not np.any(d_any_px):
            return None
        w_near_d = cv2.dilate(w_halo_px.astype(np.uint8), halo_k, iterations=1) > 0
        d_cand = np.where(d_any_px & w_near_d, np.uint8(255), np.uint8(0))
        n_hc, h_lbls, h_st, _ = cv2.connectedComponentsWithStats(d_cand, connectivity=8)
        halo_glyphs = 0
        for hk in range(1, n_hc):
            hgw = int(h_st[hk, cv2.CC_STAT_WIDTH])
            hgh = int(h_st[hk, cv2.CC_STAT_HEIGHT])
            hga = int(h_st[hk, cv2.CC_STAT_AREA])
            if 2 <= hgw <= max_hgly and 2 <= hgh <= max_hgly and hga >= 4:
                hx1, hy1 = int(h_st[hk, cv2.CC_STAT_LEFT]), int(h_st[hk, cv2.CC_STAT_TOP])
                p_x1, p_y1 = max(0, hx1 - halo_pad), max(0, hy1 - halo_pad)
                p_x2, p_y2 = min(bw, hx1 + hgw + halo_pad), min(bh, hy1 + hgh + halo_pad)
                sc_m = (h_lbls[p_y1:p_y2, p_x1:p_x2] == hk).astype(np.uint8)
                hring = cv2.dilate(sc_m, halo_k, iterations=1) - sc_m
                hrcnt = max(1, int(np.count_nonzero(hring)))
                if (int(np.count_nonzero((hring > 0) & w_halo_px[p_y1:p_y2, p_x1:p_x2])) / float(hrcnt)) >= 0.24:
                    halo_glyphs += 1
        if halo_glyphs < 3:
            return None
        verified_white_halo = True

    def _count_compact_glyphs(mask_bin: "np.ndarray") -> int:
        n_cc, _, cc_st, _ = cv2.connectedComponentsWithStats(mask_bin, connectivity=8)
        max_gw = max(50, int(bw * 0.55))
        max_gh = max(55, int(bh * 0.55))
        return sum(
            1
            for k in range(1, n_cc)
            if 2 <= int(cc_st[k, cv2.CC_STAT_WIDTH]) <= max_gw
            and 2 <= int(cc_st[k, cv2.CC_STAT_HEIGHT]) <= max_gh
            and int(cc_st[k, cv2.CC_STAT_AREA]) >= 4
        )

    bright_achrom = (sub_g >= max(208.0, p50 + 50.0)) & (sub_ch <= 60)
    dark_thr_c4 = min(115.0, p50 - 20.0) if verified_white_halo else min(110.0, p50 - 45.0)
    dark_achrom = (sub_g <= dark_thr_c4) & (sub_ch <= 68)
    bright_ratio = float(np.count_nonzero(bright_achrom)) / float(total_px)
    dark_ratio = float(np.count_nonzero(dark_achrom)) / float(total_px)

    if verified_white_halo:
        primary_white = False
    elif p50 >= 140.0:
        primary_white = False if dark_ratio >= 0.012 else (bright_ratio > dark_ratio * 1.5)
    else:
        primary_white = True if bright_ratio >= 0.008 else (bright_ratio >= dark_ratio)

    min_req_glyphs = 2
    use_white_text = primary_white
    colored_text_mode = False

    prim_mask = np.where(bright_achrom if primary_white else dark_achrom, np.uint8(255), np.uint8(0))
    if _count_compact_glyphs(prim_mask) < min_req_glyphs:
        alt_mask = np.where(dark_achrom if primary_white else bright_achrom, np.uint8(255), np.uint8(0))
        if _count_compact_glyphs(alt_mask) >= min_req_glyphs:
            use_white_text = not primary_white
        elif not has_cv_bubbles:
            bright_lum = np.where(sub_g >= max(195.0, p50 + 55.0), np.uint8(255), np.uint8(0))
            dark_lum = np.where(sub_g <= min(115.0, p50 - 50.0), np.uint8(255), np.uint8(0))
            gb = _count_compact_glyphs(bright_lum)
            gd = _count_compact_glyphs(dark_lum)
            if max(gb, gd) < min_req_glyphs:
                return None
            use_white_text = (p50 < 140.0 and gb >= min_req_glyphs) or (gb > gd)
            colored_text_mode = True
        else:
            return None

    # v26: Vertical edge-glyph continuation snap for clipped vertical outlined columns
    # (catches clipped edge kanji like `む` on Page 1 or `中`/`ま` on Page 2 without crossing panel frames or off-axis SFX!)
    is_hi_res_c4 = max(width, height) > 1400
    if bh >= int(bw * 1.10) and (verified_white_halo or (not has_cv_bubbles)):
        max_up = min(max(24, int(bh * 0.25)), int(height * 0.08))
        max_dn = min(max(24, int(bh * 0.28)), int(height * 0.13))
        sx1 = max(0, raw_x1 - max(3, int(bw * 0.05)))
        sx2 = min(width, raw_x2 + max(3, int(bw * 0.05)))
        sy1 = max(0, raw_y1 - max_up)
        sy2 = min(height, raw_y2 + max_dn)
        col_bgr = img_bgr[sy1:sy2, sx1:sx2]
        col_g = base_gray[sy1:sy2, sx1:sx2]
        col_ch = col_bgr.max(axis=2) - col_bgr.min(axis=2)
        row_dk_frac = (col_g < 75).mean(axis=1)
        hk_v = _CV2_K7 if is_hi_res_c4 else _CV2_K5
        w_thr_v = min(215.0, max(175.0, p50 + 32.0))
        d_thr_v = min(135.0, max(95.0, p50 - 15.0))
        wp_v = (col_g >= w_thr_v) & (col_ch <= 38)
        dp_v = (col_g <= d_thr_v) & (col_ch <= 42)
        paired_v = (dp_v & (cv2.dilate(wp_v.astype(np.uint8), hk_v, iterations=1) > 0)) | (
            wp_v & (cv2.dilate(dp_v.astype(np.uint8), hk_v, iterations=1) > 0)
        )
        n_pc, _, p_st, _ = cv2.connectedComponentsWithStats(paired_v.astype(np.uint8) * 255, connectivity=8)

        ry1_loc, ry2_loc = raw_y1 - sy1, raw_y2 - sy1
        top_wall = 0
        for yy in range(ry1_loc - 1, -1, -1):
            if row_dk_frac[yy] >= 0.72:
                top_wall = yy + 3
                break
        bot_wall = sy2 - sy1
        for yy in range(ry2_loc, sy2 - sy1):
            if row_dk_frac[yy] >= 0.72:
                bot_wall = yy - 3
                break

        col_w = sx2 - sx1
        col_cx = col_w / 2.0
        max_gap = max(14, min(int(bw * 0.36), int(height * 0.045)))
        new_y1_loc, new_y2_loc = ry1_loc, ry2_loc
        for _ in range(2):
            changed_v = False
            for pk in range(1, n_pc):
                pcx = int(p_st[pk, cv2.CC_STAT_LEFT])
                pcy = int(p_st[pk, cv2.CC_STAT_TOP])
                pcw = int(p_st[pk, cv2.CC_STAT_WIDTH])
                pch = int(p_st[pk, cv2.CC_STAT_HEIGHT])
                pca = int(p_st[pk, cv2.CC_STAT_AREA])
                if pca < 20 or pcw > int(col_w * 0.96) or pch > int(height * 0.11):
                    continue
                if pcy < top_wall or (pcy + pch) > bot_wall:
                    continue
                if abs((pcx + pcw / 2.0) - col_cx) > (col_w * 0.32):
                    continue
                if pcy < new_y1_loc and (0 <= (new_y1_loc - (pcy + pch)) <= max_gap or (pcy + pch) > new_y1_loc):
                    new_y1_loc = min(new_y1_loc, max(top_wall, pcy - 4))
                    changed_v = True
                if (pcy + pch) > new_y2_loc and (0 <= (pcy - new_y2_loc) <= max_gap or pcy < new_y2_loc):
                    new_y2_loc = max(new_y2_loc, min(bot_wall, pcy + pch + 4))
                    changed_v = True
            if not changed_v:
                break

        raw_y1 = sy1 + new_y1_loc
        raw_y2 = sy1 + new_y2_loc
        bh = raw_y2 - raw_y1

    # v27: Horizontal edge-glyph continuation snap for clipped white-outlined text blocks
    # (e.g. Page 6 `#7 セリカちゃんの言った通りになったなぁ。` when box_2d drifts right onto polka dots).
    # Strictly chroma-guarded (`max_halo_ch <= 28`) so colored hair/skin outlines are NEVER absorbed!
    if verified_white_halo:
        max_lr = min(max(24, int(bw * 0.45)), int(width * 0.095))
        hx1 = max(0, raw_x1 - max_lr)
        hx2 = min(width, raw_x2 + max_lr)
        hy1 = max(0, raw_y1 - 4)
        hy2 = min(height, raw_y2 + 4)
        st_bgr = img_bgr[hy1:hy2, hx1:hx2]
        st_g = base_gray[hy1:hy2, hx1:hx2]
        st_ch = st_bgr.max(axis=2) - st_bgr.min(axis=2)
        col_dk_h = (st_g < 75).mean(axis=0)
        rx1_l, rx2_l = raw_x1 - hx1, raw_x2 - hx1
        l_wall = 0
        for xx in range(rx1_l - 1, -1, -1):
            if col_dk_h[xx] >= 0.70:
                l_wall = xx + 3
                break
        r_wall = hx2 - hx1
        for xx in range(rx2_l, hx2 - hx1):
            if col_dk_h[xx] >= 0.70:
                r_wall = xx - 3
                break
        hk_h = _CV2_K7 if is_hi_res_c4 else _CV2_K5
        wp_h = (st_g >= 225) & (st_ch <= 24)
        dp_h = (st_g <= 110) & (st_ch <= 38)
        d_on_w = dp_h & (cv2.dilate(wp_h.astype(np.uint8), hk_h, iterations=1) > 0)
        n_hc2, hl2, hst2, _ = cv2.connectedComponentsWithStats(d_on_w.astype(np.uint8) * 255, connectivity=8)
        max_hgly2 = max(36, int(max(width, height) * 0.042))
        max_hgap = max(12, min(int(width * 0.028), 32))
        # Build mask of compact white-ringed glyphs (rejects long curved hair/halo lines!)
        gly_strip = np.zeros_like(st_g)
        for hk_j in range(1, n_hc2):
            gcw = int(hst2[hk_j, cv2.CC_STAT_WIDTH])
            gch = int(hst2[hk_j, cv2.CC_STAT_HEIGHT])
            gca = int(hst2[hk_j, cv2.CC_STAT_AREA])
            max_col_w = max(28, int(width * 0.036))
            is_compact_g = (2 <= gcw <= max_hgly2 and 2 <= gch <= max_hgly2)
            is_vert_cursive = (3 <= gcw <= max_col_w and gch <= int((hy2 - hy1) * 0.96) and gch >= int(gcw * 1.8))
            if (is_compact_g or is_vert_cursive) and gca >= 6:
                gx0, gy0 = int(hst2[hk_j, cv2.CC_STAT_LEFT]), int(hst2[hk_j, cv2.CC_STAT_TOP])
                p0x, p0y = max(0, gx0 - 3), max(0, gy0 - 3)
                p1x, p1y = min(hx2 - hx1, gx0 + gcw + 3), min(hy2 - hy1, gy0 + gch + 3)
                scm = (hl2[p0y:p1y, p0x:p1x] == hk_j).astype(np.uint8)
                hrg = cv2.dilate(scm, hk_h, iterations=1) - scm
                hrc = float(max(1, int(np.count_nonzero(hrg))))
                wr_j = int(np.count_nonzero((hrg > 0) & wp_h[p0y:p1y, p0x:p1x])) / hrc
                cr_j = int(np.count_nonzero((hrg > 0) & (st_ch[p0y:p1y, p0x:p1x] >= 36))) / hrc
                if wr_j >= 0.24 and cr_j <= 0.55 and gch >= 3:
                    gly_strip[p0y:p1y, p0x:p1x][scm > 0] = 255
        n_gc, _, gst_c, _ = cv2.connectedComponentsWithStats(gly_strip, connectivity=8)
        new_x1_l, new_x2_l = rx1_l, rx2_l
        for _ in range(3):
            chg_h = False
            for gk in range(1, n_gc):
                gcx = int(gst_c[gk, cv2.CC_STAT_LEFT])
                gcy = int(gst_c[gk, cv2.CC_STAT_TOP])
                gcw = int(gst_c[gk, cv2.CC_STAT_WIDTH])
                gch = int(gst_c[gk, cv2.CC_STAT_HEIGHT])
                if gcx < l_wall or (gcx + gcw) > r_wall:
                    continue
                if gcx < new_x1_l and (new_x1_l - (gcx + gcw)) <= max_hgap:
                    near_in = gly_strip[max(0, gcy - 8) : min(hy2 - hy1, gcy + gch + 8), new_x1_l : min(hx2 - hx1, new_x1_l + max_hgap * 2)]
                    if np.count_nonzero(near_in) >= 16:
                        new_x1_l = min(new_x1_l, max(l_wall, gcx - 5))
                        chg_h = True
                if (gcx + gcw) > new_x2_l and (gcx - new_x2_l) <= max_hgap:
                    near_in = gly_strip[max(0, gcy - 8) : min(hy2 - hy1, gcy + gch + 8), max(0, new_x2_l - max_hgap * 2) : new_x2_l]
                    if np.count_nonzero(near_in) >= 16:
                        new_x2_l = max(new_x2_l, min(r_wall, gcx + gcw + 5))
                        chg_h = True
            if not chg_h:
                break
        raw_x1 = hx1 + new_x1_l
        raw_x2 = hx1 + new_x2_l
        bw = raw_x2 - raw_x1
    elif (not has_cv_bubbles) and (not use_white_text):
        # v30: Horizontal stroke-continuation snap for 0-CV cover/CG hollow display titles
        # (e.g. Page 1 `重く、沈む` when Gemini's box_2d clips the left or right edge of big display kanji!).
        # Absorbs dark achromatic strokes that cross raw_x1/raw_x2 or sit immediately adjacent within
        # the title column, while rejecting wide horizontal window bars and distant artwork!
        max_lr_cg = min(max(44, int(bw * 0.55)), int(width * 0.12))
        hx1 = max(0, raw_x1 - max_lr_cg)
        hx2 = min(width, raw_x2 + max_lr_cg)
        hy1 = max(0, raw_y1 - 4)
        hy2 = min(height, raw_y2 + 4)
        st_bgr = img_bgr[hy1:hy2, hx1:hx2]
        st_g = base_gray[hy1:hy2, hx1:hx2]
        st_ch = st_bgr.max(axis=2) - st_bgr.min(axis=2)
        sw_cg, sh_cg = hx2 - hx1, hy2 - hy1
        rx1_l, rx2_l = raw_x1 - hx1, raw_x2 - hx1
        dk_cg_thr = min(100.0, max(75.0, p50 - 30.0))
        dk_cg = np.where((st_g <= dk_cg_thr) & (st_ch <= 42), np.uint8(255), np.uint8(0))
        # Dilate slightly (3x3) so hairline-broken strokes inside a single display kanji stay grouped
        dk_cg_d = cv2.dilate(dk_cg, _CV2_K3, iterations=1)
        n_cgc, _, st_cgc, _ = cv2.connectedComponentsWithStats(dk_cg_d, connectivity=8)
        new_x1_l, new_x2_l = rx1_l, rx2_l
        max_cg_gap = max(14, min(int(width * 0.030), 36))
        max_cg_w = max(90, int(width * 0.22))
        max_cg_h = max(120, int(height * 0.22))
        for _ in range(2):
            chg_cg = False
            for ck in range(1, n_cgc):
                ccx = int(st_cgc[ck, cv2.CC_STAT_LEFT])
                ccy = int(st_cgc[ck, cv2.CC_STAT_TOP])
                ccw = int(st_cgc[ck, cv2.CC_STAT_WIDTH])
                cch = int(st_cgc[ck, cv2.CC_STAT_HEIGHT])
                cca = int(st_cgc[ck, cv2.CC_STAT_AREA])
                # Skip tiny noise, wide straight window bars, or huge background character silhouettes
                if cca < 35 or (ccw > int(sw_cg * 0.85) and cch < 28) or ccw > max_cg_w or cch > max_cg_h:
                    continue
                # Never absorb a component that touches the outer search edge (likely background art/window frame!)
                if ccx <= 1 or (ccx + ccw) >= (sw_cg - 1):
                    continue
                # Right continuation: crosses new_x2_l OR sits within max_cg_gap right of a dark stroke inside box
                crosses_r = (ccx < new_x2_l) and ((ccx + ccw) > new_x2_l)
                near_r = (ccx >= new_x2_l) and ((ccx - new_x2_l) <= max_cg_gap) and (
                    np.count_nonzero(dk_cg[max(0, ccy - 18) : min(sh_cg, ccy + cch + 18), max(0, new_x2_l - max_cg_gap * 2) : new_x2_l]) >= 30
                )
                if crosses_r or near_r:
                    new_x2_l = max(new_x2_l, min(sw_cg, ccx + ccw + 6))
                    chg_cg = True
                # Left continuation: crosses new_x1_l OR sits within max_cg_gap left of a dark stroke inside box
                crosses_l = (ccx < new_x1_l) and ((ccx + ccw) > new_x1_l)
                near_l = ((ccx + ccw) <= new_x1_l) and ((new_x1_l - (ccx + ccw)) <= max_cg_gap) and (
                    np.count_nonzero(dk_cg[max(0, ccy - 18) : min(sh_cg, ccy + cch + 18), new_x1_l : min(sw_cg, new_x1_l + max_cg_gap * 2)]) >= 30
                )
                if crosses_l or near_l:
                    new_x1_l = min(new_x1_l, max(0, ccx - 6))
                    chg_cg = True
            if not chg_cg:
                break
        raw_x1 = hx1 + new_x1_l
        raw_x2 = hx1 + new_x2_l
        bw = raw_x2 - raw_x1

    pad = 8
    wx1, wy1 = max(0, raw_x1 - pad), max(0, raw_y1 - pad)
    wx2, wy2 = min(width, raw_x2 + pad), min(height, raw_y2 + pad)
    ww, wh = wx2 - wx1, wy2 - wy1
    w_bgr = img_bgr[wy1:wy2, wx1:wx2]
    w_g = base_gray[wy1:wy2, wx1:wx2]
    w_ch = w_bgr.max(axis=2) - w_bgr.min(axis=2)

    in_box = np.zeros((wh, ww), dtype=bool)
    in_box[raw_y1 - wy1 : raw_y2 - wy1, raw_x1 - wx1 : raw_x2 - wx1] = True

    # v26: Detect hollow / outlined dark-stroke display & whisper text (`重く、沈む`, `パトロール中`, `ハァ…`)
    # so we erase ONLY the letter outlines + thin white rims/fills (zero blurry rectangular smear!)
    k_h = _CV2_K7 if is_hi_res_c4 else _CV2_K5
    dk_h_thr = min(115.0, max(85.0, p50 - 20.0))
    wh_h_thr = min(220.0, max(175.0, p50 + 30.0))
    dk_h = in_box & (w_g <= dk_h_thr) & (w_ch <= 48)
    wh_h = in_box & (w_g >= wh_h_thr) & (w_ch <= 38)
    if verified_white_halo:
        # v27: Keep only compact white-ringed text strokes so intruding hair/halo outlines inside a wide
        # box_2d (e.g. Page 6 `#7` shifted right) are NEVER erased!
        dk_cand_wh = np.where(dk_h & (cv2.dilate(wh_h.astype(np.uint8), k_h, iterations=1) > 0), np.uint8(255), np.uint8(0))
        n_whc, wh_l, wh_st, _ = cv2.connectedComponentsWithStats(dk_cand_wh, connectivity=8)
        max_wh_gly = max(46, int(max(width, height) * 0.048))
        dk_h_seed = np.zeros_like(dk_cand_wh)
        max_wh_col_w = max(32, int(width * 0.040))
        for wk in range(1, n_whc):
            wgw, wgh, wga = int(wh_st[wk, cv2.CC_STAT_WIDTH]), int(wh_st[wk, cv2.CC_STAT_HEIGHT]), int(wh_st[wk, cv2.CC_STAT_AREA])
            is_wh_gly = (2 <= wgw <= max_wh_gly and 2 <= wgh <= max_wh_gly)
            is_wh_cursive = (3 <= wgw <= max_wh_col_w and wgh <= int(bh * 0.96) and wgh >= int(wgw * 1.8))
            if (is_wh_gly or is_wh_cursive) and wga >= 4:
                wgx, wgy = int(wh_st[wk, cv2.CC_STAT_LEFT]), int(wh_st[wk, cv2.CC_STAT_TOP])
                dk_h_seed[wgy : wgy + wgh, wgx : wgx + wgw][wh_l[wgy : wgy + wgh, wgx : wgx + wgw] == wk] = 255
    elif (not has_cv_bubbles) and (not use_white_text):
        # On 0-CV cover/CG illustrations (e.g. `重く、沈む` over blue sky + wall), take ALL dark text strokes
        # (excluding full-width straight window bars) even when the interior shows colored blue sky!
        dk_raw_u8 = np.where(dk_h, np.uint8(255), np.uint8(0))
        n_dkc, dk_lbls, dk_st, _ = cv2.connectedComponentsWithStats(dk_raw_u8, connectivity=8)
        dk_h_seed = np.zeros_like(dk_raw_u8)
        for dkk in range(1, n_dkc):
            dgw = int(dk_st[dkk, cv2.CC_STAT_WIDTH])
            dgh = int(dk_st[dkk, cv2.CC_STAT_HEIGHT])
            dga = int(dk_st[dkk, cv2.CC_STAT_AREA])
            if dgw > int(ww * 0.90) and dgh < 25:
                continue
            if dga >= 6:
                dgx, dgy = int(dk_st[dkk, cv2.CC_STAT_LEFT]), int(dk_st[dkk, cv2.CC_STAT_TOP])
                dk_h_seed[dgy : dgy + dgh, dgx : dgx + dgw][dk_lbls[dgy : dgy + dgh, dgx : dgx + dgw] == dkk] = 255
    else:
        dk_h_seed = np.where(dk_h & (cv2.dilate(wh_h.astype(np.uint8), k_h, iterations=1) > 0), np.uint8(255), np.uint8(0))

    dk_h_closed = cv2.morphologyEx(dk_h_seed, cv2.MORPH_CLOSE, k_h)
    dk_h_filled = _fill_mask_holes_cv2(dk_h_closed)
    hollow_int = (dk_h_filled > 0) & (dk_h_closed == 0) & (w_g >= 180) & (w_ch <= 40)
    is_hollow_outlined = (int(np.count_nonzero(dk_h_seed)) >= 40) and (
        verified_white_halo or ((not has_cv_bubbles) and (not use_white_text)) or int(np.count_nonzero(hollow_int)) >= 30
    )

    if is_hollow_outlined:
        wh_rim = wh_h & (cv2.dilate(dk_h_seed, k_h, iterations=1) > 0)
        # On transparent-interior cover titles (`not has_cv_bubbles`), keep transparent sky/wall intact inside
        # huge letters so TELEA inpaints crisp thin strokes instead of blurring huge enclosed sky pockets!
        use_hollow_fill = hollow_int if verified_white_halo else np.zeros_like(hollow_int)
        erase_u8 = cv2.dilate(
            np.where((dk_h_seed > 0) | use_hollow_fill | wh_rim, np.uint8(255), np.uint8(0)),
            _CV2_K5,
            iterations=1,
        )
        if p50 < 145.0:
            fg_rgb = (252, 252, 252)
            stroke_rgb = (16, 16, 16)
            use_white_text = True
        else:
            fg_rgb = (15, 15, 15)
            stroke_rgb = (250, 250, 250)
            use_white_text = False
    elif use_white_text:
        if colored_text_mode:
            text_core = np.where(in_box & (w_g >= max(195.0, p50 + 52.0)), np.uint8(255), np.uint8(0))
        else:
            text_core = np.where(in_box & (w_g >= max(205.0, p50 + 48.0)) & (w_ch <= 62), np.uint8(255), np.uint8(0))
        ink_dil = _fast_dilate_mask_cv2(text_core, kernel_half=5)
        ring = cv2.dilate(ink_dil, _CV2_K5, iterations=1)
        dark_outline = (ring > 0) & in_box & (w_g < min(155.0, max(95.0, p50 + 25.0)))
        erase_u8 = cv2.dilate(np.where((ink_dil > 0) | dark_outline, np.uint8(255), np.uint8(0)), _CV2_K3, iterations=1)
        erase_u8 = cv2.morphologyEx(erase_u8, cv2.MORPH_CLOSE, _CV2_K5)
        fg_rgb = (252, 252, 252)
        stroke_rgb = (16, 16, 16)
    else:
        if colored_text_mode:
            text_core = np.where(in_box & (w_g <= min(115.0, p50 - 45.0)), np.uint8(255), np.uint8(0))
        else:
            dk_e_thr = min(115.0, p50 - 20.0) if verified_white_halo else min(115.0, p50 - 40.0)
            text_core = np.where(in_box & (w_g <= dk_e_thr) & (w_ch <= 70), np.uint8(255), np.uint8(0))
        ink_dil = _fast_dilate_mask_cv2(text_core, kernel_half=5)
        ring = cv2.dilate(ink_dil, _CV2_K5, iterations=1)
        w_out_thr = min(220.0, max(175.0, p50 + 35.0)) if verified_white_halo else max(220.0, p50 + 25.0)
        white_outline = (ring > 0) & in_box & (w_g >= w_out_thr) & (w_ch <= 38)
        erase_u8 = cv2.dilate(np.where((ink_dil > 0) | white_outline, np.uint8(255), np.uint8(0)), _CV2_K3, iterations=1)
        fg_rgb = (15, 15, 15)
        stroke_rgb = (250, 250, 250)

    erase_bool = (erase_u8 > 0) & in_box
    if np.any(erase_bool):
        inp_mask = np.where(erase_bool, np.uint8(255), np.uint8(0))
        inp_scale = min(0.5, 420.0 / float(max(ww, wh)))
        if ww >= 40 and wh >= 40 and inp_scale < 1.0:
            iw, ih = max(16, int(round(ww * inp_scale))), max(16, int(round(wh * inp_scale)))
            sm_bgr = cv2.resize(w_bgr, (iw, ih), interpolation=cv2.INTER_AREA)
            sm_m = np.where(cv2.resize(inp_mask, (iw, ih), interpolation=cv2.INTER_LINEAR) >= 32, np.uint8(255), np.uint8(0))
            sm_inp = cv2.inpaint(sm_bgr, sm_m, 4, cv2.INPAINT_TELEA)
            full_inp = cv2.resize(sm_inp, (ww, wh), interpolation=cv2.INTER_LINEAR)
            w_bgr[erase_bool] = full_inp[erase_bool]
        else:
            full_inp = cv2.inpaint(w_bgr, inp_mask, 4, cv2.INPAINT_TELEA)
            w_bgr[erase_bool] = full_inp[erase_bool]

    bg_after = w_bgr[raw_y1 - wy1 : raw_y2 - wy1, raw_x1 - wx1 : raw_x2 - wx1]
    bg_std_after = float(np.std(bg_after, axis=(0, 1)).mean())
    if bg_std_after > 42.0 and (not is_hollow_outlined):
        scrim_col = (
            np.array([18, 18, 22], dtype=np.float32)
            if use_white_text
            else np.array([248, 248, 252], dtype=np.float32)
        )
        alpha = 0.42 if use_white_text else 0.52
        m_pill = np.zeros((bh, bw), dtype=np.float32)
        rad = max(6, min(18, min(bw, bh) // 5))
        cv2.rectangle(m_pill, (rad, 2), (bw - rad - 1, bh - 3), 1.0, -1)
        cv2.rectangle(m_pill, (2, rad), (bw - 3, bh - rad - 1), 1.0, -1)
        for cx_c, cy_c in ((rad, rad), (bw - rad - 1, rad), (rad, bh - rad - 1), (bw - rad - 1, bh - rad - 1)):
            cv2.circle(m_pill, (cx_c, cy_c), max(1, rad - 2), 1.0, -1)
        m_pill = cv2.GaussianBlur(m_pill, (0, 0), sigmaX=4.0) * alpha
        blended = bg_after.astype(np.float32) * (1.0 - m_pill[:, :, None]) + scrim_col * m_pill[:, :, None]
        img_bgr[raw_y1:raw_y2, raw_x1:raw_x2] = np.clip(blended, 0, 255).astype(np.uint8)

    # v27: Refine Case 4 text placement box:
    # 1) If an overly wide/shifted white-halo box was cleaned (e.g. Page 6 `#7` shifted onto dots/hair),
    #    center the text right over the actual erased glyphs instead of empty/art areas.
    # 2) If a single-column vertical whisper (e.g. `まずっ`, `ゲヘナの…？`, `あとで…`) is narrow,
    #    widen text placement slightly without crossing solid black panel frames!
    tx1, ty1, tx2, ty2 = raw_x1, raw_y1, raw_x2, raw_y2
    if is_hollow_outlined and verified_white_halo and np.any(erase_bool):
        # Compute 2nd-98th percentile erased glyph span (immune to isolated hair/border speckles!)
        eys_e, exs_e = np.nonzero(erase_bool)
        if eys_e.size >= 24:
            ex1_abs = wx1 + int(np.percentile(exs_e, 2))
            ey1_abs = wy1 + int(np.percentile(eys_e, 2))
            ex2_abs = wx1 + int(np.percentile(exs_e, 98)) + 1
            ey2_abs = wy1 + int(np.percentile(eys_e, 98)) + 1
            if (ex2_abs - ex1_abs) >= 16 and (ex2_abs - ex1_abs) < int(bw * 0.75):
                tx1, tx2 = max(raw_x1, ex1_abs - 6), min(raw_x2, ex2_abs + 6)
            if (ey2_abs - ey1_abs) >= 16 and (ey2_abs - ey1_abs) < int(bh * 0.78):
                ty1, ty2 = max(raw_y1, ey1_abs - 4), min(raw_y2, ey2_abs + 4)

    tbw, tbh = tx2 - tx1, ty2 - ty1
    if verified_white_halo and tbw < max(46, int(width * 0.055)) and tbh >= int(tbw * 1.15):
        want_extra = max(10, (max(52, int(width * 0.062)) - tbw) // 2)
        tx1, tx2 = _widen_between_dark_walls(base_gray, tx1, ty1, tx2, ty2, want_extra, tbw)
    elif verified_white_halo and tbh < max(26, int(height * 0.028)) and tbw >= int(tbh * 1.3):
        extra_y = max(4, (max(28, int(height * 0.030)) - tbh) // 2)
        ty1, ty2 = max(4, ty1 - extra_y), min(height - 4, ty2 + extra_y)

    return tx1, ty1, tx2, ty2, fg_rgb, stroke_rgb, (tx1, ty1, tx2, ty2)


def _clean_unmarked_open_bubble_and_measure_box_cv2(
    img_bgr: "np.ndarray",
    base_gray: "np.ndarray",
    raw_x1: int,
    raw_y1: int,
    raw_x2: int,
    raw_y2: int,
    has_cv_bubbles: bool = False,
) -> tuple[int, int, int, int, tuple[int, int, int], tuple[int, int, int], tuple[int, int, int, int]] | None:
    height, width = img_bgr.shape[:2]
    bw, bh = raw_x2 - raw_x1, raw_y2 - raw_y1
    if bw < 8 or bh < 8 or max(bw, bh) < 18:
        return None

    sub_g = base_gray[raw_y1:raw_y2, raw_x1:raw_x2]
    sub_bgr_chk = img_bgr[raw_y1:raw_y2, raw_x1:raw_x2]
    total_px = max(1, sub_g.size)
    median_lum = float(np.median(sub_g))

    ch_band = sub_bgr_chk.max(axis=2) - sub_bgr_chk.min(axis=2)
    mean_chroma = float(ch_band.mean())
    chroma_ratio = float(np.count_nonzero(ch_band >= 28)) / float(total_px)

    def _fallback_case4():
        return _clean_direct_on_art_box_cv2(
            img_bgr, base_gray, raw_x1, raw_y1, raw_x2, raw_y2, has_cv_bubbles=has_cv_bubbles
        )

    # Case 1: Dark speech bubble (strictly achromatic uniform dark background + bright text)
    if median_lum < 125.0:
        if mean_chroma >= 18.0 or chroma_ratio >= 0.18:
            return _fallback_case4()
        s_band = cv2.cvtColor(sub_bgr_chk, cv2.COLOR_BGR2HSV)[:, :, 1]
        if float(s_band.mean()) >= 22.0 or (float(np.count_nonzero(s_band >= 28)) / float(total_px)) >= 0.16:
            return _fallback_case4()
        dark_bgr, bg_lum, bg_std = _sample_dark_bg_bgr_and_lum_cv2(img_bgr, base_gray, raw_x1, raw_y1, raw_x2, raw_y2)
        bright_ratio = float(np.count_nonzero(sub_g >= 195)) / float(total_px)
        if bg_lum > 60 or bg_std > 28.0 or not (0.012 <= bright_ratio <= 0.40):
            return _fallback_case4()

        pad = 6
        wx1, wy1 = max(0, raw_x1 - pad), max(0, raw_y1 - pad)
        wx2, wy2 = min(width, raw_x2 + pad), min(height, raw_y2 + pad)
        sg = base_gray[wy1:wy2, wx1:wx2]
        s_bgr_d = img_bgr[wy1:wy2, wx1:wx2]
        non_chroma_d = _build_true_chroma_art_shield_cv2(s_bgr_d, chroma_thresh=24, is_dark=True)
        diff = np.where(np.abs(sg.astype(np.int16) - bg_lum) > 18, np.uint8(255), np.uint8(0))
        erase_d = _fast_dilate_mask_cv2(diff, kernel_half=3)
        s_bgr_d[(erase_d > 0) & (non_chroma_d > 0)] = dark_bgr
        sc_val = max(0, bg_lum - 20)
        return raw_x1, raw_y1, raw_x2, raw_y2, (250, 250, 250), (sc_val, sc_val, sc_val), (raw_x1, raw_y1, raw_x2, raw_y2)

    is_pastel_open = (mean_chroma >= 18.0 or chroma_ratio >= 0.18)

    # Case 2: Pastel / colored light bubble (`box_2d` fallback for borderless pastel bubbles)
    if is_pastel_open:
        if median_lum < 170.0:
            return _fallback_case4()
        s_band = cv2.cvtColor(sub_bgr_chk, cv2.COLOR_BGR2HSV)[:, :, 1]
        mean_s = float(s_band.mean())
        high_sat_ratio = float(np.count_nonzero(s_band >= 100)) / float(total_px)
        if mean_s >= 85.0 or high_sat_ratio >= 0.30:
            return _fallback_case4()

        light_bool = sub_g >= 170
        light_ratio = float(np.count_nonzero(light_bool)) / float(total_px)
        ink_ratio = float(np.count_nonzero((sub_g < 155) & (ch_band < 36))) / float(total_px)
        if light_ratio < 0.42 or ink_ratio < 0.010:
            return _fallback_case4()
        bg_std = float(np.std(sub_bgr_chk[light_bool], axis=0).mean())
        # v26: On cover/CG pages (0 CV bubbles), require truly uniform pastel background & normal
        # ink density so hollow display text over sky+wall (e.g. `重く、沈む`, bg_std=23.5, ink=0.28)
        # routes to Case 4 stroke-only inpainting instead of smearing the whole box!
        max_bg_std = 32.0 if has_cv_bubbles else 16.0
        # v27: Reject bimodal patterned backgrounds (e.g. blue polka dots mixing pure-white dots/halos
        # with saturated color >= 42) so white-outlined text like Page 6 `#7` routes to Case 4 stroke-only inpaint!
        pure_white_frac = float(np.count_nonzero((sub_g >= 235) & (ch_band <= 18))) / float(total_px)
        sat_color_frac = float(np.count_nonzero(ch_band >= 42)) / float(total_px)
        is_patterned_bg = (pure_white_frac >= 0.15 and sat_color_frac >= 0.12)
        if is_patterned_bg or bg_std > max_bg_std or ((not has_cv_bubbles) and ink_ratio > 0.16):
            return _fallback_case4()

        pad_x, pad_y = 6, 8
        wx1, wy1 = max(0, raw_x1 - pad_x), max(0, raw_y1 - pad_y)
        wx2, wy2 = min(width, raw_x2 + pad_x), min(height, raw_y2 + pad_y)
        sg = base_gray[wy1:wy2, wx1:wx2]
        s_bgr = img_bgr[wy1:wy2, wx1:wx2]
        s_sat = cv2.cvtColor(s_bgr, cv2.COLOR_BGR2HSV)[:, :, 1]

        p_seed = np.where((sg >= 175) & (s_sat < 95), np.uint8(255), np.uint8(0))
        p_zone = _fast_dilate_mask_cv2(p_seed, kernel_half=5)
        erase_bool, bg_bgr = _inpaint_pastel_bubble_region_cv2(s_bgr, sg, p_zone)
        if not np.any(erase_bool):
            return _fallback_case4()
        stroke_rgb = (bg_bgr[2], bg_bgr[1], bg_bgr[0])
        return raw_x1, raw_y1, raw_x2, raw_y2, (15, 15, 15), stroke_rgb, (raw_x1, raw_y1, raw_x2, raw_y2)

    # Case 3: Classic white / light achromatic open bubble
    white_ratio = float(np.count_nonzero(sub_g >= 220)) / float(total_px)
    ink_ratio = float(np.count_nonzero(sub_g < 155)) / float(total_px)
    is_compact_small_oval = (
        bw <= max(85, int(width * 0.095))
        and bh <= max(95, int(height * 0.095))
        and ink_ratio >= 0.015
    )
    # v24: slightly padded tiny white ovals on gray panels (e.g. `くっ`, w_rat=0.27) stay in Case 3!
    min_white_ratio = 0.25 if is_compact_small_oval else 0.38
    if white_ratio < min_white_ratio or ink_ratio < 0.010:
        return _fallback_case4()

    if has_cv_bubbles and bw >= 24 and bh >= 22:
        mx_i, my_i = max(2, int(bw * 0.10)), max(2, int(bh * 0.10))
        inner_g = sub_g[my_i : bh - my_i, mx_i : bw - mx_i]
        inner_ink = np.where(inner_g < 145, np.uint8(255), np.uint8(0))
        in_cc, _, in_st, _ = cv2.connectedComponentsWithStats(inner_ink, connectivity=8)
        # v24: Scale glyph cap to full image resolution so bold display kanji (e.g. `太った。` at 2000px) pass!
        max_gly_dim = max(48, int(max(width, height) * 0.068))
        inner_gly = sum(
            1
            for k_i in range(1, in_cc)
            if (3 <= int(in_st[k_i, cv2.CC_STAT_WIDTH]) <= max_gly_dim and 3 <= int(in_st[k_i, cv2.CC_STAT_HEIGHT]) <= max_gly_dim and int(in_st[k_i, cv2.CC_STAT_AREA]) >= 8)
            or (2 <= int(in_st[k_i, cv2.CC_STAT_WIDTH]) <= 5 and 2 <= int(in_st[k_i, cv2.CC_STAT_HEIGHT]) <= 5 and 4 <= int(in_st[k_i, cv2.CC_STAT_AREA]) <= 16)
        )
        # Small 1-2 character exclamation ovals / clean white panting breaths (`くっ`, `あっ`, `はぁー…っ`)
        # only have 1-2 glyphs inside; keep strict `inner_gly >= 3` on larger boxes to block blank art!
        is_slender_breath_box = (
            white_ratio >= 0.65
            and bw <= max(75, int(width * 0.085))
            and bh <= max(165, int(height * 0.165))
            and ink_ratio >= 0.012
        )
        is_bold_display_white_box = (
            white_ratio >= 0.62
            and ink_ratio >= 0.045
            and inner_gly >= 2
        )
        min_inner_gly = 1 if (is_compact_small_oval or is_slender_breath_box) else (2 if is_bold_display_white_box else 3)
        if inner_gly < min_inner_gly:
            return None

    pad_x, pad_y = 8, 12
    wx1, wy1 = max(0, raw_x1 - pad_x), max(0, raw_y1 - pad_y)
    wx2, wy2 = min(width, raw_x2 + pad_x), min(height, raw_y2 + pad_y)

    sg = base_gray[wy1:wy2, wx1:wx2]
    s_bgr = img_bgr[wy1:wy2, wx1:wx2]
    wh_w, ww_w = sg.shape
    non_chroma = _build_true_chroma_art_shield_cv2(s_bgr, chroma_thresh=30, is_dark=False)

    w_seed = np.where(sg >= 228, np.uint8(255), np.uint8(0))
    w_zone = _fast_dilate_mask_cv2(w_seed, kernel_half=5)

    # Rim / border shield: protect curved bubble borders & panel frames from white-on-white erasure
    rim_shield_c3 = np.zeros_like(sg)
    glyph_only_c3 = np.zeros_like(sg)
    max_stroke_dim_c3 = max(85, int(max(width, height) * 0.095))
    dark_struct_c3 = np.where((sg < 180) & (non_chroma > 0), np.uint8(255), np.uint8(0))
    rn_cc, r_lbls, r_st, _ = cv2.connectedComponentsWithStats(dark_struct_c3, connectivity=8)
    for rk in range(1, rn_cc):
        dgx = int(r_st[rk, cv2.CC_STAT_LEFT])
        dgy = int(r_st[rk, cv2.CC_STAT_TOP])
        dgw = int(r_st[rk, cv2.CC_STAT_WIDTH])
        dgh = int(r_st[rk, cv2.CC_STAT_HEIGHT])
        dga = int(r_st[rk, cv2.CC_STAT_AREA])
        touches_edge = (dgx <= 1 or dgy <= 1 or (dgx + dgw) >= (ww_w - 1) or (dgy + dgh) >= (wh_w - 1))
        fill_r = dga / float(max(1, dgw * dgh))
        is_thin_rim = (dgw >= int(bw * 0.62) or dgh >= int(bh * 0.62)) and fill_r < 0.28
        box = (slice(dgy, dgy + dgh), slice(dgx, dgx + dgw))
        comp_m = r_lbls[box] == rk
        if touches_edge or dgw > max_stroke_dim_c3 or dgh > max_stroke_dim_c3 or is_thin_rim:
            rim_shield_c3[box][comp_m] = 255
        else:
            gcx, gcy = dgx + dgw * 0.5, dgy + dgh * 0.5
            if (
                (raw_x1 - wx1 - 2) <= gcx <= (raw_x2 - wx1 + 2)
                and (raw_y1 - wy1 - 2) <= gcy <= (raw_y2 - wy1 + 2)
                and np.any(w_zone[box][comp_m] > 0)
            ):
                glyph_only_c3[box][comp_m] = 255
    has_rim_c3 = bool(np.any(rim_shield_c3))
    if has_rim_c3:
        rim_shield_c3 = cv2.dilate(rim_shield_c3, _CV2_K5, iterations=1)

    if np.any(glyph_only_c3):
        ink_dil = _fast_dilate_mask_cv2(glyph_only_c3, kernel_half=3)
        erase_bool = (ink_dil > 0) & (non_chroma > 0) & (rim_shield_c3 == 0)
    else:
        ink_m = np.where(sg < 232, np.uint8(255), np.uint8(0))
        ink_dil = _fast_dilate_mask_cv2(ink_m, kernel_half=3)
        erase_bool = (ink_dil > 0) & (w_zone > 0) & (non_chroma > 0) & (rim_shield_c3 == 0)
    if not np.any(erase_bool):
        return _fallback_case4()

    bg_bgr = _sample_light_bg_bgr_cv2(img_bgr, base_gray, raw_x1, raw_y1, raw_x2, raw_y2)
    s_bgr[erase_bool] = bg_bgr
    stroke_rgb = (bg_bgr[2], bg_bgr[1], bg_bgr[0])
    # Snap text placement strictly inside the rim-bounded cleaned interior cavity (even if box_2d drifted!)
    tx1, ty1, tx2, ty2 = raw_x1, raw_y1, raw_x2, raw_y2
    if has_rim_c3:
        w_clean = np.where(((w_seed > 0) | erase_bool) & (rim_shield_c3 == 0), np.uint8(255), np.uint8(0))
        n_wl, w_lbls, _, _ = cv2.connectedComponentsWithStats(w_clean, connectivity=4)
        overlap = np.bincount(w_lbls[erase_bool], minlength=n_wl)
        overlap[0] = 0
        best_wl = int(np.argmax(overlap)) if overlap.max() > 0 else 0
        if best_wl > 0:
            cav = np.where(w_lbls == best_wl, np.uint8(255), np.uint8(0))
            cav_in = cv2.erode(cav, _CV2_K3, iterations=1)
            inscribed_c3 = _largest_inscribed_rect_in_mask_cv2(cav_in if np.any(cav_in) else cav)
            if inscribed_c3 is not None:
                ix1, iy1, ix2, iy2 = inscribed_c3
                if (ix2 - ix1) >= max(16, int(bw * 0.42)) and (iy2 - iy1) >= max(16, int(bh * 0.42)):
                    tx1, ty1 = wx1 + ix1 + 2, wy1 + iy1 + 2
                    tx2, ty2 = wx1 + ix2 - 2, wy1 + iy2 - 2
    elif white_ratio < 0.72:
        w_clean = np.where((w_seed > 0) | erase_bool, np.uint8(255), np.uint8(0))
        w_filled = _fill_mask_holes_cv2(w_clean)
        w_in = cv2.erode(w_filled, _CV2_K3, iterations=1)
        inscribed_c3 = _largest_inscribed_rect_in_mask_cv2(w_in if np.any(w_in) else w_filled)
        if inscribed_c3 is not None:
            ix1, iy1, ix2, iy2 = inscribed_c3
            if (ix2 - ix1) >= max(16, int(bw * 0.42)) and (iy2 - iy1) >= max(16, int(bh * 0.42)):
                tx1, ty1 = wx1 + ix1 + 1, wy1 + iy1 + 1
                tx2, ty2 = wx1 + ix2 - 1, wy1 + iy2 - 1
    return tx1, ty1, tx2, ty2, (15, 15, 15), stroke_rgb, (tx1, ty1, tx2, ty2)


def _run_bubble_step(img_bgr: "np.ndarray", px_box: tuple[int, int, int, int], step, *args, **kwargs):
    """
    Runs one bubble's erase step. On error, restores the pixels around `px_box` and returns None,
    so one bad bubble neither fails the page nor leaves its text erased without a translation.
    """
    height, width = img_bgr.shape[:2]
    x1, y1, x2, y2 = px_box
    # The erase steps may snap outwards by up to about 14% of the page
    mx, my = int(width * 0.15) + 16, int(height * 0.15) + 16
    area = (slice(max(0, y1 - my), min(height, y2 + my)), slice(max(0, x1 - mx), min(width, x2 + mx)))
    backup = img_bgr[area].copy()
    try:
        return step(*args, **kwargs)
    except Exception as e:
        img_bgr[area] = backup
        api_log(f"MangaRender: bubble at {px_box} skipped: {type(e).__name__}: {e}")
        return None


def _render_translated_manga_image_cv2_sync(
    raw_bytes: bytes,
    bubbles: list[dict],
    cv_bubbles: list[dict] | None = None,
    render_stats: dict | None = None,
) -> bytes | None:
    img_bgr, too_large = _decode_page_bgr(raw_bytes)
    if too_large:
        api_log("MangaRender: page is too large to decode, not rendered")
        return None
    if img_bgr is None:
        from manga_pil_fallback import _render_translated_manga_image_pil_sync
        return _render_translated_manga_image_pil_sync(raw_bytes, bubbles, cv_bubbles, render_stats=render_stats)

    base_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    height, width = img_bgr.shape[:2]

    cv_map: dict[int, dict] = {
        int(c["bubble_id"]): c for c in (cv_bubbles or []) if c.get("bubble_id") is not None
    }
    cv_boxes_px: dict[int, tuple[int, int, int, int]] = {}
    has_dark_cv = False
    for cid, c_obj in cv_map.items():
        cy1_n, cx1_n, cy2_n, cx2_n = c_obj["bbox_norm"]
        cv_boxes_px[cid] = (
            max(0, int((cx1_n / 1000.0) * width)),
            max(0, int((cy1_n / 1000.0) * height)),
            min(width, int((cx2_n / 1000.0) * width)),
            min(height, int((cy2_n / 1000.0) * height)),
        )
        if c_obj.get("is_dark"):
            has_dark_cv = True

    white_exclusion_mask: "np.ndarray | None" = None
    if has_dark_cv:
        white_exclusion_mask = np.zeros((height, width), dtype=np.uint8)
        for cid, c_obj in cv_map.items():
            if c_obj.get("is_dark"):
                continue
            bx1, by1, bx2, by2 = cv_boxes_px[cid]
            if (bx2 - bx1) >= 4 and (by2 - by1) >= 4:
                m_src = c_obj.get("mask_np")
                if m_src is not None:
                    m_up = np.where(
                        cv2.resize(m_src, (bx2 - bx1, by2 - by1), interpolation=cv2.INTER_NEAREST) >= 128,
                        np.uint8(255),
                        np.uint8(0),
                    )
                    white_exclusion_mask[by1:by2, bx1:bx2] |= m_up
        if np.any(white_exclusion_mask):
            white_exclusion_mask = cv2.dilate(white_exclusion_mask, _CV2_K5, iterations=1)
        else:
            white_exclusion_mask = None

    prepared_renders: list[list] = []
    used_cv_ids: set[int] = set()
    used_cv_styles: dict[int, tuple[tuple[int, int, int], tuple[int, int, int]]] = {}
    rendered_rects: list[tuple[int, int, int, int]] = []
    rendered_bubble_count = 0

    # Extra entries for one badge that have no box_2d of their own are lettered together
    boxless_texts: dict[int, list[str]] = {}
    for b in bubbles:
        bid = b.get("bubble_id")
        box = b.get("box_2d")
        if bid in cv_map and not (isinstance(box, list) and len(box) == 4):
            tr_txt = _sanitize_text_for_manga_font(b.get("translated_text") or "")
            if tr_txt and tr_txt not in boxless_texts.setdefault(bid, []):
                boxless_texts[bid].append(tr_txt)
    drawn_texts: set[tuple[int, str]] = set()

    # Pass 1: Render all CV-anchored Set-of-Mark bubbles & UI banners/labels
    for b in bubbles:
        bid = b.get("bubble_id")
        tr_txt = _sanitize_text_for_manga_font(b.get("translated_text") or "")
        if not tr_txt or bid is None or bid in used_cv_ids or bid not in cv_map:
            continue

        texts = [tr_txt] + [t for t in boxless_texts.get(bid, []) if t != tr_txt]
        drawn_texts.update((bid, t) for t in texts)
        tr_txt = " ".join(texts)
        other_boxes = [box for cid, box in cv_boxes_px.items() if cid != bid]
        slots = _run_bubble_step(
            img_bgr,
            cv_boxes_px[bid],
            _clean_exact_cv_bubble_and_build_render_slots_cv2,
            img_bgr,
            base_gray,
            cv_map[bid],
            tr_txt,
            other_cv_boxes=other_boxes,
            white_exclusion_mask=white_exclusion_mask,
        )
        if not slots:
            continue
        used_cv_ids.add(bid)
        used_cv_styles[bid] = (slots[0][4], slots[0][5])
        rendered_bubble_count += 1
        for slot in slots:
            prepared_renders.append(slot)
            rendered_rects.append(slot[7])

    # Pass 2: Render unmarked open/borderless bubbles (`bubble_id == None` + `box_2d`)
    for b in bubbles:
        tr_txt = _sanitize_text_for_manga_font(b.get("translated_text") or "")
        if not tr_txt:
            continue
        bid = b.get("bubble_id")
        if bid is not None and (bid, tr_txt) in drawn_texts:
            continue

        box = b.get("box_2d")
        if not (isinstance(box, list) and len(box) == 4):
            continue

        ymin, xmin, ymax, xmax = [float(v) for v in box]
        if ymin > ymax:
            ymin, ymax = ymax, ymin
        if xmin > xmax:
            xmin, xmax = xmax, xmin
        rx1 = max(0, int((xmin / 1000.0) * width))
        ry1 = max(0, int((ymin / 1000.0) * height))
        rx2 = min(width, int((xmax / 1000.0) * width))
        ry2 = min(height, int((ymax / 1000.0) * height))
        area_new = max(1, (rx2 - rx1) * (ry2 - ry1))

        snapped_cv_id = None
        best_ov = 0.0
        for cid, (cx1_p, cy1_p, cx2_p, cy2_p) in cv_boxes_px.items():
            if cid in used_cv_ids:
                continue
            ov_x = max(0, min(rx2, cx2_p) - max(rx1, cx1_p))
            ov_y = max(0, min(ry2, cy2_p) - max(ry1, cy1_p))
            ov_ratio = (ov_x * ov_y) / float(min(area_new, max(1, (cx2_p - cx1_p) * (cy2_p - cy1_p))))
            # A tiny badge inside a large box scores 1.0 above, so it must also cover a fair share of the box
            if ov_ratio >= 0.40 and ov_ratio > best_ov and (ov_x * ov_y) >= area_new * 0.25:
                best_ov = ov_ratio
                snapped_cv_id = cid

        if snapped_cv_id is not None:
            other_boxes = [box for cid, box in cv_boxes_px.items() if cid != snapped_cv_id]
            slots = _run_bubble_step(
                img_bgr,
                cv_boxes_px[snapped_cv_id],
                _clean_exact_cv_bubble_and_build_render_slots_cv2,
                img_bgr,
                base_gray,
                cv_map[snapped_cv_id],
                tr_txt,
                other_cv_boxes=other_boxes,
                white_exclusion_mask=white_exclusion_mask,
            )
            if slots:
                used_cv_ids.add(snapped_cv_id)
                used_cv_styles[snapped_cv_id] = (slots[0][4], slots[0][5])
                rendered_bubble_count += 1
                for slot in slots:
                    prepared_renders.append(slot)
                    rendered_rects.append(slot[7])
                continue

        is_dup = False
        for ex1, ey1, ex2, ey2 in rendered_rects:
            ov_x = max(0, min(rx2, ex2) - max(rx1, ex1))
            ov_y = max(0, min(ry2, ey2) - max(ry1, ey1))
            share_small = (ov_x * ov_y) / float(min(area_new, max(1, (ex2 - ex1) * (ey2 - ey1))))
            if share_small >= 0.45 and (ov_x * ov_y) >= area_new * 0.25:
                is_dup = True
                break
        if is_dup:
            continue

        # Split-lobe safety: if an unanchored box_2d falls inside an already-cleaned CV bubble
        # (e.g. Gemma split a figure-8 double bubble into 2 entries), Pass 1 already erased its
        # ink cleanly with 100% border preservation — place text inside the unused lobe directly!
        split_lobe_placed = False
        for cid in used_cv_ids:
            c_obj_u = cv_map.get(cid)
            if not c_obj_u or c_obj_u.get("is_outlined_text") or c_obj_u.get("is_ui_banner") or c_obj_u.get("is_pastel_label"):
                continue
            cx1_u, cy1_u, cx2_u, cy2_u = cv_boxes_px[cid]
            ov_x_u = max(0, min(rx2, cx2_u) - max(rx1, cx1_u))
            ov_y_u = max(0, min(ry2, cy2_u) - max(ry1, cy1_u))
            if (ov_x_u * ov_y_u) / float(area_new) < 0.45:
                continue
            m_src_u = c_obj_u.get("mask_np")
            cw_u, ch_u = cx2_u - cx1_u, cy2_u - cy1_u
            if m_src_u is None or cw_u < 24 or ch_u < 24:
                continue
            m_full_u = np.where(cv2.resize(m_src_u, (cw_u, ch_u), interpolation=cv2.INTER_LINEAR) >= 128, np.uint8(255), np.uint8(0))
            core_u = cv2.erode(m_full_u, _CV2_K5, iterations=1)
            if not np.any(core_u):
                core_u = m_full_u
            # Subtract already-rendered sibling lobe rects (+4px gap) and intersect with the target lobe box
            for ex1_r, ey1_r, ex2_r, ey2_r in rendered_rects:
                sx1 = max(0, ex1_r - cx1_u - 4)
                sy1 = max(0, ey1_r - cy1_u - 4)
                sx2 = min(cw_u, ex2_r - cx1_u + 4)
                sy2 = min(ch_u, ey2_r - cy1_u + 4)
                if sx2 > sx1 and sy2 > sy1:
                    core_u[sy1:sy2, sx1:sx2] = 0
            lobe_mask = np.zeros_like(core_u)
            bx1_l = max(0, rx1 - cx1_u - 12)
            by1_l = max(0, ry1 - cy1_u - 12)
            bx2_l = min(cw_u, rx2 - cx1_u + 12)
            by2_l = min(ch_u, ry2 - cy1_u + 12)
            if bx2_l > bx1_l and by2_l > by1_l:
                lobe_mask[by1_l:by2_l, bx1_l:bx2_l] = core_u[by1_l:by2_l, bx1_l:bx2_l]
                ins_u = _largest_inscribed_rect_in_mask_cv2(lobe_mask)
                if ins_u is not None and (ins_u[2] - ins_u[0]) >= 24 and (ins_u[3] - ins_u[1]) >= 18:
                    hb_u = (cx1_u + ins_u[0] + 2, cy1_u + ins_u[1] + 2, cx1_u + ins_u[2] - 2, cy1_u + ins_u[3] - 2)
                    fg_u, stroke_u = used_cv_styles.get(cid, ((15, 15, 15), (255, 255, 255)))
                    rendered_bubble_count += 1
                    prepared_renders.append([hb_u[0], hb_u[1], hb_u[2], hb_u[3], fg_u, stroke_u, tr_txt, hb_u])
                    rendered_rects.append(hb_u)
                    split_lobe_placed = True
                    break
        if split_lobe_placed:
            continue

        cleaned_open = _run_bubble_step(
            img_bgr, (rx1, ry1, rx2, ry2), _clean_unmarked_open_bubble_and_measure_box_cv2,
            img_bgr, base_gray, rx1, ry1, rx2, ry2, has_cv_bubbles=bool(cv_map),
        )
        if cleaned_open is None:
            continue
        lx1, ly1, lx2, ly2, fg_text, stroke_col, hard_bounds = cleaned_open
        rendered_bubble_count += 1
        prepared_renders.append([lx1, ly1, lx2, ly2, fg_text, stroke_col, tr_txt, hard_bounds])
        rendered_rects.append(hard_bounds)

    if isinstance(render_stats, dict):
        render_stats["rendered_bubbles"] = rendered_bubble_count
        render_stats["rendered_slots"] = len(prepared_renders)
        render_stats["total_bubbles"] = len(bubbles)

    white_exclusion_mask = None
    if not prepared_renders:
        return None

    prepared_renders = _resolve_box_collisions(prepared_renders, min_gap=6)
    del base_gray

    # Single BGR -> RGB Pillow handoff for crisp Thai/Latin TrueType typesetting
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    del img_bgr
    pil_img = Image.fromarray(img_rgb)
    del img_rgb

    try:
        max_dim = max(width, height)
        max_font_px = max(28, int(max_dim * 0.021))
        draw = ImageDraw.Draw(pil_img)

        for tx1, ty1, tx2, ty2, fg_text, stroke_col, trans_text, _ in prepared_renders:
            box_w = max(18, tx2 - tx1)
            box_h = max(12, ty2 - ty1)
            is_compact_label = (box_h <= 36 and box_w >= int(box_h * 1.4))
            usable_w = max(14, int(box_w * (0.94 if is_compact_label else 0.92)))
            usable_h = max(11, int(box_h * (0.94 if is_compact_label else 0.92)))
            is_thai_text = bool(THAI_CHAR_REGEX.search(trans_text))

            if is_compact_label:
                start_font_size = min(max_font_px, max(16, int(min(box_w * 0.42, box_h * 0.64))))
            else:
                start_font_size = min(max_font_px, max(14, int(min(box_w * 0.42, box_h * 0.36))))

            chosen_font, chosen_lines, line_height, ref_top = _fit_text_binary_search(
                draw, trans_text, usable_w, usable_h, start_font_size, is_thai_text
            )

            total_text_h = line_height * len(chosen_lines)
            curr_y = ty1 + max(0, (box_h - total_text_h) // 2)

            for ln in chosen_lines:
                lw = _measure_text_width(draw, ln, chosen_font)
                lb_left = 0 if _font_needs_latin_fallback(chosen_font) else draw.textbbox((0, 0), ln, font=chosen_font)[0]
                curr_x = tx1 + max(0, (box_w - lw) // 2) - lb_left
                if is_compact_label:
                    s_width = 1
                elif fg_text == (252, 252, 252) or stroke_col == (250, 250, 250):
                    s_width = 3
                else:
                    s_width = 2
                _draw_text_line_safe(
                    draw,
                    (curr_x, curr_y - ref_top),
                    ln,
                    font=chosen_font,
                    fill=fg_text,
                    stroke_width=s_width,
                    stroke_fill=stroke_col,
                )
                curr_y += line_height

        out_io = io.BytesIO()
        pil_img.save(out_io, format="JPEG", quality=MANGA_RENDER_JPEG_QUALITY, optimize=True)
        return out_io.getvalue()
    finally:
        pil_img.close()


def render_translated_manga_image_sync(
    raw_bytes_or_path: bytes | str | os.PathLike,
    bubbles: list[dict],
    cv_bubbles: list[dict] | None = None,
    render_stats: dict | None = None,
) -> bytes | None:
    """
    Renders translated dialogue at FULL ORIGINAL RESOLUTION using vectorized OpenCV + NumPy
    masking when available (accepts either raw `bytes` or a `/tmp` disk path for low-RAM
    streaming), falling back lazily to slim pure-Pillow (`manga_pil_fallback.py`) otherwise.
    """
    raw_bytes = _coerce_image_bytes_sync(raw_bytes_or_path)
    if not raw_bytes or not bubbles:
        return None
    if HAS_CV2:
        return _render_translated_manga_image_cv2_sync(raw_bytes, bubbles, cv_bubbles, render_stats=render_stats)
    from manga_pil_fallback import _render_translated_manga_image_pil_sync
    return _render_translated_manga_image_pil_sync(raw_bytes, bubbles, cv_bubbles, render_stats=render_stats)