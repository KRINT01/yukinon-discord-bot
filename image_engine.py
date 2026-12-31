import os
import io
import re
import time
import base64
from urllib.parse import quote_plus

import aiohttp
import discord

from config import (
    HTTPS,
    CF_ACCOUNT_ID,
    CF_API_TOKEN,
    CF_IMAGE_MODEL,
    GROQ_API_KEY,
    GROQ_CHAT_FALLBACK_MODEL,
    THAI_CHAR_REGEX,
    CAT_TOPIC_REGEX,
    state,
    api_log,
    get_http_session,
)
from persona import normalize_markdown_code_fences
from llm import (
    call_gemma_ai_studio_chat,
    call_cloudflare_gemma_chat,
    call_groq_chat,
)

CODE_FENCE_BLOCK_REGEX = re.compile(r"```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```")
LANG_DEFAULT_EXT = {
    "java": "Solution.java",
    "python": "script.py",
    "py": "script.py",
    "javascript": "index.js",
    "js": "index.js",
    "typescript": "index.ts",
    "ts": "index.ts",
    "tsx": "Component.tsx",
    "jsx": "Component.jsx",
    "sql": "query.sql",
    "plsql": "package.sql",
    "xml": "pom.xml",
    "yaml": "config.yaml",
    "yml": "config.yml",
    "json": "config.json",
    "dockerfile": "Dockerfile",
    "docker": "Dockerfile",
    "bash": "script.sh",
    "sh": "script.sh",
    "powershell": "script.ps1",
    "ps1": "script.ps1",
    "html": "index.html",
    "css": "styles.css",
    "scss": "styles.scss",
    "properties": "application.properties",
    "diff": "changes.diff",
    "patch": "changes.patch",
}
EXPLICIT_FILENAME_COMMENT_REGEX = re.compile(
    r"^(?://|#|--|/\*|<!--)\s*([A-Za-z0-9_.-]+\.(?:java|py|js|ts|tsx|jsx|sql|pls|pkb|pks|xml|yaml|yml|json|sh|ps1|html|css|scss|properties|gradle|md|txt|diff|patch)|Dockerfile|docker-compose\.ya?ml|pom\.xml)\b",
    re.IGNORECASE,
)

_THAI_LEADING_VOWELS = frozenset("เแโใไ")
_THAI_ATTACH_NEXT_CHARS = frozenset("ๆฯ?!.,:;'\"')]-~")


def _is_thai_combining_char(ch: str) -> bool:
    return ("\u0E31" <= ch <= "\u0E3A") or ("\u0E47" <= ch <= "\u0E4E")


def _find_safe_thai_split_index(line: str, max_len: int) -> int:
    """
    Finds a clean split position <= `max_len` that prefers whitespace/punctuation and
    NEVER cuts a Thai syllable cluster before a combining vowel/tone mark (`\u0E31`,
    `\u0E34-\u0E3A`, `\u0E47-\u0E4E`, `ๆ`, `ฯ`) or right after a leading vowel (`เแโใไ`).
    """
    if len(line) <= max_len:
        return len(line)

    # 1. Prefer a natural whitespace boundary in the latter 65% of the window
    split_at = line.rfind(" ", int(max_len * 0.35), max_len)
    if split_at > 0:
        return split_at

    # 2. Otherwise step backward from `max_len` to avoid breaking any Thai cluster or Latin token
    idx = max_len
    min_floor = max(1, max_len - 80)
    while idx > min_floor:
        prev_ch = line[idx - 1]
        next_ch = line[idx]
        if _is_thai_combining_char(next_ch) or next_ch in _THAI_ATTACH_NEXT_CHARS:
            idx -= 1
            continue
        if prev_ch in _THAI_LEADING_VOWELS:
            idx -= 1
            continue
        if prev_ch.isascii() and prev_ch.isalnum() and next_ch.isascii() and next_ch.isalnum():
            idx -= 1
            continue
        break
    return idx if idx > 0 else max_len


# ==============================================================================
# DISCORD SMART CHUNKING & NAMED SOURCE-FILE DELIVERY
# ==============================================================================
def extract_named_code_files(text: str) -> tuple[str, list[discord.File]]:
    text = normalize_markdown_code_fences(text)
    files: list[discord.File] = []
    used_names: set[str] = set()

    def _replace_block(match: re.Match) -> str:
        lang = (match.group(1) or "").strip().lower()
        code_body = match.group(2) or ""
        lines = code_body.splitlines()
        fname = None

        if lines:
            first_line = lines[0].strip()
            m_fn = EXPLICIT_FILENAME_COMMENT_REGEX.match(first_line)
            if m_fn:
                fname = m_fn.group(1)

        if not fname:
            fname = LANG_DEFAULT_EXT.get(lang, f"snippet_{len(files) + 1}.txt")

        base, ext = os.path.splitext(fname)
        candidate = fname
        counter = 2
        while candidate.lower() in used_names:
            candidate = f"{base}_{counter}{ext}" if ext else f"{base}_{counter}"
            counter += 1
        used_names.add(candidate.lower())

        files.append(discord.File(io.StringIO(code_body), filename=candidate))
        return f"📎 **[Attached Source File: `{candidate}`]**"

    summary_text = CODE_FENCE_BLOCK_REGEX.sub(_replace_block, text)
    return summary_text, files[:10]


def _is_empty_code_chunk(chunk_lines: list[str]) -> bool:
    """True when a chunk consists solely of an empty ```lang ... ``` wrapper with zero code lines."""
    non_empty = [ln.strip() for ln in chunk_lines if ln.strip()]
    if not non_empty:
        return True
    if len(non_empty) == 2 and non_empty[0].startswith("```") and non_empty[1] == "```":
        return True
    return False


def split_discord_message_smart(text: str, max_len: int = 1900) -> list[str]:
    """
    Splits long Discord messages cleanly at <= `max_len` chars:
    - Normalizes malformed/inline code fences first so fence parity can NEVER invert across chunks.
    - Never leaves an orphaned opening fence (` ```lang\\n``` `) at the tail of a chunk.
    - Preserves language headers when splitting multi-line code blocks across messages.
    """
    text = normalize_markdown_code_fences(text)
    if len(text) <= 1990:
        return [text]

    lines = text.split("\n")
    chunks: list[str] = []
    current_lines: list[str] = []
    current_len = 0
    in_code_block = False
    code_fence_header = "```"

    def _flush_current(reopen_if_in_code: bool = True):
        nonlocal current_lines, current_len
        if not current_lines:
            return
        if in_code_block:
            # Avoid emitting a trailing empty ```lang\n``` block
            if len(current_lines) == 1 and current_lines[0].strip().startswith("```"):
                current_lines = [code_fence_header] if reopen_if_in_code else []
                current_len = (len(code_fence_header) + 1) if reopen_if_in_code else 0
                return
            current_lines.append("```")
        if not _is_empty_code_chunk(current_lines):
            chunks.append("\n".join(current_lines))
        if in_code_block and reopen_if_in_code:
            current_lines = [code_fence_header]
            current_len = len(code_fence_header) + 1
        else:
            current_lines = []
            current_len = 0

    for line in lines:
        stripped = line.strip()
        is_fence_line = stripped.startswith("```")

        # If an opening code fence lands near the end of a chunk (< 120 chars left),
        # flush BEFORE opening it so the code block begins cleanly in the next message!
        if is_fence_line and not in_code_block and current_lines and (current_len + len(stripped) + 120 > max_len):
            _flush_current(reopen_if_in_code=False)

        if len(line) > max_len:
            _flush_current(reopen_if_in_code=True)
            while len(line) > max_len:
                split_at = _find_safe_thai_split_index(line, max_len)
                part = line[:split_at]
                if in_code_block:
                    chunks.append(f"{code_fence_header}\n{part}\n```")
                else:
                    chunks.append(part)
                line = line[split_at:].lstrip()

        add_len = len(line) + 1
        # Reserve 5 chars for closing "\n```" if currently inside a code block
        effective_limit = (max_len - 5) if in_code_block else max_len
        if current_len + add_len > effective_limit and current_lines:
            # Don't split right before a closing ``` if it can fit within Discord's 1990 ceiling
            if not (is_fence_line and in_code_block and current_len + add_len <= 1980):
                _flush_current(reopen_if_in_code=True)

        current_lines.append(line)
        current_len += add_len

        if is_fence_line:
            if not in_code_block:
                in_code_block = True
                code_fence_header = stripped
            else:
                in_code_block = False
                code_fence_header = "```"

    _flush_current(reopen_if_in_code=False)
    return [c for c in chunks if c.strip()]


async def _send_or_reply(
    target_channel,
    reply_to: discord.Message | None,
    content: str = None,
    file: discord.File = None,
    files: list[discord.File] = None,
):
    kwargs = {"content": content}
    if files:
        kwargs["files"] = files[:10]
    elif file is not None:
        kwargs["file"] = file

    if reply_to is not None:
        try:
            return await reply_to.reply(**kwargs, mention_author=False)
        except Exception:
            # The failed attempt consumed the file streams; rewind before sending again
            for f in kwargs.get("files") or [kwargs.get("file")]:
                if f is not None:
                    f.reset(seek=True)
    return await target_channel.send(**kwargs)


async def send_chunked_response(
    ctx_or_channel, text: str, filename_fallback: str = "output.md", reply_to: discord.Message = None
):
    if not text or not text.strip():
        return
    target_channel = ctx_or_channel.channel if hasattr(ctx_or_channel, "channel") else ctx_or_channel
    if len(text) > 7500:
        summary_text, code_files = extract_named_code_files(text)
        # Above Discord's 10-file cap, fall through to one .md so no code block is lost
        if code_files and len(CODE_FENCE_BLOCK_REGEX.findall(normalize_markdown_code_fences(text))) <= 10:
            chunks = split_discord_message_smart(summary_text, max_len=1900)
            if len(chunks) <= 3:
                for idx, chunk in enumerate(chunks):
                    await _send_or_reply(
                        target_channel,
                        reply_to if idx == 0 else None,
                        content=chunk,
                        files=code_files if idx == len(chunks) - 1 else None,
                    )
                return
            # The .md holds the full text, so it replaces the last source file when at the cap
            code_files = [discord.File(io.StringIO(text), filename=filename_fallback)] + code_files[:9]
            await _send_or_reply(
                target_channel,
                reply_to,
                content="**ข้อความกับโค้ดยาวเกินไป ฉันแยกเป็นไฟล์แนบไว้ให้ด้านล่างแทนนะคะ:**",
                files=code_files,
            )
            return

        await _send_or_reply(
            target_channel,
            reply_to,
            content="**เนื้อหายาวเกินไป ฉันแนบเป็นไฟล์ไว้ให้ด้านล่างนะคะ:**",
            file=discord.File(io.StringIO(text), filename=filename_fallback),
        )
        return
    chunks = split_discord_message_smart(text, max_len=1900)
    for idx, chunk in enumerate(chunks):
        await _send_or_reply(target_channel, reply_to if idx == 0 else None, content=chunk)


# ==============================================================================
# CLOUDFLARE WORKERS AI IMAGE GENERATION (100% FREE NEURONS TIER)
# ==============================================================================
_PICTURE_COUNT = r"([0-9๐-๙]+|หนึ่ง|สอง|สาม|สี่|ห้า|หก|เจ็ด|แปด|เก้า|สิบ|หลาย)"
_EN_COUNT = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|several)"
# How many PICTURES were asked for. Counts of the subject (แมว 3 ตัว) use other counting words and stay.
# shortcut: only a clearly marked request is read; an unsure count stays in the prompt, since cutting
# a real subject is worse than keeping a number
_PICTURE_COUNT_REGEXES = (
    re.compile(
        # 'ขอ', 'สัก' and the like need a space before them: รอยสัก 2 รูป is two tattoos
        rf"\s*(?:ให้|(?<=\s)(?:ขอ|เอา|สัก|อีก|จำนวน))\s*{_PICTURE_COUNT}\s*(?:รูป|ภาพ)"
        rf"(?=(?:\s*(?:ด้วย|เลย|ที(?!่)|นะ|คะ|ค่ะ|ครับ))*\s*[.!?]*$)"
    ),
    re.compile(rf"^(?:ให้\s*)?{_PICTURE_COUNT}\s*(?:รูป|ภาพ)(?=\s|ของ)\s*(?:ของ)?"),
    re.compile(rf"^{_EN_COUNT}\s+(?:pictures|images|drawings)\s+of\s+", re.IGNORECASE),
    re.compile(rf",\s*{_EN_COUNT}\s+(?:pictures|images|drawings)(?:\s+please)?\s*$", re.IGNORECASE),
)
_SEVERAL_PICTURES_NOTE = "-# ฉันวาดได้ทีละรูปนะคะ"


def _strip_picture_count(text: str) -> tuple[str, bool]:
    """Returns the text without the number of pictures, and whether more than one was asked for."""
    several = False
    for regex in _PICTURE_COUNT_REGEXES:
        for match in regex.finditer(text):
            several = several or match.group(1).lower() not in ("1", "๑", "หนึ่ง", "one")
        text = regex.sub("", text).strip()
    return text, several


def _split_image_request(raw_text: str) -> tuple[str, bool]:
    cleaned = raw_text.strip()
    cleaned = re.sub(
        r"^(?:ยูกิโนะ|ยูกิน่อน|บอท)?\s*(?:ช่วย|ลอง|ช่วยลอง|อยากให้|ไหนลอง)?\s*"
        r"(?:วาดรูป|สร้างรูป|เจนรูป|ขอรูป|วาดภาพ|สร้างภาพ|เจนภาพ|"
        r"draw\s+(?:an?\s+|me\s+an?\s+)?(?:image|picture|illustration)\s+(?:of\s+)?|"
        r"generate\s+(?:an?\s+)?(?:image|picture)\s+(?:of\s+)?)\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    cleaned = re.sub(
        r"\s*(?:ให้ดูหน่อย|ให้หน่อย|ดูหน่อย|ให้ที|ให้ดูที|ดูที|หน่อย)?\s*(?:นะคะ|นะครับ|ค่ะ|ครับ|นะ|จ้ะ|จ๊ะ|สิ)?\s*$",
        "",
        cleaned,
    ).strip()
    subject, several = _strip_picture_count(cleaned)
    # A bare count ('วาดรูป 3 รูป') names no subject at all
    return subject or ("ภาพสวยๆ" if cleaned else raw_text.strip()), several


def _clean_conversational_image_prefix(raw_text: str) -> str:
    return _split_image_request(raw_text)[0]


async def translate_prompt_to_english_for_flux(raw_prompt: str, is_anime_style: bool = False) -> str:
    prefix = "2D anime illustration, " if is_anime_style else ""

    t0 = time.monotonic()
    try:
        gtrans_host = "translate." + "googleapis.com"
        gt_url = (
            f"{HTTPS}{gtrans_host}/translate_a/single"
            f"?client=gtx&sl=th&tl=en&dt=t&q={quote_plus(raw_prompt)}"
        )
        session = get_http_session()
        async with session.get(
            gt_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=aiohttp.ClientTimeout(total=10)
        ) as resp:
            if resp.status == 200:
                gt_data = await resp.json(content_type=None)
                translated_segments = [seg[0] for seg in (gt_data[0] or []) if seg and seg[0]]
                en_literal = "".join(translated_segments).strip()
                if en_literal and not THAI_CHAR_REGEX.search(en_literal):
                    api_log(f"Prompt Translate (Tier 1 Google NMT) -> 200 OK ({time.monotonic() - t0:.2f}s)")
                    return f"{prefix}{en_literal}"
    except Exception as e:
        api_log(f"Prompt Translate (Tier 1 Google NMT) -> failed ({type(e).__name__}); fallback to Tier 2")

    strict_sys_msg = (
        "You are a strict, literal Thai-to-English translator. "
        "Translate the user's Thai text into English accurately and faithfully.\n"
        "CRITICAL RULES:\n"
        "1. Translate ONLY the words present in the original Thai text.\n"
        "2. Do NOT add any extra words, adjectives, lighting, furniture, or background details.\n"
        "3. Do NOT change colors or subjects (for example, 'แมวส้ม' means 'orange cat').\n"
        "4. Output ONLY the direct English translation in plain text, with no quotes or explanations."
    )
    trans_messages = [
        {"role": "system", "content": strict_sys_msg},
        {"role": "user", "content": raw_prompt},
    ]

    for gemma_fn, p_label in (
        (call_gemma_ai_studio_chat, "Prompt Translate Tier 2 AI Studio Gemma 4"),
        (call_cloudflare_gemma_chat, "Prompt Translate Tier 2 CF Gemma 4"),
    ):
        try:
            res = await gemma_fn(trans_messages, temperature=0.0, purpose=p_label)
            if res and not THAI_CHAR_REGEX.search(res):
                clean_res = res.strip(' "\'\n\r\t')
                return f"{prefix}{clean_res}"
        except Exception:
            pass

    if GROQ_API_KEY:
        try:
            res = await call_groq_chat(
                trans_messages, GROQ_CHAT_FALLBACK_MODEL, 0.0, is_coding=False, purpose="Prompt Translate Tier 3"
            )
            if res and not THAI_CHAR_REGEX.search(res):
                clean_res = res.strip(' "\'\n\r\t')
                return f"{prefix}{clean_res}"
        except Exception:
            pass

    return raw_prompt


async def generate_image_cloudflare_flux(user_prompt: str) -> tuple[bytes, str, str]:
    if not CF_ACCOUNT_ID or not CF_API_TOKEN:
        raise RuntimeError("Cloudflare credentials (CF_ACCOUNT_ID, CF_API_TOKEN) are not configured")

    raw_p = user_prompt.strip()
    selected_model = CF_IMAGE_MODEL
    mode_tag = "FLUX.1-schnell (8 steps)"
    is_anime_style = False

    lower_p = raw_p.lower()
    if lower_p.startswith(("--hq ", "--phoenix ")):
        selected_model = "@cf/leonardo/phoenix-1.0"
        mode_tag = "Leonardo Phoenix 1.0 (HQ)"
        raw_p = raw_p.split(" ", 1)[1].strip()
    elif lower_p.startswith("--fl2hq "):
        selected_model = "@cf/black-forest-labs/flux-2-klein-9b"
        mode_tag = "FLUX.2 Klein 9B"
        raw_p = raw_p.split(" ", 1)[1].strip()
    elif lower_p.startswith(("--fl2 ", "--flux2 ")):
        selected_model = "@cf/black-forest-labs/flux-2-klein-4b"
        mode_tag = "FLUX.2 Klein 4B"
        raw_p = raw_p.split(" ", 1)[1].strip()
    elif lower_p.startswith("--anime "):
        selected_model = "@cf/black-forest-labs/flux-1-schnell"
        mode_tag = "FLUX.1-schnell (Anime Style)"
        is_anime_style = True
        raw_p = raw_p.split(" ", 1)[1].strip()

    cleaned_subject = _clean_conversational_image_prefix(raw_p)
    english_prompt = cleaned_subject
    if THAI_CHAR_REGEX.search(cleaned_subject) or is_anime_style:
        english_prompt = await translate_prompt_to_english_for_flux(cleaned_subject, is_anime_style=is_anime_style)

    cf_host = "api." + "cloudflare.com"
    cf_url = f"{HTTPS}{cf_host}/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/{selected_model}"
    headers = {"Authorization": f"Bearer {CF_API_TOKEN}"}

    t0 = time.monotonic()
    session = get_http_session()
    req_timeout = aiohttp.ClientTimeout(total=60)
    if "flux-2-" in selected_model:
        form = aiohttp.FormData()
        form.add_field("prompt", english_prompt)
        form.add_field("width", "1024")
        form.add_field("height", "1024")
        req_ctx = session.post(cf_url, headers=headers, data=form, timeout=req_timeout)
    elif "phoenix" in selected_model:
        headers["Content-Type"] = "application/json"
        payload = {
            "prompt": english_prompt,
            "negative_prompt": "blurry, low quality, deformed hands, extra fingers, watermark, bad anatomy",
            "num_steps": 25,
            "guidance": 3.5,
            "width": 1024,
            "height": 1024,
        }
        req_ctx = session.post(cf_url, headers=headers, json=payload, timeout=req_timeout)
    else:
        headers["Content-Type"] = "application/json"
        payload = {"prompt": english_prompt, "steps": 8}
        req_ctx = session.post(cf_url, headers=headers, json=payload, timeout=req_timeout)

    async with req_ctx as resp:
        elapsed = time.monotonic() - t0
        if resp.status != 200:
            err_txt = await resp.text()
            api_log(f"Cloudflare Image -> {selected_model} HTTP {resp.status} ({elapsed:.2f}s)")
            raise RuntimeError(f"Cloudflare Workers AI HTTP {resp.status}: {err_txt[:200]}")

        state.record_provider_call("cloudflare")
        api_log(f"Cloudflare Image -> {selected_model} 200 OK ({elapsed:.2f}s)")
        content_type = (resp.headers.get("Content-Type") or "").lower()
        if "image/" in content_type or "octet-stream" in content_type:
            return await resp.read(), f"[{mode_tag}] {english_prompt}", cleaned_subject

        data = await resp.json()
        b64_img = (data.get("result") or {}).get("image")
        if not b64_img:
            raise RuntimeError("Cloudflare Workers AI did not return an image payload.")
        return base64.b64decode(b64_img), f"[{mode_tag}] {english_prompt}", cleaned_subject


def build_yukino_image_caption(
    subject_text: str, formatted_en_prompt: str, speaker_user=None
) -> str:
    from persona import is_owner_user

    combined = f"{subject_text} {formatted_en_prompt}"
    is_owner_ctx = (speaker_user is None) or is_owner_user(speaker_user)
    req_phrase = "ตามที่นายขอ" if is_owner_ctx else "ตามที่ขอ"
    variant = sum(ord(ch) for ch in (subject_text or "")) % 3

    # The prompt is echoed back, so it must not be able to form an OT record footer
    subject_text = (subject_text or "").replace("[OT_RECORD", "[OT-RECORD")
    formatted_en_prompt = formatted_en_prompt.replace("[OT_RECORD", "[OT-RECORD")
    # Discord rejects messages over 2000 characters
    if len(subject_text or "") > 300:
        subject_text = subject_text[:297] + "..."

    if CAT_TOPIC_REGEX.search(combined):
        is_panda = bool(re.search(r"(แพนซัง|แพนด้า|\bpan-?san\b|\bpanda\b)", combined, re.IGNORECASE))
        fav_item = "แพนซัง" if is_panda else "แมว"
        cat_lines = (
            f"วาดให้{req_phrase}แล้วค่ะ ที่ใส่ใจกว่าปกติหน่อย ไม่ได้เป็นเพราะ{fav_item}หรอกนะ (`{subject_text}`)",
            f"ม-ไม่ได้ตื่นเต้นอะไรนะคะ ก็แค่{fav_item}เองค่ะ (`{subject_text}`)",
            f"เสร็จแล้วค่ะ {fav_item}ตัวนี้... ก็ไม่เลวนะ (`{subject_text}`)",
        )
        return (
            f"{cat_lines[variant]}\n"
            f"-# Prompt: *{formatted_en_prompt[:500]}*"
        )

    normal_lines = (
        f"วาด `{subject_text}` ให้{req_phrase}แล้วค่ะ ลองดูนะคะ",
        f"จัดการวาด `{subject_text}` ให้เรียบร้อยแล้วค่ะ เช็คดูว่าตรงกับที่ต้องการไหมนะคะ",
        f"ได้ภาพ `{subject_text}` ตามที่ระบุแล้วค่ะ",
    )
    return (
        f"{normal_lines[variant]}\n"
        f"-# Prompt: *{formatted_en_prompt[:500]}*"
    )


async def send_generated_image_to_channel(
    channel, prompt_text: str, reply_to: discord.Message = None, speaker_user=None
):
    try:
        img_bytes, en_prompt_tag, clean_subj = await generate_image_cloudflare_flux(prompt_text)
        caption = build_yukino_image_caption(
            clean_subj,
            en_prompt_tag,
            speaker_user=speaker_user or getattr(reply_to, "author", None),
        )
        if _split_image_request(prompt_text)[1]:
            caption = f"{caption}\n{_SEVERAL_PICTURES_NOTE}"
        await _send_or_reply(
            channel,
            reply_to,
            content=caption,
            file=discord.File(io.BytesIO(img_bytes), filename="yukinon_flux.png"),
        )
    except Exception as e:
        api_log(f"Image send failed -> {type(e).__name__}: {str(e)[:200]}")
        await _send_or_reply(channel, reply_to, content="ตอนนี้วาดรูปให้ไม่ได้ชั่วคราวค่ะ ลองใหม่อีกทีนะคะ")


# ==============================================================================
# BACKWARD-COMPATIBLE FACADE RE-EXPORTS (ZERO EDITS REQUIRED IN CALLER MODULES!)
# ==============================================================================
from manga_cv_render import (  # noqa: E402,F401
    HAS_CV2,
    SOM_CV_MAX_DIM,
    render_translated_manga_image_sync,
)
from manga_translator import (  # noqa: E402,F401
    MAX_MANGA_BATCH_PAGES,
    MANGA_BATCH_HEDGE_DELAY_SMALL_SEC,
    MANGA_BATCH_HEDGE_DELAY_LARGE_SEC,
    extract_and_translate_manga_pages_batch,
    extract_and_translate_manga_bubbles,
    process_manga_translation_request,
)