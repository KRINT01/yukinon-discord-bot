import io
import os
import re
import sys
import traceback
import math
import time
import signal
import asyncio
import platform
from datetime import datetime
from zoneinfo import ZoneInfo

import psutil
from aiohttp import web
import discord
from discord.ext import commands, tasks

import config
from config import (
    DISCORD_TOKEN,
    PORT,
    BOOT_TIME,
    CONTAINER_RAM_LIMIT_MB,
    OPENCV_THREADS,
    MANGA_CONCURRENCY,
    VOICE_STT_CONCURRENCY,
    MAX_CACHED_CHANNELS,
    ALLOWED_GUILD_IDS,
    AI_CHANNEL_IDS,
    GROQ_API_KEY,
    GROQ_CODE_MODEL,
    CF_API_TOKEN,
    CF_ACCOUNT_ID,
    CF_IMAGE_MODEL,
    CF_VISION_MODEL,
    CF_VISION_FALLBACK_MODEL,
    CF_DECISION_MODEL,
    CF_CODE_MODEL,
    CF_CHAT_FAST_MODEL,
    GEMINI_API_KEY,
    GEMINI_DECISION_MODEL,
    GEMINI_HEAVY_MODEL,
    GEMINI_CODE_FLASH_MODEL,
    GEMINI_TRANSCRIBE_LIVE_MODEL,
    OPENROUTER_API_KEY,
    OPENROUTER_MANGA_MODEL,
    TTS_PRIMARY_ENGINE,
    TTS_PARADEE_SPEED,
    TTS_PARADEE_PITCH,
    TTS_GOOGLE_PITCH,
    TTS_GOOGLE_SPEED,
    AUDIO_EXTENSIONS,
    IMAGE_EXTENSIONS,
    CUSTOM_EMOJI_REGEX,
    YUKIPEDIA_INTENT_PATTERN,
    MANGA_TRANSLATE_INTENT_PATTERN,
    IMAGE_GEN_INTENT_PATTERN,
    AGENTIC_IMAGE_TAG_REGEX,
    WEATHER_INTENT_PATTERN,
    COMPOUND_CONNECTOR_REGEX,
    MATH_EXPR_CUE_REGEX,
    MEMORY_INLINE_CUE_REGEX,
    OT_INLINE_CUE_REGEX,
    URL_REGEX,
    CODE_AND_LOG_EXTENSIONS,
    STACK_TRACE_SIGNATURE_REGEX,
    intents,
    channel_memory,
    channel_last_attachment,
    voice_wake_word_enabled,
    voice_scribe_sessions,
    state,
    davey,
    api_log,
    begin_turn_trace,
    debug_log,
    handle_debug_command_args,
    get_http_session,
    release_unused_memory,
    load_temp_image_cache,
    save_temp_image_cache,
    prune_stale_attachments,
    close_http_session,
    allow_user_request,
    is_discord_cloudflare_1015,
    format_discord_http_error_brief,
)
from persona import (
    is_owner_user,
    get_current_thai_datetime_str,
    try_instant_datetime_reply,
    should_reply_to_message,
    maybe_react_to_discord_message,
    FAST_SYSTEM_PROMPT,
    CODE_SYSTEM_PROMPT,
    YUKIPEDIA_SYSTEM_PROMPT,
)
from persona_rules import character_name_rule
from user_memory import (
    restore_user_profiles_from_discord,
    backup_user_profiles_to_discord,
    has_dirty_user_profiles,
    resolve_user_mentions_and_build_dossier,
    is_ot_command_text,
    process_ot_request,
    is_memory_command_text,
    process_memory_request,
    memory_notice_without_card,
    build_monthly_ot_summary_markdown,
    _parse_stored_ot_date,
    user_profiles,
    META_KEY,
    user_profile_count,
    is_user_ot_auto_report_enabled,
    get_user_last_ot_report_ym,
    mark_user_ot_report_sent,
)
from search_engine import detect_coding_intent, run_safe_web_search_async
from llm import (
    query_ai_chat,
    orchestrate_message_with_decision_1,
)
from media_context import (
    MAX_BATCH_IMAGES,
    TWITTER_STATUS_URL_REGEX,
    PIXIV_ILLUST_URL_REGEX,
    BSKY_POST_URL_REGEX,
    DIRECT_IMAGE_URL_REGEX,
    extract_all_context,
    resolve_referenced_message,
    get_batch_ocr_encode_params,
    encode_ocr_and_decision_thumb_sync,
    resolve_recent_artifact_recheck_target,
    recheck_image_ocr_verification_async,
)
from image_engine import (
    _send_or_reply,
    send_chunked_response,
    send_generated_image_to_channel,
    process_manga_translation_request,
)
from tts_engine import (
    speak_in_voice_channel,
    unload_paradee_tts,
    has_baked_paradee_model,
)
from voice_engine import (
    HAS_VOICE_RECV,
    voice_recv,
    SilenceGatedVoiceSink,
    is_voice_scribe_active,
    start_voice_scribe_session,
    stop_voice_scribe_session,
    clear_voice_scribe_session,
    register_voice_sink,
    unregister_voice_sink,
    _ACTIVE_VOICE_SINKS,
)
from ui_interactions import (
    CodeReviewActionView,
    OTActionView,
    MemoryActionView,
    build_contextual_suggestion_view,
    parse_ot_record_metadata,
    get_previous_month_info,
    register_app_commands,
    should_attach_interactive_view,
    has_valid_extracted_context,
    is_failure_or_refusal_reply,
    is_dm_user_allowed,
    defuse_ot_markers,
)
from tools import ToolExecutionContext, TOOL_SPECS, eval_math
from discord_tables import format_markdown_tables_for_discord
from reminders import (
    ReminderActionView,
    dispatch_due_reminders,
    is_reminder_command_text,
    process_reminder_request,
)
from unifi_protect import (
    is_protect_configured,
    handle_cam_command,
    cancel_all_protect_peeks,
)
from protect_watcher import (
    handle_watch_command,
    start_protect_watcher,
    stop_protect_watcher,
    get_protect_watcher_health,
)

OT_REPORT_CHANNEL_ID = int(os.getenv("OT_REPORT_CHANNEL_ID", "0") or "0")
RESTORE_WAIT_SEC = 30.0
RATE_LIMIT_NOTICE = "ส่งมาถี่เกินไปแล้วค่ะ เว้นสักครู่แล้วค่อยลองใหม่นะคะ"
DM_NOT_ALLOWED_NOTICE = "ข้อความส่วนตัวเปิดให้เฉพาะสมาชิกของเซิร์ฟเวอร์ที่ได้รับสิทธิ์ค่ะ"


class _HeavyStatusTracker:
    """
    Bundle 2 progressive status message manager for heavy `gemini-4-hydrogen` calls:
    - Posts a temporary status message ONLY if Hydrogen is actually invoked.
    - Edits in place on slow-thinking heartbeat updates (throttled to >= 2.0s).
    - Auto-deletes cleanly before the final response is posted (or on exception).
    """

    def __init__(self, channel, reply_to: discord.Message | None = None):
        self.channel = channel
        self.reply_to = reply_to
        self._msg: discord.Message | None = None
        self._last_edit_ts: float = 0.0

    async def update(self, text: str) -> None:
        if not text or not self.channel:
            return
        now = time.monotonic()
        if self._msg is not None and (now - self._last_edit_ts) < 2.0:
            return
        try:
            if self._msg is None:
                self._msg = await _send_or_reply(self.channel, self.reply_to, content=text)
            else:
                await self._msg.edit(content=text)
            self._last_edit_ts = now
        except Exception:
            pass

    async def cleanup(self) -> None:
        msg = self._msg
        self._msg = None
        if msg is None:
            return
        try:
            await msg.delete()
        except Exception:
            pass


def _looks_like_compound_request(text: str) -> bool:
    """
    Detects multi-intent compound prompts (e.g., weather + math + memory, or search + image gen)
    so they bypass single-intent fast-paths and execute all actions in parallel via Native Function Calling!
    """
    if not text or len(text.strip()) < 14:
        return False
    if not COMPOUND_CONNECTOR_REGEX.search(text):
        return False

    hit_domains = 0
    if WEATHER_INTENT_PATTERN.search(text):
        hit_domains += 1
    if MATH_EXPR_CUE_REGEX.search(text):
        hit_domains += 1
    if MEMORY_INLINE_CUE_REGEX.search(text):
        hit_domains += 1
    if OT_INLINE_CUE_REGEX.search(text):
        hit_domains += 1
    if IMAGE_GEN_INTENT_PATTERN.search(text):
        hit_domains += 1
    if re.search(r"(ข่าว|ราคา|ค้นหา|สรุป|เช็คข้อมูล|\bsearch\b|\bnews\b|\bprice\b)", text, re.IGNORECASE):
        hit_domains += 1
    if is_reminder_command_text(text) or re.search(
        r"(?:เตือน(?:ความจำ)?|ตั้งเตือน|\bremind(?:er)?s?\b)", text, re.IGNORECASE):
        hit_domains += 1
    return hit_domains >= 2


MASS_PING_COOLDOWN_SEC = max(0, int(os.getenv("MASS_PING_COOLDOWN_SEC", "600") or "600"))
_MASS_PING_REQUEST_REGEX = re.compile(
    r"(@everyone|@here|<@&\d+>|แท็กทุกคน|เรียกทุกคน|ปิงทุกคน|"
    r"\b(?:ping|tag|mention)\s+(?:everyone|all|here)\b)",
    re.IGNORECASE,
)
_last_mass_ping_at: dict[int, float] = {}


def _resolve_mass_ping(message: discord.Message, user_text: str, answer: str) -> tuple[discord.AllowedMentions | None, str]:
    """
    Opt-in @everyone/@here/role pings for ONE reply when the user explicitly asked for a ping.
    Mirrors Discord's own rules (both author and bot need `mention_everyone`, or the role must be
    mentionable), checks post-table-formatted length before consuming cooldown, and enforces a
    per-guild cooldown (`MASS_PING_COOLDOWN_SEC`, default 600s) against spam.
    Returns `(allowed_mentions_override_or_None, answer_with_optional_note)`.
    """
    guild = message.guild
    if guild is None or not answer or not _MASS_PING_REQUEST_REGEX.search(user_text or ""):
        return None, answer
    # ASCII lookahead so `@everyoneทุกคน` / `@hereมาดูหน่อย` without a space still matches cleanly
    prose_only = re.sub(r"```[\s\S]*?```|`[^`\n]+`", " ", answer)
    wants_everyone = bool(re.search(r"@(?:everyone|here)(?![A-Za-z0-9_])", prose_only))
    role_ids = {int(r) for r in re.findall(r"<@&(\d+)>", prose_only)}
    if not wants_everyone and not role_ids:
        return None, answer

    # Check post-table-formatted length BEFORE burning cooldown (override only applies to <=1900 single replies)
    formatted_len = len(format_markdown_tables_for_discord(answer)) if len(answer) <= 7500 else len(answer)
    if formatted_len > 1900:
        return None, answer

    perms = message.channel.permissions_for(message.author)
    allow_everyone = wants_everyone and perms.mention_everyone
    roles = [
        r for r in (guild.get_role(rid) for rid in role_ids)
        if r is not None and (r.mentionable or perms.mention_everyone)
    ]
    if not allow_everyone and not roles:
        return None, f"{answer}\n-# (ผู้สั่งไม่มีสิทธิ์แท็กทุกคน/แท็กยศนี้ในห้องนี้ ครั้งนี้เลยไม่ได้ส่งแจ้งเตือนนะคะ)"

    # Also verify the bot itself can ping @everyone/unmentionable roles before consuming cooldown
    bot_member = getattr(guild, "me", None)
    if bot_member is not None:
        bot_perms = message.channel.permissions_for(bot_member)
        bot_can_everyone = allow_everyone and bot_perms.mention_everyone
        bot_roles = [r for r in roles if r.mentionable or bot_perms.mention_everyone]
        if not bot_can_everyone and not bot_roles:
            return None, f"{answer}\n-# (บอทไม่มีสิทธิ์แท็กทุกคน/แท็กยศนี้ในห้องนี้ ครั้งนี้เลยไม่ได้ส่งแจ้งเตือนนะคะ)"
        allow_everyone = bot_can_everyone
        roles = bot_roles

    now = time.monotonic()
    last_ts = _last_mass_ping_at.get(guild.id)
    if last_ts is not None and (now - last_ts) < MASS_PING_COOLDOWN_SEC:
        wait_min = max(1, math.ceil((MASS_PING_COOLDOWN_SEC - (now - last_ts)) / 60))
        return None, f"{answer}\n-# (การแท็กทุกคน/แท็กยศติดคูลดาวน์อีกประมาณ {wait_min} นาที ครั้งนี้เลยไม่ได้ส่งแจ้งเตือนนะคะ)"

    _last_mass_ping_at[guild.id] = now
    return discord.AllowedMentions(everyone=allow_everyone, roles=roles, users=True), answer


def _format_uptime(seconds: int) -> str:
    days, rem = divmod(max(0, int(seconds)), 86400)
    hours, rem = divmod(rem, 3600)
    mins, secs = divmod(rem, 60)
    if days > 0:
        return f"{days}d {hours}h {mins}m {secs}s"
    if hours > 0:
        return f"{hours}h {mins}m {secs}s"
    return f"{mins}m {secs}s"


async def _maybe_recheck_recent_channel_artifact(
    message: discord.Message,
    clean_prompt: str,
    decision_plan: dict | None,
) -> tuple[str, str, dict | None]:
    """
    Delegates re-check intent & newest-artifact routing to `resolve_recent_artifact_recheck_target()`
    (Decision-1 first, live-editable `intent_lexicon` fallback on outages).
    Reloads original image bytes for high-res pixel audit only when the newest artifact is an image.
    """
    if not clean_prompt or not getattr(message, "channel", None):
        return "", "", None
    kind, recent_meta = resolve_recent_artifact_recheck_target(
        clean_prompt, decision_plan, message.channel.id, ttl_sec=1800
    )
    if not kind or not recent_meta:
        return "", "", None
    if kind != "image":
        return "attachment", "", recent_meta
    last_msg_id = int(recent_meta.get("msg_id") or 0)
    if not last_msg_id:
        return "attachment", "", recent_meta
    imgs_list: list[tuple[bytes, str]] = []
    cached = await asyncio.to_thread(load_temp_image_cache, last_msg_id)
    if cached and cached[0]:
        imgs_list = list(cached[0])
    else:
        try:
            src_msg = await message.channel.fetch_message(last_msg_id)
            for att in (src_msg.attachments or []):
                if att.filename.lower().endswith(IMAGE_EXTENSIONS) and att.size <= 10 * 1024 * 1024:
                    raw_b = await att.read()
                    if raw_b:
                        imgs_list.append((raw_b, att.filename))
                        break
            if imgs_list:
                await asyncio.to_thread(save_temp_image_cache, last_msg_id, [(b, fn, "") for b, fn in imgs_list], [])
        except Exception as e:
            api_log(f"ArtifactRecheck -> fetch_message({last_msg_id}) skipped ({type(e).__name__})")
    if not imgs_list:
        return "attachment", "", recent_meta
    prev_reply = ""
    for hist_m in reversed(list(channel_memory.get(message.channel.id) or ())):
        if hist_m.get("role") == "assistant" and hist_m.get("content"):
            prev_reply = str(hist_m["content"])
            break
    audit_out = await recheck_image_ocr_verification_async(
        imgs_list,
        user_query=clean_prompt,
        prev_reply=prev_reply,
        prev_ocr_ctx=str(recent_meta.get("content") or ""),
    )
    if not audit_out:
        return "attachment", "", recent_meta
    img_t = str(recent_meta.get("image_type") or "document_table")
    triage_tag = f"[ImageTriage: type={img_t} | conf=0.95 | has_japanese_dialogue=False]"
    api_log(f"ArtifactRecheck -> re-verified image msg={last_msg_id} (type={img_t}) from original pixels")
    return "image", f"=== Fresh High-Res Image Re-Verification Audit (Ground Truth) ===\n{triage_tag}\n{audit_out}", recent_meta


async def _preload_image_attachments_and_thumb(
    all_msg_atts: list[discord.Attachment],
) -> tuple[dict[int, bytes], list[tuple[str, str]], dict[int, tuple[str, str, bool, int, int]]]:
    """
    Preloads up to 4 image attachments and decodes the first image ONCE via
    `encode_ocr_and_decision_thumb_sync` to produce BOTH the 512px PreRoute thumbnail
    and the OCR-ready JPEG reused directly by `extract_all_context` (zero duplicate decode).
    Supports both `gemini-decision-1` AND Cloudflare `@cf/cloudflare/clef-flash` fallback.
    """
    preloaded: dict[int, bytes] = {}
    all_valid_imgs = [
        a for a in all_msg_atts
        if a.filename.lower().endswith(IMAGE_EXTENSIONS) and a.size <= 8 * 1024 * 1024
    ]
    total_img_count = min(MAX_BATCH_IMAGES, len(all_valid_imgs))
    img_atts = all_valid_imgs[:4]
    for att in img_atts:
        try:
            preloaded[att.id] = await att.read()
        except Exception:
            continue

    low_res_imgs: list[tuple[str, str]] = []
    preencoded_ocr: dict[int, tuple[str, str, bool, int, int]] = {}
    now = time.time()
    has_decision_backend = bool(
        (GEMINI_API_KEY and GEMINI_DECISION_MODEL and now >= state.gemini_decision_cooldown_until)
        or (
            CF_ACCOUNT_ID
            and CF_API_TOKEN
            and CF_DECISION_MODEL
            and now >= getattr(state, "cf_decision_cooldown_until", 0.0)
        )
    )
    if preloaded and has_decision_backend:
        try:
            first_att_id = next(iter(preloaded))
            first_bytes = preloaded[first_att_id]
            ocr_dim, ocr_q, _ = get_batch_ocr_encode_params(max(1, total_img_count))
            ocr_b64, ocr_mime, is_col, b64_thumb = await asyncio.to_thread(
                encode_ocr_and_decision_thumb_sync,
                first_bytes,
                ocr_dim,
                ocr_q,
                512,
                72,
            )
            low_res_imgs.append((b64_thumb, "image/jpeg"))
            preencoded_ocr[first_att_id] = (ocr_b64, ocr_mime, is_col, ocr_dim, ocr_q)
        except Exception:
            pass

    return preloaded, low_res_imgs, preencoded_ocr


def _collect_health_metrics() -> dict:
    prune_stale_attachments()
    now = time.time()
    proc = psutil.Process(os.getpid())
    rss_mb = round(proc.memory_info().rss / (1024 ** 2), 1)
    ram_limit_f = float(CONTAINER_RAM_LIMIT_MB)
    ram_pct = round((rss_mb / ram_limit_f) * 100.0, 1)
    uptime_sec = int(now - BOOT_TIME)

    ws_ping_ms = (
        round(bot.latency * 1000, 1)
        if bot.is_ready() and bot.latency == bot.latency
        else None
    )
    gemini_cd = max(0, int(state.gemini_grounding_cooldown_until - now))
    decision_cd = max(0, int(state.gemini_decision_cooldown_until - now))
    cf_decision_cd = max(0, int(getattr(state, "cf_decision_cooldown_until", 0.0) - now))
    openrouter_cd = max(0, int(getattr(state, "openrouter_manga_cooldown_until", 0.0) - now))
    hydrogen_cd = max(0, int(state.gemini_hydrogen_cooldown_until - now))
    live_stt_cd = max(0, int(state.gemini_transcribe_live_cooldown_until - now))
    paradee_cd = max(0, int(state.paradee_tts_cooldown_until - now))
    cached_files_count = sum(len(q) for q in channel_last_attachment.values())
    active_scribe_count = sum(1 for s in voice_scribe_sessions.values() if s.get("active"))
    telemetry = state.get_telemetry_summary()

    return {
        "status": "ok" if rss_mb < (ram_limit_f * 0.90) else "warning_high_memory",
        "system_time_th": get_current_thai_datetime_str(),
        "uptime_sec": uptime_sec,
        "uptime_human": _format_uptime(uptime_sec),
        "discord": {
            "connected": bot.is_ready(),
            "user": str(bot.user) if bot.user else None,
            "gateway_ping_ms": ws_ping_ms,
            "guilds_count": len(bot.guilds) if bot.is_ready() else 0,
            "active_voice_sessions": len(bot.voice_clients),
            "active_scribe_sessions": active_scribe_count,
            "dave_e2ee_ready": bool(davey is not None and HAS_VOICE_RECV),
            "cf1015_backoff": getattr(bot, "_cf1015_backoff_note", "") or None,
        },
        "memory": {
            "bot_ram_mb": rss_mb,
            "ram_limit_mb": CONTAINER_RAM_LIMIT_MB,
            "render_limit_mb": CONTAINER_RAM_LIMIT_MB,
            "ram_usage_pct": ram_pct,
            "active_chat_channels": len(channel_memory),
            "max_cached_channels": MAX_CACHED_CHANNELS,
            "cached_attachments": cached_files_count,
            "stored_user_profiles": user_profile_count(),
        },
        "runtime_limits": {
            "ram_limit_mb": CONTAINER_RAM_LIMIT_MB,
            "opencv_threads": OPENCV_THREADS,
            "manga_concurrency": MANGA_CONCURRENCY,
            "voice_stt_concurrency": VOICE_STT_CONCURRENCY,
            "max_cached_channels": MAX_CACHED_CHANNELS,
        },
        "telemetry": telemetry,
        "ai_backends": {
            "native_function_calling": True,
            "registered_tools": [s["name"] for s in TOOL_SPECS],
            "code_model": GROQ_CODE_MODEL if GROQ_API_KEY else CF_CODE_MODEL,
            "groq_enabled": bool(GROQ_API_KEY),
            "groq_search_model": state.active_groq_search_model if GROQ_API_KEY else None,
            "groq_vision_model": state.active_groq_vision_model if GROQ_API_KEY else None,
            "openrouter_enabled": bool(OPENROUTER_API_KEY),
            "openrouter_manga_model": OPENROUTER_MANGA_MODEL if OPENROUTER_API_KEY else None,
            "openrouter_manga_cooldown_sec": openrouter_cd,
            "cloudflare_enabled": bool(CF_API_TOKEN and CF_ACCOUNT_ID),
            "cloudflare_decision_model": CF_DECISION_MODEL if CF_API_TOKEN else None,
            "cloudflare_decision_cooldown_sec": cf_decision_cd,
            "cloudflare_image_model": CF_IMAGE_MODEL if CF_API_TOKEN else None,
            "cloudflare_gemma_model": CF_VISION_MODEL if CF_API_TOKEN else None,
            "cloudflare_vision_fallback_model": CF_VISION_FALLBACK_MODEL if CF_API_TOKEN else None,
            "cloudflare_chat_models": [CF_CODE_MODEL, CF_CHAT_FAST_MODEL] if CF_API_TOKEN else [],
            "gemini_enabled": bool(GEMINI_API_KEY),
            "gemini_decision_orchestrator": GEMINI_DECISION_MODEL if GEMINI_API_KEY else None,
            "gemini_decision_cooldown_sec": decision_cd,
            "gemini_heavy_specialist": GEMINI_HEAVY_MODEL if GEMINI_API_KEY else None,
            "gemini_code_flash_model": GEMINI_CODE_FLASH_MODEL if GEMINI_API_KEY else None,
            "gemini_hydrogen_cooldown_sec": hydrogen_cd,
            "gemini_transcribe_live_model": GEMINI_TRANSCRIBE_LIVE_MODEL if GEMINI_API_KEY else None,
            "gemini_transcribe_live_cooldown_sec": live_stt_cd,
            "gemma_active_model": getattr(state, "active_gemma_model", None) if GEMINI_API_KEY else None,
            "gemini_active_model": state.active_gemini_model if GEMINI_API_KEY else None,
            "gemini_grounding_cooldown_sec": gemini_cd,
            "tts_primary_engine": TTS_PRIMARY_ENGINE,
            "tts_active_engine": state.active_tts_engine,
            "tts_paradee_speed": TTS_PARADEE_SPEED,
            "tts_paradee_pitch": TTS_PARADEE_PITCH,
            "tts_paradee_baked": has_baked_paradee_model(),
            "tts_paradee_loaded": state.paradee_tts_loaded,
            "tts_paradee_cooldown_sec": paradee_cd,
            "tts_google_pitch": TTS_GOOGLE_PITCH,
            "tts_google_speed": TTS_GOOGLE_SPEED,
            "unifi_protect_enabled": is_protect_configured(),
            "unifi_protect_watch_running": bool(get_protect_watcher_health().get("running")),
        },
    }


async def handle_root(request: web.Request) -> web.Response:
    m = _collect_health_metrics()
    d = m["discord"]
    mem = m["memory"]
    rl = m["runtime_limits"]
    ai = m["ai_backends"]
    tel = m["telemetry"]
    pc = tel["provider_calls"]

    ping_str = f"{d['gateway_ping_ms']} ms" if d["gateway_ping_ms"] is not None else "N/A"
    gw_status = (
        f"🟢 Connected as <b>{d['user']}</b> ({d['guilds_count']} guilds | Ping: {ping_str})"
        if d["connected"]
        else (f'🟠 {d["cf1015_backoff"]}' if d.get("cf1015_backoff") else "🟡 Connecting to Discord Gateway...")
    )
    gemini_cd_note = f" (Grounding Cooldown: {ai['gemini_grounding_cooldown_sec']}s)" if ai["gemini_grounding_cooldown_sec"] else ""
    if ai["tts_primary_engine"] == "paradee":
        tts_note = (
            f" | TTS: MakHamTTS Paradee INT8 (pitch={ai['tts_paradee_pitch']}, speed={ai['tts_paradee_speed']}x, "
            f"baked={ai['tts_paradee_baked']}, loaded={ai['tts_paradee_loaded']})"
        )
    else:
        tts_note = f" | TTS: Google Yukino (pitch={ai['tts_google_pitch']}, speed={ai['tts_google_speed']}x)"

    html = f"""
    <html>
    <head>
        <meta charset="utf-8">
        <title>Yukinon Discord Bot - System Telemetry</title>
    </head>
    <body style="font-family: system-ui, sans-serif; max-width: 740px; margin: 36px auto; line-height: 1.6; color: #1f2937; padding: 0 16px;">
        <h2>❄️ Yukino Yukinoshita Discord Bot (Decision-1 Orchestrated, Native Tools &amp; Voice Scribe Edition)</h2>
        <p><b>System Time (TH):</b> {m['system_time_th']}</p>
        <p><b>Discord Gateway:</b> {gw_status}</p>
        <p><b>Native Tools:</b> {len(ai['registered_tools'])} active (<code>{', '.join(ai['registered_tools'])}</code>)</p>
        <p><b>Voice &amp; Scribe:</b> {d['active_voice_sessions']} voice session(s), {d['active_scribe_sessions']} active scribe(s) | DAVE Ready: {d['dave_e2ee_ready']} | Live STT: <code>{ai['gemini_transcribe_live_model']}</code>{tts_note}</p>
        <p><b>Container RAM:</b> {mem['bot_ram_mb']} MB / {mem['ram_limit_mb']} MB ({mem['ram_usage_pct']}%) |
           <b>Cached Contexts:</b> {mem['active_chat_channels']}/{mem['max_cached_channels']} chat(s), {mem['cached_attachments']} file(s), {mem['stored_user_profiles']} profile(s)</p>
        <p><b>Runtime Limits:</b> OpenCV <code>{rl['opencv_threads']}</code> thread(s) | Manga Concurrency <code>{rl['manga_concurrency']}</code> | Voice STT Concurrency <code>{rl['voice_stt_concurrency']}</code> | Channel LRU Cap <code>{rl['max_cached_channels']}</code></p>
        <p><b>Runtime Telemetry:</b> Decision-1 <code>{tel['decision_calls']}</code> calls (avg <code>{tel['decision_avg_ms']}ms</code>, errs <code>{tel['decision_errors']}</code>) |
           SearchFilter dropped <code>{tel['search_filter_dropped']}</code> (<code>{tel['search_filter_drop_pct']}%</code>) |
           Gemini Implicit Cache: <code>{tel['gemini_cache_hits']}</code> hit(s), <code>{tel['gemini_cached_tokens_total']:,}</code> tokens</p>
        <p><b>Provider Calls:</b> Flash <code>{pc.get('gemini_flash', 0)}</code> | Hydrogen <code>{pc.get('gemini_hydrogen', 0)}</code> | Gemma <code>{pc.get('gemma_ai_studio', 0)}</code> | Groq <code>{pc.get('groq', 0)}</code> | CF <code>{pc.get('cloudflare', 0)}</code> | OR <code>{pc.get('openrouter', 0)}</code></p>
        <hr style="border: 0; border-top: 1px solid #e5e7eb; margin: 16px 0;">
        <p><b>Google AI Studio:</b> {"Enabled (Orchestrator: <code>" + str(ai['gemini_decision_orchestrator']) + "</code> | Heavy: <code>" + str(ai['gemini_heavy_specialist']) + "</code> | Code Flash: <code>" + str(ai['gemini_code_flash_model']) + "</code> | Live STT: <code>" + str(ai['gemini_transcribe_live_model']) + "</code> | Gemma 4: <code>" + str(ai['gemma_active_model']) + "</code> | Flash-Lite: <code>" + str(ai['gemini_active_model']) + "</code>)" + gemini_cd_note if ai['gemini_enabled'] else "Disabled"}</p>
        <p><b>Cloudflare Workers AI:</b> {"Enabled (Decision Fallback: <code>" + str(ai['cloudflare_decision_model']) + "</code> | Code: <code>" + CF_CODE_MODEL + "</code> | Fast: <code>" + CF_CHAT_FAST_MODEL + "</code> | Vision/Gemma: <code>" + str(ai['cloudflare_gemma_model']) + "</code> | Vision Fallback: <code>" + str(ai['cloudflare_vision_fallback_model']) + "</code> | Image: <code>" + str(ai['cloudflare_image_model']) + "</code>)" if ai['cloudflare_enabled'] else "Disabled"}</p>
        <p><b>Groq LPU Acceleration:</b> {"Enabled (Code: <code>" + GROQ_CODE_MODEL + "</code> | Search: <code>" + str(ai['groq_search_model']) + "</code> | Vision: <code>" + str(ai['groq_vision_model']) + "</code>)" if ai['groq_enabled'] else "Disabled"}</p>
        <p><b>OpenRouter Fallback:</b> {"Enabled (MangaBatch: <code>" + str(ai['openrouter_manga_model']) + "</code>)" if ai['openrouter_enabled'] else "Disabled"}</p>
        <p><b>Uptime:</b> {m['uptime_human']} ({m['uptime_sec']}s)</p>
    </body>
    </html>
    """
    return web.Response(
        text=html,
        content_type="text/html",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


async def handle_healthz(request: web.Request) -> web.Response:
    metrics = _collect_health_metrics()
    return web.json_response(
        metrics,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


async def _resolve_ot_report_dm_channel(uid_str: str, prof: dict):
    """
    Delivers monthly OT reports privately via Direct Message (DM) so each person only sees their own data.
    If DMs are closed (`discord.Forbidden`), falls back to `OT_REPORT_CHANNEL_ID` ONLY for the Owner
    (never leaks another member's private OT log into a public server channel).
    """
    if uid_str.isdigit():
        uid_int = int(uid_str)
        target_user = bot.get_user(uid_int)
        if target_user is None:
            try:
                target_user = await bot.fetch_user(uid_int)
            except Exception:
                target_user = None
        if target_user is not None:
            try:
                return await target_user.create_dm(), True
            except Exception:
                pass
    if prof.get("is_owner") and OT_REPORT_CHANNEL_ID:
        ch = bot.get_channel(OT_REPORT_CHANNEL_ID)
        if ch is not None:
            return ch, False
    return None, False


@tasks.loop(minutes=15)
async def monthly_ot_auto_report_task():
    if not bot.is_ready() or not state.profiles_restored:
        return
    now_th = datetime.now(ZoneInfo("Asia/Bangkok"))
    # Days 2-7 catch up after downtime on day 1; the per-user month mark prevents duplicates
    if now_th.day > 7 or (now_th.day == 1 and now_th.hour < 9):
        return

    prev_year, prev_month, prev_month_label = get_previous_month_info(now_th)
    ym_key = f"{prev_year:04d}-{prev_month:02d}"

    for uid_str, prof in list(user_profiles.items()):
        if uid_str == META_KEY or not isinstance(prof, dict):
            continue
        try:
            await _send_monthly_ot_report(uid_str, prof, prev_year, prev_month, prev_month_label, ym_key)
        except Exception as e:
            api_log(f"OT Auto-Report -> failed uid={uid_str[-4:]} ({type(e).__name__}: {str(e)[:100]})")


async def _send_monthly_ot_report(
    uid_str: str, prof: dict, prev_year: int, prev_month: int, prev_month_label: str, ym_key: str
) -> None:
    if not is_user_ot_auto_report_enabled(prof):
        return
    last_ym = get_user_last_ot_report_ym(prof)
    if last_ym == ym_key:
        return

    ot_logs = prof.get("ot_logs") or []
    has_prev_month_data = any(
        (pk := _parse_stored_ot_date(e.get("date", ""))) is not None
        and pk[0] == prev_year
        and pk[1] == prev_month
        for e in ot_logs
    )
    # Do nothing for users who have no OT entries for the previous month
    if not has_prev_month_data:
        return

    target_channel, is_dm_dest = await _resolve_ot_report_dm_channel(uid_str, prof)
    if not target_channel:
        return

    summary_md = build_monthly_ot_summary_markdown(
        ot_logs, prev_year, prev_month, auto_report_enabled=True
    )
    report_text = f"📅 **[สรุปยอด OT ประจำเดือน{prev_month_label} — รายงานอัตโนมัติต้นเดือน]**\n{summary_md}"
    if len(report_text) <= 7500:
        report_text = format_markdown_tables_for_discord(report_text)

    # At-most-once per user: persisted right before sending so restarts never resend duplicate DMs
    await mark_user_ot_report_sent(uid_str, ym_key)
    try:
        await send_chunked_response(target_channel, report_text)
        api_log(f"OT Auto-Report -> sent {ym_key} to uid={uid_str[-4:]} ({'DM' if is_dm_dest else 'OwnerChannel'})")
    except discord.Forbidden:
        # User closed server DMs: fallback to OT_REPORT_CHANNEL_ID only for Owner; never leak others publicly
        if is_dm_dest and prof.get("is_owner") and OT_REPORT_CHANNEL_ID:
            fallback_ch = bot.get_channel(OT_REPORT_CHANNEL_ID)
            if fallback_ch is not None:
                try:
                    await send_chunked_response(fallback_ch, report_text)
                    api_log(f"OT Auto-Report -> DM closed for owner; sent {ym_key} to OT_REPORT_CHANNEL_ID")
                    return
                except Exception:
                    pass
        api_log(f"OT Auto-Report -> skipped uid={uid_str[-4:]} (DMs disabled)")
    except Exception as e:
        # Transient failure: clear the mark so a later tick retries
        await mark_user_ot_report_sent(uid_str, last_ym)
        api_log(f"OT Auto-Report -> send failed, will retry uid={uid_str[-4:]} ({type(e).__name__})")


@monthly_ot_auto_report_task.error
async def _monthly_ot_auto_report_error(error: BaseException):
    api_log(f"OT Auto-Report -> loop error ({type(error).__name__}); restarting")
    monthly_ot_auto_report_task.restart()


@tasks.loop(seconds=30)
async def reminder_dispatch_task():
    # Waits for the profile restore so reminders loaded from the Discord backup are never missed
    if not bot.is_ready() or not state.profiles_restored:
        return
    try:
        await dispatch_due_reminders(bot)
    except Exception as e:
        api_log(f"Reminder Dispatch -> loop note ({type(e).__name__}: {str(e)[:100]})")


async def _send_reminder_reply(channel, reply_to, author_id: int, reply_text: str, reminder_id: str):
    view = ReminderActionView(author_id, reminder_id) if reminder_id else None
    await _send_response_with_interactive_view(channel, reply_text, view, reply_to=reply_to)


async def _send_memory_response(channel, reply_to, author, reply_text: str, target_uid: str):
    """Delivers memory cards privately via DM when invoked from a guild channel (never leaks publicly)."""
    if not is_owner_user(author):
        await _send_or_reply(channel, reply_to, content=memory_notice_without_card(reply_text))
        return
    mem_view = MemoryActionView(requester_id=author.id, target_uid=target_uid)
    if getattr(reply_to, "guild", None) is None:
        await _send_response_with_interactive_view(channel, reply_text, mem_view, reply_to=reply_to)
        return
    try:
        dm_ch = await author.create_dm()
        await _send_response_with_interactive_view(dm_ch, reply_text, mem_view)
        await _send_or_reply(
            channel,
            reply_to,
            content="-# 🧠 ส่งข้อมูลความจำไปให้ทาง DM ส่วนตัวแล้วค่ะ (หรือใช้ `/memory` เพื่อดูแบบส่วนตัวในห้องนี้ได้เลยนะคะ)",
        )
    except discord.Forbidden:
        await _send_or_reply(
            channel,
            reply_to,
            content="ฉันส่งข้อมูลความจำให้ทาง DM ไม่ได้ค่ะ (ตั้งปิดรับ DM จากเซิร์ฟเวอร์ไว้) ใช้คำสั่ง `/memory` เพื่อดูและแก้ไขแบบส่วนตัวในห้องนี้แทนได้เลยนะคะ",
        )
    except Exception as e:
        api_log(f"MemoryDM -> fallback notice ({type(e).__name__})")
        await _send_or_reply(
            channel,
            reply_to,
            content="ส่งข้อมูลความจำทาง DM ไม่สำเร็จค่ะ ใช้คำสั่ง `/memory` เพื่อดูและแก้ไขแบบส่วนตัวในห้องนี้แทนได้เลยนะคะ",
        )


def _can_control_voice_room(ctx) -> bool:
    """Allows Owner, voice moderators (`move_members`/`manage_channels`), or members currently in the bot's VC."""
    if is_owner_user(ctx.author) or ctx.guild is None:
        return True
    perms = ctx.channel.permissions_for(ctx.author)
    if perms.move_members or perms.manage_channels or perms.administrator:
        return True
    vc = ctx.guild.voice_client
    author_vc = getattr(getattr(ctx.author, "voice", None), "channel", None)
    if vc and vc.is_connected() and getattr(vc, "channel", None) is not None and author_vc == vc.channel:
        return True
    return False


class YukinonBot(commands.Bot):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.web_runner = None
        self._flush_task = None
        self._restore_running = False
        self._restore_done = asyncio.Event()
        self._cf1015_backoff_note = ""
        self._shutdown_event = None
        self._sigterm_registered = False

    async def _flush_state_before_shutdown(self, reason: str = "Shutdown") -> None:
        """
        Flushes dirty `user_profiles.json` to `#yukinon-memory`, then saves any active Voice Scribe
        transcripts, before Render stops the container. Concurrent callers share one flush.
        """
        if self._flush_task is None:
            self._flush_task = asyncio.create_task(self._run_shutdown_flush(reason))
        await asyncio.shield(self._flush_task)

    async def _run_shutdown_flush(self, reason: str) -> None:
        api_log(f"Graceful Shutdown ({reason}) -> flushing dirty user profiles & active Scribe sessions...")
        # No reminder may be dequeued and saved after the final flush
        if reminder_dispatch_task.is_running():
            task = reminder_dispatch_task.get_task()
            reminder_dispatch_task.cancel()
            # Let it requeue and save the unsent reminders; wait() never cancels it a second time
            if task is not None:
                await asyncio.wait({task}, timeout=6.0)

        # 1. Profiles first: Render's grace period is short and this is the only durable copy
        await self._flush_dirty_profiles()

        # 2. Save raw transcripts in parallel (no LLM summary, which would not finish in time)
        active = [gid for gid in list(voice_scribe_sessions.keys()) if is_voice_scribe_active(gid)]
        if active:
            try:
                await asyncio.wait_for(
                    asyncio.gather(
                        *(self._save_scribe_transcript(gid) for gid in active), return_exceptions=True
                    ),
                    timeout=10.0,
                )
            except Exception as e:
                api_log(f"Graceful Shutdown Scribe note: {type(e).__name__}")

        await self._flush_dirty_profiles()

    async def _save_scribe_transcript(self, gid: int) -> None:
        sess = voice_scribe_sessions.get(gid)
        if not sess:
            return
        sink = _ACTIVE_VOICE_SINKS.get(gid)
        if sink is not None:
            try:
                await sink.flush_pending_utterances(timeout_sec=4.0)
            except Exception as e:
                api_log(f"Graceful Shutdown Scribe flush note: {type(e).__name__}")
        sess["stopping"] = True
        entries = sorted(sess.get("entries") or [], key=lambda x: x["ts"])
        channel = sess.get("text_channel")
        if entries and channel is not None:
            transcript = "\n".join(f"[{e['time_str']}] {e['speaker']}: {e['text']}" for e in entries)
            await channel.send(
                "📝 ระบบกำลังรีสตาร์ท จึงหยุดจดและแนบบันทึกคำพูดไว้ให้ค่ะ (ยังไม่ได้สรุป)",
                file=discord.File(io.BytesIO(transcript.encode("utf-8")), filename="scribe_transcript.txt"),
            )
        clear_voice_scribe_session(gid)

    async def _flush_dirty_profiles(self) -> None:
        if has_dirty_user_profiles() and self.is_ready():
            try:
                await asyncio.wait_for(backup_user_profiles_to_discord(force=True), timeout=6.0)
                api_log("Graceful Shutdown -> flushed dirty user_profiles.json to Discord cloud backup.")
            except Exception as e:
                api_log(f"Graceful Shutdown profile flush note: {type(e).__name__}")

    async def _ensure_health_server_started(self):
        """Binds the Render health-check HTTP port and SIGTERM handler once (idempotent)."""
        if self._shutdown_event is None:
            self._shutdown_event = asyncio.Event()
        if self.web_runner is None:
            app = web.Application()
            app.router.add_get("/", handle_root)
            app.router.add_get("/healthz", handle_healthz)
            self.web_runner = web.AppRunner(app, access_log=None)
            await self.web_runner.setup()
            site = web.TCPSite(self.web_runner, "0.0.0.0", PORT)
            await site.start()
            print(f"[Render Web Service Health Server] Listening on 0.0.0.0:{PORT}", flush=True)
        if not self._sigterm_registered:
            self._sigterm_registered = True
            # Register POSIX SIGTERM handler for clean Render redeploy / restart flushes
            try:
                loop = asyncio.get_running_loop()

                def _on_sigterm():
                    if self._shutdown_event is not None:
                        self._shutdown_event.set()
                    if getattr(self, "_sigterm_close_task", None) is not None:
                        return
                    api_log("Received SIGTERM from host — initiating graceful flush & shutdown...")
                    # Keep a strong reference so the shutdown task cannot be garbage-collected mid-flush
                    self._sigterm_close_task = loop.create_task(self.close())

                loop.add_signal_handler(signal.SIGTERM, _on_sigterm)
            except (NotImplementedError, RuntimeError, ValueError):
                pass

    async def login(self, token: str):
        # Bind Render health server BEFORE Discord REST login so a shared-IP Cloudflare 1015
        # cooldown never fails deploy port checks or triggers a tight Render crash loop.
        await self._ensure_health_server_started()
        backoff_schedule = (120, 300, 600)
        attempt = 0
        while True:
            try:
                await super().login(token)
                self._cf1015_backoff_note = ""
                return
            except Exception as e:
                if not is_discord_cloudflare_1015(e):
                    raise
                delay = backoff_schedule[min(attempt, len(backoff_schedule) - 1)]
                attempt += 1
                summary = format_discord_http_error_brief(e)
                self._cf1015_backoff_note = f"{summary} (retrying in {delay}s, attempt #{attempt})"
                api_log(
                    f"Discord Startup Login blocked -> {summary}; "
                    f"holding health server on :{PORT} and retrying in {delay}s (attempt #{attempt})..."
                )
                try:
                    await asyncio.wait_for(self._shutdown_event.wait(), timeout=delay)
                    raise SystemExit(0)
                except asyncio.TimeoutError:
                    if self.is_closed():
                        raise SystemExit(0)

    async def setup_hook(self):
        register_app_commands(self)
        get_http_session()
        await self._ensure_health_server_started()

    async def close(self):
        try:
            await self._flush_state_before_shutdown(reason="SIGTERM/Close")
        except Exception:
            pass
        for gid in list(voice_scribe_sessions.keys()):
            clear_voice_scribe_session(gid)
        unload_paradee_tts(reason="shutdown")
        if monthly_ot_auto_report_task.is_running():
            monthly_ot_auto_report_task.cancel()
        # reminder_dispatch_task is stopped by the flush above; cancelling again would cut its save
        cancel_all_protect_peeks()
        stop_protect_watcher()
        await close_http_session()
        if self.web_runner:
            await self.web_runner.cleanup()
        await super().close()


# Bot-wide safe default: LLM output / echoed user text can never ping @everyone, @here, or roles.
# Explicit user-requested mass pings are opted in per message by `_resolve_mass_ping()` (permission + cooldown).
bot = YukinonBot(
    command_prefix="!",
    intents=intents,
    help_command=None,
    allowed_mentions=discord.AllowedMentions(everyone=False, roles=False, users=True),
)
state.bot = bot


async def _wait_for_profile_restore() -> None:
    """Holds incoming requests until the startup restore ends, so a profile write never races it."""
    if state.profiles_restored or bot.ws is None:
        return
    try:
        await asyncio.wait_for(bot._restore_done.wait(), timeout=RESTORE_WAIT_SEC)
    except asyncio.TimeoutError:
        api_log("Profile restore still running -> handling request anyway")


async def _refuse_request(channel, author, is_dm: bool) -> bool:
    """DM allowlist and per-user rate limit. Sends the notice and returns True when refused."""
    if is_dm and not await is_dm_user_allowed(bot, author):
        await channel.send(DM_NOT_ALLOWED_NOTICE)
        return True
    if not is_owner_user(author) and not allow_user_request(author.id):
        await channel.send(RATE_LIMIT_NOTICE)
        return True
    return False


@bot.check
async def verify_allowed_guild(ctx):
    if ALLOWED_GUILD_IDS and ctx.guild is not None and ctx.guild.id not in ALLOWED_GUILD_IDS:
        await ctx.send("เซิร์ฟเวอร์นี้ยังไม่ได้เปิดสิทธิ์ให้ฉันใช้งานนะคะ")
        return False
    if await _refuse_request(ctx, ctx.author, ctx.guild is None):
        return False
    await _wait_for_profile_restore()
    return True


@bot.event
async def on_command_error(ctx, error):
    if isinstance(error, (commands.CommandNotFound, commands.CheckFailure)):
        return
    if isinstance(error, commands.MissingRequiredArgument):
        await ctx.send(f"ยังพิมพ์ข้อมูลไม่ครบนะคะ (ขาด `{error.param.name}`)")
        return
    if isinstance(error, commands.BadArgument):
        api_log(f"PrefixCommand BadArgument -> {str(error)[:160]}")
        await ctx.send("รูปแบบข้อมูลไม่ถูกต้องนะคะ")
        return
    orig = getattr(error, "original", error)
    cmd_name = getattr(getattr(ctx, "command", None), "name", "unknown")
    api_log(f"PrefixCommand Error (!{cmd_name}) -> {format_discord_http_error_brief(orig)}")
    if is_discord_cloudflare_1015(orig):
        return
    try:
        await ctx.send(f"คำสั่ง `!{cmd_name}` ติดขัดนิดหน่อยค่ะ (`{type(orig).__name__}`) ลองใหม่อีกทีนะคะ")
    except Exception:
        pass


@bot.event
async def on_error(event_method, *args, **kwargs):
    _, exc, _ = sys.exc_info()
    if exc is not None and is_discord_cloudflare_1015(exc):
        api_log(f"Discord Event Error ({event_method}) -> {format_discord_http_error_brief(exc)}")
        return
    traceback.print_exc()


@bot.event
async def on_ready():
    # Guard against Discord gateway reconnects so unsaved in-RAM profile updates are never overwritten!
    if state.profiles_restored:
        api_log("Discord Gateway reconnected (on_ready) -> preserved in-RAM user profiles.")
    elif not bot._restore_running:
        bot._restore_running = True
        try:
            await restore_user_profiles_from_discord(bot)
            state.profiles_restored = True
        except Exception as e:
            # Tasks below still start; they wait for a later on_ready to restore successfully
            api_log(f"Profile restore failed -> {type(e).__name__}: {str(e)[:120]}")
        finally:
            bot._restore_running = False
            bot._restore_done.set()
    if not monthly_ot_auto_report_task.is_running():
        monthly_ot_auto_report_task.start()
    if not reminder_dispatch_task.is_running():
        reminder_dispatch_task.start()
    if is_protect_configured():
        start_protect_watcher(bot)
    print(f"Logged in as {bot.user} on {platform.machine()} at {get_current_thai_datetime_str()}", flush=True)


@bot.event
async def on_voice_state_update(member: discord.Member, before: discord.VoiceState, after: discord.VoiceState):
    """
    1) Registers mid-call joiners into DAVE `_KNOWN_VOICE_USER_IDS` for multi-speaker decryption.
    2) Auto-finalizes & clears in-RAM Voice Scribe sessions if the bot is disconnected OR all humans leave.
    """
    guild = member.guild
    if not guild:
        return
    vc = guild.voice_client

    # Case A: Bot itself was disconnected/kicked from a voice channel
    if bot.user and member.id == bot.user.id:
        if before.channel is not None and after.channel is None:
            if is_voice_scribe_active(guild.id):
                await stop_voice_scribe_session(
                    guild,
                    triggered_by="Disconnect",
                    speak_ack=False,
                    reason="ตัดการเชื่อมต่อจากห้องเสียง",
                )
            else:
                clear_voice_scribe_session(guild.id)
            unregister_voice_sink(guild.id)
        return

    if not vc or not vc.is_connected() or not getattr(vc, "channel", None):
        return

    # Case B: Another human joins the bot's active voice channel -> register for DAVE multi-speaker E2EE
    if not member.bot and after.channel is not None and after.channel.id == vc.channel.id:
        from voice_engine import _KNOWN_VOICE_USER_IDS
        _KNOWN_VOICE_USER_IDS.add(int(member.id))
        return

    # Case C: A human left the bot's active voice channel -> check if room is now empty
    if not member.bot and before.channel is not None and before.channel.id == vc.channel.id:
        if after.channel is None or after.channel.id != vc.channel.id:
            remaining_humans = [m for m in vc.channel.members if not m.bot]
            if not remaining_humans:
                if is_voice_scribe_active(guild.id):
                    await stop_voice_scribe_session(
                        guild,
                        triggered_by="Auto-Leave",
                        speak_ack=False,
                        reason="สมาชิกออกจากห้องเสียงครบทุกคนแล้ว",
                    )
                else:
                    clear_voice_scribe_session(guild.id)
                # The summary can take a while; stay if someone came back meanwhile
                if any(not m.bot for m in vc.channel.members):
                    return
                if hasattr(vc, "stop_listening"):
                    try:
                        vc.stop_listening()
                    except Exception:
                        pass
                unregister_voice_sink(guild.id)
                try:
                    await vc.disconnect(force=True)
                except Exception:
                    pass


async def _send_response_with_interactive_view(
    channel: discord.abc.Messageable,
    answer: str,
    view: discord.ui.View | None,
    reply_to: discord.Message | None = None,
    allowed_mentions: discord.AllowedMentions | None = None,
):
    if not answer or not answer.strip():
        return
    display_answer = format_markdown_tables_for_discord(answer) if len(answer) <= 7500 else answer
    if len(display_answer) <= 1900:
        # `allowed_mentions=None` keeps the bot-wide safe default (no @everyone/@here/role pings)
        sent_msg = None
        if reply_to is not None:
            try:
                sent_msg = await reply_to.reply(
                    display_answer, view=view, mention_author=False, allowed_mentions=allowed_mentions
                )
            except Exception:
                sent_msg = None
        if sent_msg is None:
            sent_msg = await channel.send(display_answer, view=view, allowed_mentions=allowed_mentions)
        if view is not None and hasattr(view, "message"):
            view.message = sent_msg
            view.delete_message_on_timeout = False
        return

    # If formatting expanded an inline message past 7500, let send_chunked_response attach raw Markdown (.md)
    chunk_payload = display_answer if len(display_answer) <= 7500 else answer
    await send_chunked_response(channel, chunk_payload, reply_to=reply_to)
    if view is not None:
        footer_msg = await channel.send("-# ตัวเลือกเพิ่มเติม:", view=view)
        if hasattr(view, "message"):
            view.message = footer_msg
            view.delete_message_on_timeout = True


async def _dispatch_post_tool_side_effects(
    channel,
    message: discord.Message,
    answer: str,
    user_request: str,
    tool_ctx: ToolExecutionContext,
    decision_plan: dict | None = None,
):
    """Executes queued reactions (with Decision-1 tone cues) and FLUX image generations emitted by Native Function Calling."""
    await maybe_react_to_discord_message(
        message,
        raw_llm_output=answer,
        user_text=user_request,
        queued_reactions=tool_ctx.reactions,
        decision_plan=decision_plan,
    )
    for img_prompt in tool_ctx.generated_images[:2]:
        await send_generated_image_to_channel(channel, img_prompt, reply_to=message)


async def process_yukipedia_request(ctx_or_message, raw_prompt: str = ""):
    """
    Unified 'Yukipedia Mode' dispatcher:
    1) If image/link + manga translation requested -> runs Manga Localization.
    2) If image/document/reply attached -> runs OCR/Document extraction + Yukipedia analysis.
    3) Otherwise -> runs Decision-1 first (~250ms) to get calibrated `search_domain`, then runs
       domain-matched Web Search (Jikan/Steam/News RSS/Wikipedia) for sharper Yukipedia answers.
    """
    msg = ctx_or_message.message if hasattr(ctx_or_message, "message") else ctx_or_message
    channel = ctx_or_message.channel
    author = msg.author

    clean_q = re.sub(
        r"^(?:เปิดโหมด|โหมด|ถาม|ค้นหา|ช่วยค้น|เรียก)?\s*(?:yukipedia|ยูกิพีเดีย|ยูคิพีเดีย)\s*[:,-]?\s*",
        "",
        raw_prompt.strip(),
        flags=re.IGNORECASE,
    ).strip()

    ref_msg = await resolve_referenced_message(msg) if msg.reference else None
    all_atts = list(msg.attachments) + (list(ref_msg.attachments) if ref_msg else [])
    has_images = any(a.filename.lower().endswith(IMAGE_EXTENSIONS) for a in all_atts)

    if has_images and MANGA_TRANSLATE_INTENT_PATTERN.search(clean_q):
        await process_manga_translation_request(msg, clean_q)
        return

    begin_turn_trace(getattr(channel, "id", None), clean_q or raw_prompt, kind="yukipedia")
    async with channel.typing():
        extracted_ctx, spoken_clip_text = await extract_all_context(msg)
        effective_query = clean_q or spoken_clip_text

        if not extracted_ctx and ref_msg and ref_msg.content and ref_msg.content.strip():
            extracted_ctx = f"=== ข้อความอ้างอิงที่ต้องการให้ Yukipedia ตรวจสอบ/แปล ===\n{ref_msg.content.strip()}"

        if extracted_ctx and not effective_query:
            effective_query = (
                "อ่านข้อความ แปล และวิเคราะห์รายละเอียดทั้งหมดในฐานะ Yukipedia "
                "พร้อมช่วยดูคำผิดหรือจุดบกพร่องในต้นฉบับให้ด้วย"
            )
        elif not effective_query and not extracted_ctx:
            await _send_or_reply(
                channel,
                msg,
                content=(
                    "หากจะพึ่งพาคลังความรู้ **Yukipedia** ของฉัน ก็บอกหัวข้อที่จะให้ค้นหา "
                    "หรือแนบรูป/เอกสารที่อยากให้ช่วยอ่านและแปลเข้ามาด้วยสิคะ "
                    "(เช่น `!yukipedia สรุปข่าว...` หรือแนบรูปพร้อมพิมพ์ `!yukipedia แปลและตรวจคำผิด` ค่ะ)"
                ),
            )
            return

        dec_plan = await orchestrate_message_with_decision_1(
            effective_query,
            extracted_ctx=extracted_ctx,
            purpose="Yukipedia",
            channel_id=channel.id,
        )
        search_block = ""
        if effective_query and not extracted_ctx:
            yp_domain = (
                str(dec_plan.get("search_domain") or "").strip().lower()
                if (dec_plan and float(dec_plan.get("search_domain_confidence") or 0.0) >= 0.65)
                else None
            )
            search_block = await run_safe_web_search_async(
                effective_query[:180], max_results=5, search_domain=yp_domain
            )

        composed_prompt = effective_query
        if extracted_ctx:
            composed_prompt = f"{composed_prompt}\n\n{extracted_ctx}"
        if search_block:
            composed_prompt = f"{composed_prompt}\n\n{search_block}"

        tool_ctx = ToolExecutionContext(
            channel_id=channel.id,
            guild=msg.guild,
            channel=channel,
            speaker_user=author,
            message=msg,
            mode="general",
        )
        heavy_tracker = _HeavyStatusTracker(channel, reply_to=msg)
        try:
            answer, did_search = await query_ai_chat(
                composed_prompt,
                system_prompt=YUKIPEDIA_SYSTEM_PROMPT,
                mode="general",
                channel_id=channel.id,
                temperature=0.3,
                allow_agentic_search=True,
                has_fresh_attachment=bool(extracted_ctx or search_block),
                speaker_user=author,
                decision_plan=dec_plan,
                tool_ctx=tool_ctx,
                on_heavy_status=heavy_tracker.update,
            )
        finally:
            await heavy_tracker.cleanup()
        answer = defuse_ot_markers(answer, tool_ctx)

        view = (
            build_contextual_suggestion_view(
                channel.id,
                effective_query,
                answer,
                extracted_ctx=extracted_ctx,
                source_message=msg,
                decision_plan=dec_plan,
            )
            # No guide or summary buttons for a subject the search could not find
            if 'status="no_results"' not in search_block and should_attach_interactive_view(
                effective_query,
                answer,
                did_search=bool(did_search or search_block),
                extracted_ctx=extracted_ctx,
                decision_plan=dec_plan,
            )
            else None
        )
        await _send_response_with_interactive_view(channel, answer, view, reply_to=msg)
        await _dispatch_post_tool_side_effects(
            channel, msg, answer, effective_query, tool_ctx, decision_plan=dec_plan
        )


def _own_role_ids(guild) -> set[int]:
    """The bot's integration role shares its name, so members often mention it instead of the user."""
    if guild is None or bot.user is None:
        return set()
    return {r.id for r in guild.roles if r.tags and r.tags.bot_id == bot.user.id}


def _strip_bot_mentions(text: str, own_role_ids: set[int]) -> str:
    patterns = [rf"<@!?{bot.user.id}>"] + [rf"<@&{rid}>" for rid in own_role_ids]
    return re.sub("|".join(patterns), "", text).strip()


@bot.event
async def on_message(message: discord.Message):
    if message.author.bot or (message.guild and ALLOWED_GUILD_IDS and message.guild.id not in ALLOWED_GUILD_IDS):
        return
    if message.content.startswith(bot.command_prefix):
        await bot.process_commands(message)
        return
    is_dm = message.guild is None
    is_ai_chan = message.channel.id in AI_CHANNEL_IDS
    own_role_ids = _own_role_ids(message.guild)
    is_mentioned = bot.user in message.mentions or any(r.id in own_role_ids for r in message.role_mentions)
    is_ot_trigger = is_ot_command_text(
        message.content,
        channel_id=message.channel.id,
        user_id=message.author.id,
    )
    is_mem_trigger = is_memory_command_text(message.content)
    is_rem_trigger = is_reminder_command_text(message.content)

    ref_msg = await resolve_referenced_message(message) if message.reference else None
    is_reply = bool(ref_msg and bot.user and ref_msg.author.id == bot.user.id)
    has_audio = any(a.filename.lower().endswith(AUDIO_EXTENSIONS) for a in message.attachments)
    if not (is_dm or is_ai_chan or is_mentioned or is_reply or is_ot_trigger or is_mem_trigger or is_rem_trigger):
        return
    if await _refuse_request(message.channel, message.author, is_dm):
        return
    await _wait_for_profile_restore()

    clean_prompt = _strip_bot_mentions(message.content, own_role_ids)
    clean_prompt = CUSTOM_EMOJI_REGEX.sub(r":\1:", clean_prompt).strip()

    if not clean_prompt and ref_msg and ref_msg.content and (not bot.user or ref_msg.author.id != bot.user.id):
        inherited = _strip_bot_mentions(ref_msg.content, own_role_ids)
        inherited = CUSTOM_EMOJI_REGEX.sub(r":\1:", inherited).strip()
        if re.match(r"^!(?:manga|translate|tl)\b", inherited, re.IGNORECASE):
            lang_arg = re.sub(r"^!(?:manga|translate|tl)\s*", "", inherited, flags=re.IGNORECASE).strip()
            clean_prompt = f"translate manga {lang_arg}".strip()
        elif re.match(r"^!(?:source|sauce|whatis|วาร์ป)\b", inherited, re.IGNORECASE):
            clean_prompt = (
                re.sub(r"^!(?:source|sauce|whatis|วาร์ป)\s*", "", inherited, flags=re.IGNORECASE).strip()
                or "ช่วยระบุที่มาของภาพนี้อย่างละเอียด"
            )
        else:
            clean_prompt = inherited

    is_compound_prompt = _looks_like_compound_request(clean_prompt)

    # 0A. Pure Single-Intent Persistent User Memory Viewer & Editor (Zero API cost)
    if is_memory_command_text(clean_prompt) and not is_compound_prompt:
        mem_reply, target_uid = await process_memory_request(message, clean_prompt)
        await _send_memory_response(message.channel, message, message.author, mem_reply, target_uid)
        return

    clean_prompt, mentioned_dossier = resolve_user_mentions_and_build_dossier(
        clean_prompt,
        message.guild,
        bot.user.id if bot.user else 0,
        speaker_user=message.author,
    )

    all_msg_atts = list(message.attachments) + (list(ref_msg.attachments) if ref_msg else [])
    has_image_att = any(a.filename.lower().endswith(IMAGE_EXTENSIONS) for a in all_msg_atts)
    has_code_att = any(a.filename.lower().endswith(CODE_AND_LOG_EXTENSIONS) for a in all_msg_atts)
    has_doc_att = any(a.filename.lower().endswith((".pdf", ".docx", ".xlsx")) for a in all_msg_atts)
    has_embedded_media_or_link = (
        bool(message.embeds)
        or bool(ref_msg and ref_msg.embeds)
        or bool(URL_REGEX.search(clean_prompt))
        or bool(ref_msg and URL_REGEX.search(ref_msg.content or ""))
    )

    # 0B. Fast Instant Date/Time Check (Zero API cost)
    if not message.attachments and not message.embeds and not is_compound_prompt:
        instant_dt = try_instant_datetime_reply(clean_prompt)
        if instant_dt:
            channel_memory[message.channel.id].append({"role": "user", "content": clean_prompt})
            channel_memory[message.channel.id].append({"role": "assistant", "content": instant_dt})
            await message.channel.send(instant_dt)
            return

    # 0C. Deterministic Single-Intent Fast-Path Triggers (skipped on compound prompts so Native Tools handle all intents!)
    if not is_compound_prompt:
        if is_ot_command_text(clean_prompt, channel_id=message.channel.id, user_id=message.author.id):
            ot_reply = await process_ot_request(message, clean_prompt)
            rec_date, rec_slot, rec_detail = parse_ot_record_metadata(ot_reply)
            ot_view = (
                OTActionView(message.author.id, rec_date, rec_slot, rec_detail)
                if rec_date and not is_failure_or_refusal_reply(ot_reply)
                else None
            )
            await _send_response_with_interactive_view(message.channel, ot_reply, ot_view, reply_to=message)
            return

        # Deterministic reminder fast path (zero API cost); unparseable times fall through to the
        # LLM, which can ask for the time or call the `manage_reminder` tool.
        if is_reminder_command_text(clean_prompt):
            rem_reply, rem_id = await process_reminder_request(message, clean_prompt, strict=False)
            if rem_reply is not None:
                await _send_reminder_reply(message.channel, message, message.author.id, rem_reply, rem_id)
                return

        if YUKIPEDIA_INTENT_PATTERN.search(clean_prompt):
            await process_yukipedia_request(message, clean_prompt)
            return

        combined_link_text = f"{clean_prompt} {getattr(ref_msg, 'content', '') or ''}"
        has_visual_social_or_img_url = bool(
            TWITTER_STATUS_URL_REGEX.search(combined_link_text)
            or PIXIV_ILLUST_URL_REGEX.search(combined_link_text)
            or BSKY_POST_URL_REGEX.search(combined_link_text)
            or DIRECT_IMAGE_URL_REGEX.search(combined_link_text)
        )
        has_visual_media_for_manga = bool(
            has_image_att
            or has_visual_social_or_img_url
            or any(
                getattr(e, "image", None) and getattr(e.image, "url", None)
                for e in (list(message.embeds) + (list(ref_msg.embeds) if ref_msg else []))
            )
        )
        has_explicit_manga_phrase = bool(
            re.search(
                r"(แปลมังงะ|แปลรูป|แปลภาพ|แปลการ์ตูน|แปลหน้า|\btranslate\b.*?\b(?:manga|manhwa|comic|panel|panels|bubble|bubbles)\b)",
                clean_prompt,
                re.IGNORECASE,
            )
        )
        if has_explicit_manga_phrase or (
            has_visual_media_for_manga
            and (
                MANGA_TRANSLATE_INTENT_PATTERN.search(clean_prompt)
                or re.search(r"(แปล|\btranslate\b|\btl\b)", clean_prompt, re.IGNORECASE)
            )
        ):
            await process_manga_translation_request(message, clean_prompt)
            return

        if not message.attachments and IMAGE_GEN_INTENT_PATTERN.search(clean_prompt):
            async with message.channel.typing():
                await send_generated_image_to_channel(message.channel, clean_prompt, reply_to=message)
            return

    begin_turn_trace(message.channel.id, clean_prompt, kind="chat")
    # 1. Single-Pass vs PreRoute Decision-1 Orchestration (context-aware with last 2 turns of channel_memory!)
    # Bundle 2: When an image is uploaded, PreRoute also evaluates ImageTriage in the SAME pass AND
    # decodes the first image ONCE to produce both the 512px PreRoute thumb & OCR JPEG!
    text_without_urls = URL_REGEX.sub("", clean_prompt).strip()
    is_bare_link_only = bool(has_embedded_media_or_link and not text_without_urls and not all_msg_atts)
    has_ambiguous_action_cue = bool(
        re.search(r"(แปล|วาด|สร้างภาพ|รูป|\bot\b|โอที|จำไว้|ความจำ|โปรไฟล์|translate|draw|remember)", clean_prompt, re.IGNORECASE)
    )
    skip_preroute = (
        is_bare_link_only
        or is_compound_prompt
        or has_code_att
        or has_doc_att
        or (has_embedded_media_or_link and not has_ambiguous_action_cue)
    )

    preloaded_att_bytes, low_res_imgs, preencoded_ocr = (
        await _preload_image_attachments_and_thumb(all_msg_atts)
        if (has_image_att and not skip_preroute)
        else ({}, [], {})
    )
    pre_plan = (
        None
        if skip_preroute
        else await orchestrate_message_with_decision_1(
            clean_prompt,
            has_code_attachment=has_code_att,
            inline_images_b64=low_res_imgs,
            purpose="PreRoute",
            channel_id=message.channel.id,
        )
    )
    pre_route = (pre_plan or {}).get("route", "")
    pre_conf = float((pre_plan or {}).get("route_confidence") or 0.0)
    pre_image_triage = (pre_plan or {}).get("image_triage")

    if pre_route == "ot_log" and pre_conf >= 0.82:
        preloaded_att_bytes.clear()
        preencoded_ocr.clear()
        ot_reply = await process_ot_request(message, clean_prompt)
        rec_date, rec_slot, rec_detail = parse_ot_record_metadata(ot_reply)
        ot_view = (
            OTActionView(message.author.id, rec_date, rec_slot, rec_detail)
            if rec_date and not is_failure_or_refusal_reply(ot_reply)
            else None
        )
        await _send_response_with_interactive_view(message.channel, ot_reply, ot_view, reply_to=message)
        return

    if pre_route == "memory_op" and pre_conf >= 0.80:
        if is_memory_command_text(clean_prompt):
            preloaded_att_bytes.clear()
            preencoded_ocr.clear()
            mem_reply, target_uid = await process_memory_request(message, clean_prompt)
            await _send_memory_response(message.channel, message, message.author, mem_reply, target_uid)
            return
        # Natural phrasing (e.g. "ปกติเธอจำอะไรเกี่ยวกับฉันไว้บ้าง") -> force native `manage_user_memory` tool!
        if isinstance(pre_plan, dict):
            pre_plan = dict(pre_plan)
            pre_plan["needs_tool_use"] = True
            pre_plan["tool_confidence"] = max(float(pre_plan.get("tool_confidence") or 0.0), 0.92)

    if (has_image_att or has_embedded_media_or_link) and pre_route == "manga_translate" and pre_conf >= 0.78:
        preloaded_att_bytes.clear()
        preencoded_ocr.clear()
        await process_manga_translation_request(message, clean_prompt)
        return

    if not message.attachments and pre_route == "image_gen" and pre_conf >= 0.82:
        preloaded_att_bytes.clear()
        preencoded_ocr.clear()
        async with message.channel.typing():
            await send_generated_image_to_channel(message.channel, clean_prompt, reply_to=message)
        return

    async with message.channel.typing():
        extracted_ctx, spoken_clip_text = await extract_all_context(
            message,
            preloaded_attachments=preloaded_att_bytes,
            pre_triage=pre_image_triage,
            preencoded_ocr=preencoded_ocr,
        )
        preloaded_att_bytes.clear()
        preencoded_ocr.clear()

        if is_compound_prompt:
            # Still run Decision-1 once for complexity, tone, guardrails, and passive memory (forcing compound route)
            decision_plan = await orchestrate_message_with_decision_1(
                clean_prompt or spoken_clip_text,
                extracted_ctx=extracted_ctx,
                has_code_attachment=has_code_att,
                purpose="CompoundRoute",
                channel_id=message.channel.id,
            ) or {}
            decision_plan["route"] = "compound"
            decision_plan["route_confidence"] = 0.95
            decision_plan["needs_web_search"] = False
            decision_plan["needs_tool_use"] = True
            decision_plan["tool_confidence"] = 0.99
        else:
            needs_refined_route = (
                pre_plan is None
                or pre_conf < 0.85
                or bool(spoken_clip_text and not clean_prompt)
            )
            if needs_refined_route and (extracted_ctx or spoken_clip_text or skip_preroute):
                decision_plan = await orchestrate_message_with_decision_1(
                    clean_prompt or spoken_clip_text,
                    extracted_ctx=extracted_ctx,
                    has_code_attachment=has_code_att,
                    purpose="Route",
                    channel_id=message.channel.id,
                ) or pre_plan
            else:
                decision_plan = pre_plan

        regex_coder = detect_coding_intent(
            clean_prompt,
            message.attachments,
            message.channel.id,
            extracted_ctx=extracted_ctx,
        )
        dec_route = (decision_plan or {}).get("route", "")
        dec_conf = float((decision_plan or {}).get("route_confidence") or 0.0)

        # Ensure Decision-1 probability-promoted compounds & natural memory_op turns always ship native tools
        if isinstance(decision_plan, dict):
            if dec_route == "compound" and dec_conf >= 0.55:
                decision_plan = dict(decision_plan)
                decision_plan["needs_web_search"] = False
                decision_plan["needs_tool_use"] = True
                decision_plan["tool_confidence"] = max(float(decision_plan.get("tool_confidence") or 0.0), 0.95)
            elif dec_route == "memory_op" and dec_conf >= 0.80:
                decision_plan = dict(decision_plan)
                decision_plan["needs_tool_use"] = True
                decision_plan["tool_confidence"] = max(float(decision_plan.get("tool_confidence") or 0.0), 0.92)

        is_image_recheck_turn = False
        is_artifact_recheck_turn = False
        recheck_artifact_is_code = False
        if (
            not extracted_ctx
            and not has_image_att
            and not has_code_att
            and not has_doc_att
            and not has_embedded_media_or_link
            and clean_prompt
        ):
            recheck_kind, recheck_ctx, _recheck_meta = await _maybe_recheck_recent_channel_artifact(
                message, clean_prompt, decision_plan
            )
            if recheck_kind == "image" and recheck_ctx:
                extracted_ctx = recheck_ctx
                is_image_recheck_turn = True
                is_artifact_recheck_turn = True
                decision_plan = dict(decision_plan or {})
                decision_plan["is_image_recheck"] = True
                decision_plan["is_artifact_recheck"] = True
                decision_plan["needs_web_search"] = False
                decision_plan["search_confidence"] = 0.99
                decision_plan["needs_tool_use"] = False
                decision_plan["tool_confidence"] = 0.95
                decision_plan["attach_buttons"] = False
                decision_plan["buttons_confidence"] = 0.95
            elif recheck_kind == "attachment":
                is_artifact_recheck_turn = True
                recheck_artifact_is_code = bool((_recheck_meta or {}).get("is_code"))
                decision_plan = dict(decision_plan or {})
                decision_plan["is_artifact_recheck"] = True
                decision_plan["needs_web_search"] = False
                decision_plan["search_confidence"] = 0.99
                if not recheck_artifact_is_code:
                    decision_plan["attach_buttons"] = False
                    decision_plan["buttons_confidence"] = 0.95

        has_hard_code_evidence = bool(
            has_code_att
            or "```" in (clean_prompt or "")
            or STACK_TRACE_SIGNATURE_REGEX.search(clean_prompt or "")
            or STACK_TRACE_SIGNATURE_REGEX.search(extracted_ctx or "")
        )
        is_document_table_turn = bool("[ImageTriage: type=document_table" in (extracted_ctx or ""))
        if (is_document_table_turn or is_image_recheck_turn or (is_artifact_recheck_turn and not recheck_artifact_is_code)) and not has_hard_code_evidence:
            # Spreadsheet/document OCR & image re-verification stay in Yukino's natural general mode
            # (prevents Groq Code / gpt-oss-120b 'Root Cause + วิธีแก้' bug-report templates on tables!)
            use_coder = False
        elif dec_route == "code" and dec_conf >= 0.72:
            use_coder = True
        elif dec_route == "compound":
            use_coder = False
        elif dec_route and dec_route != "code" and dec_conf >= 0.72 and not has_hard_code_evidence:
            # Trust confident Decision-1 non-code routing (e.g. game class/build web_search) over ambiguous regex words
            use_coder = False
        else:
            use_coder = regex_coder

        if clean_prompt and not text_without_urls and extracted_ctx:
            if isinstance(decision_plan, dict):
                decision_plan = dict(decision_plan)
                decision_plan["no_tables"] = True
                decision_plan["suppress_social_embeds"] = True
            else:
                decision_plan = {"no_tables": True, "suppress_social_embeds": True}
            is_social_post_link = bool(re.search(r"=== Embedded (?:X \(Twitter\)|Pixiv|Bluesky)", extracted_ctx or ""))
            has_valid_link_ctx = has_valid_extracted_context(extracted_ctx)
            if is_social_post_link:
                user_request = (
                    f"{clean_prompt}\n"
                    "(ผู้ใช้ส่งลิงก์นี้มาให้ เล่าเหตุการณ์และบริบทของโพสต์โดยเชื่อมโยงแคปชัน ชื่อผู้วาด และบทสนทนาในภาพเป็นย่อหน้าสนทนาต่อเนื่อง "
                    f"แปลบทพูดสำคัญให้เป็นธรรมชาติ {character_name_rule()} "
                    "ไม่ต้องวางลิงก์โพสต์ซ้ำ แล้วแทรกความเห็นส่วนตัวสั้นๆ ลงไปอย่างเป็นธรรมชาติโดยไม่ตั้งหัวข้อและไม่จบด้วยคำถามชวนคุย)"
                )
            elif has_valid_link_ctx:
                user_request = (
                    f"{clean_prompt}\n"
                    "(ผู้ใช้ส่งลิงก์เว็บนี้มาให้ สรุปใจความสำคัญและข้อมูลหลักของหน้าเว็บนี้ตามประเภทจริงของหน้า (เช่น บทความ เอกสารเทคนิค/API หรือสื่อสร้างสรรค์ — เฉพาะที่ปรากฏจริงในข้อมูลหน้าเว็บ ผลวิเคราะห์ภาพปก หรือผลการค้นหาที่ตรงกับลิงก์นี้เท่านั้น) "
                    "เป็นย่อหน้าสนทนาต่อเนื่องอย่างเป็นธรรมชาติ ไม่ต้องวางลิงก์ซ้ำ ห้ามเดาหรือแต่งรายละเอียด Endpoint พารามิเตอร์ ชื่อผู้แต่ง หรือเนื้อเรื่องที่ไม่ได้ปรากฏในข้อมูลขึ้นมาเองเด็ดขาด "
                    "และแทรกความเห็นส่วนตัวสั้นๆ ลงไปโดยไม่ตั้งหัวข้อและไม่จบด้วยคำถามชวนคุย)"
                )
            else:
                user_request = (
                    f"{clean_prompt}\n"
                    "(ผู้ใช้ส่งลิงก์เว็บนี้มาให้ แต่ระบบดึงเนื้อหาจากหน้าเว็บโดยตรงไม่สำเร็จ — หากมีข้อมูลจากผลการค้นหาเว็บให้สรุปเฉพาะข้อเท็จจริงที่มีหลักฐานยืนยันเท่านั้น "
                    "หากไม่มีข้อมูลเพียงพอให้บอกตามตรงว่าไม่สามารถดึงรายละเอียดจากหน้าเว็บนี้ได้ ห้ามเดาชื่อผู้แต่งหรือแต่งเนื้อเรื่องจากชื่อ URL ขึ้นมาเองเด็ดขาด)"
                )
        elif clean_prompt or spoken_clip_text:
            user_request = clean_prompt or spoken_clip_text
        elif message.stickers:
            stk_names = ", ".join(s.name for s in message.stickers)
            user_request = f"(ผู้ใช้ส่งสติกเกอร์ `{stk_names}` มาให้ ช่วยตอบโต้หรือแสดงความเห็นสั้นๆ อย่างเป็นธรรมชาติ)"
        elif extracted_ctx:
            if use_coder:
                user_request = "ช่วยตรวจสอบ วิเคราะห์จุดบกพร่องหรือหา Root Cause และสรุปแนวทางแก้ไขสำหรับสิ่งที่แนบมาให้หน่อย"
            else:
                user_request = (
                    "เล่าเหตุการณ์และบทสนทนาที่เห็นในภาพที่แนบมาเป็นย่อหน้าสนทนาต่อเนื่อง แปลบทพูดสำคัญให้เป็นธรรมชาติ "
                    "และแทรกความรู้สึกส่วนตัวต่อฉากนี้ลงไปตรงๆ โดยไม่ตั้งหัวข้อ"
                )
        else:
            user_request = "สวัสดี (ทักทายกลับสั้นๆ อย่างเป็นธรรมชาติ)"

        extra_blocks = "\n\n".join(b for b in (mentioned_dossier, extracted_ctx) if b)
        full_prompt = f"{user_request}\n\n{extra_blocks}" if extra_blocks else user_request
        chat_mode = "code" if use_coder else "general"
        sys_prompt = CODE_SYSTEM_PROMPT if use_coder else FAST_SYSTEM_PROMPT
        debug_log(
            "route",
            "OnMessageDispatch",
            f"mode={chat_mode} use_coder={use_coder} dec={dec_route}({dec_conf:.2f}) bare_link={is_bare_link_only} "
            f"recheck_img={is_image_recheck_turn} recheck_art={is_artifact_recheck_turn} ctx_len={len(extracted_ctx or '')}",
            preview=extracted_ctx or "",
        )

        tool_ctx = ToolExecutionContext(
            channel_id=message.channel.id,
            guild=message.guild,
            channel=message.channel,
            speaker_user=message.author,
            message=message,
            mode=chat_mode,
        )
        heavy_tracker = _HeavyStatusTracker(message.channel, reply_to=message)
        try:
            answer, did_search = await query_ai_chat(
                full_prompt,
                system_prompt=sys_prompt,
                mode=chat_mode,
                channel_id=message.channel.id,
                temperature=0.2 if use_coder else 0.55,
                allow_agentic_search=(not use_coder),
                has_fresh_attachment=bool(extracted_ctx),
                speaker_user=message.author,
                decision_plan=decision_plan,
                tool_ctx=tool_ctx,
                on_heavy_status=heavy_tracker.update,
            )
        finally:
            await heavy_tracker.cleanup()
        answer = defuse_ot_markers(answer, tool_ctx)

        use_reply = should_reply_to_message(
            user_request,
            has_attachments=bool(message.attachments or extracted_ctx or tool_ctx.tools_used),
            decision_plan=decision_plan,
        )
        reply_target = message if use_reply else None

        # Legacy [IMAGE: ...] tag safeguard (for fallback models without native tools)
        img_tag_match = AGENTIC_IMAGE_TAG_REGEX.search(answer)
        if (
            img_tag_match
            and not tool_ctx.generated_images
            and CF_ACCOUNT_ID
            and CF_API_TOKEN
            and re.search(r"(รูป|ภาพ|วาด|เจน|สร้าง|image|picture|draw|art|photo)", clean_prompt, re.IGNORECASE)
        ):
            # Queue the image and keep the text, buttons, reactions and voice reply
            tool_ctx.generated_images.append(img_tag_match.group(1).strip())
            answer = AGENTIC_IMAGE_TAG_REGEX.sub("", answer, count=1).strip()

        action_view = None
        if tool_ctx.reminder_set_id:
            action_view = ReminderActionView(message.author.id, tool_ctx.reminder_set_id)
        elif tool_ctx.ot_reply_meta and not is_failure_or_refusal_reply(answer):
            rec_d, rec_s, rec_det = tool_ctx.ot_reply_meta
            action_view = OTActionView(message.author.id, rec_d, rec_s, rec_det)
        elif (
            tool_ctx.memory_updated_uid
            and (message.guild or is_owner_user(message.author))
            and not is_failure_or_refusal_reply(answer)
            and not tool_ctx.did_search
            and not use_coder
        ):
            action_view = MemoryActionView(requester_id=message.author.id, target_uid=tool_ctx.memory_updated_uid)
        elif should_attach_interactive_view(
            user_request,
            answer,
            use_coder=use_coder,
            did_search=did_search,
            extracted_ctx=extracted_ctx,
            decision_plan=decision_plan,
        ):
            if use_coder:
                action_view = CodeReviewActionView(message.author.id, message.channel.id, user_request, answer)
            else:
                action_view = build_contextual_suggestion_view(
                    message.channel.id,
                    clean_prompt or user_request,
                    answer,
                    extracted_ctx=extracted_ctx,
                    source_message=message,
                    decision_plan=decision_plan,
                )

        mass_ping_mentions, send_answer = _resolve_mass_ping(message, clean_prompt, answer)
        await _send_response_with_interactive_view(
            message.channel, send_answer, action_view, reply_to=reply_target, allowed_mentions=mass_ping_mentions
        )
        await _dispatch_post_tool_side_effects(
            message.channel, message, answer, user_request, tool_ctx, decision_plan=decision_plan
        )
        if has_audio and not use_coder:
            await speak_in_voice_channel(message.guild, answer, fallback_channel=message.channel, speaker_user=message.author)


@bot.command(name="sync")
async def sync_app_commands(ctx, scope: str = "guild"):
    if not is_owner_user(ctx.author):
        await ctx.send("คำสั่งนี้ให้เฉพาะเจ้าของบอทใช้เท่านั้นนะคะ")
        return
    try:
        if scope.strip().lower() == "global":
            synced = await bot.tree.sync()
            await ctx.send(f"❄️ ซิงค์ Slash Commands & Context Menus แบบ **Global** เรียบร้อยแล้วค่ะ (`{len(synced)}` รายการ — อาจใช้เวลาสูงสุด 1 ชม. ในการอัปเดตทุกเซิร์ฟเวอร์)")
        elif ctx.guild:
            bot.tree.copy_global_to(guild=ctx.guild)
            synced = await bot.tree.sync(guild=ctx.guild)
            await ctx.send(f"❄️ ซิงค์ Slash Commands & Context Menus เข้าสู่เซิร์ฟเวอร์ **`{ctx.guild.name}`** ทันทีเรียบร้อยแล้วค่ะ (`{len(synced)}` รายการ)")
        else:
            synced = await bot.tree.sync()
            await ctx.send(f"❄️ ซิงค์ Global Commands เรียบร้อยแล้วค่ะ (`{len(synced)}` รายการ)")
    except Exception as e:
        api_log(f"Command Sync failed -> {format_discord_http_error_brief(e)}")
        await ctx.send(f"ซิงค์คำสั่งติดขัดนิดหน่อยค่ะ (`{type(e).__name__}`)")


_voice_join_locks: dict[int, asyncio.Lock] = {}


def _can_move_voice_bot(ctx) -> bool:
    """Moving the bot needs room control, unless its current room has no humans."""
    vc = ctx.guild.voice_client
    if not vc or not vc.is_connected() or _can_control_voice_room(ctx):
        return True
    return not any(not m.bot for m in vc.channel.members)


async def _connect_bot_to_voice_channel(ctx, target_channel, greet: bool = True):
    """Shared voice connection helper with DAVE E2EE + registered SilenceGatedVoiceSink."""
    async with _voice_join_locks.setdefault(ctx.guild.id, asyncio.Lock()):
        vc = ctx.guild.voice_client
        if vc and vc.is_connected() and vc.channel == target_channel:
            return vc
        return await _connect_voice_locked(ctx, target_channel, greet)


def _start_listening(guild, text_channel, vc, restarts_left: int = 3) -> None:
    """Attaches a fresh voice sink; if the receive loop dies with an error, attaches a new one."""
    sink = SilenceGatedVoiceSink(guild, text_channel, vc=vc)
    register_voice_sink(guild.id, sink)
    loop = asyncio.get_running_loop()

    def _restart():
        if vc.is_connected() and not vc.is_listening():
            _start_listening(guild, text_channel, vc, restarts_left - 1)

    def _after(error=None):
        # Called from the receive thread; a normal stop_listening() passes no error
        if error is None:
            return
        api_log(f"Voice receive stopped -> {type(error).__name__}: {str(error)[:160]}")
        if restarts_left > 0:
            loop.call_soon_threadsafe(loop.call_later, 2.0, _restart)

    vc.listen(sink, after=_after)


async def _connect_voice_locked(ctx, target_channel, greet: bool):
    from voice_engine import _KNOWN_VOICE_USER_IDS
    for m in target_channel.members:
        _KNOWN_VOICE_USER_IDS.add(int(m.id))
    if bot.user:
        _KNOWN_VOICE_USER_IDS.add(int(bot.user.id))

    if ctx.guild.voice_client:
        if is_voice_scribe_active(ctx.guild.id):
            await stop_voice_scribe_session(
                ctx.guild,
                fallback_text_channel=ctx.channel,
                triggered_by=ctx.author.display_name,
                speak_ack=False,
                reason="ย้ายห้องเสียง",
            )
        unregister_voice_sink(ctx.guild.id)
        await ctx.guild.voice_client.disconnect(force=True)
        await asyncio.sleep(0.5)

    vc = (
        await asyncio.wait_for(
            target_channel.connect(cls=voice_recv.VoiceRecvClient, self_deaf=False, self_mute=False),
            timeout=15.0,
        )
        if HAS_VOICE_RECV
        else await asyncio.wait_for(
            target_channel.connect(self_deaf=False, self_mute=False),
            timeout=15.0,
        )
    )

    await asyncio.sleep(1.5)

    if HAS_VOICE_RECV and hasattr(vc, "listen"):
        _start_listening(ctx.guild, ctx.channel, vc)

    conn = getattr(vc, "_connection", None)
    dave_sess = getattr(conn, "dave_session", None)
    print(
        f"[Voice Join] Connected to '{target_channel.name}' "
        f"(discord.py={discord.__version__}, davey={davey is not None}, "
        f"dave_session={dave_sess is not None})",
        flush=True,
    )

    if greet:
        await ctx.send(f"เข้ามาในห้องเสียง `{target_channel.name}` แล้วค่ะ 🎙️")
        await speak_in_voice_channel(
            ctx.guild, "เข้ามาในห้องเสียงแล้วค่ะ ถ้ามีธุระอะไรก็พูดมาได้เลยนะคะ"
        )
    return vc


@bot.command(name="join")
async def join_voice(ctx):
    if not ctx.guild:
        await ctx.send("คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์ที่มีห้องเสียงค่ะ")
        return
    if not getattr(ctx.author, "voice", None) or not ctx.author.voice.channel:
        await ctx.send("ต้องเข้าไปอยู่ในห้องเสียงก่อนนะคะ ถึงจะเรียกฉันเข้าไปได้")
        return
    target_channel = ctx.author.voice.channel
    vc = ctx.guild.voice_client
    if vc and vc.is_connected() and vc.channel == target_channel:
        await ctx.send("ฉันอยู่ในห้องเสียงนี้แล้วค่ะ")
        return
    if not _can_move_voice_bot(ctx):
        await ctx.send("ตอนนี้ฉันอยู่อีกห้องที่มีคนใช้อยู่ค่ะ ต้องมีสิทธิ์จัดการห้องเสียงถึงจะย้ายฉันได้นะคะ")
        return
    print(f"[Voice Join] Command invoked by {ctx.author} for channel '{target_channel.name}'", flush=True)
    try:
        await _connect_bot_to_voice_channel(ctx, target_channel, greet=True)
    except Exception as e:
        print(f"[Voice Join Error] {type(e).__name__}: {e}", flush=True)
        await ctx.send(
            "เข้าห้องเสียงไม่ได้ชั่วคราวค่ะ "
            "แต่ยังส่งไฟล์เสียงในแชทให้ฉันตอบกลับได้ตามปกตินะคะ"
        )


@bot.command(name="scribe", aliases=["จดประชุม", "จดบันทึก", "สรุปเสียง", "meeting", "notes"])
async def scribe_command(ctx, *, args: str = ""):
    """
    Starts (or stops if arg is 'stop'/'หยุด'/'สรุป') passive multi-speaker Voice Scribe mode.
    Auto-joins the caller's voice channel if the bot is not connected yet.
    """
    if not ctx.guild:
        await ctx.send("คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์ที่มีห้องเสียงค่ะ")
        return

    arg_clean = args.strip()
    if arg_clean.lower() in ("stop", "end", "finish", "หยุด", "หยุดจด", "หยุดบันทึก", "สรุป", "สรุปประชุม"):
        if not is_voice_scribe_active(ctx.guild.id):
            await ctx.send("ตอนนี้ยังไม่ได้เปิดโหมดจดบันทึกในห้องเสียงค่ะ")
            return
        if not _can_control_voice_room(ctx):
            await ctx.send("ต้องอยู่ในห้องเสียงเดียวกับฉันหรือมีสิทธิ์จัดการห้องเสียงถึงจะสั่งหยุดจดประชุมได้นะคะ")
            return
        await stop_voice_scribe_session(
            ctx.guild,
            fallback_text_channel=ctx.channel,
            triggered_by=ctx.author.display_name,
            speak_ack=True,
        )
        return

    vc = ctx.guild.voice_client
    if not vc or not vc.is_connected():
        if not getattr(ctx.author, "voice", None) or not ctx.author.voice.channel:
            await ctx.send("เข้าไปในห้องเสียงก่อนนะคะ แล้วค่อยพิมพ์ `!scribe` หรือ `!join` ค่ะ")
            return
        try:
            await _connect_bot_to_voice_channel(ctx, ctx.author.voice.channel, greet=False)
        except Exception as e:
            api_log(f"Scribe voice join failed -> {type(e).__name__}: {str(e)[:160]}")
            await ctx.send("เข้าห้องเสียงเพื่อเริ่มจดให้ไม่ได้ชั่วคราวค่ะ")
            return
    elif not _can_control_voice_room(ctx):
        await ctx.send("ต้องอยู่ในห้องเสียงเดียวกับฉันหรือมีสิทธิ์จัดการห้องเสียงถึงจะเริ่มจดประชุมได้นะคะ")
        return

    await start_voice_scribe_session(
        ctx.guild,
        ctx.channel,
        started_by=ctx.author.display_name,
        topic=arg_clean,
        speak_ack=True,
    )


@bot.command(name="stopscribe", aliases=["หยุดจด", "หยุดบันทึก", "สรุปประชุม", "endscribe"])
async def stop_scribe_command(ctx):
    """Stops active Voice Scribe mode, summarizes everyone's discussion, and clears in-RAM transcript."""
    if not ctx.guild or not is_voice_scribe_active(ctx.guild.id):
        await ctx.send("ตอนนี้ยังไม่มีโหมดจดบันทึกที่กำลังทำงานอยู่ค่ะ")
        return
    if not _can_control_voice_room(ctx):
        await ctx.send("ต้องอยู่ในห้องเสียงเดียวกับฉันหรือมีสิทธิ์จัดการห้องเสียงถึงจะสั่งหยุดจดประชุมได้นะคะ")
        return
    await stop_voice_scribe_session(
        ctx.guild,
        fallback_text_channel=ctx.channel,
        triggered_by=ctx.author.display_name,
        speak_ack=True,
    )


@bot.command(name="leave")
async def leave_voice(ctx):
    if not ctx.guild:
        await ctx.send("คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์ที่มีห้องเสียงค่ะ")
        return
    if not _can_control_voice_room(ctx):
        await ctx.send("ต้องอยู่ในห้องเสียงเดียวกับฉันหรือมีสิทธิ์จัดการห้องเสียงถึงจะสั่งให้ฉันออกจากห้องได้นะคะ")
        return
    if is_voice_scribe_active(ctx.guild.id):
        await stop_voice_scribe_session(
            ctx.guild,
            fallback_text_channel=ctx.channel,
            triggered_by=ctx.author.display_name,
            speak_ack=False,
            reason="ออกจากห้องเสียง (!leave)",
        )
    else:
        clear_voice_scribe_session(ctx.guild.id)

    vc = ctx.guild.voice_client
    if vc:
        if hasattr(vc, "stop_listening"):
            try:
                vc.stop_listening()
            except Exception:
                pass
        await speak_in_voice_channel(
            ctx.guild, "ถ้าหมดธุระแล้ว ฉันขอตัวกลับไปอ่านหนังสือต่อนะคะ ลาก่อนค่ะ"
        )
        await asyncio.sleep(0.25)
        await vc.disconnect(force=True)
        unregister_voice_sink(ctx.guild.id)
    else:
        await ctx.send("ตอนนี้ฉันไม่ได้อยู่ในห้องเสียงค่ะ")


@bot.command(name="wakeword")
async def toggle_wakeword(ctx, mode: str = ""):
    if not ctx.guild:
        await ctx.send("คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์ที่มีห้องเสียงค่ะ")
        return
    if not _can_control_voice_room(ctx):
        await ctx.send("ต้องอยู่ในห้องเสียงเดียวกับฉันหรือมีสิทธิ์จัดการห้องเสียงถึงจะเปลี่ยนโหมดเรียกชื่อได้นะคะ")
        return
    gid = ctx.guild.id
    m = mode.strip().lower()
    if m in ("on", "true", "1", "เปิด"):
        voice_wake_word_enabled[gid] = True
    elif m in ("off", "false", "0", "ปิด"):
        voice_wake_word_enabled[gid] = False
    else:
        voice_wake_word_enabled[gid] = not voice_wake_word_enabled[gid]

    state_th = (
        "เปิดใช้งาน (ต้องเรียกชื่อ 'ยูกิโนะ' หรือ 'ยูกิน่อน' ก่อนพูด)"
        if voice_wake_word_enabled[gid]
        else "ปิดใช้งาน (พูดคุยได้ทันทีโดยไม่ต้องเรียกชื่อนำหน้า)"
    )
    await ctx.send(f"🎙️ โหมดเรียกชื่อก่อนพูดในห้องเสียงตอนนี้: **{state_th}** ค่ะ")


@bot.command(name="vstatus")
async def voice_status_command(ctx):
    if not ctx.guild:
        await ctx.send("คำสั่งนี้ใช้ได้เฉพาะในเซิร์ฟเวอร์ที่มีห้องเสียงค่ะ")
        return
    vc = ctx.guild.voice_client
    if not vc or not vc.is_connected():
        await ctx.send("ตอนนี้ฉันไม่ได้อยู่ในห้องเสียงค่ะ")
        return
    conn = getattr(vc, "_connection", None)
    dave_s = getattr(conn, "dave_session", None) if conn else None
    status = getattr(dave_s, "status", "None") if dave_s else "None"
    ready = getattr(dave_s, "ready", False) if dave_s else False
    can_enc = getattr(dave_s, "can_encrypt", False) if dave_s else False
    uids = dave_s.get_user_ids() if (dave_s and hasattr(dave_s, "get_user_ids")) else []
    scribe_sess = voice_scribe_sessions.get(ctx.guild.id)
    scribe_line = (
        f"กำลังจดบันทึก (`{len(scribe_sess.get('entries') or [])}` ประโยค)"
        if (scribe_sess and scribe_sess.get("active"))
        else "ปิดอยู่ (พิมพ์ `!scribe` เพื่อเริ่มจดประชุม)"
    )
    await ctx.send(
        f"🎙️ **สถานะห้องเสียง (`{vc.channel.name}`):**\n"
        f"- **Voice Scribe:** {scribe_line}\n"
        f"- **Primary Live STT:** `{GEMINI_TRANSCRIBE_LIVE_MODEL}` (Fallback: Groq Whisper-v3 + Google STT)\n"
        + (
            f"- **TTS Engine:** `MakHamTTS Paradee INT8` (`pitch={TTS_PARADEE_PITCH}`, `speed={TTS_PARADEE_SPEED}x`, "
            f"`baked={has_baked_paradee_model()}`, `loaded={state.paradee_tts_loaded}`)\n"
            if TTS_PRIMARY_ENGINE == "paradee"
            else f"- **TTS Engine:** `{TTS_PRIMARY_ENGINE}` (`pitch={TTS_GOOGLE_PITCH}`, `speed={TTS_GOOGLE_SPEED}x`)\n"
        )
        + f"- **DAVE E2EE Status:** `{status}` | **Ready:** `{ready}` | **Can Encrypt:** `{can_enc}`\n"
        f"- **MLS Group User IDs:** `{uids}`"
    )


@bot.command(name="imagine", aliases=["img", "draw"])
async def imagine_command(ctx, *, prompt: str = ""):
    if not prompt.strip():
        await ctx.send("ระบุมาด้วยนะคะว่าจะให้วาดอะไร เช่น `!imagine แมวส้มนั่งใช้คอมพิวเตอร์ในห้อง` ค่ะ")
        return
    async with ctx.typing():
        await send_generated_image_to_channel(ctx.channel, prompt, reply_to=ctx.message)


@bot.command(name="manga", aliases=["translate", "tl"])
async def manga_command(ctx, *, args: str = "English"):
    await process_manga_translation_request(ctx, args)


@bot.command(name="yukipedia", aliases=["yp", "wiki", "ยูกิพีเดีย"])
async def yukipedia_command(ctx, *, query: str = ""):
    await process_yukipedia_request(ctx, query)


@bot.command(name="ask")
async def ask_fast(ctx, *, prompt: str = ""):
    begin_turn_trace(ctx.channel.id, prompt, kind="ask")
    async with ctx.typing():
        ctx_text, _ = await extract_all_context(ctx.message)
        effective_prompt = prompt.strip() or (
            "ช่วยตรวจสอบ สรุปเนื้อหา และบอกความรู้สึกหรือความคิดเห็นของเธอต่อสิ่งที่แนบมาให้หน่อย" if ctx_text else "สวัสดี"
        )
        is_dt = (not ctx_text) and (try_instant_datetime_reply(effective_prompt) is not None)
        dec_plan = None if is_dt else await orchestrate_message_with_decision_1(
            effective_prompt,
            extracted_ctx=ctx_text,
            purpose="AskCmd",
            channel_id=ctx.channel.id,
        )
        tool_ctx = ToolExecutionContext(
            channel_id=ctx.channel.id,
            guild=ctx.guild,
            channel=ctx.channel,
            speaker_user=ctx.author,
            message=ctx.message,
            mode="general",
        )
        heavy_tracker = _HeavyStatusTracker(ctx.channel, reply_to=ctx.message)
        try:
            answer, did_search = await query_ai_chat(
                f"{effective_prompt}\n\n{ctx_text}" if ctx_text else effective_prompt,
                system_prompt=FAST_SYSTEM_PROMPT,
                mode="general",
                channel_id=ctx.channel.id,
                has_fresh_attachment=bool(ctx_text),
                speaker_user=ctx.author,
                decision_plan=dec_plan,
                tool_ctx=tool_ctx,
                on_heavy_status=heavy_tracker.update,
            )
        finally:
            await heavy_tracker.cleanup()
        answer = defuse_ot_markers(answer, tool_ctx)

        use_reply = should_reply_to_message(
            effective_prompt,
            has_attachments=bool(ctx_text or tool_ctx.tools_used),
            is_instant_datetime=is_dt,
            decision_plan=dec_plan,
        )
        view = (
            build_contextual_suggestion_view(
                ctx.channel.id,
                effective_prompt,
                answer,
                extracted_ctx=ctx_text,
                source_message=ctx.message,
                decision_plan=dec_plan,
            )
            if should_attach_interactive_view(
                effective_prompt,
                answer,
                did_search=did_search,
                extracted_ctx=ctx_text,
                is_instant_dt=is_dt,
                decision_plan=dec_plan,
            )
            else None
        )
        await _send_response_with_interactive_view(ctx.channel, answer, view, reply_to=ctx.message if use_reply else None)
        await _dispatch_post_tool_side_effects(
            ctx.channel, ctx.message, answer, effective_prompt, tool_ctx, decision_plan=dec_plan
        )


@bot.command(name="code", aliases=["review", "diff", "trace"])
async def ask_code(ctx, *, prompt: str = "วิเคราะห์โค้ดหรือ Stack Trace ที่แนบมาและระบุ Root Cause พร้อมวิธีแก้ไข"):
    begin_turn_trace(ctx.channel.id, prompt, kind="code")
    async with ctx.typing():
        ctx_text, _ = await extract_all_context(ctx.message)
        tool_ctx = ToolExecutionContext(
            channel_id=ctx.channel.id,
            guild=ctx.guild,
            channel=ctx.channel,
            speaker_user=ctx.author,
            message=ctx.message,
            mode="code",
        )
        code_plan = {"route": "code", "route_confidence": 0.99, "needs_web_search": False, "search_confidence": 0.99}
        heavy_tracker = _HeavyStatusTracker(ctx.channel, reply_to=ctx.message)
        try:
            answer, _ = await query_ai_chat(
                f"{prompt}\n\n{ctx_text}" if ctx_text else prompt,
                system_prompt=CODE_SYSTEM_PROMPT,
                mode="code",
                channel_id=ctx.channel.id,
                temperature=0.2,
                allow_agentic_search=False,
                has_fresh_attachment=bool(ctx_text),
                speaker_user=ctx.author,
                decision_plan=code_plan,
                tool_ctx=tool_ctx,
                on_heavy_status=heavy_tracker.update,
            )
        finally:
            await heavy_tracker.cleanup()
        answer = defuse_ot_markers(answer, tool_ctx)

        view = (
            CodeReviewActionView(ctx.author.id, ctx.channel.id, prompt, answer)
            if should_attach_interactive_view(prompt, answer, use_coder=True, extracted_ctx=ctx_text)
            else None
        )
        await _send_response_with_interactive_view(ctx.channel, answer, view, reply_to=ctx.message)
        await _dispatch_post_tool_side_effects(
            ctx.channel, ctx.message, answer, prompt, tool_ctx, decision_plan=code_plan
        )


@bot.command(name="source", aliases=["sauce", "whatis", "วาร์ป"])
async def source_command(ctx, *, question: str = ""):
    begin_turn_trace(ctx.channel.id, question or ctx.message.content, kind="source")
    async with ctx.typing():
        ctx_text, _ = await extract_all_context(ctx.message)
        if not ctx_text:
            await ctx.send(
                "ถ้าไม่แนบรูป วางลิงก์ (X/Twitter, Pixiv/phixiv หรือลิงก์รูปภาพ) "
                "หรือกด Reply ข้อความที่มีรูปมาด้วย ฉันก็ช่วยเช็คที่มาให้ไม่ได้นะคะ"
            )
            return
        dec_plan = await orchestrate_message_with_decision_1(
            question.strip() or ctx.message.content,
            extracted_ctx=ctx_text,
            purpose="SourceCmd",
            channel_id=ctx.channel.id,
        ) or {}
        dec_plan = dict(dec_plan)
        dec_plan["suppress_social_embeds"] = False
        user_q = question.strip() or (
            "ช่วยระบุที่มาของภาพและลิงก์นี้อย่างละเอียด: "
            "หากเป็นภาพวาด/อนิเมะ/มังงะ ให้บอกชื่อเรื่อง ชื่อตัวละคร ตอนที่/Chapter ชื่อผู้วาด และแนบลิงก์ที่มา (เช่น Pixiv/X/MyAnimeList) ถ้ามี "
            "หากเป็นภาพถ่ายสิ่งของหรืออุปกรณ์ ให้ระบุยี่ห้อ รุ่น และรายละเอียดสำคัญของสิ่งนั้น"
        )
        tool_ctx = ToolExecutionContext(
            channel_id=ctx.channel.id,
            guild=ctx.guild,
            channel=ctx.channel,
            speaker_user=ctx.author,
            message=ctx.message,
            mode="general",
        )
        heavy_tracker = _HeavyStatusTracker(ctx.channel, reply_to=ctx.message)
        try:
            answer, did_search = await query_ai_chat(
                f"{user_q}\n\n{ctx_text}",
                system_prompt=FAST_SYSTEM_PROMPT,
                mode="general",
                channel_id=ctx.channel.id,
                temperature=0.2,
                allow_agentic_search=True,
                has_fresh_attachment=True,
                speaker_user=ctx.author,
                decision_plan=dec_plan,
                tool_ctx=tool_ctx,
                on_heavy_status=heavy_tracker.update,
            )
        finally:
            await heavy_tracker.cleanup()
        answer = defuse_ot_markers(answer, tool_ctx)

        view = (
            build_contextual_suggestion_view(
                ctx.channel.id,
                question.strip() or ctx.message.content,
                answer,
                extracted_ctx=ctx_text,
                source_message=ctx.message,
                decision_plan=dec_plan,
            )
            if should_attach_interactive_view(
                user_q, answer, did_search=did_search, extracted_ctx=ctx_text, decision_plan=dec_plan
            )
            else None
        )
        await _send_response_with_interactive_view(ctx.channel, answer, view, reply_to=ctx.message)
        await _dispatch_post_tool_side_effects(
            ctx.channel, ctx.message, answer, user_q, tool_ctx, decision_plan=dec_plan
        )


@bot.command(name="status", aliases=["stat", "ping", "ram"])
async def status_command(ctx):
    m = _collect_health_metrics()
    d = m["discord"]
    mem = m["memory"]
    rl = m["runtime_limits"]
    ai = m["ai_backends"]
    tel = m["telemetry"]
    pc = tel["provider_calls"]

    ping_str = f"{d['gateway_ping_ms']} ms" if d["gateway_ping_ms"] is not None else "N/A"
    active_topics_count = len(getattr(config, "channel_active_topic", {}))

    await ctx.send(
        f"❄️ **สถานะระบบ (Yukinon System Status)**\n"
        f"- **เวลาปัจจุบัน:** `{m['system_time_th']}`\n"
        f"- **Uptime:** `{m['uptime_human']}` | **Ping:** `{ping_str}`\n"
        f"- **Voice & Scribe:** `{d['active_voice_sessions']}` ห้องเสียง | `{d['active_scribe_sessions']}` จดบันทึก | "
        + (
            f"TTS `paradee {ai['tts_paradee_pitch']}p / {ai['tts_paradee_speed']}x` (`loaded={ai['tts_paradee_loaded']}`)\n"
            if ai["tts_primary_engine"] == "paradee"
            else f"TTS `{ai['tts_primary_engine']} {ai['tts_google_pitch']}p / {ai['tts_google_speed']}x`\n"
        )
        + f"- **Native Tools:** `{len(ai['registered_tools'])}` เครื่องมือ (`{', '.join(ai['registered_tools'])}`)\n"
        f"- **Container RAM:** `{mem['bot_ram_mb']} MB / {mem['ram_limit_mb']} MB ({mem['ram_usage_pct']}%)`\n"
        f"- **Runtime Limits:** OpenCV `{rl['opencv_threads']}t` | Manga `{rl['manga_concurrency']}` | STT `{rl['voice_stt_concurrency']}` | Channel LRU `{rl['max_cached_channels']}`\n"
        f"- **Cached Contexts:** `{mem['active_chat_channels']}/{mem['max_cached_channels']}` แชท | "
        f"`{mem['cached_attachments']}` ไฟล์แนบ | "
        f"`{active_topics_count}` หัวข้อสนทนา | "
        f"`{mem['stored_user_profiles']}` โปรไฟล์ผู้ใช้\n"
        f"- **Telemetry:** Decision-1 `{tel['decision_calls']}` calls (`{tel['decision_avg_ms']}ms`, err `{tel['decision_errors']}`) | "
        f"SearchFilter drop `{tel['search_filter_dropped']}` (`{tel['search_filter_drop_pct']}%`) | "
        f"Cache `{tel['gemini_cache_hits']}` hits (`{tel['gemini_cached_tokens_total']:,}` tok)\n"
        f"- **Provider Calls:** Flash `{pc.get('gemini_flash', 0)}` | H2 `{pc.get('gemini_hydrogen', 0)}` | "
        f"Gemma `{pc.get('gemma_ai_studio', 0)}` | Groq `{pc.get('groq', 0)}` | CF `{pc.get('cloudflare', 0)}` | OR `{pc.get('openrouter', 0)}`"
    )


@bot.command(name="clear")
async def clear_memory(ctx, scope: str = ""):
    if ctx.guild and not is_owner_user(ctx.author) and not ctx.channel.permissions_for(ctx.author).manage_messages:
        await ctx.send("การล้างประวัติห้องแชทในเซิร์ฟเวอร์ต้องมีสิทธิ์ `Manage Messages` หรือเป็นเจ้าของบอทนะคะ")
        return
    if scope.strip().lower() == "all" and not is_owner_user(ctx.author):
        await ctx.send("การล้างประวัติของทุกห้องแชทให้เฉพาะเจ้าของบอทใช้นะคะ (ใช้ `!clear` เพื่อล้างเฉพาะห้องนี้ได้ค่ะ)")
        return
    if scope.strip().lower() == "all":
        channel_memory.clear()
        channel_last_attachment.clear()
        if hasattr(config, "channel_active_topic"):
            config.channel_active_topic.clear()
        scope_label = "ทุกห้องแชท"
    else:
        channel_memory.pop(ctx.channel.id, None)
        channel_last_attachment.pop(ctx.channel.id, None)
        if hasattr(config, "channel_active_topic"):
            config.channel_active_topic.pop(ctx.channel.id, None)
        scope_label = "ห้องแชทนี้"

    before_mb, after_mb = release_unused_memory()
    freed_mb = round(max(0.0, before_mb - after_mb), 1)
    ram_note = (
        f"คืนพื้นที่ RAM `{before_mb} MB` -> `{after_mb} MB` (ลดลง `{freed_mb} MB`)"
        if freed_mb > 0
        else f"RAM ปัจจุบัน: `{after_mb} MB / {CONTAINER_RAM_LIMIT_MB} MB`"
    )
    await ctx.send(
        f"🧹 ล้างประวัติคุยกับไฟล์แนบของ**{scope_label}**ให้เรียบร้อยแล้วค่ะ ({ram_note})"
    )


@bot.command(name="calc")
async def calc_exp(ctx, *, expr: str = ""):
    clean_expr = (expr or "").strip()
    if not clean_expr:
        await ctx.send("ใส่โจทย์ที่จะให้คำนวณมาด้วยนะคะ เช่น `!calc (1250 * 1.07) / 3` ค่ะ")
        return
    if len(clean_expr) > 200:
        await ctx.send("โจทย์ยาวเกินไปค่ะ (ไม่เกิน 200 ตัวอักษรนะคะ)")
        return
    try:
        res = eval_math(clean_expr)
        res_str = str(res)
        if len(res_str) > 1500:
            res_str = res_str[:1500] + "... (truncated)"
        await ctx.send(defuse_ot_markers(f"ได้ `{res_str}` ค่ะ"))
    except Exception as e:
        api_log(f"Calc failed -> {type(e).__name__}: {str(e)[:160]}")
        await ctx.send(f"คิดเลขไม่ได้ค่ะ (`{type(e).__name__}`)")


@bot.command(name="ot")
async def ot_command(ctx, *, args: str = ""):
    query = args.strip()
    if (
        query
        and not query.lower().startswith("auto")
        and not is_ot_command_text(query, channel_id=ctx.channel.id, user_id=ctx.author.id)
    ):
        query = f"จด OT {query}"
    reply = await process_ot_request(ctx.message, query or "สรุป OT")
    rec_date, rec_slot, rec_detail = parse_ot_record_metadata(reply)
    ot_view = (
        OTActionView(ctx.author.id, rec_date, rec_slot, rec_detail)
        if rec_date and not is_failure_or_refusal_reply(reply)
        else None
    )
    await _send_response_with_interactive_view(ctx.channel, reply, ot_view, reply_to=ctx.message)


@bot.command(name="remind", aliases=["reminder", "reminders", "เตือน"])
async def remind_command(ctx, *, args: str = ""):
    """`!remind <when> <message>` | `!remind list` | `!remind cancel <id|all>`"""
    reply, rem_id = await process_reminder_request(ctx.message, args.strip(), strict=True)
    await _send_reminder_reply(ctx.channel, ctx.message, ctx.author.id, reply, rem_id)


@bot.command(name="cam", aliases=["camera", "cameras", "protect", "cctv", "กล้อง"])
async def cam_command(ctx, *, args: str = ""):
    """Owner-only UniFi Protect camera snapshots, groups, Live Peek, and on-demand Gemma 4 inspection."""
    await handle_cam_command(ctx, args)


@bot.command(name="watch", aliases=["watcher", "guard", "monitor", "เฝ้าบ้าน", "เฝ้ากล้อง"])
async def watch_command(ctx, *, args: str = ""):
    """Owner-only UniFi Protect Phase 2 scheduled AI watch loop & alert configuration."""
    await handle_watch_command(ctx, args)


@bot.command(name="debug", aliases=["dbg"])
async def debug_command(ctx, *, args: str = ""):
    """Owner-only live debug logger & per-channel turn trace inspector."""
    if not is_owner_user(ctx.author):
        await ctx.send("คำสั่งนี้ให้เฉพาะเจ้าของบอทใช้เท่านั้นนะคะ")
        return
    reply_msg, file_text, fname = handle_debug_command_args(args, ctx.channel.id)
    if file_text:
        await ctx.send(
            content=reply_msg,
            file=discord.File(io.StringIO(file_text), filename=fname or "debug_trace.txt"),
        )
        return
    await ctx.send(reply_msg)


_LEXICON_HELP = (
    "**`!lexicon`**\n"
    "- `!lexicon` — ดูรายการ intent ทั้งหมด\n"
    "- `!lexicon show <intent>` — ดูคำทั้งหมดของ intent\n"
    "- `!lexicon add <intent> <คำ>` / `!lexicon remove <intent> <คำ>` — เพิ่ม/ลบคำ (มีผลทันที ไม่ต้องรีสตาร์ท)\n"
    "- `!lexicon test <ข้อความ>` — ดูว่าข้อความนี้ตรงกับ intent ไหนบ้าง\n"
    "- `!lexicon reset <intent|all>` — คืนค่าเริ่มต้น"
)


@bot.command(name="lexicon", aliases=["lex"])
async def lexicon_command(ctx, action: str = "", intent: str = "", *, term: str = ""):
    """Owner-only runtime editor for the data-driven intent vocabulary (`intent_lexicon.py`)."""
    import intent_lexicon as lx
    from user_memory import save_intent_lexicon_overrides

    if not is_owner_user(ctx.author):
        await ctx.send("คำสั่งนี้ให้เฉพาะเจ้าของบอทใช้เท่านั้นนะคะ")
        return
    act = action.strip().lower()
    overrides = lx.export_overrides()

    if act in ("", "list", "ls"):
        lines = ["🧩 **Intent Lexicon** (จำนวนคำ | +เพิ่ม / -ลบ จากค่าเริ่มต้น)"]
        for name, entry in lx.LEXICON.items():
            ov = overrides.get(name) or {}
            delta = f" (+{len(ov.get('add', []))}/-{len(ov.get('remove', []))})" if ov else ""
            lines.append(f"- `{name}` — {len(lx.list_terms(name))} คำ{delta} · {entry.description}")
        lines.append("-# พิมพ์ `!lexicon help` เพื่อดูวิธีใช้ค่ะ")
        await send_chunked_response(ctx.channel, "\n".join(lines))
        return
    if act == "help":
        await ctx.send(_LEXICON_HELP)
        return
    if act == "test":
        sample = f"{intent} {term}".strip()
        if not sample:
            await ctx.send("ใส่ข้อความที่จะทดสอบด้วยนะคะ เช่น `!lexicon test พรุ่งนี้ฝนจะตกไหม`")
            return
        hits = lx.explain(sample)
        if not hits:
            await ctx.send("ข้อความนี้ไม่ตรงกับ intent ไหนเลยค่ะ")
            return
        body = "\n".join(f"- `{k}`: " + ", ".join(f"`{h}`" for h in v) for k, v in hits.items())
        await ctx.send(f"🔎 ข้อความนี้ตรงกับ:\n{body}")
        return

    if intent not in lx.LEXICON and not (act == "reset" and intent.lower() == "all"):
        await ctx.send(f"ไม่รู้จัก intent `{intent or '-'}` ค่ะ ดูรายชื่อได้จาก `!lexicon`")
        return

    if act == "show":
        entry = lx.LEXICON[intent]
        terms = ", ".join(f"`{t}`" for t in lx.list_terms(intent))
        extra = f"\n-# + regex โครงสร้างอีก {len(entry.patterns)} แบบ (แก้ได้เฉพาะในโค้ด)" if entry.patterns else ""
        await send_chunked_response(ctx.channel, f"🧩 **{intent}** — {entry.description}\n{terms}{extra}")
        return

    if act in ("add", "remove", "rm", "del"):
        if not term.strip():
            await ctx.send("ใส่คำที่จะเพิ่มหรือลบด้วยนะคะ")
            return
        fn = lx.add_term if act == "add" else lx.remove_term
        ok, code = fn(intent, term)
        notes = {
            "added": f"เพิ่ม `{term}` ใน `{intent}` แล้วค่ะ มีผลทันที",
            "already_present": f"`{term}` มีอยู่ใน `{intent}` แล้วค่ะ",
            "removed": f"ลบ `{term}` ออกจาก `{intent}` แล้วค่ะ มีผลทันที",
            "not_found": f"ไม่พบ `{term}` ใน `{intent}` ค่ะ",
            "invalid_term": f"คำต้องยาวไม่เกิน {lx.MAX_TERM_CHARS} ตัวอักษรและอยู่ในบรรทัดเดียวนะคะ",
            "limit": f"เพิ่มคำใน `{intent}` ครบ {lx.MAX_OVERRIDE_TERMS_PER_INTENT} คำแล้วค่ะ",
            "add_only": f"`{intent}` ลบคำเริ่มต้นไม่ได้ค่ะ (เพื่อความปลอดภัย เพิ่มได้อย่างเดียว)",
        }
        if ok and code in ("added", "removed"):
            await save_intent_lexicon_overrides()
        await ctx.send(notes.get(code, code))
        return

    if act == "reset":
        lx.reset_overrides(None if intent.lower() == "all" else intent)
        await save_intent_lexicon_overrides()
        await ctx.send(f"คืนค่าเริ่มต้นของ `{intent}` ให้แล้วค่ะ")
        return

    await ctx.send(_LEXICON_HELP)


@bot.command(name="memory", aliases=["memo", "profile", "ความจำ"])
async def memory_command(ctx, *, args: str = ""):
    query = args.strip() or "ดูความจำ"
    reply, target_uid = await process_memory_request(ctx.message, query)
    await _send_memory_response(ctx.channel, ctx.message, ctx.author, reply, target_uid)


if __name__ == "__main__":
    bot.run(DISCORD_TOKEN)