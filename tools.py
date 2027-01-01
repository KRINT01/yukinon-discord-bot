import re
import ast
import json
import math
import time
import asyncio
from dataclasses import dataclass, field
from typing import Any

import discord
import simpleeval
from simpleeval import SimpleEval

simpleeval.MAX_POWER = 1000

from config import (
    DEFAULT_WEATHER_CITY,
    api_log,
)
from persona_rules import search_result_rule
from search_engine import (
    run_safe_web_search_async,
    fetch_webpage_async,
    fetch_live_weather_context,
)

MAX_TOOL_OUTPUT_CHARS = 7500
MAX_TOOLS_PER_TURN = 6
MAX_CALC_EXPR_CHARS = 200

# Reject blind web searches that contain a raw URL, bare @handle, numeric tweet/post ID,
# or an embedded 15-22 digit social status/snowflake ID (e.g. "AkinaMurasame status 2122997367670718604").
_BLIND_HANDLE_OR_URL_ONLY_REGEX = re.compile(
    r"^(?:https?://\S+|@[A-Za-z0-9_]{2,30}|\d{8,24}|@?[A-Za-z0-9_]{2,30}\s+\d{8,24})$",
    re.IGNORECASE,
)
_EMBEDDED_SOCIAL_STATUS_ID_REGEX = re.compile(r"\b\d{15,22}\b")


def _safe_power(base, exponent):
    """Bounds the RESULT size (not the base), so '1024**2' works while huge powers stay rejected."""
    if abs(exponent) > 1000 or (abs(base) > 1 and abs(exponent) * math.log10(abs(base)) > 300):
        raise simpleeval.NumberTooHigh("Power result is too large")
    return base ** exponent


def eval_math(expr: str):
    """One evaluator for the `!calc` command and the calculate tool."""
    operators = dict(simpleeval.DEFAULT_OPERATORS)
    operators[ast.Pow] = _safe_power
    return SimpleEval(operators=operators).eval(expr)


def _untrusted_page(url: str, text: str) -> str:
    """Marks fetched page or video text as untrusted data, the same way search results are marked."""
    body = re.sub(r"</?\s*untrusted_web_search_results", "[untrusted_web_search_results]", text, flags=re.IGNORECASE)
    safe_url = url.replace('"', "%22").replace("<", "%3C").replace(">", "%3E")
    closing = "\n</untrusted_web_search_results>"
    head = f'<untrusted_web_search_results url="{safe_url}">\n'
    return head + body[: max(0, MAX_TOOL_OUTPUT_CHARS - len(head) - len(closing))] + closing


def _is_direct_message(ctx: "ToolExecutionContext") -> bool:
    """True only when this turn is known to be a direct message."""
    msg_or_channel = ctx.message or ctx.channel
    return msg_or_channel is not None and getattr(msg_or_channel, "guild", None) is None and ctx.guild is None


async def _deliver_memory_card(ctx: "ToolExecutionContext", card: str) -> str:
    """A memory card is private: only the owner gets it, by DM unless this turn is already one."""
    from persona import is_owner_user

    if not is_owner_user(ctx.speaker_user):
        return "[Memory Notice: The memory card is not shown here. Tell the user to use /memory in the server. Do not list memory here.]"
    if _is_direct_message(ctx):
        return card[:MAX_TOOL_OUTPUT_CHARS]
    try:
        for start in range(0, len(card), 1900):
            await ctx.speaker_user.send(card[start:start + 1900])
    except Exception as e:
        api_log(f"ToolExec -> memory card DM failed ({type(e).__name__})")
        return "[Memory Notice: Could not DM the memory card. Tell the user to use /memory. Do not list memory here.]"
    return "[Memory Notice: The memory card was sent to the user by private DM. Say so briefly. Do not list memory here.]"


# ==============================================================================
# CANONICAL NATIVE FUNCTION-CALLING TOOL SPECIFICATIONS
# (Auto-compiled into both Google AI Studio & OpenAI/Groq/Cloudflare schemas)
# ==============================================================================
TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "web_search",
        "modes": ("general", "code", "voice"),
        "description": (
            "Search the live web (Google Grounding, News RSS, Wikipedia, Jikan MAL, Steam TH, Tavily, DuckDuckGo) "
            "for up-to-date facts, news, prices, game/anime details, software docs, or fact-checking. "
            "For embedded posts/images that already have OCR/Visual Context, ONLY call web_search when extra facts "
            "(price, release date, specs, verification) are genuinely needed or requested—and search by the visually "
            "identified subject/franchise/product name, NEVER blindly by a raw @handle, URL, or status ID unless the user asks about the creator."
        ),
        "parameters": {
            "query": {
                "type": "string",
                "description": (
                    "Concise, specific search query using the identified subject/entity/product name "
                    "(prefer English keywords for technical/game/anime/model-kit entities, Thai for local Thai news). "
                    "NEVER pass a raw URL or bare tweet/post ID."
                ),
                "required": True,
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of search results (1 to 6, default 5).",
                "required": False,
            },
        },
    },
    {
        "name": "read_webpage",
        "modes": ("general", "code"),
        "description": "Download and extract the readable article text from a specific public HTTP/HTTPS URL (SSRF-protected).",
        "parameters": {
            "url": {
                "type": "string",
                "description": "Full public http:// or https:// URL to read.",
                "required": True,
            },
        },
    },
    {
        "name": "get_weather",
        "modes": ("general", "voice"),
        "description": (
            "Fetch live weather conditions, temperature, humidity, and 3-hour rain probability forecast "
            "for a city or district in Thailand (defaults to Thung Song Hong, Lak Si, Bangkok if omitted)."
        ),
        "parameters": {
            "location": {
                "type": "string",
                "description": "Thai province, district, or city name (leave empty for default location).",
                "required": False,
            },
        },
    },
    {
        "name": "youtube_inspect",
        "modes": ("general",),
        "description": "Extract video title, uploader, description, and subtitles/transcript from a YouTube URL or video ID.",
        "parameters": {
            "url": {
                "type": "string",
                "description": "Full YouTube video URL or 11-character video ID.",
                "required": True,
            },
        },
    },
    {
        "name": "calculate",
        "modes": ("general", "code", "voice"),
        "description": (
            "Evaluate mathematical expressions accurately (arithmetic, percentages, currency conversions, "
            "time/data sizing, powers). Always use this instead of doing mental arithmetic."
        ),
        "parameters": {
            "expression": {
                "type": "string",
                "description": "Mathematical expression using digits and operators + - * / ** % ( ).",
                "required": True,
            },
        },
    },
    {
        "name": "manage_overtime",
        "modes": ("general", "voice"),
        "description": (
            "Log, update, delete, or display the monthly summary table of the user's Overtime (OT) work hours. "
            "Use whenever the user wants to record OT, edit OT, delete an OT day, or check their monthly OT table."
        ),
        "parameters": {
            "command": {
                "type": "string",
                "description": (
                    "Thai OT command built strictly from the user's actual words without inventing any times, dates, or task details. "
                    "Syntax: 'จด OT [<date>] [<HH.MM> - <HH.MM>] [<task>]', 'สรุป OT [<month>]', or 'ลบ OT [<date>]'. "
                    "Thai time reference: 6 โมงเย็น=18.00, ทุ่มนึง/1 ทุ่ม=19.00, 2 ทุ่ม=20.00, 3 ทุ่ม=21.00. "
                    "NEVER invent a task description if the user did not mention one."
                ),
                "required": True,
            },
        },
    },
    {
        "name": "manage_user_memory",
        "modes": ("general", "code", "voice"),
        "description": (
            "Read or update the current speaker's persistent long-term profile stored in #yukinon-memory. "
            "Use 'pin_fact' for permanent personal preferences/facts the user explicitly asks to remember or clearly states; "
            "use 'add_note' for short rolling observations; use 'view' to inspect saved memory."
        ),
        "parameters": {
            "action": {
                "type": "string",
                "enum": ["view", "pin_fact", "add_note", "add_topic", "delete_fact", "delete_note"],
                "description": "Memory operation to perform.",
                "required": True,
            },
            "value": {
                "type": "string",
                "description": "Short concise fact, note, topic name, or keyword/index to delete (not needed for 'view').",
                "required": False,
            },
        },
    },
    {
        "name": "manage_reminder",
        "modes": ("general", "voice"),
        "description": (
            "Set, list, or cancel one-time reminders for the current user (delivered by Yukino at the due time). "
            "Use when the user asks to be reminded about something later (e.g. 'เตือนฉันพรุ่งนี้ 9 โมงให้ส่งรายงาน'). "
            "If the user gave no time, ask for it instead of guessing."
        ),
        "parameters": {
            "action": {
                "type": "string",
                "enum": ["set", "list", "cancel"],
                "description": "Reminder operation (default 'set').",
                "required": True,
            },
            "when": {
                "type": "string",
                "description": (
                    "For 'set': due time in Bangkok time as 'YYYY-MM-DD HH:MM' computed from the Real-Time System Clock, "
                    "or a relative phrase such as 'อีก 30 นาที' / 'in 2 hours'."
                ),
                "required": False,
            },
            "message": {
                "type": "string",
                "description": "For 'set': short reminder text in the user's language, from the user's own words.",
                "required": False,
            },
            "reminder_id": {
                "type": "string",
                "description": "For 'cancel': the reminder id shown in the list, or 'all'.",
                "required": False,
            },
        },
    },
    {
        "name": "generate_image",
        "modes": ("general",),
        "description": (
            "Queue an AI image/illustration generation via Cloudflare FLUX or Leonardo Phoenix "
            "when the user explicitly asks to draw, create, or generate a new picture."
        ),
        "parameters": {
            "prompt": {
                "type": "string",
                "description": "Detailed, literal English visual description of the image to generate.",
                "required": True,
            },
            "style": {
                "type": "string",
                "enum": ["default", "anime", "hq", "fl2", "fl2hq"],
                "description": "Optional rendering model/style preset (default = FLUX.1-schnell, anime = 2D anime style, hq = Leonardo Phoenix, fl2/fl2hq = FLUX.2 Klein).",
                "required": False,
            },
        },
    },
    {
        "name": "add_reaction",
        "modes": ("general",),
        "description": "Add a single subtle Unicode emoji reaction to the user's Discord message when emotionally fitting (e.g., snowflake, paw prints, panda, tea).",
        "parameters": {
            "emoji": {
                "type": "string",
                "description": "A single standard Unicode emoji character.",
                "required": True,
            },
        },
    },
]

_GEMINI_TYPE_MAP = {
    "string": "STRING",
    "integer": "INTEGER",
    "number": "NUMBER",
    "boolean": "BOOLEAN",
    "object": "OBJECT",
    "array": "ARRAY",
}


def build_gemini_tool_declarations(mode: str = "general") -> list[dict[str, Any]]:
    """Builds Google AI Studio `functionDeclarations` list filtered for the requested mode."""
    decls: list[dict[str, Any]] = []
    for spec in TOOL_SPECS:
        if mode not in spec["modes"]:
            continue
        props: dict[str, Any] = {}
        req: list[str] = []
        for p_name, p_cfg in spec["parameters"].items():
            entry: dict[str, Any] = {
                "type": _GEMINI_TYPE_MAP.get(p_cfg["type"], "STRING"),
                "description": p_cfg["description"],
            }
            if "enum" in p_cfg:
                entry["enum"] = list(p_cfg["enum"])
            props[p_name] = entry
            if p_cfg.get("required"):
                req.append(p_name)

        fn_decl: dict[str, Any] = {
            "name": spec["name"],
            "description": spec["description"],
            "parameters": {
                "type": "OBJECT",
                "properties": props,
            },
        }
        if req:
            fn_decl["parameters"]["required"] = req
        decls.append(fn_decl)
    return decls


def build_openai_tool_declarations(mode: str = "general") -> list[dict[str, Any]]:
    """Builds OpenAI-compatible `tools` list for Groq & Cloudflare Workers AI."""
    tools_out: list[dict[str, Any]] = []
    for spec in TOOL_SPECS:
        if mode not in spec["modes"]:
            continue
        props: dict[str, Any] = {}
        req: list[str] = []
        for p_name, p_cfg in spec["parameters"].items():
            entry: dict[str, Any] = {
                "type": p_cfg["type"],
                "description": p_cfg["description"],
            }
            if "enum" in p_cfg:
                entry["enum"] = list(p_cfg["enum"])
            props[p_name] = entry
            if p_cfg.get("required"):
                req.append(p_name)

        params_obj: dict[str, Any] = {
            "type": "object",
            "properties": props,
        }
        if req:
            params_obj["required"] = req

        tools_out.append({
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec["description"],
                "parameters": params_obj,
            },
        })
    return tools_out


GEMINI_TOOLS_BY_MODE = {
    m: build_gemini_tool_declarations(m) for m in ("general", "code", "voice")
}
OPENAI_TOOLS_BY_MODE = {
    m: build_openai_tool_declarations(m) for m in ("general", "code", "voice")
}
VALID_TOOL_NAMES = {s["name"] for s in TOOL_SPECS}


@dataclass
class ToolExecutionContext:
    """Mutable per-turn execution context shared between the LLM tool loop and bot/voice callers."""

    channel_id: int | None = None
    guild: discord.Guild | None = None
    channel: Any = None
    speaker_user: Any = None
    message: discord.Message | None = None
    mode: str = "general"  # "general" | "code" | "voice"

    # Accumulated side effects & telemetry
    did_search: bool = False
    did_weather: bool = False
    search_found: bool = False
    search_no_results: bool = False
    generated_images: list[str] = field(default_factory=list)
    reactions: list[str] = field(default_factory=list)
    ot_reply_text: str = ""
    ot_reply_meta: tuple[str, str, str] | None = None
    memory_updated_uid: str = ""
    reminder_set_id: str = ""
    tools_used: list[str] = field(default_factory=list)
    _seen_call_keys: set[str] = field(default_factory=set)
    _total_calls: int = 0


def _safe_parse_tool_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            m = re.search(r"\{[\s\S]*\}", s)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                    if isinstance(parsed, dict):
                        return parsed
                except Exception:
                    pass
    return {}


def _is_blind_web_search_query(query: str) -> bool:
    """Returns True if query is a raw URL, bare handle, status ID, or contains an embedded 15-22 digit tweet/post ID."""
    q = re.sub(r"\s+", " ", (query or "")).strip()
    if not q:
        return True
    if _BLIND_HANDLE_OR_URL_ONLY_REGEX.match(q):
        return True
    if _EMBEDDED_SOCIAL_STATUS_ID_REGEX.search(q):
        return True
    low = q.lower()
    if any(tok in low for tok in ("x.com/", "twitter.com/", "fxtwitter.com/", "vxtwitter.com/", "fixupx.com/", "/status/")):
        return True
    return False


class _ToolProxyMessage:
    """Lightweight message proxy for OT/Memory handlers invoked from voice or slash interactions."""

    def __init__(self, author, channel, guild, content: str = ""):
        self.author = author
        self.channel = channel
        self.guild = guild
        self.content = content


async def execute_tool_call(
    tool_name: str,
    raw_args: Any,
    ctx: ToolExecutionContext,
) -> str:
    """Executes a single native function call safely, recording side effects on `ctx`."""
    t_name = (tool_name or "").strip().lower()
    args = _safe_parse_tool_args(raw_args)

    if t_name not in VALID_TOOL_NAMES:
        return f"[Tool Error: Unknown tool '{t_name}'.]"

    if ctx._total_calls >= MAX_TOOLS_PER_TURN:
        return "[Tool Limit Reached: Summarize and answer the user now with the data already gathered.]"

    dedup_key = f"{t_name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
    if dedup_key in ctx._seen_call_keys:
        return f"[Tool Notice: '{t_name}' was already called with identical arguments in this turn. Reuse its earlier result.]"
    ctx._seen_call_keys.add(dedup_key)
    ctx._total_calls += 1

    t0 = time.monotonic()
    try:
        if t_name == "web_search":
            query = str(args.get("query") or "").strip()[:180]
            if not query:
                return "[Tool Error: 'query' is required.]"
            if _is_blind_web_search_query(query):
                api_log(f"ToolExec -> web_search BLOCKED blind handle/URL/ID query '{query[:50]}'")
                return (
                    "[Tool Notice: Do not search bare URLs, raw/embedded status IDs, or single handles. "
                    "Answer directly from the Vision/OCR context already provided, or search using "
                    "the specific identified subject/product/series name instead.]"
                )
            max_res = max(1, min(6, int(args.get("max_results") or 5)))
            res = await run_safe_web_search_async(query, max_results=max_res)
            if res:
                ctx.did_search = True
            opening_tag = (res or "").split(">", 1)[0]
            if res and 'status="no_results"' not in opening_tag and 'relevance="low"' not in opening_tag:
                ctx.search_found = True
            else:
                ctx.search_no_results = True
            ctx.tools_used.append(t_name)
            api_log(f"ToolExec -> web_search('{query[:45]}') ({time.monotonic() - t0:.2f}s)")
            if not res:
                return f"[No web search results found for '{query}'.]"[:MAX_TOOL_OUTPUT_CHARS]
            rule = search_result_rule()
            return f"{res[: MAX_TOOL_OUTPUT_CHARS - len(rule) - 1]}\n{rule}"

        if t_name == "read_webpage":
            url = str(args.get("url") or "").strip()
            if not url:
                return "[Tool Error: 'url' is required.]"
            text = await fetch_webpage_async(url, max_chars=6500, timeout_sec=6.0)
            if text and not text.lstrip().startswith(("[Web extraction error", "[Error", "[Blocked")):
                ctx.did_search = True
            ctx.tools_used.append(t_name)
            api_log(f"ToolExec -> read_webpage('{url[:55]}') ({time.monotonic() - t0:.2f}s)")
            return _untrusted_page(url, text or "")

        if t_name == "get_weather":
            loc = str(args.get("location") or DEFAULT_WEATHER_CITY).strip()
            res = await fetch_live_weather_context(loc, channel_id=ctx.channel_id)
            if res and 'status="unsupported"' not in res:
                ctx.did_weather = True
            ctx.tools_used.append(t_name)
            api_log(f"ToolExec -> get_weather('{loc[:35]}') ({time.monotonic() - t0:.2f}s)")
            return (res or f"[Could not retrieve weather for '{loc}'.]")[:MAX_TOOL_OUTPUT_CHARS]

        if t_name == "youtube_inspect":
            url = str(args.get("url") or "").strip()
            if not url:
                return "[Tool Error: 'url' is required.]"
            # Lazy import prevents circular import: llm -> tools -> media_context -> llm
            from media_context import extract_youtube_id, fetch_youtube_context_async

            vid = extract_youtube_id(url) or url[:11]
            res = await fetch_youtube_context_async(vid, max_chars=7000)
            ctx.tools_used.append(t_name)
            api_log(f"ToolExec -> youtube_inspect('{vid}') ({time.monotonic() - t0:.2f}s)")
            if not res:
                return f"[Could not inspect YouTube video '{url}'.]"[:MAX_TOOL_OUTPUT_CHARS]
            return _untrusted_page(url, res)

        if t_name == "calculate":
            expr = str(args.get("expression") or "").strip()
            if len(expr) > MAX_CALC_EXPR_CHARS:
                return f"[Tool Error: Expression is too long (max {MAX_CALC_EXPR_CHARS} characters).]"
            # Normalize common math notation, then reject anything else instead of silently dropping
            # characters (which turned '1e10' into '110' and '2x3' into '23')
            expr_norm = expr.replace("×", "*").replace("÷", "/").replace("−", "-")
            expr_norm = re.sub(r"(?<=\d)\s*[xX]\s*(?=[\d(])", "*", expr_norm)
            expr_norm = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr_norm)
            if re.search(r"[^0-9+\-*/().%\s^]", expr_norm):
                return (
                    "[Tool Error: Expression must contain only numbers and operators + - * / ** % ( ). "
                    "Convert units/currency names into plain numbers and call calculate again.]"
                )
            expr_clean = expr_norm.replace("^", "**").strip()
            if not expr_clean:
                return "[Tool Error: Invalid or empty math expression.]"
            val = eval_math(expr_clean)
            ctx.tools_used.append(t_name)
            api_log(f"ToolExec -> calculate('{expr_clean}') = {val}")
            return f"Calculation Result: {expr_clean} = {val}"

        if t_name == "manage_overtime":
            cmd = str(args.get("command") or "").strip()
            if not cmd:
                return "[Tool Error: 'command' is required.]"
            if ctx.speaker_user is None:
                return "[Tool Error: Speaker user context unavailable for OT logging.]"
            from user_memory import process_ot_request

            proxy = ctx.message or _ToolProxyMessage(
                ctx.speaker_user,
                ctx.channel or type("_Ch", (), {"id": ctx.channel_id or 0})(),
                ctx.guild,
                content=cmd,
            )
            ot_reply = await process_ot_request(proxy, cmd)
            ctx.ot_reply_text = ot_reply
            m_meta = re.search(
                r"\[OT_RECORD:\s*uid=\d+\s*\|\s*date=([0-9/\-]+)\s*\|\s*slot=([0-9:.]+-[0-9:.]+)\s*\|\s*hours=[0-9.]+\s*\|\s*detail=(.+)\]\s*$",
                ot_reply or "",
                re.MULTILINE,
            )
            if m_meta:
                ctx.ot_reply_meta = (
                    m_meta.group(1).strip(),
                    m_meta.group(2).strip(),
                    m_meta.group(3).strip(),
                )
            ctx.tools_used.append(t_name)
            api_log(f"ToolExec -> manage_overtime('{cmd[:40]}') ({time.monotonic() - t0:.2f}s)")
            if ctx.mode == "voice":
                return (
                    "Overtime action completed. Confirm briefly in 1 short spoken sentence "
                    "(recorded date, time slot, and total hours only — under 35 words for TTS):\n"
                    + ot_reply
                )[:MAX_TOOL_OUTPUT_CHARS]
            return (
                "Overtime action completed. Include the exact recorded date, time slot, hours, and summary below in your response:\n"
                + ot_reply
            )[:MAX_TOOL_OUTPUT_CHARS]

        if t_name == "manage_user_memory":
            action = str(args.get("action") or "view").strip().lower()
            value = str(args.get("value") or "").strip()
            if ctx.speaker_user is None:
                return "[Tool Error: Speaker user context unavailable for memory operations.]"
            from user_memory import apply_tool_memory_action

            res_text, target_uid = await apply_tool_memory_action(ctx.speaker_user, action, value)
            from persona import is_owner_user

            # For others, a result that starts with the card changed nothing
            if target_uid and (action == "view" or (not is_owner_user(ctx.speaker_user) and res_text.startswith("🧠"))):
                res_text = await _deliver_memory_card(ctx, res_text)
            elif target_uid:
                ctx.memory_updated_uid = target_uid
                if not is_owner_user(ctx.speaker_user):
                    res_text = "[Memory Notice: Done. Do not repeat or list memory here. Tell the user to check it with /memory in the server.]"
                elif not _is_direct_message(ctx):
                    # The owner's card stays away from the model too, which could post it; the outcome line is kept
                    outcome = res_text.split("🧠", 1)[0].strip()
                    if not outcome:
                        ctx.memory_updated_uid = ""
                        outcome = "[Memory Notice: Nothing was changed.]"
                    res_text = outcome + "\n[Memory Notice: Say whether it worked. Do not list memory here.]"
            ctx.tools_used.append(t_name)
            api_log(f"ToolExec -> manage_user_memory({action}, '{value[:35]}') ({time.monotonic() - t0:.2f}s)")
            return res_text[:MAX_TOOL_OUTPUT_CHARS]

        if t_name == "manage_reminder":
            from reminders import execute_reminder_tool

            res_text = await execute_reminder_tool(
                ctx.speaker_user,
                ctx.channel_id,
                getattr(ctx.guild, "id", None),
                args,
            )
            if res_text.startswith("Reminder scheduled (id="):
                ctx.reminder_set_id = res_text.split("id=", 1)[1].split(")", 1)[0]
            ctx.tools_used.append(t_name)
            api_log(f"ToolExec -> manage_reminder({args.get('action') or 'set'}) ({time.monotonic() - t0:.2f}s)")
            return res_text[:MAX_TOOL_OUTPUT_CHARS]

        if t_name == "generate_image":
            prompt = str(args.get("prompt") or "").strip()
            style = str(args.get("style") or "default").strip().lower()
            if not prompt:
                return "[Tool Error: 'prompt' is required.]"
            flag_map = {
                "anime": "--anime ",
                "hq": "--hq ",
                "fl2": "--fl2 ",
                "fl2hq": "--fl2hq ",
            }
            full_p = f"{flag_map.get(style, '')}{prompt}"
            if len(ctx.generated_images) >= 2:
                return "[Image limit reached: only 2 images per reply. This one was NOT queued.]"
            ctx.generated_images.append(full_p)
            ctx.tools_used.append(t_name)
            api_log(f"ToolExec -> generate_image(style={style}, '{prompt[:45]}')")
            return (
                f"[Image generation queued for prompt: '{full_p}'. "
                "The rendered image will be automatically attached right after your text reply — "
                "tell the user briefly that you are drawing it now. It is not finished yet.]"
            )

        if t_name == "add_reaction":
            emoji_parts = str(args.get("emoji") or "").split()
            emoji = emoji_parts[0] if emoji_parts else ""
            if ctx.message is None:
                api_log(f"ToolExec -> add_reaction('{emoji}') skipped (no target message)")
                return "[Reaction skipped: no direct user message target in this interaction. Reply directly now.]"
            if emoji and len(emoji) <= 8 and emoji not in ctx.reactions and len(ctx.reactions) < 2:
                ctx.reactions.append(emoji)
                ctx.tools_used.append(t_name)
                api_log(f"ToolExec -> add_reaction('{emoji}')")
            if emoji not in ctx.reactions:
                return "[Reaction skipped: not a single emoji, or the reaction limit is reached.]"
            return f"[Reaction '{emoji}' queued for the user's message.]"

        return f"[Tool Error: Unhandled tool '{t_name}'.]"
    except Exception as e:
        api_log(f"ToolExec -> {t_name} FAILED ({type(e).__name__}: {str(e)[:100]})")
        return f"[Tool Execution Error in '{t_name}': {type(e).__name__}: {e}]"


async def execute_tool_calls_parallel(
    calls: list[tuple[str, Any]],
    ctx: ToolExecutionContext,
) -> list[str]:
    """Executes a batch of requested tool calls concurrently while preserving order."""
    if not calls:
        return []
    if len(calls) == 1:
        return [await execute_tool_call(calls[0][0], calls[0][1], ctx)]

    tasks = [execute_tool_call(name, raw_args, ctx) for name, raw_args in calls]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    out: list[str] = []
    for r in results:
        if isinstance(r, Exception):
            out.append(f"[Tool Execution Exception: {type(r).__name__}: {r}]")
        else:
            out.append(str(r))
    return out