import os
import re
import gc
import sys
import json
import time
import shutil
import ctypes
import asyncio
import uuid
import tempfile
import ipaddress
import contextvars
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import defaultdict, deque
import aiohttp
import discord
from dotenv import load_dotenv

from intent_lexicon import get_pattern  # data-driven intent vocabulary (see intent_lexicon.py)

try:
    import davey
except ImportError:
    davey = None


_GLIBC_LIBC = None


def _configure_glibc_low_ram_allocator():
    """
    Locks Linux glibc `M_TRIM_THRESHOLD` (-1) and `M_MMAP_THRESHOLD` (-3) to 128 KB and caps
    `M_ARENA_MAX` (-8) (default 2, override via `MALLOC_ARENA_MAX`) so multi-megabyte Pillow/OpenCV
    buffers allocated inside `asyncio.to_thread()` workers use `mmap()` and return cleanly to the OS
    instead of fragmenting per-thread `brk` arenas on 512 MB Render containers.
    """
    global _GLIBC_LIBC
    try:
        libc = ctypes.CDLL("libc.so.6")
        _GLIBC_LIBC = libc
        arena_max = max(1, int(os.getenv("MALLOC_ARENA_MAX", "2") or "2"))
        libc.mallopt(-1, 131072)     # M_TRIM_THRESHOLD = 128 KB
        libc.mallopt(-3, 131072)     # M_MMAP_THRESHOLD = 128 KB
        libc.mallopt(-8, arena_max)  # M_ARENA_MAX = 2 (caps worker-thread arenas)
        libc.malloc_trim(0)
    except Exception:
        pass


_configure_glibc_low_ram_allocator()

# Constructed protocol prefix so chat/markdown renderers never auto-link URLs in code blocks
HTTPS = "https" + "://"


def clean_url(url: str) -> str:
    """Safeguard: unwraps any accidental [url](url) Markdown links in-place while preserving path/query suffixes."""
    if not url:
        return ""
    s = url.strip()
    s = re.sub(r"\[[^\]]+\]\((https?://[^)\s]+)\)", r"\1", s)
    s = re.sub(r"^(https?://)+", r"\1", s, flags=re.IGNORECASE)
    s = re.sub(r"^\[|\]$", "", s)
    return s.strip()


def api_log(msg: str):
    """Writes API telemetry directly to unbuffered sys.stderr so Render never delays or drops log lines."""
    ts = datetime.now(ZoneInfo("Asia/Bangkok")).strftime("%H:%M:%S")
    sys.stderr.write(f"[{ts}] [API] {msg}\n")
    sys.stderr.flush()


# Load environment credentials and model defaults
load_dotenv()
DISCORD_TOKEN = os.getenv("DISCORD_BOT_TOKEN")
OWNER_USER_ID = os.getenv("OWNER_USER_ID", "").strip()

# Hardware & Concurrency Scaling (defaults tuned for Render 512 MB / 0.1 vCPU; scale via env on VPS/ARM64 hosts)
CONTAINER_RAM_LIMIT_MB = max(128, int(os.getenv("CONTAINER_RAM_LIMIT_MB", "512") or "512"))
OPENCV_THREADS = max(1, int(os.getenv("OPENCV_THREADS", "1") or "1"))
MANGA_CONCURRENCY = max(1, int(os.getenv("MANGA_CONCURRENCY", "1") or "1"))
VOICE_STT_CONCURRENCY = max(1, int(os.getenv("VOICE_STT_CONCURRENCY", "2") or "2"))
MAX_CACHED_CHANNELS = max(8, int(os.getenv("MAX_CACHED_CHANNELS", "64") or "64"))

# Groq Free LPU API Settings
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_CODE_MODEL = os.getenv("GROQ_CODE_MODEL", "openai/gpt-oss-120b")
GROQ_SEARCH_MODEL = os.getenv("GROQ_SEARCH_MODEL", "openai/gpt-oss-20b")
GROQ_CHAT_FALLBACK_MODEL = os.getenv("GROQ_CHAT_FALLBACK_MODEL", "openai/gpt-oss-20b")
GROQ_VISION_FALLBACK_MODEL = os.getenv("GROQ_VISION_FALLBACK_MODEL", "qwen/qwen3.8-27b")
GROQ_STT_MODEL = os.getenv("GROQ_STT_MODEL", "whisper-large-v3")

# Cloudflare Workers AI Free Tier (10,000 Neurons/day: FLUX Image, Gemma 4 Vision/Chat, GPT-OSS 120B/20B)
CF_ACCOUNT_ID = os.getenv("CF_ACCOUNT_ID", "").strip()
CF_API_TOKEN = os.getenv("CF_API_TOKEN", "").strip()
CF_IMAGE_MODEL = os.getenv("CF_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell").strip()
CF_VISION_MODEL = os.getenv("CF_VISION_MODEL", "@cf/google/gemma-4-26b-a4b-it").strip()
CF_VISION_FALLBACK_MODEL = os.getenv("CF_VISION_FALLBACK_MODEL", "@cf/qwen/qwen3.8-27b").strip()
CF_DECISION_MODEL = os.getenv("CF_DECISION_MODEL", "@cf/cloudflare/clef-flash").strip()
CF_CODE_MODEL = os.getenv("CF_CODE_MODEL", "@cf/openai/gpt-oss-120b").strip()
CF_CHAT_FAST_MODEL = os.getenv("CF_CHAT_FAST_MODEL", "@cf/zai-org/glm-4.7-flash").strip()

# Google AI Studio Free Tier (Decisions API + Gemini 3.8 Flash [Coding/Caching] + 3.5 Flash-Lite -> 3.1 Flash-Lite -> 3 Flash Preview + Hydrogen + Gemma 4 + Live STT)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_DECISION_MODEL = os.getenv("GEMINI_DECISION_MODEL", "gemini-decision-1").strip()
GEMINI_HEAVY_MODEL = os.getenv("GEMINI_HEAVY_MODEL", "gemini-4-hydrogen").strip()
GEMINI_CODE_FLASH_MODEL = os.getenv("GEMINI_CODE_FLASH_MODEL", "gemini-3.8-flash").strip()
GEMINI_SEARCH_MODEL = os.getenv("GEMINI_SEARCH_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite").strip()
GEMINI_PREVIEW_MODEL = os.getenv("GEMINI_PREVIEW_MODEL", "gemini-3-flash-preview").strip()
GEMINI_TRANSCRIBE_LIVE_MODEL = os.getenv("GEMINI_TRANSCRIBE_LIVE_MODEL", "gemini-3.5-transcribe-live").strip()
GEMMA_CHAT_MODEL = os.getenv("GEMMA_CHAT_MODEL", "gemma-4-31b-it").strip()
GEMMA_VISION_MODEL = os.getenv("GEMMA_VISION_MODEL", "gemma-4-26b-a4b-it").strip()
# Google Search Grounding is Paid-Tier-only on Gemini API (not available on Free Tier); default off to avoid wasting quota on 400/403
ENABLE_GEMINI_GROUNDING = os.getenv("ENABLE_GEMINI_GROUNDING", "0").strip().lower() not in ("0", "false", "no", "off")

# OpenRouter Free Tier (Emergency Multi-Page MangaBatch Vision Fallback when Google AI Studio is down)
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_MANGA_MODEL = os.getenv("OPENROUTER_MANGA_MODEL", "nvidia/nemotron-3.5-super-vl:free").strip()

# Search & Weather Defaults (Defaulting to Thung Song Hong, Lak Si: 13.862694, 100.555222)
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()
DEFAULT_WEATHER_CITY = os.getenv("DEFAULT_WEATHER_CITY", "ทุ่งสองห้อง, เขตหลักสี่, กรุงเทพฯ").strip()
DEFAULT_WEATHER_LAT = float(os.getenv("DEFAULT_WEATHER_LAT", "13.862694"))
DEFAULT_WEATHER_LON = float(os.getenv("DEFAULT_WEATHER_LON", "100.555222"))

DDGS_PROXY = os.getenv("DDGS_PROXY", "").strip() or None
YOUTUBE_PROXY_URL = os.getenv("YOUTUBE_PROXY_URL", "").strip()
SAUCENAO_API_KEY = os.getenv("SAUCENAO_API_KEY", "").strip()

# UniFi Protect Integration (Site Manager Cloud Connector; strictly owner-only)
UNIFI_API_KEY = os.getenv("UNIFI_API_KEY", "").strip()
UNIFI_CONSOLE_ID = os.getenv("UNIFI_CONSOLE_ID", "").strip()
UNIFI_PROTECT_BASE_URL = os.getenv("UNIFI_PROTECT_BASE_URL", "").strip().rstrip("/")
PROTECT_ALERT_CHANNEL_ID = int(os.getenv("PROTECT_ALERT_CHANNEL_ID", "0") or "0")
PROTECT_SNAPSHOT_CONCURRENCY = max(1, min(4, int(os.getenv("PROTECT_SNAPSHOT_CONCURRENCY", "2") or "2")))
GEMMA_PROTECT_VISION_MODEL = os.getenv("GEMMA_PROTECT_VISION_MODEL", "gemma-4-31b-it").strip()

# Render Free Web Service dynamically injects PORT (defaults to 10000)
PORT = int(os.getenv("PORT", "10000"))

# Yukino Yukinoshita Voice Profile (Cool, calm, crisp articulation)
# TTS_PRIMARY_ENGINE: "paradee" (offline MakHamTTS Paradee 1.1 INT8 for Thai + Google TTS for EN/fallback) or "google"
TTS_PRIMARY_ENGINE = os.getenv("TTS_PRIMARY_ENGINE", "paradee").strip().lower()
TTS_PARADEE_SPEED = float(os.getenv("TTS_PARADEE_SPEED", "1.18"))
TTS_PARADEE_PITCH = float(os.getenv("TTS_PARADEE_PITCH", "1.00"))
TTS_PARADEE_MODEL_DIR = os.getenv("TTS_PARADEE_MODEL_DIR", "/app/models/paradee_thai").strip()
TTS_PARADEE_IDLE_UNLOAD_SEC = max(30, int(os.getenv("TTS_PARADEE_IDLE_UNLOAD_SEC", "180") or "180"))
TTS_PARADEE_RAM_GUARD_MB = max(220, int(os.getenv("TTS_PARADEE_RAM_GUARD_MB", "340") or "340"))
TTS_PARADEE_TIMEOUT_SEC = max(3.0, float(os.getenv("TTS_PARADEE_TIMEOUT_SEC", "12.0") or "12.0"))
TTS_GOOGLE_PITCH = float(os.getenv("TTS_GOOGLE_PITCH", "0.97"))
TTS_GOOGLE_SPEED = float(os.getenv("TTS_GOOGLE_SPEED", "1.24"))
TTS_SILENCE_TRIM = os.getenv("TTS_SILENCE_TRIM", "1").strip().lower() not in ("0", "false", "no", "off")
STT_PRIMARY_LANG = os.getenv("STT_PRIMARY_LANG", "th-TH")

# Passive Multi-Speaker Voice Scribe Guardrails (Option 1: In-RAM only, auto-cleared on finish/leave)
VOICE_SCRIBE_MAX_ENTRIES = int(os.getenv("VOICE_SCRIBE_MAX_ENTRIES", "2000"))
VOICE_SCRIBE_MAX_DURATION_SEC = int(os.getenv("VOICE_SCRIBE_MAX_DURATION_SEC", "10800"))

# Multi-server allowlist & AI channel IDs
raw_guilds = os.getenv("ALLOWED_GUILD_IDS", "").strip()
ALLOWED_GUILD_IDS = {
    int(gid.strip()) for gid in raw_guilds.split(",") if gid.strip().isdigit()
}

raw_channels = os.getenv("AI_CHANNEL_IDS", "").strip()
AI_CHANNEL_IDS = {
    int(cid.strip()) for cid in raw_channels.split(",") if cid.strip().isdigit()
}

# Discord Gateway Intents
intents = discord.Intents.default()
intents.message_content = True
intents.guilds = True
intents.voice_states = True

# Concurrency locks & boot timestamp
tts_lock = asyncio.Lock()
# Global OOM guard: defaults to Semaphore(1) on 512 MB containers; scales via MANGA_CONCURRENCY on multi-core VPS hosts
manga_semaphore = asyncio.Semaphore(MANGA_CONCURRENCY)
# Caps concurrent multi-speaker STT tasks; scales via VOICE_STT_CONCURRENCY
voice_stt_semaphore = asyncio.Semaphore(VOICE_STT_CONCURRENCY)
BOOT_TIME = time.time()


class BoundedChannelDict(dict):
    """
    LRU-bounded per-channel dictionary capped at `MAX_CACHED_CHANNELS` (default 64)
    so multi-server channel caches never grow unbounded over long uptimes.
    Uses Python 3.7+ insertion-ordered `dict` (zero `OrderedDict.pop` quirks);
    read-only `.get()` avoids mutating order during iteration, while `__getitem__`
    and `__setitem__` refresh recency and evict oldest entries beyond `maxsize`.
    """

    def __init__(self, maxsize: int = MAX_CACHED_CHANNELS):
        super().__init__()
        self._maxsize = max(1, int(maxsize))

    def __getitem__(self, key):
        val = super().__getitem__(key)
        if len(self) > 1:
            super().__delitem__(key)
            super().__setitem__(key, val)
        return val

    def __setitem__(self, key, value):
        if key in self:
            super().__delitem__(key)
        super().__setitem__(key, value)
        while len(self) > self._maxsize:
            super().__delitem__(next(iter(self)))

    def setdefault(self, key, default=None):
        if key in self:
            return self[key]
        self[key] = default
        return default

    def update(self, *args, **kwargs):
        for k, v in dict(*args, **kwargs).items():
            self[k] = v


class BoundedChannelDefaultDict(BoundedChannelDict):
    """Drop-in LRU-bounded replacement for `defaultdict(factory)` keyed by Discord channel_id."""

    def __init__(self, default_factory, maxsize: int = MAX_CACHED_CHANNELS):
        super().__init__(maxsize=maxsize)
        self._default_factory = default_factory

    def __missing__(self, key):
        if self._default_factory is None:
            raise KeyError(key)
        val = self._default_factory()
        self[key] = val
        return val


class RuntimeState:
    """Centralized mutable runtime state and lightweight performance telemetry shared across all modules."""

    def __init__(self):
        self.bot = None
        self.http_session: aiohttp.ClientSession | None = None
        self.has_voice_recv: bool = False
        self.profiles_restored: bool = False
        self.active_gemini_model: str = GEMINI_SEARCH_MODEL
        self.active_gemma_model: str = GEMMA_CHAT_MODEL
        self.active_groq_search_model: str = GROQ_SEARCH_MODEL
        self.active_groq_vision_model: str = GROQ_VISION_FALLBACK_MODEL
        self.gemini_grounding_cooldown_until: float = 0.0
        self.gemini_decision_cooldown_until: float = 0.0
        self.cf_decision_cooldown_until: float = 0.0
        self.gemini_hydrogen_cooldown_until: float = 0.0
        self.gemini_transcribe_live_cooldown_until: float = 0.0
        self.gemini_hydrogen_call_timestamps: deque = deque(maxlen=5)
        self.cf_gpt_oss_cooldown_until: float = 0.0
        self.openrouter_manga_cooldown_until: float = 0.0
        self.paradee_tts_cooldown_until: float = 0.0
        self.paradee_tts_loaded: bool = False
        self.active_tts_engine: str = TTS_PRIMARY_ENGINE

        # Lightweight zero-RAM runtime telemetry counters
        self.decision_calls: int = 0
        self.decision_errors: int = 0
        self.decision_total_sec: float = 0.0
        self.search_filter_kept: int = 0
        self.search_filter_dropped: int = 0
        self.gemini_cache_hits: int = 0
        self.gemini_cached_tokens_total: int = 0
        self.provider_calls: dict[str, int] = {
            "gemini_flash": 0,
            "gemini_hydrogen": 0,
            "gemma_ai_studio": 0,
            "groq": 0,
            "cloudflare": 0,
            "openrouter": 0,
        }

    def record_decision_stat(self, elapsed_sec: float, ok: bool = True) -> None:
        self.decision_calls += 1
        if ok:
            self.decision_total_sec += max(0.0, float(elapsed_sec))
        else:
            self.decision_errors += 1

    def record_provider_call(self, provider_key: str) -> None:
        if provider_key in self.provider_calls:
            self.provider_calls[provider_key] += 1
        else:
            self.provider_calls[provider_key] = 1

    def record_gemini_cache_hit(self, cached_tokens: int) -> None:
        if cached_tokens > 0:
            self.gemini_cache_hits += 1
            self.gemini_cached_tokens_total += int(cached_tokens)

    def record_search_filter_stats(self, kept: int, dropped: int) -> None:
        self.search_filter_kept += max(0, int(kept))
        self.search_filter_dropped += max(0, int(dropped))

    def get_telemetry_summary(self) -> dict:
        ok_dec = max(0, self.decision_calls - self.decision_errors)
        avg_dec_ms = round((self.decision_total_sec / ok_dec) * 1000.0, 1) if ok_dec > 0 else 0.0
        total_sf = self.search_filter_kept + self.search_filter_dropped
        sf_drop_pct = round((self.search_filter_dropped / total_sf) * 100.0, 1) if total_sf > 0 else 0.0
        return {
            "decision_calls": self.decision_calls,
            "decision_errors": self.decision_errors,
            "decision_avg_ms": avg_dec_ms,
            "search_filter_kept": self.search_filter_kept,
            "search_filter_dropped": self.search_filter_dropped,
            "search_filter_drop_pct": sf_drop_pct,
            "gemini_cache_hits": self.gemini_cache_hits,
            "gemini_cached_tokens_total": self.gemini_cached_tokens_total,
            "provider_calls": dict(self.provider_calls),
        }


state = RuntimeState()


def get_http_session() -> aiohttp.ClientSession:
    """
    Returns the shared pooled aiohttp.ClientSession with 5-minute DNS caching and
    keep-alive connection reuse across Google AI Studio, Cloudflare, Groq, FxTwitter, and Pixiv.
    """
    if state.http_session is None or state.http_session.closed:
        connector = aiohttp.TCPConnector(
            limit=40,
            limit_per_host=12,
            ttl_dns_cache=300,
            enable_cleanup_closed=True,
        )
        state.http_session = aiohttp.ClientSession(connector=connector)
    return state.http_session


async def close_http_session():
    if state.http_session and not state.http_session.closed:
        await state.http_session.close()


# Rolling per-channel conversation memory (LRU-capped at MAX_CACHED_CHANNELS; 12 messages per channel)
channel_memory = BoundedChannelDefaultDict(lambda: deque(maxlen=12), maxsize=MAX_CACHED_CHANNELS)
# Primary topic/subject anchor per channel (LRU-capped at MAX_CACHED_CHANNELS)
channel_active_topic = BoundedChannelDict(maxsize=MAX_CACHED_CHANNELS)
# Multi-file rolling attachment buffer per channel (LRU-capped; up to 4 recent files/logs within 30-min TTL)
channel_last_attachment: BoundedChannelDefaultDict = BoundedChannelDefaultDict(
    lambda: deque(maxlen=4), maxsize=MAX_CACHED_CHANNELS
)
# Most recent live weather report per channel (LRU-capped; 30-min TTL) for follow-up questions
channel_last_weather = BoundedChannelDict(maxsize=MAX_CACHED_CHANNELS)
# False = reply to all speech in voice channel; True = require wake word ("ยูกิโนะ", etc.)
voice_wake_word_enabled = defaultdict(lambda: False)
# Active in-RAM passive Voice Scribe sessions keyed by guild_id (cleared on stop/leave/disconnect)
voice_scribe_sessions: dict[int, dict] = {}

# ==============================================================================
# OWNER-ONLY RUNTIME DEBUG LOGGER & PER-CHANNEL TURN TRACE RING BUFFER (`!debug`)
# ==============================================================================
DEBUG_DEFAULT_TTL_MINUTES = 60
DEBUG_VALID_LEVELS = ("summary", "verbose")
DEBUG_VALID_FILTERS = ("all", "web", "ocr", "route", "llm", "ui", "manga", "protect")
DEBUG_CONCRETE_FILTERS = tuple(c for c in DEBUG_VALID_FILTERS if c != "all")
DEBUG_MAX_TRACES_PER_CHANNEL = 5
DEBUG_MAX_EVENTS_PER_TRACE = 96

_DEBUG_TRACE_CTX: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "yukinon_debug_trace", default=None
)
channel_debug_traces: BoundedChannelDefaultDict = BoundedChannelDefaultDict(
    lambda: deque(maxlen=DEBUG_MAX_TRACES_PER_CHANNEL), maxsize=MAX_CACHED_CHANNELS
)
_debug_runtime_cfg: dict = {
    "enabled": False,
    "level": "summary",
    "filter": "all",
    "filter_include": None,   # None = all categories; otherwise set[str] of included categories
    "filter_exclude": set(),  # set[str] of excluded concrete categories
    "expires_at": 0.0,  # 0.0 = no auto-off timer when enabled
    "enabled_at": 0.0,
}

_DEBUG_B64_DATA_URI_RE = re.compile(r"data:image/[a-z0-9.+-]+;base64,[A-Za-z0-9+/=]{24,}", re.IGNORECASE)
_DEBUG_B64_BLOB_RE = re.compile(r"(?<![A-Za-z0-9_])(?=[A-Za-z0-9+/]*[0-9+/])[A-Za-z0-9+/]{160,}={0,2}(?![A-Za-z0-9_])")
_DEBUG_SECRET_KV_RE = re.compile(
    r"(\b(?:api[_-]?key|token|authorization|key)\s*[=:]\s*(?:Bearer\s+)?)([A-Za-z0-9._\-]{12,})",
    re.IGNORECASE,
)


def _scrub_debug_text(text: str) -> str:
    """Strips configured API secrets, bearer tokens, and raw base64 blobs from debug output."""
    if not text:
        return ""
    s = str(text)
    for secret in (
        DISCORD_TOKEN,
        GEMINI_API_KEY,
        GROQ_API_KEY,
        CF_API_TOKEN,
        OPENROUTER_API_KEY,
        TAVILY_API_KEY,
        SAUCENAO_API_KEY,
        UNIFI_API_KEY,
        UNIFI_CONSOLE_ID,
        DDGS_PROXY,
        YOUTUBE_PROXY_URL,
    ):
        if secret and len(secret) >= 8 and secret in s:
            s = s.replace(secret, "[REDACTED]")
    s = _DEBUG_SECRET_KV_RE.sub(r"\1[REDACTED]", s)
    s = _DEBUG_B64_DATA_URI_RE.sub("<data-uri-base64-omitted>", s)
    s = _DEBUG_B64_BLOB_RE.sub("<base64-omitted>", s)
    return s


def _compact_debug_preview(text: str, max_len: int) -> str:
    cleaned = re.sub(r"\s+", " ", _scrub_debug_text(text or "")).strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max(16, max_len - 3)].rstrip() + "..."


def _refresh_debug_expiry() -> None:
    if _debug_runtime_cfg["enabled"]:
        exp = float(_debug_runtime_cfg.get("expires_at") or 0.0)
        if exp > 0.0 and time.time() >= exp:
            _debug_runtime_cfg["enabled"] = False
            _debug_runtime_cfg["expires_at"] = 0.0
            api_log("DebugMode -> auto-disabled (TTL expired)")


def _parse_debug_filter_spec(
    raw_spec: str,
    current_include: set[str] | None = None,
    current_exclude: set[str] | None = None,
) -> tuple[set[str] | None, set[str], str]:
    """Parses single, multi-category, exclusion (`all -protect`, `-protect`), or incremental (`+ocr`, `-ui`) debug filter expressions."""
    raw_tokens = [t.strip().lower() for t in re.split(r"[\s,]+", str(raw_spec or "").strip()) if t.strip()]
    if not raw_tokens:
        raise ValueError("invalid_filter:empty")
    parsed: list[tuple[str, str]] = []
    for tok in raw_tokens:
        if tok[0] == "+":
            op, name = "+", tok[1:].strip()
        elif tok[0] in ("-", "!", "~"):
            op, name = "-", tok[1:].strip()
        else:
            op, name = "", tok
        if name not in DEBUG_VALID_FILTERS or (op == "-" and name == "all"):
            raise ValueError(f"invalid_filter:{tok}")
        parsed.append((op, name))

    has_plain = any(op == "" for op, _ in parsed)
    has_plus_all = any(op == "+" and nm == "all" for op, nm in parsed)
    if has_plain or has_plus_all:
        inc: set[str] | None = None if any(nm == "all" for _, nm in parsed) else set()
        exc: set[str] = set()
        for op, nm in parsed:
            if nm == "all":
                inc = None
                exc.clear()
            elif op == "-":
                if inc is None:
                    exc.add(nm)
                else:
                    inc.discard(nm)
            else:
                if inc is None:
                    exc.discard(nm)
                else:
                    inc.add(nm)
    else:
        inc = None if current_include is None else set(current_include)
        exc = set(current_exclude or ())
        if inc is not None and all(op == "-" for op, _ in parsed) and all(nm not in inc for _, nm in parsed):
            inc = None
            exc = {nm for _, nm in parsed}
        else:
            for op, nm in parsed:
                if op == "+":
                    if inc is None:
                        exc.discard(nm)
                    else:
                        inc.add(nm)
                else:
                    if inc is None:
                        exc.add(nm)
                    else:
                        inc.discard(nm)
                        if not inc:
                            inc = None
                            exc = {nm}

    if inc is not None:
        inc -= exc
        if not inc:
            raise ValueError("invalid_filter:empty")
        if inc == set(DEBUG_CONCRETE_FILTERS):
            inc = None
            exc = set()
        else:
            exc = set()
    elif len(exc) >= len(DEBUG_CONCRETE_FILTERS):
        raise ValueError("invalid_filter:empty")

    if inc is None and not exc:
        disp = "all"
    elif inc is None:
        disp = "all," + ",".join(f"-{c}" for c in sorted(exc))
    else:
        disp = ",".join(sorted(inc))
    return inc, exc, disp


def is_debug_enabled(category: str = "all") -> bool:
    _refresh_debug_expiry()
    if not _debug_runtime_cfg["enabled"]:
        return False
    cat = str(category or "").strip().lower()
    if cat in ("all", "turn"):
        return True
    inc = _debug_runtime_cfg.get("filter_include")
    exc = _debug_runtime_cfg.get("filter_exclude") or set()
    if inc is None:
        return cat not in exc
    return (cat in inc) and (cat not in exc)


def is_debug_verbose(category: str = "all") -> bool:
    """Returns True when live debug is active for `category` AND level is set to `verbose`."""
    return is_debug_enabled(category) and (_debug_runtime_cfg.get("level") == "verbose")


def has_active_turn_trace() -> bool:
    """Returns True when the current async task already has an active turn trace context."""
    return _DEBUG_TRACE_CTX.get() is not None


def set_debug_mode(
    enabled: bool | None = None,
    minutes: int | None = None,
    level: str | None = None,
    cat_filter: str | None = None,
) -> dict:
    _refresh_debug_expiry()
    now = time.time()
    if level is not None:
        lv = str(level).strip().lower()
        if lv in ("sum", "short", "brief"):
            lv = "summary"
        elif lv in ("v", "full", "detail", "detailed"):
            lv = "verbose"
        if lv not in DEBUG_VALID_LEVELS:
            raise ValueError(f"invalid_level:{level}")
        _debug_runtime_cfg["level"] = lv
    if cat_filter is not None:
        inc, exc, disp = _parse_debug_filter_spec(
            cat_filter,
            current_include=_debug_runtime_cfg.get("filter_include"),
            current_exclude=_debug_runtime_cfg.get("filter_exclude"),
        )
        _debug_runtime_cfg["filter_include"] = inc
        _debug_runtime_cfg["filter_exclude"] = exc
        _debug_runtime_cfg["filter"] = disp
    if enabled is not None:
        _debug_runtime_cfg["enabled"] = bool(enabled)
        if enabled:
            ttl_m = DEBUG_DEFAULT_TTL_MINUTES if minutes is None else max(0, min(1440, int(minutes)))
            _debug_runtime_cfg["enabled_at"] = now
            _debug_runtime_cfg["expires_at"] = (now + ttl_m * 60.0) if ttl_m > 0 else 0.0
        else:
            _debug_runtime_cfg["expires_at"] = 0.0
    return get_debug_status()


def get_debug_status(channel_id: int | None = None) -> dict:
    _refresh_debug_expiry()
    now = time.time()
    exp = float(_debug_runtime_cfg.get("expires_at") or 0.0)
    rem_min = max(0, int((exp - now + 59) // 60)) if (_debug_runtime_cfg["enabled"] and exp > now) else 0
    ch_traces = len(channel_debug_traces.get(channel_id) or ()) if channel_id is not None else 0
    return {
        "enabled": bool(_debug_runtime_cfg["enabled"]),
        "level": str(_debug_runtime_cfg["level"]),
        "filter": str(_debug_runtime_cfg["filter"]),
        "remaining_minutes": rem_min,
        "unlimited": bool(_debug_runtime_cfg["enabled"] and exp == 0.0),
        "channel_traces": ch_traces,
    }


def begin_turn_trace(channel_id: int | None, user_preview: str = "", kind: str = "chat") -> str:
    """Starts a per-turn trace context (always recorded in the tiny 5-turn ring buffer)."""
    trace_id = f"t-{uuid.uuid4().hex[:4]}"
    ts_str = datetime.now(ZoneInfo("Asia/Bangkok")).strftime("%H:%M:%S")
    rec = {
        "id": trace_id,
        "ts": ts_str,
        "started_at": time.monotonic(),
        "channel_id": channel_id,
        "kind": str(kind or "chat"),
        "input": _compact_debug_preview(user_preview, 240),
        "events": [],
    }
    _DEBUG_TRACE_CTX.set(rec)
    if channel_id is not None:
        channel_debug_traces[channel_id].append(rec)
    if is_debug_enabled("turn"):
        sys.stderr.write(
            f"[{ts_str}] [DBG][{trace_id}] [turn] START kind={rec['kind']} ch={channel_id} "
            f"input='{rec['input']}'\n"
        )
        sys.stderr.flush()
    return trace_id


def debug_log(category: str, event: str, detail: str = "", *, preview: str = "") -> None:
    """
    Records a structured stage event to the active turn's ring buffer (for `!debug last`)
    and streams `[DBG]` lines to Render stderr when `!debug` is enabled. Zero overhead when idle.
    """
    cat = str(category or "general").strip().lower()
    live_on = is_debug_enabled(cat)
    trace = _DEBUG_TRACE_CTX.get()
    if not live_on and trace is None:
        return

    ts_str = datetime.now(ZoneInfo("Asia/Bangkok")).strftime("%H:%M:%S")
    clean_detail = _compact_debug_preview(detail, 320) if detail else ""
    detail_verbose = _compact_debug_preview(detail, 900) if detail else ""
    prev_summary = _compact_debug_preview(preview, 260) if preview else ""
    prev_verbose = _compact_debug_preview(preview, 3000) if preview else ""

    if trace is not None and len(trace["events"]) < DEBUG_MAX_EVENTS_PER_TRACE:
        trace["events"].append({
            "ts": ts_str,
            "cat": cat,
            "event": str(event),
            "detail": clean_detail,
            "detail_verbose": detail_verbose,
            "preview_summary": prev_summary,
            "preview_verbose": prev_verbose,
        })

    if live_on:
        tid = trace["id"] if trace else "no-turn"
        is_verbose = (_debug_runtime_cfg.get("level") == "verbose")
        det_out = detail_verbose if is_verbose else clean_detail
        prev_out = prev_verbose if is_verbose else prev_summary
        parts = [p for p in (det_out, f"preview='{prev_out}'" if prev_out else "") if p]
        body = " | ".join(parts)
        sys.stderr.write(f"[{ts_str}] [DBG][{tid}] [{cat}] {event}" + (f" -> {body}\n" if body else "\n"))
        sys.stderr.flush()


def format_channel_trace(
    channel_id: int | None,
    index_from_last: int = 1,
    verbose: bool = False,
) -> tuple[str, str]:
    """Formats a recorded turn trace from `channel_debug_traces`. Returns `(trace_id, formatted_text)`."""
    if channel_id is None:
        return "", ""
    traces = list(channel_debug_traces.get(channel_id) or ())
    if not traces:
        return "", ""
    idx = max(1, min(len(traces), int(index_from_last)))
    rec = traces[-idx]
    lines = [
        f"=== Debug Trace {rec['id']} ({rec['ts']} | kind={rec['kind']} | #{idx} from latest of {len(traces)}) ===",
        f"Input: {rec.get('input') or '(empty)'}",
        "",
    ]
    for ev in rec.get("events") or ():
        det = (ev.get("detail_verbose") or ev.get("detail")) if verbose else ev.get("detail")
        prev = ev.get("preview_verbose") if verbose else ev.get("preview_summary")
        parts = [p for p in (det, f"preview='{prev}'" if prev else "") if p]
        suffix = f" -> {' | '.join(parts)}" if parts else ""
        lines.append(f"[{ev['ts']}] [{ev['cat']}] {ev['event']}{suffix}")
    if not rec.get("events"):
        lines.append("(No trace events recorded for this turn)")
    return rec["id"], "\n".join(lines)


_DEBUG_HELP_TEXT = (
    "**`!debug`**\n"
    "- `!debug` — สลับเปิด/ปิด Live `[DBG]` logs บน Render (เปิดค่าเริ่มต้นปิดอัตโนมัติใน 60 นาที)\n"
    "- `!debug [นาที]` หรือ `!debug on [นาที]` — เปิดแบบระบุเวลาปิดอัตโนมัติ (`0` = เปิดค้างจนกว่าจะปิดเอง)\n"
    "- `!debug off` — ปิด Live logs ทันที\n"
    "- `!debug level <summary|verbose>` — ปรับความละเอียด (`summary` ~260 ตัวอักษร / `verbose` ~3000 ตัวอักษร + detail เต็ม)\n"
    "- `!debug filter <หมวด... | all -หมวด | +หมวด | -หมวด>` — กรองหลายหมวดหรือยกเว้นได้ เช่น `!debug filter all -protect`, `!debug filter ocr manga llm`\n"
    "- `!debug status` — ดูสถานะปัจจุบัน\n"
    "- `!debug last [summary|full|1-5]` — ดู trace ย้อนหลังของรอบล่าสุดในห้องนี้ (ยึดตาม level ปัจจุบัน และบันทึกย้อนหลัง 5 รอบเสมอ)"
)


def handle_debug_command_args(raw_args: str, channel_id: int | None) -> tuple[str, str | None, str]:
    """
    Pure command dispatcher for owner-only `!debug`.
    Returns `(reply_message, optional_txt_file_content, suggested_filename)`.
    """
    tokens = [t for t in (raw_args or "").strip().split() if t]
    st_before = get_debug_status(channel_id)

    # Bare `!debug` -> toggles ON (60m default) if OFF, or OFF if already ON
    if not tokens:
        if st_before["enabled"]:
            set_debug_mode(enabled=False)
            return "ปิดโหมด Debug แล้วค่ะ (ยังใช้ `!debug last` ดูย้อนหลัง 5 รอบล่าสุดได้เสมอนะคะ)", None, ""
        st = set_debug_mode(enabled=True, minutes=DEBUG_DEFAULT_TTL_MINUTES)
        return (
            f"เปิดโหมด Debug แล้วค่ะ (ระดับ: `{st['level']}` | ตัวกรอง: `{st['filter']}` | "
            f"ปิดอัตโนมัติใน `{st['remaining_minutes']}` นาที — พิมพ์ `!debug` อีกครั้งหรือ `!debug off` เพื่อปิดนะคะ)"
        ), None, ""

    cmd = tokens[0].lower()
    rest = tokens[1:]

    if cmd in ("help", "?", "-h"):
        return _DEBUG_HELP_TEXT, None, ""

    # Bare numeric `!debug 30` or `!debug 0` -> turn ON with explicit TTL
    if cmd.isdigit():
        mins = int(cmd)
        st = set_debug_mode(enabled=True, minutes=mins)
        ttl_txt = "ไม่จำกัดเวลา (จนกว่าจะปิดหรือรีสตาร์ท)" if st["unlimited"] else f"ปิดอัตโนมัติใน `{st['remaining_minutes']}` นาที"
        return (
            f"เปิดโหมด Debug แล้วค่ะ (ระดับ: `{st['level']}` | ตัวกรอง: `{st['filter']}` | {ttl_txt})"
        ), None, ""

    if cmd in ("on", "enable", "start", "เปิด"):
        mins = DEBUG_DEFAULT_TTL_MINUTES
        if rest:
            if not rest[0].isdigit():
                return "ระบุจำนวนนาทีเป็นตัวเลขนะคะ เช่น `!debug on 30` หรือ `!debug on 0` ค่ะ", None, ""
            mins = int(rest[0])
        st = set_debug_mode(enabled=True, minutes=mins)
        ttl_txt = "ไม่จำกัดเวลา" if st["unlimited"] else f"ปิดอัตโนมัติใน `{st['remaining_minutes']}` นาที"
        return (
            f"เปิดโหมด Debug แล้วค่ะ (ระดับ: `{st['level']}` | ตัวกรอง: `{st['filter']}` | {ttl_txt})"
        ), None, ""

    if cmd in ("off", "disable", "stop", "ปิด"):
        set_debug_mode(enabled=False)
        return "ปิดโหมด Debug แล้วค่ะ (ยังใช้ `!debug last` ดูย้อนหลัง 5 รอบล่าสุดได้เสมอนะคะ)", None, ""

    if cmd in ("status", "stat", "info"):
        st = get_debug_status(channel_id)
        state_str = (
            ("เปิดอยู่ (ไม่จำกัดเวลา)" if st["unlimited"] else f"เปิดอยู่ (เหลืออีก `{st['remaining_minutes']}` นาที)")
            if st["enabled"]
            else "ปิดอยู่"
        )
        return (
            f"**สถานะโหมด Debug:** {state_str}\n"
            f"- **Level:** `{st['level']}` | **Filter:** `{st['filter']}`\n"
            f"- **Buffered Traces (ห้องนี้):** `{st['channel_traces']}/{DEBUG_MAX_TRACES_PER_CHANNEL}` รอบ (เรียกดูด้วย `!debug last`)"
        ), None, ""

    if cmd in ("level", "lvl"):
        if not rest:
            return f"ระบุระดับที่ต้องการด้วยนะคะ (`summary` หรือ `verbose` — ตอนนี้คือ `{st_before['level']}`)", None, ""
        try:
            st = set_debug_mode(level=rest[0])
            return f"ปรับระดับ Debug เป็น `{st['level']}` เรียบร้อยแล้วค่ะ", None, ""
        except ValueError:
            return "ระดับ Debug รองรับเฉพาะ `summary` หรือ `verbose` นะคะ", None, ""

    if cmd in ("filter", "flt", "cat"):
        if not rest:
            return (
                f"ระบุตัวกรองที่ต้องการด้วยนะคะ (`{'|'.join(DEBUG_VALID_FILTERS)}` เช่น `all -protect`, `ocr manga llm`, `+web`, `-ui` — ตอนนี้คือ `{st_before['filter']}`)"
            ), None, ""
        try:
            st = set_debug_mode(cat_filter=" ".join(rest))
            return f"ตั้งตัวกรอง Debug เป็น `{st['filter']}` เรียบร้อยแล้วค่ะ", None, ""
        except ValueError:
            return f"ตัวกรองรองรับเฉพาะ: `{'`, `'.join(DEBUG_VALID_FILTERS)}` (ระบุหลายหมวดหรือใส่ `-หมวด` เพื่อยกเว้นได้ เช่น `!debug filter all -protect`) ค่ะ", None, ""

    if cmd in ("last", "trace", "tail"):
        verbose_flag = (st_before["level"] == "verbose")
        idx = 1
        for tok in rest:
            tl = tok.lower()
            if tl in ("full", "verbose", "v"):
                verbose_flag = True
            elif tl in ("summary", "sum", "short", "brief"):
                verbose_flag = False
            elif tl.isdigit():
                idx = max(1, min(DEBUG_MAX_TRACES_PER_CHANNEL, int(tl)))
        tid, text_out = format_channel_trace(channel_id, index_from_last=idx, verbose=verbose_flag)
        if not text_out:
            return "ยังไม่มีบันทึก trace ในห้องแชทนี้เลยค่ะ ลองส่งข้อความให้ฉันตอบสักรอบก่อนนะคะ", None, ""
        # A fence inside a preview would close the block early; zero-width spaces break it up
        text_out = text_out.replace("```", "`\u200b`\u200b`")
        if len(text_out) <= 1850:
            return f"```text\n{text_out}\n```", None, ""
        return (
            f"บันทึก Debug Trace `{tid}` ยาวเกิน 1,850 ตัวอักษร ฉันแนบเป็นไฟล์ให้ด้านล่างนะคะ:"
        ), text_out, f"debug_trace_{tid}.txt"

    return _DEBUG_HELP_TEXT, None, ""

# ==============================================================================
# ZERO-RAM /tmp IMAGE CACHE (15-min TTL, 50 MB cap — speeds up In-Bubble & OCR re-check follow-ups)
# ==============================================================================
TEMP_IMG_CACHE_DIR = os.path.join(tempfile.gettempdir(), "yukinon_img_cache")
TEMP_IMG_CACHE_TTL_SEC = 900
TEMP_IMG_CACHE_MAX_BYTES = max(10, int(os.getenv("TEMP_IMG_CACHE_MAX_MB", "50") or "50")) * 1024 * 1024
MAX_TEMP_IMG_CACHE_IMAGES = 24


def _dir_size_bytes(path: str) -> int:
    total = 0
    try:
        for entry in os.scandir(path):
            if entry.is_file():
                total += entry.stat().st_size
    except OSError:
        pass
    return total


def prune_temp_image_cache(ttl_sec: int = TEMP_IMG_CACHE_TTL_SEC):
    """Evicts expired (>ttl_sec) or oldest /tmp image cache buckets beyond TEMP_IMG_CACHE_MAX_BYTES."""
    if not os.path.isdir(TEMP_IMG_CACHE_DIR):
        return
    now = time.time()
    buckets: list[tuple[float, int, str]] = []
    try:
        for entry in os.scandir(TEMP_IMG_CACHE_DIR):
            if not entry.is_dir():
                continue
            try:
                mtime = entry.stat().st_mtime
            except OSError:
                continue
            if (now - mtime) >= ttl_sec:
                shutil.rmtree(entry.path, ignore_errors=True)
            else:
                buckets.append((mtime, _dir_size_bytes(entry.path), entry.path))
    except OSError:
        return

    total_sz = sum(sz for _, sz, _ in buckets)
    if total_sz > TEMP_IMG_CACHE_MAX_BYTES:
        buckets.sort(key=lambda x: x[0])
        for _, sz, b_path in buckets:
            if total_sz <= TEMP_IMG_CACHE_MAX_BYTES:
                break
            shutil.rmtree(b_path, ignore_errors=True)
            total_sz -= sz


def save_temp_image_cache(
    msg_id: int,
    images_list: list,
    meta_sections: list[str] | None = None,
) -> None:
    """
    Spills downloaded embed/attachment image bytes to `/tmp/yukinon_img_cache/<msg_id>/`
    so clicking 'แปลลงภาพ (In-Bubble)' reuses them instantly with zero RAM footprint.
    """
    if not msg_id or not images_list:
        return
    try:
        os.makedirs(TEMP_IMG_CACHE_DIR, exist_ok=True)
        bucket_dir = os.path.join(TEMP_IMG_CACHE_DIR, str(int(msg_id)))
        tmp_dir = f"{bucket_dir}.tmp"
        shutil.rmtree(tmp_dir, ignore_errors=True)
        os.makedirs(tmp_dir, exist_ok=True)

        manifest_files = []
        for idx, item in enumerate(images_list[:MAX_TEMP_IMG_CACHE_IMAGES]):
            raw_b = item[0]
            orig_fname = str(item[1] or f"img_{idx + 1}.jpg")
            if not raw_b:
                continue
            safe_ext = os.path.splitext(orig_fname)[1].lower()
            if safe_ext not in (".jpg", ".jpeg", ".png", ".webp"):
                safe_ext = ".jpg"
            disk_name = f"p{idx + 1:02d}{safe_ext}"
            with open(os.path.join(tmp_dir, disk_name), "wb") as f:
                f.write(raw_b)
            manifest_files.append({"disk": disk_name, "filename": orig_fname})

        if not manifest_files:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return

        manifest = {
            "ts": time.time(),
            "files": manifest_files,
            "meta_sections": list(meta_sections or []),
        }
        with open(os.path.join(tmp_dir, "meta.json"), "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, ensure_ascii=False)

        shutil.rmtree(bucket_dir, ignore_errors=True)
        os.replace(tmp_dir, bucket_dir)
        prune_temp_image_cache()
    except Exception:
        pass


def get_temp_image_cache_count(msg_id: int, ttl_sec: int = TEMP_IMG_CACHE_TTL_SEC) -> int:
    """Returns cached image count for `msg_id` by reading only `meta.json` (zero image RAM)."""
    if not msg_id:
        return 0
    bucket_dir = os.path.join(TEMP_IMG_CACHE_DIR, str(int(msg_id)))
    meta_path = os.path.join(bucket_dir, "meta.json")
    if not os.path.isfile(meta_path):
        return 0
    try:
        with open(meta_path, "r", encoding="utf-8") as mf:
            manifest = json.load(mf)
        if (time.time() - float(manifest.get("ts") or 0.0)) >= ttl_sec:
            return 0
        return len(manifest.get("files") or [])
    except Exception:
        return 0


def load_temp_image_cache(
    msg_id: int, ttl_sec: int = TEMP_IMG_CACHE_TTL_SEC
) -> tuple[list[tuple[bytes, str]], list[str]] | None:
    """Loads cached `(pages_input, meta_sections)` for `msg_id` from `/tmp` if fresh."""
    if not msg_id:
        return None
    bucket_dir = os.path.join(TEMP_IMG_CACHE_DIR, str(int(msg_id)))
    meta_path = os.path.join(bucket_dir, "meta.json")
    if not os.path.isfile(meta_path):
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as mf:
            manifest = json.load(mf)
        if (time.time() - float(manifest.get("ts") or 0.0)) >= ttl_sec:
            shutil.rmtree(bucket_dir, ignore_errors=True)
            return None
        pages: list[tuple[bytes, str]] = []
        for entry in manifest.get("files") or []:
            fpath = os.path.join(bucket_dir, entry["disk"])
            if os.path.isfile(fpath):
                with open(fpath, "rb") as f:
                    pages.append((f.read(), entry.get("filename") or entry["disk"]))
        if not pages:
            return None
        return pages, list(manifest.get("meta_sections") or [])
    except Exception:
        return None


_last_disk_prune_at = 0.0

# Per-user request ceiling so one person cannot drain the free-tier quotas (0 disables)
USER_RATE_LIMIT_PER_MIN = max(0, int(os.getenv("USER_RATE_LIMIT_PER_MIN", "20") or "20"))
_user_request_times: dict[int, deque] = {}


def allow_user_request(user_id: int) -> bool:
    """Sliding one-minute window per user. Records the request when it is allowed."""
    if USER_RATE_LIMIT_PER_MIN <= 0:
        return True
    now = time.monotonic()
    if len(_user_request_times) > 1024:
        for uid in [u for u, q in _user_request_times.items() if not q or now - q[-1] >= 60.0]:
            del _user_request_times[uid]
    times = _user_request_times.setdefault(user_id, deque())
    while times and now - times[0] >= 60.0:
        times.popleft()
    if len(times) >= USER_RATE_LIMIT_PER_MIN:
        return False
    times.append(now)
    return True


def prune_stale_attachments(ttl_sec: int = 1800):
    """Evicts cached channel attachments older than ttl_sec (default 30 mins) and stale /tmp image caches."""
    now = time.time()
    empty_cids = []
    for cid, entries in list(channel_last_attachment.items()):
        while entries and (now - entries[0].get("timestamp", 0) >= ttl_sec):
            entries.popleft()
        if not entries:
            empty_cids.append(cid)
    for cid in empty_cids:
        channel_last_attachment.pop(cid, None)
    # The disk scan runs on the event loop, so throttle it (saves still prune immediately)
    global _last_disk_prune_at
    if now - _last_disk_prune_at >= 60.0:
        _last_disk_prune_at = now
        prune_temp_image_cache()


def get_cached_channel_attachments(
    channel_id: int | None,
    ttl_sec: int = 1800,
    max_total_chars: int = 85000,
    code_only: bool = False,
) -> str:
    """Returns combined recent attachments for a channel in chronological order within RAM/token bounds."""
    if channel_id is None:
        return ""
    prune_stale_attachments(ttl_sec)
    entries = list(channel_last_attachment.get(channel_id) or ())
    if not entries:
        return ""

    selected = []
    used_chars = 0
    for item in reversed(entries):
        if code_only and not item.get("is_code"):
            continue
        c = item.get("content") or ""
        if not c:
            continue
        if used_chars + len(c) > max_total_chars and selected:
            break
        selected.append(c[:max_total_chars])
        used_chars += len(c[:max_total_chars])

    selected.reverse()
    return "\n\n".join(selected)


def channel_has_recent_code_attachment(channel_id: int | None, ttl_sec: int = 1800) -> bool:
    if channel_id is None:
        return False
    prune_stale_attachments(ttl_sec)
    return any(item.get("is_code") for item in channel_last_attachment.get(channel_id, ()))


def get_latest_channel_image_attachment_meta(channel_id: int | None, ttl_sec: int = 1800) -> dict | None:
    """Returns metadata for the most recent cached image attachment in `channel_id`."""
    if channel_id is None:
        return None
    prune_stale_attachments(ttl_sec)
    entries = list(channel_last_attachment.get(channel_id) or ())
    for item in reversed(entries):
        if item.get("has_image") and item.get("msg_id"):
            return item
    return None


def get_latest_channel_attachment_meta(channel_id: int | None, ttl_sec: int = 1800) -> dict | None:
    """Returns metadata for the single most recent cached attachment (image, code, or doc) in `channel_id`."""
    if channel_id is None:
        return None
    prune_stale_attachments(ttl_sec)
    entries = list(channel_last_attachment.get(channel_id) or ())
    return entries[-1] if entries else None


def release_unused_memory() -> tuple[float, float]:
    """
    Forces Python's full generation-2 garbage collector and Linux glibc (`mallopt` + `malloc_trim`)
    to immediately return freed heap memory (such as Pillow manga buffers) back to the OS kernel.
    Returns (before_mb, after_mb).
    """
    import psutil

    proc = psutil.Process(os.getpid())
    before_mb = round(proc.memory_info().rss / (1024 ** 2), 1)

    prune_stale_attachments()
    gc.collect(2)

    try:
        libc = _GLIBC_LIBC or ctypes.CDLL("libc.so.6")
        libc.mallopt(-1, 131072)
        libc.mallopt(-3, 131072)
        libc.malloc_trim(0)
    except Exception:
        pass

    after_mb = round(proc.memory_info().rss / (1024 ** 2), 1)
    return before_mb, after_mb


# --- Shared Constants & Compiled Regex Patterns ---
# Vocabulary-style intent patterns come from `intent_lexicon.LEXICON` (editable at runtime via `!lexicon`);
# structural/grammar regexes below stay hand-written.
VOICE_WAKE_WORDS = (
    "ยูกิโนะ", "ยูคิโนะ", "ยูกิน่อน", "ยูคิน่อน", "ยูกิ", "ยูคิ",
    "yukino", "yukinon", "yuki", "บอท", "ไต้ฝุ่น", "typhoon", "bot"
)

CODE_AND_LOG_EXTENSIONS = (
    ".java", ".py", ".js", ".ts", ".tsx", ".jsx", ".vue", ".svelte",
    ".c", ".cpp", ".h", ".hpp", ".cs", ".go", ".rs", ".php", ".rb",
    ".kt", ".swift", ".scala", ".sql", ".pls", ".plb", ".pks", ".pkb",
    ".sh", ".bash", ".ps1", ".json", ".yaml", ".yml", ".xml", ".toml",
    ".ini", ".gradle", ".properties", ".dockerfile", ".html", ".css",
    ".scss", ".log", ".diff", ".patch"
)
PLAIN_TEXT_EXTENSIONS = (".txt", ".md", ".csv", ".rst", ".env.example")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
AUDIO_EXTENSIONS = (".ogg", ".wav", ".mp3", ".m4a", ".flac")

# Debian `fonts-tlwg-garuda-otf` installs OpenType (.otf) under `/usr/share/fonts/opentype/tlwg/`.
# Prioritize Garuda OTF/TTF (full Thai + Latin + digits + ASCII punctuation coverage) before
# `NotoSansThai-Bold.ttf`, which is Thai-only on Debian and renders ASCII/digits/quotes as tofu boxes [].
FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/tlwg/Garuda-Bold.otf",
    "/usr/share/fonts/opentype/tlwg/Garuda.otf",
    "/usr/share/fonts/truetype/tlwg/Garuda-Bold.ttf",
    "/usr/share/fonts/truetype/tlwg/Garuda.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansThai-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)

CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")

THAI_WEEKDAYS = (
    "วันจันทร์", "วันอังคาร", "วันพุธ", "วันพฤหัสบดี", "วันศุกร์", "วันเสาร์", "วันอาทิตย์"
)
THAI_MONTHS = (
    "", "มกราคม", "กุมภาพันธ์", "มีนาคม", "เมษายน", "พฤษภาคม", "มิถุนายน",
    "กรกฎาคม", "สิงหาคม", "กันยายน", "ตุลาคม", "พฤศจิกายน", "ธันวาคม"
)

THAI_LOCATION_COORDS = {
    "ทุ่งสองห้อง": (13.862694, 100.555222, "ทุ่งสองห้อง, เขตหลักสี่", "Lak+Si"),
    "หลักสี่": (13.862694, 100.555222, "ทุ่งสองห้อง, เขตหลักสี่", "Lak+Si"),
    "แจ้งวัฒนะ": (13.8892, 100.5630, "แจ้งวัฒนะ, หลักสี่/ปากเกร็ด", "Lak+Si"),
    "ดอนเมือง": (13.9133, 100.5942, "เขตดอนเมือง, กรุงเทพฯ", "Don+Mueang"),
    "บางเขน": (13.8739, 100.5964, "เขตบางเขน, กรุงเทพฯ", "Bang+Khen"),
    "จตุจักร": (13.8286, 100.5597, "เขตจตุจักร, กรุงเทพฯ", "Chatuchak"),
    "ปากเกร็ด": (13.9125, 100.4981, "ปากเกร็ด, นนทบุรี", "Nonthaburi"),
    "นนทบุรี": (13.8591, 100.5217, "นนทบุรี", "Nonthaburi"),
    "ปทุมธานี": (14.0208, 100.5250, "ปทุมธานี", "Pathum+Thani"),
    "สมุทรปราการ": (13.5991, 100.5998, "สมุทรปราการ", "Samut+Prakan"),
    "กรุงเทพ": (13.7563, 100.5018, "กรุงเทพมหานคร", "Bangkok"),
    "กทม": (13.7563, 100.5018, "กรุงเทพมหานคร", "Bangkok"),
    # shortcut: common Bangkok areas only, other area names still count as unsupported; use a geocoder if needed
    "สยาม": (13.7456, 100.5340, "สยาม, เขตปทุมวัน, กรุงเทพฯ", "Pathum+Wan"),
    "สีลม": (13.7286, 100.5340, "สีลม, เขตบางรัก, กรุงเทพฯ", "Bang+Rak"),
    "สุขุมวิท": (13.7380, 100.5608, "สุขุมวิท, กรุงเทพฯ", "Watthana"),
    "ลาดพร้าว": (13.8036, 100.6075, "เขตลาดพร้าว, กรุงเทพฯ", "Lat+Phrao"),
    "เชียงใหม่": (18.7883, 98.9853, "เชียงใหม่", "Chiang+Mai"),
    "เชียงราย": (19.9105, 99.8406, "เชียงราย", "Chiang+Rai"),
    "ภูเก็ต": (7.8804, 98.3923, "ภูเก็ต", "Phuket"),
    "ขอนแก่น": (16.4322, 102.8236, "ขอนแก่น", "Khon+Kaen"),
    "โคราช": (14.9799, 102.0978, "นครราชสีมา", "Nakhon+Ratchasima"),
    "นครราชสีมา": (14.9799, 102.0978, "นครราชสีมา", "Nakhon+Ratchasima"),
    "ชลบุรี": (13.3611, 100.9847, "ชลบุรี", "Chonburi"),
    "พัทยา": (12.9236, 100.8825, "พัทยา, ชลบุรี", "Pattaya"),
    "หาดใหญ่": (7.0086, 100.4747, "หาดใหญ่, สงขลา", "Hat+Yai"),
    "สงขลา": (7.1898, 100.5954, "สงขลา", "Songkhla"),
    "อุดรธานี": (17.4156, 102.7872, "อุดรธานี", "Udon+Thani"),
    "อุบลราชธานี": (15.2287, 104.8564, "อุบลราชธานี", "Ubon+Ratchathani"),
    "พิษณุโลก": (16.8211, 100.2659, "พิษณุโลก", "Phitsanulok"),
    "สุราษฎร์ธานี": (9.1382, 99.3217, "สุราษฎร์ธานี", "Surat+Thani"),
    "นครศรีธรรมราช": (8.4304, 99.9631, "นครศรีธรรมราช", "Nakhon+Si+Thammarat"),
    "ระยอง": (12.6814, 101.2816, "ระยอง", "Rayong"),
    "อยุธยา": (14.3532, 100.5684, "พระนครศรีอยุธยา", "Ayutthaya"),
}

WMO_WEATHER_TH = {
    0: "ท้องฟ้าแจ่มใส",
    1: "มีเมฆบางส่วน",
    2: "มีเมฆปานกลาง",
    3: "มีเมฆมาก/ครึ้มฟ้าครึ้มฝน",
    45: "มีหมอก",
    48: "มีหมอกลงจัด",
    51: "ฝนตกปรอยๆ เบาบาง",
    53: "ฝนตกปรอยๆ ปานกลาง",
    55: "ฝนตกปรอยๆ ค่อนข้างหนัก",
    61: "ฝนตกเล็กน้อย",
    63: "ฝนตกปานกลาง",
    65: "ฝนตกหนัก",
    80: "ฝนฟ้าคะนองเป็นแห่งๆ เล็กน้อย",
    81: "ฝนฟ้าคะนองปานกลาง",
    82: "ฝนฟ้าคะนองรุนแรง/ฝนตกหนักมาก",
    95: "พายุฝนฟ้าคะนอง",
    96: "พายุฝนฟ้าคะนองและมีลมกระโชกแรง",
    99: "พายุฝนฟ้าคะนองรุนแรง",
}

THAI_CHAR_REGEX = re.compile(r"[\u0E00-\u0E7F]")
CJK_LEAK_REGEX = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]+")
CAT_TOPIC_REGEX = get_pattern("cat_topic")
STUTTER_REGEX = re.compile(
    r"(?:([ก-ฮA-Za-z])-[เแโใไ]?\1|ฉะ\.\.\.|ม-ไม่|ข-ขอ|ฉ-ฉัน|I-It's|I-I\b)",
    re.IGNORECASE,
)
PROMPT_INJECTION_REGEX = get_pattern("prompt_injection")
YUKIPEDIA_INTENT_PATTERN = get_pattern("yukipedia_intent")
EXPLICIT_JAPANESE_REQUEST_REGEX = get_pattern("explicit_japanese_request")
CUSTOM_EMOJI_REGEX = re.compile(r"<a?:([a-zA-Z0-9_]+):(\d+)>")
AGENTIC_REACT_TAG_REGEX = re.compile(r"\[REACT:\s*([^\]]+?)\s*\]", re.IGNORECASE)
UNICODE_EMOJI_ONLY_REGEX = re.compile(
    r"^[\s\U0001F300-\U0001FAFF\U00002600-\U000027BF\u200d\ufe0f]+$"
)
NEWS_QUERY_REGEX = get_pattern("news_query")
ANIME_MANGA_QUERY_REGEX = get_pattern("anime_manga_query")
GAME_QUERY_REGEX = get_pattern("game_query")

RECENCY_INTENT_REGEX = get_pattern("recency_intent")

USER_CORRECTION_PATTERN = get_pattern("user_correction")
RECHECK_REQUEST_PATTERN = get_pattern("recheck_or_verify")

WEB_SEARCH_INTENT_PATTERN = get_pattern("web_search_intent")
PURE_DATETIME_PATTERN = re.compile(
    r"(วันนี้วันอะไร|วันนี้วันที่เท่าไหร่|วันนี้วันไหน|ตอนนี้กี่โมง|เวลากี่โมง|กี่โมงแล้ว|ตอนนี้เวลาเท่าไหร่|"
    r"what\s+time\s+is\s+it|what\s+day\s+is\s+(it|today)|what\s+is\s+today'?s\s+date|what'?s\s+the\s+(time|date))",
    re.IGNORECASE,
)
OTHER_TOPIC_BLOCKER_PATTERN = get_pattern("other_topic_blocker")
REQUEST_OR_QUESTION_PATTERN = get_pattern("request_or_question")
SIMPLE_GREETING_ONLY_PATTERN = re.compile(
    r"^(สวัสดี|หวัดดี|ดีจ้า|ดีค่ะ|ดีครับ|ทักทาย|โอเค|เค|ขอบคุณ|แต้งกิ้ว|ฝันดี|"
    r"hi|hello|hey|ok|okay|thanks|thank\s+you|good\s+morning|good\s+night)[\s!.~ค่ะครับนะ]*$",
    re.IGNORECASE,
)
IMAGE_GEN_INTENT_PATTERN = re.compile(
    r"(?:^(?:ลอง|ช่วย|ช่วยลอง|อยากให้|ไหนลอง)?\s*(?:วาดรูป|สร้างรูป|เจนรูป|ขอรูป|วาดภาพ|สร้างภาพ|เจนภาพ)|"
    r"(?:วาดรูป|สร้างรูป|เจนรูป|วาดภาพ|สร้างภาพ|เจนภาพ).*(?:ให้หน่อย|ดูหน่อย|ให้ที|หน่อยค่ะ|หน่อยครับ|ออกมา)|"
    r"\b(?:draw|generate|create)\s+(?:an?\s+|me\s+an?\s+)?(?:image|picture|illustration|art|photo)\s+(?:of\s+)?)",
    re.IGNORECASE,
)
MANGA_TRANSLATE_INTENT_PATTERN = re.compile(
    r"(แปลมังงะ|แปลรูป|แปลภาพ|แปลการ์ตูน|แปลข้อความ|แปลหน้า|แปลอันนี้|แปลพวกนี้|ช่วยแปล|แปลเป็น|"
    r"\btranslate\b.*?\b(?:this|these|all|manga|manhwa|image|images|panel|panels|comic|page|pages|bubble|bubbles)\b|"
    r"\btranslate\s+to\s+)",
    re.IGNORECASE,
)
# Latin-only lookahead: `\b` never matches after a Thai combining mark (e.g. the final `์` in `กรินทร์`)
OWNER_NAME_STRIP_REGEX = re.compile(
    r"(?:คุณ\s*)?(?:กรินทร์|ครินท์|krint)(?![A-Za-z0-9_])", re.IGNORECASE
)
URL_REGEX = re.compile(r"https?://[^\s<>'\"]+")
AGENTIC_SEARCH_TAG_REGEX = re.compile(r"\[SEARCH:\s*(.+?)\]", re.IGNORECASE)
AGENTIC_IMAGE_TAG_REGEX = re.compile(r"^\s*\[IMAGE:\s*(.+?)\]", re.IGNORECASE)

# Canonical Compound-Intent & Native Tool Routing Regexes (shared by bot.py & chat_pipeline.py)
COMPOUND_CONNECTOR_REGEX = re.compile(
    r"(แล้ว(?:ก็)?|พร้อม(?:กับ|ทั้ง)?|และ(?:ช่วย)?|กับ|แถม|\band\s+(?:also|then)?\b|\bplus\b|,)",
    re.IGNORECASE,
)
_MATH_EXPR_CUE_PAT = (
    r"\d+\s*[\+\-\*/x×^%]\s*\d+|คำนวณ|แปลงค่าเงิน|กี่บาท|กี่เยน|กี่ดอลลาร์|\bcalculate\b|\bconvert\b"
)
_MEMORY_INLINE_CUE_PAT = (
    r"จำไว้ว่า|ช่วยจำว่า|ปักหมุดความจำ|บันทึกความจำ|\bremember\s+that\b"
)
_OT_INLINE_CUE_PAT = (
    r"(?:จด|บันทึก|สรุป|ลบ)\s*(?:เวลา\s*)?ot\b"
)
MATH_EXPR_CUE_REGEX = re.compile(rf"({_MATH_EXPR_CUE_PAT})", re.IGNORECASE)
MEMORY_INLINE_CUE_REGEX = re.compile(rf"({_MEMORY_INLINE_CUE_PAT})", re.IGNORECASE)
OT_INLINE_CUE_REGEX = re.compile(rf"({_OT_INLINE_CUE_PAT})", re.IGNORECASE)
NATIVE_TOOL_CUE_REGEX = re.compile(
    rf"({_MATH_EXPR_CUE_PAT}|{_MEMORY_INLINE_CUE_PAT}|{_OT_INLINE_CUE_PAT}|"
    r"ช่วยจำ|ความจำ|บันทึกไว้|\bot\b|โอที|เตือน|\bremind(?:er)?s?\b|"
    r"วาดรูป|สร้างภาพ|เจนรูป|draw\s+a|generate\s+an?\s+image|"
    r"อากาศ|ฝนตก|พยากรณ์|\bweather\b|\bforecast\b)",
    re.IGNORECASE,
)

# Enterprise & Full-Stack Engineering Intent Pattern + Stack Trace Signatures
CODE_INTENT_PATTERN = get_pattern("code_intent")

STACK_TRACE_SIGNATURE_REGEX = re.compile(
    r"(Caused\s+by:\s+[a-zA-Z0-9_.$/-]+|"
    r"Exception\s+in\s+thread\s+\"[^\"]+\"|"
    r"at\s+[a-zA-Z0-9_$.]+\([A-Za-z0-9_]+\.(?:java|kt|scala):\d+\)|"
    r"org\.springframework\.[a-zA-Z0-9_.]+\.Exception|"
    r"java\.(?:lang|sql|io|net|util)\.[a-zA-Z0-9_.]+\.Exception|"
    r"ORA-\d{4,5}:|TNS-\d{4,5}:|"
    r"Traceback\s+\(most\s+recent\s+call\s+last\):|"
    r"UnhandledPromiseRejection|TypeError:|ReferenceError:|SyntaxError:|"
    r"CrashLoopBackOff|OOMKilled|ImagePullBackOff|ErrImagePull|"
    r"Back-off\s+restarting\s+failed\s+container)",
    re.IGNORECASE,
)

WEATHER_INTENT_PATTERN = get_pattern("weather_intent")

_CF1015_RAY_RE = re.compile(r"Ray\s+ID:\s*(?:<[^>]+>\s*)*([0-9a-fA-F]{8,32})")
_CF1015_IP_RE = re.compile(r'id=["\']cf-footer-ip["\'][^>]*>\s*([0-9a-fA-F.:]+)\s*<')


def is_discord_cloudflare_1015(exc: BaseException | None) -> bool:
    """Returns True when `exc` is a Discord shared-IP HTTP 429 ban (Cloudflare Error 1015 HTML OR Discord plain-text global IP block)."""
    if exc is None:
        return False
    status = getattr(exc, "status", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status", None)
    if status != 429:
        return False
    code = getattr(exc, "code", None)
    if code not in (None, 0):
        return False
    _et = getattr(exc, "text", "") or ""
    raw_txt = f"{_et} {exc}".lower()
    return any(
        sig in raw_txt
        for sig in (
            "cloudflare",
            "error 1015",
            "<!doctype html",
            "<html",
            "blocked from accessing our api",
            "exceeding global rate limits",
        )
    )


def format_discord_http_error_brief(exc: BaseException) -> str:
    """Formats Discord HTTP errors into a clean single line (never dumps 150-line Cloudflare 1015 HTML)."""
    if is_discord_cloudflare_1015(exc):
        _et = getattr(exc, "text", "") or ""
        raw_s = f"{_et} {exc}"
        raw_l = raw_s.lower()
        if "blocked from accessing our api" in raw_l or "exceeding global rate limits" in raw_l:
            return "Discord shared-IP global 429 API block (temporary)"
        m_ip = _CF1015_IP_RE.search(raw_s)
        m_ray = _CF1015_RAY_RE.search(raw_s)
        parts: list[str] = []
        if m_ip:
            parts.append(f"IP={m_ip.group(1)}")
        if m_ray:
            parts.append(f"ray={m_ray.group(1)}")
        meta_joined = ", ".join(parts)
        meta = f" ({meta_joined})" if meta_joined else ""
        return f"Discord Cloudflare 1015 shared-IP rate limit{meta}"
    first_line = str(exc).splitlines()[0].strip() if str(exc) else ""
    return f"{type(exc).__name__}: {first_line[:180]}"
