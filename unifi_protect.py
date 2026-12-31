"""
UniFi Protect Integration (Phase 1: Cloud Connector Client, ONVIF-Safe Snapshots,
Camera Grouping, Live Snapshot Peek, and On-Demand Gemma 4 Vision Inspection).

Strictly owner-only. All snapshots stay transient in RAM (never persisted to disk or
channel attachment history). Persists only camera group assignments (`outdoor`/`indoor`)
and aliases inside `user_profiles["_meta"]["unifi_protect"]`.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from datetime import datetime
from urllib.parse import quote
from zoneinfo import ZoneInfo

import aiohttp
import discord

import config
from config import (
    api_log,
    begin_turn_trace,
    debug_log,
    get_http_session,
)
from persona import is_owner_user, sanitize_yukino_output

UNIFI_SITE_MANAGER_HOSTS_URL = "https://api.ui.com/v1/hosts"
UNIFI_CLOUD_CONNECTOR_BASE = "https://api.ui.com/v1/connector/consoles"

VALID_CAMERA_GROUPS = ("outdoor", "indoor")
GROUP_LABELS_TH = {
    "outdoor": "ภายนอก (Outdoor)",
    "indoor": "ภายใน (Indoor)",
    "unassigned": "ยังไม่จัดกลุ่ม (Unassigned)",
}

CAMERA_CACHE_TTL_SEC = 300.0
LIVE_PEEK_INTERVAL_SEC = 5.0
LIVE_PEEK_MAX_FRAMES = 12  # 12 * 5s = 60s
MAX_SNAPSHOT_BYTES = 10 * 1024 * 1024  # Cloud Connector 10 MB ceiling

# Transient in-RAM caches (cleared on restart; zero image bytes stored long-term)
_camera_list_cache: dict = {"ts": 0.0, "cameras": []}
_hq_unsupported_camera_ids: set[str] = set()
_hq_retry_after: dict[str, float] = {}  # cam_id -> monotonic ts; marks caused by 5xx/invalid replies expire
HQ_TRANSIENT_RETRY_SEC = 600.0
_camera_snapshot_params_cache: dict[str, dict[str, str] | None] = {}
_resolved_console_id_cache: str = ""
_snapshot_semaphore: asyncio.Semaphore | None = None
_active_peek_tasks: dict[tuple[int, str], asyncio.Task] = {}
PROTECT_GEMMA_TIMEOUT_SEC = 12.0
PROTECT_GEMMA_ERROR_COOLDOWN_SEC = 300.0
PROTECT_GEMMA_TIMEOUT_COOLDOWN_SEC = 90.0
_gemma_vision_cooldown_until: dict[str, float] = {}


class ProtectApiError(RuntimeError):
    """Structured error raised by UniFi Protect / Cloud Connector API calls."""

    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = int(status or 0)


def _get_snapshot_semaphore() -> asyncio.Semaphore:
    global _snapshot_semaphore
    limit = max(1, min(4, int(getattr(config, "PROTECT_SNAPSHOT_CONCURRENCY", 2) or 2)))
    if _snapshot_semaphore is None:
        _snapshot_semaphore = asyncio.Semaphore(limit)
    return _snapshot_semaphore


_CHAT_ERROR_BY_STATUS = {
    401: "กุญแจ UniFi ใช้ไม่ได้ค่ะ ลองเช็คการตั้งค่าดูนะคะ",
    403: "กุญแจ UniFi ยังไม่มีสิทธิ์เข้าถึง Protect ค่ะ",
    404: "หากล้องหรือ Console ที่ตั้งไว้ไม่เจอค่ะ",
    408: "UniFi ตอบช้าเกินไปค่ะ ลองใหม่อีกทีนะคะ",
    429: "UniFi ขอให้เว้นจังหวะก่อนค่ะ รอสักครู่แล้วลองใหม่นะคะ",
    502: "Console อาจออฟไลน์อยู่ค่ะ",
}


def chat_error_line(e: object, context: str) -> str:
    """Logs the raw error and returns a chat-safe Thai line (no exception or env text)."""
    api_log(f"{context}: {type(e).__name__}: {str(e)[:200]}")
    return _CHAT_ERROR_BY_STATUS.get(getattr(e, "status", 0), "ตรงนี้ยังทำไม่สำเร็จค่ะ ลองใหม่อีกทีนะคะ")


def is_channel_exposed(channel, guild, owner) -> bool:
    """True when a guild channel can be read by someone other than the owner and bots."""
    if guild is None or channel is None:
        return False
    try:
        perms = channel.permissions_for(guild.default_role)
        if perms.read_messages is True:
            return True
    except Exception:
        pass
    members = getattr(channel, "members", None)
    if not isinstance(members, (list, tuple)):
        return False
    # Thread members carry no `bot` flag, so this bot is also excluded by id
    ignored = (getattr(owner, "id", None), getattr(getattr(guild, "me", None), "id", None))
    return any(not getattr(m, "bot", False) and getattr(m, "id", None) not in ignored for m in members)


class _DirectMessageCtx:
    """Command context whose replies go to the owner's DM instead of a shared channel."""

    def __init__(self, ctx):
        self.author = ctx.author
        self.channel = ctx.channel
        self.guild = getattr(ctx, "guild", None)
        self.bot = getattr(ctx, "bot", None)
        self._ctx = ctx
        self._noted = False

    def typing(self):
        return self._ctx.typing()

    async def send(self, *args, **kwargs):
        try:
            sent = await self.author.send(*args, **kwargs)
        except Exception as e:
            api_log(f"UniFi Protect -> owner DM failed: {type(e).__name__}")
            await self._ctx.send("ห้องนี้คนอื่นมองเห็นได้ แต่ฉันส่ง DM ไม่ได้ค่ะ เปิดรับ DM หรือสั่งจากห้องส่วนตัวนะคะ")
            return None
        if not self._noted:
            self._noted = True
            await self._ctx.send("ห้องนี้คนอื่นมองเห็นได้ ฉันส่งให้ทาง DM แล้วนะคะ")
        return sent


def private_reply_ctx(ctx):
    """Returns `ctx`, or a DM-redirecting wrapper when camera output would be visible to others."""
    channel = getattr(ctx, "channel", None)
    if not is_channel_exposed(channel, getattr(ctx, "guild", None), ctx.author):
        return ctx
    watch = _get_saved_protect_cfg().get("watch") or {}
    alert_id = watch.get("alert_channel_id") or getattr(config, "PROTECT_ALERT_CHANNEL_ID", 0)
    if alert_id and getattr(channel, "id", None) == alert_id:
        return ctx
    return _DirectMessageCtx(ctx)


def is_protect_configured() -> bool:
    return bool(getattr(config, "UNIFI_API_KEY", "").strip())


def _build_auth_headers(accept: str = "application/json") -> dict[str, str]:
    api_key = getattr(config, "UNIFI_API_KEY", "").strip()
    if not api_key:
        raise ProtectApiError("ยังไม่ได้ใส่ `UNIFI_API_KEY` ใน Environment Variables เลยนะคะ")
    return {
        "X-API-Key": api_key,
        "Accept": accept,
    }


def _now_th_str() -> str:
    return datetime.now(ZoneInfo("Asia/Bangkok")).strftime("%d/%m/%Y %H.%M.%S")


def _parse_hosts_payload(data) -> list[dict]:
    """Normalizes UniFi Site Manager `GET /v1/hosts` response into concise console dicts."""
    raw_list = data.get("data") if isinstance(data, dict) else (data if isinstance(data, list) else [])
    out: list[dict] = []
    for item in raw_list or []:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("id") or "").strip()
        if not cid:
            continue
        reported = item.get("reportedState") if isinstance(item.get("reportedState"), dict) else {}
        user_data = item.get("userData") if isinstance(item.get("userData"), dict) else {}
        controllers = reported.get("controllers") or user_data.get("controllers") or []
        apps: list[str] = []
        has_protect = False
        if isinstance(controllers, list):
            for ctrl in controllers:
                if isinstance(ctrl, dict):
                    cname = str(ctrl.get("name") or ctrl.get("type") or "").strip()
                    if cname:
                        apps.append(cname)
                    if cname.lower() == "protect" and str(ctrl.get("state") or "running").lower() not in (
                        "not_installed",
                        "stopped",
                    ):
                        has_protect = True
        hw = reported.get("hardware") if isinstance(reported.get("hardware"), dict) else {}
        name = (
            str(reported.get("name") or "").strip()
            or str(reported.get("hostname") or "").strip()
            or str(hw.get("shortname") or hw.get("name") or "").strip()
            or cid
        )
        fw = str(reported.get("version") or reported.get("firmwareVersion") or "").strip()
        ip_addr = str(item.get("ipAddress") or reported.get("ip") or "").strip()
        out.append({
            "id": cid,
            "name": name,
            "model": str(hw.get("shortname") or hw.get("name") or item.get("type") or "").strip(),
            "firmware": fw,
            "ip": ip_addr,
            "apps": apps,
            "has_protect": has_protect,
            "is_owner": bool(item.get("isOwner", True)),
        })
    return out


async def list_unifi_hosts_async(timeout_sec: float = 12.0) -> list[dict]:
    """Queries `GET https://api.ui.com/v1/hosts` to list consoles visible to `UNIFI_API_KEY`."""
    headers = _build_auth_headers("application/json")
    session = get_http_session()
    t0 = time.monotonic()
    async with session.get(
        UNIFI_SITE_MANAGER_HOSTS_URL,
        headers=headers,
        timeout=aiohttp.ClientTimeout(total=timeout_sec),
    ) as resp:
        raw_txt = await resp.text(errors="replace")
        elapsed = time.monotonic() - t0
        if resp.status == 401:
            raise ProtectApiError(
                "ติด HTTP 401 ค่ะ ลองเช็คดูนะคะว่าใช้ **Site Manager API Key** จาก `unifi.ui.com → Settings → API Keys` (ไม่ใช่ Local Console Key)",
                status=401,
            )
        if resp.status != 200:
            raise ProtectApiError(
                f"Site Manager `/v1/hosts` ตอบกลับ HTTP {resp.status}: {raw_txt[:160]}", status=resp.status
            )
        try:
            payload = json.loads(raw_txt)
        except Exception as e:
            raise ProtectApiError(f"อ่านข้อมูลจาก `/v1/hosts` ไม่ได้ค่ะ ({e})")
    hosts = _parse_hosts_payload(payload)
    api_log(f"UniFi SiteManager (/v1/hosts) -> {len(hosts)} host(s) ({elapsed:.2f}s)")
    debug_log("protect", "ListHosts", f"count={len(hosts)} names={[h['name'] for h in hosts]}")
    return hosts


async def resolve_protect_base_url_async() -> str:
    """
    Returns the UniFi Protect Integration API v1 base URL:
      1. Explicit `UNIFI_PROTECT_BASE_URL` override (for local/custom setups).
      2. Cloud Connector using `UNIFI_CONSOLE_ID` env var.
      3. Auto-discovered Protect console ID via `GET https://api.ui.com/v1/hosts` (cached in RAM).
    """
    global _resolved_console_id_cache
    custom_base = getattr(config, "UNIFI_PROTECT_BASE_URL", "").strip().rstrip("/")
    if custom_base:
        return custom_base

    console_id = getattr(config, "UNIFI_CONSOLE_ID", "").strip() or _resolved_console_id_cache
    if not console_id:
        hosts = await list_unifi_hosts_async()
        if not hosts:
            raise ProtectApiError(
                "ไม่เจอ UniFi Console ในบัญชีนี้เลยค่ะ ลองเช็คดูนะคะว่าเปิด Remote Management และสร้าง API Key จากบัญชีเจ้าของ Console ไว้หรือยัง"
            )
        protect_hosts = [h for h in hosts if h.get("has_protect")]
        chosen = protect_hosts[0] if protect_hosts else hosts[0]
        console_id = chosen["id"]
        if protect_hosts:
            _resolved_console_id_cache = console_id
        api_log(f"UniFi Protect -> auto-resolved console '{chosen['name']}' (protect_app={chosen['has_protect']})")

    return f"{UNIFI_CLOUD_CONNECTOR_BASE}/{quote(console_id, safe='')}/proxy/protect/integration/v1"


async def _protect_request_async(
    method: str,
    rel_path: str,
    *,
    params: dict[str, str] | None = None,
    accept: str = "application/json",
    timeout_sec: float = 22.0,
    retry_429: bool = True,
) -> tuple[int, dict[str, str], bytes]:
    """Low-level async HTTP wrapper for UniFi Protect Integration API with 429 retry and clean errors."""
    global _resolved_console_id_cache
    base_url = await resolve_protect_base_url_async()
    url = f"{base_url}/{rel_path.lstrip('/')}"
    headers = _build_auth_headers(accept=accept)
    session = get_http_session()

    for attempt in range(2):
        try:
            async with session.request(
                method.upper(),
                url,
                headers=headers,
                params=params,
                timeout=aiohttp.ClientTimeout(total=timeout_sec),
            ) as resp:
                hdrs = {k.lower(): v for k, v in resp.headers.items()}
                if resp.status == 429 and retry_429 and attempt == 0:
                    try:
                        retry_after = float(hdrs.get("retry-after", "1.5") or 1.5)
                    except ValueError:
                        retry_after = 1.5  # HTTP-date form
                    wait_s = min(5.0, max(1.0, retry_after))
                    api_log(f"UniFi Protect -> HTTP 429 on {rel_path}; retrying in {wait_s:.1f}s")
                    await asyncio.sleep(wait_s)
                    continue
                body = bytearray()
                async for chunk in resp.content.iter_chunked(65536):
                    body.extend(chunk)
                    if len(body) > MAX_SNAPSHOT_BYTES:
                        raise ProtectApiError("ไฟล์ภาพจากกล้องใหญ่เกิน 10 MB ที่ Cloud Connector รับไหวค่ะ", status=413)
                if resp.status == 404:
                    _resolved_console_id_cache = ""
                return resp.status, hdrs, bytes(body)
        except ProtectApiError:
            raise
        except asyncio.TimeoutError:
            raise ProtectApiError(f"รอ UniFi Protect ตอบกลับนานเกิน {timeout_sec:.0f} วินาทีแล้วค่ะ (`{rel_path}`)", status=408)
        except aiohttp.ClientError as e:
            raise ProtectApiError(f"เชื่อมต่อ UniFi Protect ไม่ได้ค่ะ ({type(e).__name__}: {str(e)[:120]})")

    raise ProtectApiError("UniFi Protect rate-limited (HTTP 429) ค่ะ", status=429)


def _format_http_error(status: int, body: bytes, context_label: str) -> ProtectApiError:
    snippet = ""
    try:
        snippet = body.decode("utf-8", errors="replace").strip()[:180]
    except Exception:
        pass
    if status == 401:
        return ProtectApiError(
            "ติด HTTP 401 ค่ะ ลองเช็ค `UNIFI_API_KEY` ดูนะคะ (ต้องใช้ Site Manager API Key จาก `unifi.ui.com`)",
            status=401,
        )
    if status == 403:
        return ProtectApiError(
            "ติด HTTP 403 ค่ะ API Key นี้ยังไม่มีสิทธิ์เข้าถึง Protect บน Console เครื่องนี้",
            status=403,
        )
    if status == 404:
        return ProtectApiError(
            f"ติด HTTP 404 ({context_label}) ค่ะ ลองเช็ค `UNIFI_CONSOLE_ID` หรือรายชื่อกล้องจาก `!cam list` ดูนะคะ",
            status=404,
        )
    if status == 502:
        return ProtectApiError(
            "ติด HTTP 502 ค่ะ Console อาจจะออฟไลน์ แอป Protect ปิดอยู่ หรือ Firmware ต่ำกว่า `5.0.3` นะคะ",
            status=502,
        )
    return ProtectApiError(f"{context_label} ตอบกลับ HTTP {status}" + (f": `{snippet}`" if snippet else ""), status=status)


async def get_protect_meta_info_async() -> dict:
    """Fetches `GET /v1/meta/info` (Protect application version)."""
    status, _, body = await _protect_request_async("GET", "meta/info", timeout_sec=12.0)
    if status != 200:
        raise _format_http_error(status, body, "Protect meta/info")
    try:
        data = json.loads(body.decode("utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _get_saved_protect_cfg() -> dict:
    try:
        from user_memory import get_protect_config
        cfg = get_protect_config()
        if isinstance(cfg, dict):
            return cfg
    except Exception:
        pass
    return {"groups": {}, "aliases": {}}


async def _persist_protect_cfg(cfg: dict) -> None:
    from user_memory import save_protect_config
    await save_protect_config(cfg)


def _normalize_camera_record(raw: dict, saved_cfg: dict) -> dict:
    cid = str(raw.get("id") or "").strip()
    name = str(raw.get("name") or "").strip() or f"Camera-{cid[-6:]}"
    state_s = str(raw.get("state") or "UNKNOWN").strip().upper()
    model_key = str(raw.get("modelKey") or "").strip()
    cam_type = str(raw.get("type") or raw.get("marketName") or model_key or "camera").strip()
    is_third_party = bool(
        raw.get("isThirdPartyCamera")
        or "onvif" in cam_type.lower()
        or "third" in cam_type.lower()
        or "third" in model_key.lower()
    )
    groups_map = saved_cfg.get("groups") if isinstance(saved_cfg.get("groups"), dict) else {}
    aliases_map = saved_cfg.get("aliases") if isinstance(saved_cfg.get("aliases"), dict) else {}
    grp = str(groups_map.get(cid) or "unassigned").strip().lower()
    if grp not in VALID_CAMERA_GROUPS:
        grp = "unassigned"
    alias = str(aliases_map.get(cid) or "").strip()
    return {
        "id": cid,
        "name": name,
        "state": state_s,
        "model_key": model_key,
        "type": cam_type,
        "is_third_party": is_third_party,
        "group": grp,
        "alias": alias,
        "is_ptz": bool(
            (isinstance(raw.get("featureFlags"), dict) and (raw["featureFlags"].get("hasPtz") or raw["featureFlags"].get("isPtz")))
            or raw.get("isPtz")
            or "ptz" in cam_type.lower()
            or "ptz" in model_key.lower()
        ),
    }


def _enrich_and_sort_cameras(raw_cameras: list[dict], saved_cfg: dict | None = None) -> list[dict]:
    cfg = saved_cfg if saved_cfg is not None else _get_saved_protect_cfg()
    group_order = {"outdoor": 0, "indoor": 1, "unassigned": 2}
    cams = [_normalize_camera_record(c, cfg) for c in raw_cameras if isinstance(c, dict) and c.get("id")]
    # Assign stable 1-based `#index` strictly by (name, id) BEFORE grouping so `!cam setgroup` never shifts numbers
    cams.sort(key=lambda c: (c["name"].lower(), c["id"]))
    for idx, c in enumerate(cams, 1):
        c["index"] = idx
    cams.sort(key=lambda c: (group_order.get(c["group"], 9), c["index"]))
    return cams


async def list_cameras_async(
    force_refresh: bool = False,
    *,
    max_age_sec: float | None = None,
    allow_stale: bool = False,
) -> list[dict]:
    """
    Lists all Protect cameras via `GET /v1/cameras`, enriched with saved groups/aliases and 1-based indices.
    With `allow_stale=True` a failed refresh returns the last good list and counts the failure in
    `_camera_list_cache["fail_count"]`.
    """
    now = time.monotonic()
    max_age = CAMERA_CACHE_TTL_SEC if max_age_sec is None else max_age_sec
    if (
        not force_refresh
        and _camera_list_cache["cameras"]
        and (now - float(_camera_list_cache["ts"])) < max_age
    ):
        return _enrich_and_sort_cameras(_camera_list_cache["cameras"])

    try:
        cams = await _fetch_camera_list_async()
    except Exception as e:
        _camera_list_cache["fail_count"] = int(_camera_list_cache.get("fail_count", 0)) + 1
        if not (allow_stale and _camera_list_cache["cameras"]):
            raise
        api_log(f"UniFi Protect -> camera list refresh failed, using last list: {str(e)[:120]}")
        return _enrich_and_sort_cameras(_camera_list_cache["cameras"])
    _camera_list_cache["fail_count"] = 0
    return cams


async def _fetch_camera_list_async() -> list[dict]:
    t0 = time.monotonic()
    status, _, body = await _protect_request_async("GET", "cameras", timeout_sec=15.0)
    elapsed = time.monotonic() - t0
    if status != 200:
        raise _format_http_error(status, body, "Protect /v1/cameras")
    try:
        parsed = json.loads(body.decode("utf-8", errors="replace"))
    except Exception as e:
        raise ProtectApiError(f"อ่านรายชื่อกล้องไม่ได้ค่ะ ({e})")

    raw_list = parsed if isinstance(parsed, list) else (parsed.get("data") if isinstance(parsed, dict) else [])
    if not isinstance(raw_list, list):
        raw_list = []

    _camera_list_cache["ts"] = time.monotonic()
    _camera_list_cache["cameras"] = raw_list
    cams = _enrich_and_sort_cameras(raw_list)
    api_log(f"UniFi Protect (/v1/cameras) -> {len(cams)} camera(s) ({elapsed:.2f}s)")
    debug_log(
        "protect",
        "ListCameras",
        f"total={len(cams)} connected={sum(1 for c in cams if c['state'] == 'CONNECTED')}",
        preview=", ".join(f"#{c['index']}:{c['name']}[{c['group']}/{c['state']}]" for c in cams),
    )
    return cams


def resolve_camera_target(query: str, cameras: list[dict]) -> tuple[dict | None, str]:
    """
    Matches a camera by 1-based `#index`, exact ID, exact alias, exact name, or substring.
    Returns `(camera_dict, error_message)`.
    """
    q = (query or "").strip()
    if not q:
        return None, "ระบุชื่อหรือหมายเลขกล้องด้วยนะคะ (ดูรายชื่อได้จาก `!cam list`)"
    if not cameras:
        return None, "ไม่พบกล้องในระบบ UniFi Protect ค่ะ"

    q_num = q.lstrip("#")
    if q_num.isdigit():
        idx = int(q_num)
        for cam in cameras:
            if cam.get("index") == idx:
                return cam, ""
        return None, f"ไม่พบกล้องหมายเลข `#{idx}` ค่ะ (มีทั้งหมด `{len(cameras)}` ตัว — ดูได้จาก `!cam list`)"

    ql = q.lower()
    for cam in cameras:
        if cam["id"].lower() == ql or (cam.get("alias") and cam["alias"].lower() == ql) or cam["name"].lower() == ql:
            return cam, ""

    matches = [
        cam for cam in cameras
        if ql in cam["name"].lower() or (cam.get("alias") and ql in cam["alias"].lower())
    ]
    if len(matches) == 1:
        return matches[0], ""
    if len(matches) > 1:
        cand = ", ".join(f"`#{c['index']} {c['name']}`" for c in matches[:6])
        return None, f"ชื่อ `{q}` ตรงกับกล้องหลายตัวค่ะ: {cand} — ระบุเป็นหมายเลข `#` หรือชื่อให้ชัดขึ้นนะคะ"
    return None, f"ไม่พบกล้องชื่อ `{q}` ค่ะ ดูรายชื่อทั้งหมดได้จาก `!cam list`"


def _is_valid_image_bytes(raw: bytes) -> bool:
    if not raw or len(raw) < 128:
        return False
    return raw.startswith(b"\xff\xd8") or raw.startswith(b"\x89PNG\r\n\x1a\n")


def _inspect_snapshot_image_sync(raw_bytes: bytes) -> dict:
    """Extracts resolution and detects solid/blank placeholder frames using Pillow (if available)."""
    info = {
        "width": 0,
        "height": 0,
        "size_kb": round(len(raw_bytes) / 1024.0, 1),
        "is_blank_frame": False,
        "luma_std": -1.0,
    }
    try:
        from PIL import Image, ImageStat

        with Image.open(io.BytesIO(raw_bytes)) as im:
            info["width"], info["height"] = im.size
            gray_small = im.convert("L").resize((96, 54))
            stat = ImageStat.Stat(gray_small)
            std_val = float(stat.stddev[0]) if stat.stddev else 0.0
            info["luma_std"] = round(std_val, 2)
            info["is_blank_frame"] = std_val < 2.5
    except Exception:
        pass
    return info


def _sanitize_inline_code(text: str, max_len: int = 110) -> str:
    """Strips backticks and collapses whitespace so Discord inline code blocks never break."""
    cleaned = " ".join(str(text or "").split()).replace("`", "'")
    return cleaned[:max_len]


async def fetch_camera_snapshot_async(
    camera_id: str,
    *,
    high_quality: bool = True,
    timeout_sec: float = 20.0,
    quiet_api_log: bool = False,
) -> tuple[bytes, dict]:
    """
    Fetches a transient JPEG snapshot from `GET /v1/cameras/{id}/snapshot`.
    Automatically falls back from `highQuality=true` on HTTP 400/422/500/502/503
    (ONVIF cameras and dual-lens doorbells) through standard snapshot, explicit
    `highQuality=false`, and `channel=main&highQuality=false`, caching the working
    parameter set per camera in RAM.
    """
    cid = str(camera_id or "").strip()
    if not cid:
        raise ProtectApiError("ไม่มีรหัสกล้องให้ดึงภาพค่ะ")

    rel_path = f"cameras/{quote(cid, safe='')}/snapshot"
    candidates: list[tuple[dict[str, str] | None, bool, str]] = []
    if cid in _hq_retry_after and time.monotonic() >= _hq_retry_after[cid]:
        _hq_retry_after.pop(cid, None)
        _hq_unsupported_camera_ids.discard(cid)
        _camera_snapshot_params_cache.pop(cid, None)
    if cid in _camera_snapshot_params_cache and (high_quality or _camera_snapshot_params_cache[cid] != {"highQuality": "true"}):
        cached_p = _camera_snapshot_params_cache[cid]
        is_cached_hq = bool(cached_p and cached_p.get("highQuality") == "true")
        lbl_cached = "HQ" if is_cached_hq else ("Std-Main" if (cached_p and cached_p.get("channel") == "main") else "Std")
        candidates.append((cached_p, is_cached_hq, lbl_cached))
    if high_quality and cid not in _hq_unsupported_camera_ids:
        candidates.append(({"highQuality": "true"}, True, "HQ"))
    candidates.append((None, False, "Std"))
    candidates.append(({"highQuality": "false"}, False, "Std-Explicit"))
    candidates.append(({"channel": "main", "highQuality": "false"}, False, "Std-Main"))

    seen_keys: set[tuple[tuple[str, str], ...]] = set()
    attempts: list[tuple[dict[str, str] | None, bool, str]] = []
    for p_dict, is_hq_flag, mode_lbl in candidates:
        k_sig = tuple(sorted((p_dict or {}).items()))
        if k_sig not in seen_keys:
            seen_keys.add(k_sig)
            attempts.append((p_dict, is_hq_flag, mode_lbl))

    sem = _get_snapshot_semaphore()
    async with sem:
        last_err: ProtectApiError | None = None
        for idx_att, (params, use_hq, mode_lbl) in enumerate(attempts):
            t0 = time.monotonic()
            status, hdrs, body = await _protect_request_async(
                "GET",
                rel_path,
                params=params,
                accept="image/jpeg, image/*;q=0.9, application/json;q=0.5",
                timeout_sec=timeout_sec,
            )
            elapsed_ms = int(round((time.monotonic() - t0) * 1000))

            if status == 200 and _is_valid_image_bytes(body):
                meta = await asyncio.to_thread(_inspect_snapshot_image_sync, body)
                meta["hq_used"] = use_hq
                meta["quality_label"] = mode_lbl
                meta["elapsed_ms"] = elapsed_ms
                meta["content_type"] = hdrs.get("content-type", "image/jpeg")
                _camera_snapshot_params_cache[cid] = dict(params) if params else None
                if not quiet_api_log:
                    api_log(
                        f"UniFi Protect Snapshot (cam={cid[-6:]}) -> 200 OK "
                        f"({meta['width']}x{meta['height']}, {meta['size_kb']} KB, mode={mode_lbl}, {elapsed_ms}ms)"
                    )
                debug_log(
                    "protect",
                    "Snapshot",
                    f"cam={cid[-6:]} mode={mode_lbl} hq={use_hq} {meta['width']}x{meta['height']} {meta['size_kb']}KB blank={meta['is_blank_frame']} {elapsed_ms}ms",
                )
                return body, meta

            err_preview = _sanitize_inline_code(body.decode("utf-8", errors="replace"), 140) if body else ""
            has_more = (idx_att + 1) < len(attempts)
            if use_hq and status in (400, 422, 500, 502, 503, 200):
                _hq_unsupported_camera_ids.add(cid)
                if status in (400, 422):
                    _hq_retry_after.pop(cid, None)
                else:
                    _hq_retry_after[cid] = time.monotonic() + HQ_TRANSIENT_RETRY_SEC
                if _camera_snapshot_params_cache.get(cid) == {"highQuality": "true"}:
                    _camera_snapshot_params_cache.pop(cid, None)
                debug_log(
                    "protect",
                    "SnapshotHqFallback",
                    f"cam={cid[-6:]} status={status} -> cached standard quality",
                    preview=err_preview,
                )
                if has_more:
                    continue

            if (not use_hq) and has_more and status in (400, 422, 500, 502, 503):
                if cid in _camera_snapshot_params_cache:
                    _camera_snapshot_params_cache.pop(cid, None)
                debug_log(
                    "protect",
                    "SnapshotFallback",
                    f"cam={cid[-6:]} mode={mode_lbl} status={status} -> trying next snapshot params",
                    preview=err_preview,
                )
                continue

            debug_log(
                "protect",
                "SnapshotError",
                f"cam={cid[-6:]} mode={mode_lbl} status={status} params={params}",
                preview=err_preview,
            )
            if status == 200 and not _is_valid_image_bytes(body):
                last_err = ProtectApiError(f"ข้อมูลที่ได้จากกล้อง `{cid[-6:]}` ไม่ใช่ไฟล์ภาพค่ะ", status=502)
            else:
                last_err = _format_http_error(status, body, f"Snapshot cam={cid[-6:]}")
            break

    raise last_err or ProtectApiError("ดึงภาพ snapshot จากกล้องไม่สำเร็จค่ะ")


def compose_camera_grid_jpeg_sync(
    frames: list[tuple[str, bytes]],
    *,
    tile_w: int = 640,
    tile_h: int = 360,
    jpeg_quality: int = 84,
) -> bytes | None:
    """
    Composes up to 9 camera snapshots into a single labeled contact-sheet JPEG in RAM
    using Pillow (returns None if Pillow is unavailable or no frames decoded).
    """
    if not frames:
        return None
    try:
        from PIL import Image, ImageDraw, ImageFont, ImageOps
    except Exception:
        return None

    decoded: list[tuple[str, Image.Image]] = []
    for label, raw_b in frames[:9]:
        try:
            with Image.open(io.BytesIO(raw_b)) as im:
                rgb = ImageOps.fit(im.convert("RGB"), (tile_w, tile_h), method=Image.Resampling.LANCZOS)
                decoded.append((label, rgb))
        except Exception:
            continue
    if not decoded:
        return None

    count = len(decoded)
    cols = 1 if count == 1 else (2 if count <= 4 else 3)
    rows = (count + cols - 1) // cols
    pad = 8
    canvas_w = cols * tile_w + (cols + 1) * pad
    canvas_h = rows * tile_h + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)

    font = None
    for fpath in getattr(config, "FONT_CANDIDATES", ()):
        try:
            font = ImageFont.truetype(fpath, 18)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()

    for idx, (label, tile_im) in enumerate(decoded):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (tile_h + pad)
        canvas.paste(tile_im, (x0, y0))
        tile_im.close()
        bar_h = 28
        draw.rectangle([x0, y0, x0 + tile_w, y0 + bar_h], fill=(15, 18, 24))
        draw.text((x0 + 10, y0 + 5), label[:48], fill=(245, 248, 255), font=font)

    out_io = io.BytesIO()
    canvas.save(out_io, format="JPEG", quality=jpeg_quality, optimize=True)
    canvas.close()
    return out_io.getvalue()


async def call_protect_gemma_vision_async(
    img_bytes: bytes,
    prompt_text: str,
    *,
    cam_name: str = "camera",
    max_output_tokens: int = 450,
    max_dim: int = 1280,
    provider_mode: str = "auto",
    allow_cf_fallback: bool = True,
    purpose: str = "ProtectVision",
    response_json: bool = False,
) -> tuple[str, str]:
    """
    Shared Gemma 4 Vision caller for Phase 1 (`!cam`) and Phase 2 (`!watch`):
      - 12s per-model timeout on Google AI Studio (`gemma-4-26b-a4b-it` -> `gemma-4-31b-it`)
        with 300s cooldown on HTTP 5xx, 90s on timeout/network error and 60s on HTTP 429.
      - Rapid failover to Cloudflare Workers AI (`@cf/google/gemma-4-26b-a4b-it`).
    Returns `(response_text, used_model_label)`.
    """
    api_key = getattr(config, "GEMINI_API_KEY", "").strip()
    has_cf = bool(getattr(config, "CF_ACCOUNT_ID", "").strip() and getattr(config, "CF_API_TOKEN", "").strip())
    mode = str(provider_mode or "auto").strip().lower()
    use_google = bool(api_key and mode in ("auto", "google"))
    use_cf = bool(has_cf and ((mode == "cloudflare") or (mode == "auto" and allow_cf_fallback)))
    if not use_google and not use_cf:
        raise ProtectApiError("ยังไม่ได้ตั้งค่า `GEMINI_API_KEY` หรือ Cloudflare สำหรับช่วยดูภาพเลยนะคะ")

    send_bytes = img_bytes
    mime_type = "image/jpeg"
    try:
        from PIL import Image

        def _prep_jpeg(raw_b: bytes) -> bytes:
            with Image.open(io.BytesIO(raw_b)) as im:
                rgb = im.convert("RGB")
                if max(rgb.size) > max_dim:
                    rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=80, optimize=True)
                return buf.getvalue()

        send_bytes = await asyncio.to_thread(_prep_jpeg, img_bytes)
    except Exception:
        if img_bytes.startswith(b"\x89PNG"):
            mime_type = "image/png"

    b64_img = base64.b64encode(send_bytes).decode("ascii")
    last_err = ""

    if use_google:
        fast_model = getattr(config, "GEMMA_VISION_MODEL", "gemma-4-26b-a4b-it").strip() or "gemma-4-26b-a4b-it"
        dense_model = getattr(config, "GEMMA_PROTECT_VISION_MODEL", "gemma-4-31b-it").strip() or "gemma-4-31b-it"
        candidates = [fast_model] if fast_model == dense_model else [fast_model, dense_model]
        session = get_http_session()
        now_m = time.monotonic()
        for mod in candidates:
            if now_m < float(_gemma_vision_cooldown_until.get(mod, 0.0)):
                last_err = f"{mod} cooldown"
                continue
            payload = {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {"inlineData": {"mimeType": mime_type, "data": b64_img}},
                            {"text": prompt_text},
                        ],
                    }
                ],
                "generationConfig": {
                    "temperature": 0.1,
                    "maxOutputTokens": int(max_output_tokens),
                    "thinkingConfig": {"thinkingLevel": "MINIMAL"},
                },
            }
            if response_json:
                payload["generationConfig"]["responseMimeType"] = "application/json"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{mod}:generateContent"
            for attempt in range(2):
                t0 = time.monotonic()
                try:
                    async with session.post(
                        url,
                        headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                        json=payload,
                        timeout=aiohttp.ClientTimeout(total=PROTECT_GEMMA_TIMEOUT_SEC),
                    ) as resp:
                        elapsed = time.monotonic() - t0
                        if resp.status == 400 and attempt == 0 and "thinkingConfig" in payload["generationConfig"]:
                            payload["generationConfig"].pop("thinkingConfig", None)
                            payload["generationConfig"].pop("responseMimeType", None)
                            continue
                        if resp.status != 200:
                            last_err = f"{mod} HTTP {resp.status}"
                            if resp.status == 429:
                                _gemma_vision_cooldown_until[mod] = time.monotonic() + 60.0
                            elif resp.status >= 500:
                                _gemma_vision_cooldown_until[mod] = time.monotonic() + PROTECT_GEMMA_ERROR_COOLDOWN_SEC
                            api_log(f"Gemma {purpose} -> {mod} HTTP {resp.status} ({elapsed:.2f}s)")
                            debug_log("protect", "GemmaInspectError", f"cam={cam_name} model={mod} status={resp.status}")
                            break
                        data = await resp.json()
                        parts = ((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
                        txt = "".join(
                            p.get("text", "") for p in parts if p.get("text") and not p.get("thought", False)
                        ).strip()
                        if txt:
                            api_log(f"Gemma {purpose} -> {mod} 200 OK ({elapsed:.2f}s)")
                            config.state.record_provider_call("gemma_ai_studio")
                            debug_log("protect", "GemmaInspect", f"cam={cam_name} model={mod} chars={len(txt)}", preview=txt)
                            return txt, mod
                        last_err = f"{mod} empty output"
                        break
                except Exception as e:
                    _gemma_vision_cooldown_until[mod] = time.monotonic() + PROTECT_GEMMA_TIMEOUT_COOLDOWN_SEC
                    last_err = f"{mod} {type(e).__name__}"
                    api_log(f"Gemma {purpose} -> {mod} error ({type(e).__name__})")
                    break

    if use_cf:
        try:
            from llm_providers import call_cloudflare_vision_chat

            cf_out = await call_cloudflare_vision_chat(
                prompt_text,
                mime_type,
                b64_img,
                max_tokens=max(int(max_output_tokens), 512),
                purpose=f"{purpose}CF",
                enable_thinking=False,
            )
            if cf_out:
                cf_mod = getattr(config, "CF_VISION_MODEL", "@cf/google/gemma-4-26b-a4b-it")
                model_lbl = f"cf/{cf_mod}"
                debug_log("protect", "GemmaInspect", f"cam={cam_name} model={model_lbl} chars={len(cf_out)}", preview=cf_out)
                return cf_out, model_lbl
            last_err = f"{last_err} | CF empty" if last_err else "CF empty"
        except Exception as e:
            last_err = f"{last_err} | CF {type(e).__name__}" if last_err else f"CF {type(e).__name__}"
            api_log(f"Gemma {purpose} (CF Fallback) -> error ({type(e).__name__})")

    raise ProtectApiError(f"ตอนนี้ฉันยังดูภาพนี้ให้ไม่ได้ชั่วคราวค่ะ ({last_err})")


async def inspect_camera_snapshot_with_gemma_async(
    img_bytes: bytes,
    cam_name: str,
    cam_group: str = "unassigned",
) -> str:
    """On-demand Thai scene inspection in Yukino's natural voice via shared fast-failover Vision engine."""
    zone_desc = GROUP_LABELS_TH.get(cam_group, cam_group)
    prompt_text = (
        f"You are Yukino Yukinoshita looking at a home security camera snapshot from '{cam_name}' (Zone: {zone_desc}) for your partner.\n"
        "Write 2–3 brief, natural Thai bullet points in Yukino's calm, observant female voice (ending in ค่ะ/นะคะ):\n"
        "- คน: say plainly if anyone is visible, where they are, and what they are doing (or simply say nobody is there).\n"
        "- สิ่งของและบริเวณรอบๆ: note any vehicles, packages, animals, open gates/doors, or anything out of place.\n"
        "- สภาพภาพ: brief note on lighting (day/night/IR) or visibility.\n"
        "STRICT STYLE RULES: Do NOT write an intro line like 'จากการตรวจสอบภาพ...' or stiff security-report phrasing like 'ไม่พบเห็นบุคคลในบริเวณพื้นที่ที่บันทึกภาพได้'. "
        "Do NOT use emojis. Do NOT mention AI or models. Report ONLY what is clearly visible in the pixels."
    )
    txt, _ = await call_protect_gemma_vision_async(
        img_bytes,
        prompt_text,
        cam_name=cam_name,
        max_output_tokens=450,
        max_dim=1280,
        provider_mode="auto",
        allow_cf_fallback=True,
        purpose="ProtectVision",
    )
    return sanitize_yukino_output(txt) or txt


def cancel_all_protect_peeks() -> int:
    """Cancels all active Live Snapshot Peek tasks cleanly (called on bot shutdown)."""
    cancelled = 0
    for key, task in list(_active_peek_tasks.items()):
        if task and not task.done():
            task.cancel()
            cancelled += 1
        _active_peek_tasks.pop(key, None)
    return cancelled


def _format_snapshot_embed(cam: dict, meta: dict, *, peek_note: str = "") -> discord.Embed:
    grp_label = GROUP_LABELS_TH.get(cam.get("group", "unassigned"), "Unassigned")
    title = f"#{cam.get('index', '?')} {cam['name']}" + (f" ({cam['alias']})" if cam.get("alias") else "")
    color = discord.Color.green() if cam.get("state") == "CONNECTED" else discord.Color.orange()
    embed = discord.Embed(title=title, color=color)
    qual_tag = str(meta.get("quality_label") or ("HQ" if meta.get("hq_used") else "Std"))
    res_str = f"{meta.get('width', 0)}×{meta.get('height', 0)}" if meta.get("width") else "JPEG"
    desc_lines = [
        f"**กลุ่ม:** `{grp_label}` | **สถานะ:** `{cam.get('state', 'UNKNOWN')}`",
        f"**ภาพ:** `{res_str}` (`{meta.get('size_kb', 0)} KB`, `{qual_tag}`, `{meta.get('elapsed_ms', 0)} ms`) | **เวลา:** `{_now_th_str()}`",
    ]
    if meta.get("is_blank_frame"):
        desc_lines.append("*(ภาพนี้มืดหรือเรียบผิดปกติ อาจมืดสนิทหรือกล้องกำลังต่อสัญญาณใหม่ค่ะ)*")
    if peek_note:
        desc_lines.append(peek_note)
    embed.description = "\n".join(desc_lines)
    embed.set_image(url="attachment://snapshot.jpg")
    return embed


class CameraSnapshotView(discord.ui.View):
    """Owner-only interactive controls for a camera snapshot (Refresh, 60s Live Peek, Gemma 4 AI Inspect)."""

    def __init__(self, cam: dict, last_jpeg: bytes, channel_id: int, *, auto_start_peek: bool = False):
        super().__init__(timeout=300)
        self.cam = dict(cam)
        self.last_jpeg = last_jpeg
        self.channel_id = int(channel_id or 0)
        self.message: discord.Message | None = None
        self.peeking: bool = bool(auto_start_peek)
        self._sync_peek_button_label()

    def _sync_peek_button_label(self) -> None:
        for item in getattr(self, "children", ()):
            if getattr(item, "custom_id", None) == "cam_peek_toggle":
                if self.peeking:
                    item.label = "หยุด Live Peek"
                    item.emoji = "⏹"
                    item.style = discord.ButtonStyle.danger
                else:
                    item.label = "Live Peek (60s)"
                    item.emoji = "👀"
                    item.style = discord.ButtonStyle.secondary

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if not is_owner_user(interaction.user):
            await interaction.response.send_message("ปุ่มควบคุมกล้องนี้ให้เฉพาะเจ้าของบอทใช้เท่านั้นนะคะ", ephemeral=True)
            return False
        return True

    def start_peek_loop(self) -> None:
        if self.message is None:
            return
        key = (self.channel_id, self.cam["id"])
        old_t = _active_peek_tasks.get(key)
        if old_t and not old_t.done():
            old_t.cancel()
        self.peeking = True
        self._sync_peek_button_label()
        task = asyncio.create_task(self._peek_worker(key))
        _active_peek_tasks[key] = task

    def stop_peek_loop(self) -> None:
        key = (self.channel_id, self.cam["id"])
        t = _active_peek_tasks.pop(key, None)
        if t and not t.done():
            t.cancel()
        self.peeking = False
        self._sync_peek_button_label()

    async def _peek_worker(self, key: tuple[int, str]) -> None:
        try:
            for step in range(1, LIVE_PEEK_MAX_FRAMES + 1):
                await asyncio.sleep(LIVE_PEEK_INTERVAL_SEC)
                if not self.peeking or self.message is None:
                    break
                try:
                    raw_b, meta = await fetch_camera_snapshot_async(self.cam["id"])
                    self.last_jpeg = raw_b
                    is_last = (step >= LIVE_PEEK_MAX_FRAMES)
                    if is_last:
                        self.peeking = False
                        self._sync_peek_button_label()
                    note = (
                        f"**Live Peek:** เฟรม `{step}/{LIVE_PEEK_MAX_FRAMES}` (รีเฟรชทุก `{int(LIVE_PEEK_INTERVAL_SEC)}s`)"
                        if not is_last
                        else "**Live Peek ครบ 60 วินาทีแล้วค่ะ** (กด `Live Peek (60s)` หรือ `รีเฟรช` เพื่อดูต่อได้นะคะ)"
                    )
                    emb = _format_snapshot_embed(self.cam, meta, peek_note=note)
                    await self.message.edit(
                        embed=emb,
                        attachments=[discord.File(io.BytesIO(raw_b), filename="snapshot.jpg")],
                        view=self,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    api_log(f"UniFi Protect LivePeek note (cam={self.cam['name']}): {type(e).__name__}: {str(e)[:100]}")
                    break
        except asyncio.CancelledError:
            pass
        finally:
            self.peeking = False
            self._sync_peek_button_label()
            if _active_peek_tasks.get(key) is asyncio.current_task():
                _active_peek_tasks.pop(key, None)

    async def on_timeout(self) -> None:
        self.stop_peek_loop()
        self.last_jpeg = b""
        for item in getattr(self, "children", ()):
            item.disabled = True
        if self.message is not None:
            try:
                await self.message.edit(view=self)
            except Exception:
                pass

    @discord.ui.button(label="รีเฟรช", emoji="🔄", style=discord.ButtonStyle.primary)
    async def refresh_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.defer()
        begin_turn_trace(self.channel_id, f"[CamRefresh] {self.cam['name']}", kind="protect")
        try:
            raw_b, meta = await fetch_camera_snapshot_async(self.cam["id"])
            self.last_jpeg = raw_b
            emb = _format_snapshot_embed(self.cam, meta)
            await interaction.edit_original_response(
                embed=emb,
                attachments=[discord.File(io.BytesIO(raw_b), filename="snapshot.jpg")],
                view=self,
            )
        except Exception as e:
            await interaction.followup.send(f"รีเฟรชภาพกล้องไม่สำเร็จค่ะ {chat_error_line(e, 'CamRefresh')}", ephemeral=True)

    @discord.ui.button(label="Live Peek (60s)", emoji="👀", style=discord.ButtonStyle.secondary, custom_id="cam_peek_toggle")
    async def peek_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.defer()
        if self.peeking:
            self.stop_peek_loop()
            await interaction.edit_original_response(view=self)
            return
        self.message = interaction.message
        self.start_peek_loop()
        await interaction.edit_original_response(view=self)

    @discord.ui.button(label="ช่วยดูภาพนี้", emoji="🔍", style=discord.ButtonStyle.success)
    async def ai_inspect_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.defer(thinking=True)
        begin_turn_trace(self.channel_id, f"[CamInspect] {self.cam['name']}", kind="protect")
        try:
            jpeg_to_check = self.last_jpeg
            if not jpeg_to_check:
                jpeg_to_check, _ = await fetch_camera_snapshot_async(self.cam["id"])
                self.last_jpeg = jpeg_to_check
            report = await inspect_camera_snapshot_with_gemma_async(
                jpeg_to_check,
                self.cam["name"],
                self.cam.get("group", "unassigned"),
            )
            await interaction.followup.send(
                f"**ภาพจากกล้อง `{self.cam['name']}`**\n{report}"
            )
        except Exception as e:
            await interaction.followup.send(f"ตอนนี้ฉันยังดูภาพนี้ให้ไม่ได้ค่ะ {chat_error_line(e, 'CamInspect')}", ephemeral=True)


class GroupGridRefreshView(discord.ui.View):
    """Owner-only refresh button for `!cam group <outdoor|indoor>` contact sheets."""

    def __init__(self, group_name: str):
        super().__init__(timeout=300)
        self.group_name = group_name
        self.message: discord.Message | None = None

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if not is_owner_user(interaction.user):
            await interaction.response.send_message("ปุ่มนี้ให้เฉพาะเจ้าของบอทใช้เท่านั้นนะคะ", ephemeral=True)
            return False
        return True

    async def on_timeout(self) -> None:
        for item in getattr(self, "children", ()):
            item.disabled = True
        if self.message is not None:
            try:
                await self.message.edit(view=self)
            except Exception:
                pass

    @discord.ui.button(label="รีเฟรชทั้งกลุ่ม", emoji="🔄", style=discord.ButtonStyle.primary)
    async def refresh_group_btn(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.defer()
        try:
            content, grid_bytes = await _build_group_grid_payload_async(self.group_name)
            if grid_bytes:
                await interaction.edit_original_response(
                    content=content,
                    attachments=[discord.File(io.BytesIO(grid_bytes), filename=f"group_{self.group_name}.jpg")],
                    view=self,
                )
            else:
                await interaction.followup.send(content, ephemeral=True)
        except Exception as e:
            await interaction.followup.send(f"รีเฟรชกลุ่มกล้องไม่สำเร็จค่ะ {chat_error_line(e, 'CamGroupRefresh')}", ephemeral=True)


async def _build_group_grid_payload_async(group_name: str) -> tuple[str, bytes | None]:
    cams = await list_cameras_async(force_refresh=False)
    target_cams = [c for c in cams if c["group"] == group_name]
    if not target_cams:
        return (
            f"ยังไม่มีกล้องในกลุ่ม `{GROUP_LABELS_TH.get(group_name, group_name)}` ค่ะ\n"
            f"-# จัดกลุ่มได้ด้วยคำสั่ง `!cam setgroup {group_name} 1 2 3` (ดูหมายเลขจาก `!cam list`)",
            None,
        )

    async def _grab_one(cam_obj: dict):
        if cam_obj["state"] != "CONNECTED":
            return cam_obj, None, f"status={cam_obj['state']}"
        try:
            raw_b, _ = await fetch_camera_snapshot_async(cam_obj["id"])
            return cam_obj, raw_b, ""
        except Exception as e:
            return cam_obj, None, chat_error_line(e, f"CamGroup cam={cam_obj['name']}")

    results = await asyncio.gather(*[_grab_one(c) for c in target_cams])
    frames: list[tuple[str, bytes]] = []
    failed_notes: list[str] = []
    for cam_obj, raw_b, err in results:
        if raw_b:
            lbl = f"#{cam_obj['index']} {cam_obj['name']}" + (f" ({cam_obj['alias']})" if cam_obj.get("alias") else "")
            frames.append((lbl, raw_b))
        else:
            failed_notes.append(f"`#{cam_obj['index']} {cam_obj['name']}` ({err})")

    if not frames:
        return f"ดึงภาพจากกลุ่ม `{group_name}` ไม่สำเร็จเลยค่ะ: " + ", ".join(failed_notes), None

    grid_bytes = await asyncio.to_thread(compose_camera_grid_jpeg_sync, frames)
    grp_label = GROUP_LABELS_TH.get(group_name, group_name)
    header = f"**ภาพรวมกล้องกลุ่ม {grp_label}** (`{min(len(frames), 9)}/{len(target_cams)}` ตัว | `{_now_th_str()}`)"
    if len(frames) > 9:
        omitted = ", ".join(f"`{label}`" for label, _ in frames[9:])
        header += f"\n-# ตารางแสดงได้ 9 ตัว ที่ไม่ได้ใส่: {omitted}"
    if failed_notes:
        header += f"\n-# ข้ามที่ดึงไม่ได้: {', '.join(failed_notes)}"
    return header, grid_bytes


def format_camera_list_message(cameras: list[dict]) -> str:
    if not cameras:
        return "ไม่พบกล้องในระบบ UniFi Protect ค่ะ"

    by_group: dict[str, list[dict]] = {"outdoor": [], "indoor": [], "unassigned": []}
    for c in cameras:
        by_group.setdefault(c["group"], []).append(c)

    state_icon = {"CONNECTED": "🟢", "CONNECTING": "🟡", "DISCONNECTED": "🔴"}
    lines = [f"**รายการกล้อง UniFi Protect (`{len(cameras)}` ตัว)**"]
    for grp in ("outdoor", "indoor", "unassigned"):
        items = by_group.get(grp) or []
        if not items:
            continue
        lines.append(f"\n**{GROUP_LABELS_TH[grp]} (`{len(items)}`)**")
        for c in items:
            ico = state_icon.get(c["state"], "⚪")
            alias_s = f" · alias: `{c['alias']}`" if c.get("alias") else ""
            onvif_s = " · `ONVIF/3rd-Party`" if c.get("is_third_party") else ""
            hq_s = " · `Std-Snap`" if c["id"] in _hq_unsupported_camera_ids else ""
            lines.append(f"- {ico} **`#{c['index']}` {c['name']}** (`{c['type']}`{onvif_s}{hq_s}){alias_s}")

    lines.append(
        "\n-# ดูภาพ: `!cam <เลขหรือชื่อ>` | ดูกลุ่ม: `!cam group outdoor` | จัดกลุ่ม: `!cam setgroup outdoor 1 2 3` | ทดสอบทุกตัว: `!cam test`"
    )
    return "\n".join(lines)


CAM_HELP_TEXT = (
    "**`!cam` — ควบคุมกล้อง UniFi Protect**\n"
    "- `!cam` หรือ `!cam list` — ดูรายชื่อกล้องทั้งหมดแยกตามกลุ่ม (`Outdoor` / `Indoor`)\n"
    "- `!cam <เลขหรือชื่อ>` — ดึงภาพล่าสุด พร้อมปุ่ม `รีเฟรช` / `Live Peek (60s)` / `ช่วยดูภาพนี้`\n"
    "- `!cam peek <เลขหรือชื่อ>` — รีเฟรชภาพต่อเนื่องทุก 5 วินาที (นาน 60 วินาที)\n"
    "- `!cam group <outdoor|indoor>` — ดูภาพรวมทุกกล้องในกลุ่มเป็นตารางภาพเดียว\n"
    "- `!cam setgroup <outdoor|indoor|none> <เลข/ชื่อ...>` — จัดกลุ่มกล้อง (จำไว้ข้ามการรีสตาร์ท)\n"
    "- `!cam alias <เลขหรือชื่อ> <ชื่อเล่น|clear>` — ตั้งชื่อเล่นสั้นๆ ให้เรียกง่ายขึ้น\n"
    "- `!cam test` — ทดสอบดึงภาพจากกล้องทุกตัว\n"
    "- `!cam hosts` — ดูรายชื่อ UniFi Console ที่ API Key นี้เข้าถึงได้"
)


async def handle_cam_command(ctx, raw_args: str = "") -> None:
    """Owner-only `!cam` command router."""
    if not is_owner_user(ctx.author):
        await ctx.send("คำสั่งควบคุมกล้องนี้ให้เฉพาะเจ้าของบอทใช้เท่านั้นนะคะ")
        return

    begin_turn_trace(getattr(ctx.channel, "id", None), f"!cam {raw_args}".strip(), kind="protect")
    args = (raw_args or "").strip()
    tokens = args.split() if args else []
    sub = tokens[0].lower() if tokens else "list"
    rest = tokens[1:]

    if sub in ("help", "?", "-h"):
        await ctx.send(CAM_HELP_TEXT)
        return

    if not is_protect_configured():
        api_log("UniFi Protect -> UNIFI_API_KEY is not set (create a Site Manager API key at unifi.ui.com)")
        await ctx.send(
            "ยังไม่ได้ตั้งค่ากุญแจ UniFi ค่ะ\n"
            "-# สร้าง Site Manager API Key ได้ที่ `unifi.ui.com → Settings → API Keys` แล้วใส่ในการตั้งค่าของบอทนะคะ"
        )
        return

    ctx = private_reply_ctx(ctx)

    if sub in ("hosts", "consoles", "console"):
        async with ctx.typing():
            try:
                hosts = await list_unifi_hosts_async()
            except Exception as e:
                await ctx.send(f"ดึงรายชื่อ UniFi Console ไม่สำเร็จค่ะ {chat_error_line(e, 'CamHosts')}")
                return
            if not hosts:
                await ctx.send("ไม่พบ Console ในบัญชีนี้ค่ะ")
                return
            lines = [f"**UniFi Consoles ที่ API Key นี้เข้าถึงได้ (`{len(hosts)}` เครื่อง)**"]
            for h in hosts:
                apps_s = ", ".join(h["apps"]) if h["apps"] else "-"
                p_badge = " | Protect" if h["has_protect"] else ""
                lines.append(
                    f"- **{h['name']}** (`{h['model'] or 'Console'}` | FW `{h['firmware'] or '?'}`{p_badge})\n"
                    f"  Console ID: `{h['id']}` | Apps: `{apps_s}`"
                )
            lines.append("-# นำ Console ID ไปใส่ใน Render Env เป็น `UNIFI_CONSOLE_ID` ได้เลยค่ะ (หรือปล่อยว่างให้บอทเลือกเครื่องที่มี Protect ให้อัตโนมัติ)")
            await ctx.send("\n".join(lines)[:1950])
        return

    if sub in ("list", "ls", "refresh"):
        async with ctx.typing():
            try:
                cams = await list_cameras_async(force_refresh=(sub == "refresh" or not tokens))
                await ctx.send(format_camera_list_message(cams)[:1950])
            except Exception as e:
                await ctx.send(f"ดึงรายชื่อกล้องจาก UniFi Protect ไม่สำเร็จค่ะ {chat_error_line(e, 'CamList')}")
        return

    if sub in ("setgroup", "grp", "assign"):
        if len(rest) < 2:
            await ctx.send("พิมพ์ให้ครบหน่อยนะคะ เช่น `!cam setgroup outdoor 1 2 3 4 5`")
            return
        target_grp = rest[0].lower()
        if target_grp in ("out", "outside", "ภายนอก"):
            target_grp = "outdoor"
        elif target_grp in ("in", "inside", "ภายใน"):
            target_grp = "indoor"
        elif target_grp in ("none", "clear", "unassigned", "reset"):
            target_grp = "unassigned"
        if target_grp not in ("outdoor", "indoor", "unassigned"):
            await ctx.send("กลุ่มรองรับเฉพาะ `outdoor`, `indoor`, หรือ `none` นะคะ")
            return
        async with ctx.typing():
            try:
                cams = await list_cameras_async(force_refresh=False)
            except Exception as e:
                await ctx.send(f"ดึงรายชื่อกล้องไม่สำเร็จค่ะ {chat_error_line(e, 'CamCommand')}")
                return
            cfg = _get_saved_protect_cfg()
            groups_map = dict(cfg.get("groups") or {})
            updated_names: list[str] = []
            errors: list[str] = []
            raw_targets = [t.strip() for chunk in rest[1:] for t in chunk.split(",") if t.strip()]
            for tok in raw_targets:
                cam_obj, err = resolve_camera_target(tok, cams)
                if cam_obj is None:
                    errors.append(f"`{tok}` ({err})")
                    continue
                if target_grp == "unassigned":
                    groups_map.pop(cam_obj["id"], None)
                else:
                    groups_map[cam_obj["id"]] = target_grp
                updated_names.append(f"`#{cam_obj['index']} {cam_obj['name']}`")
            if updated_names:
                cfg["groups"] = groups_map
                await _persist_protect_cfg(cfg)
            msg_parts = []
            if updated_names:
                msg_parts.append(
                    f"ย้ายกล้อง {', '.join(updated_names)} ไปอยู่กลุ่ม **{GROUP_LABELS_TH[target_grp]}** ให้แล้วค่ะ"
                )
            if errors:
                msg_parts.append("รายการที่ไม่พบ: " + "; ".join(errors[:4]))
            await ctx.send("\n".join(msg_parts) or "ไม่มีรายการไหนถูกเปลี่ยนเลยค่ะ")
        return

    if sub == "alias":
        if len(rest) < 2:
            await ctx.send("พิมพ์ให้ครบหน่อยนะคะ เช่น `!cam alias 1 หน้าบ้าน` หรือ `!cam alias 1 clear`")
            return
        async with ctx.typing():
            try:
                cams = await list_cameras_async(force_refresh=False)
            except Exception as e:
                await ctx.send(f"ดึงรายชื่อกล้องไม่สำเร็จค่ะ {chat_error_line(e, 'CamCommand')}")
                return
            cam_obj, err = resolve_camera_target(rest[0], cams)
            if cam_obj is None:
                await ctx.send(err)
                return
            new_alias = " ".join(rest[1:]).strip()
            cfg = _get_saved_protect_cfg()
            aliases_map = dict(cfg.get("aliases") or {})
            if new_alias.lower() in ("clear", "none", "del", "ลบ"):
                aliases_map.pop(cam_obj["id"], None)
                cfg["aliases"] = aliases_map
                await _persist_protect_cfg(cfg)
                await ctx.send(f"ลบชื่อเล่นของกล้อง `#{cam_obj['index']} {cam_obj['name']}` ออกให้แล้วค่ะ")
            else:
                aliases_map[cam_obj["id"]] = new_alias[:32]
                cfg["aliases"] = aliases_map
                await _persist_protect_cfg(cfg)
                await ctx.send(f"ตั้งชื่อเล่นให้กล้อง `#{cam_obj['index']} {cam_obj['name']}` เป็น **`{new_alias[:32]}`** แล้วค่ะ")
        return

    if sub in ("group", "grid", "outdoor", "indoor"):
        grp_target = sub if sub in ("outdoor", "indoor") else (rest[0].lower() if rest else "")
        if grp_target in ("out", "outside", "ภายนอก"):
            grp_target = "outdoor"
        elif grp_target in ("in", "inside", "ภายใน"):
            grp_target = "indoor"
        if grp_target not in VALID_CAMERA_GROUPS:
            await ctx.send("ระบุกลุ่มที่ต้องการด้วยนะคะ เช่น `!cam group outdoor` หรือ `!cam group indoor` ค่ะ")
            return
        async with ctx.typing():
            try:
                header, grid_bytes = await _build_group_grid_payload_async(grp_target)
                if not grid_bytes:
                    await ctx.send(header)
                    return
                view = GroupGridRefreshView(grp_target)
                sent = await ctx.send(
                    content=header,
                    file=discord.File(io.BytesIO(grid_bytes), filename=f"group_{grp_target}.jpg"),
                    view=view,
                )
                view.message = sent
            except Exception as e:
                await ctx.send(f"ดึงภาพกลุ่มกล้องไม่สำเร็จค่ะ {chat_error_line(e, 'CamGroup')}")
        return

    if sub in ("test", "smoke", "diag", "status"):
        async with ctx.typing():
            try:
                meta_info = {}
                try:
                    meta_info = await get_protect_meta_info_async()
                except Exception:
                    pass
                cams = await list_cameras_async(force_refresh=True)
            except Exception as e:
                await ctx.send(f"เชื่อมต่อ UniFi Protect ไม่ได้ค่ะ {chat_error_line(e, 'CamTest')}")
                return

            if not cams:
                await ctx.send("เชื่อมต่อได้แล้วค่ะ แต่ไม่เห็นกล้องใน Protect เลย")
                return

            async def _probe_cam(c: dict) -> str:
                if c["state"] != "CONNECTED":
                    return f"- 🔴 `#{c['index']} {c['name']}` — `{c['state']}` (ข้าม)"
                try:
                    _, m = await fetch_camera_snapshot_async(c["id"], high_quality=True)
                    q_lbl = str(m.get("quality_label") or ("HQ" if m.get("hq_used") else "Std-Fallback"))
                    blank_s = " (blank/dark)" if m.get("is_blank_frame") else ""
                    return (
                        f"- 🟢 `#{c['index']} {c['name']}` [`{c['group']}`] — "
                        f"`{m['width']}×{m['height']}` · `{m['size_kb']} KB` · `{q_lbl}` · `{m['elapsed_ms']}ms`{blank_s}"
                    )
                except Exception as e:
                    return f"- 🔴 `#{c['index']} {c['name']}` — {chat_error_line(e, 'CamTest cam=' + c['name'])}"

            rows = await asyncio.gather(*[_probe_cam(c) for c in cams])
            ver = meta_info.get("applicationVersion") or meta_info.get("version") or "unknown"
            report = (
                f"**ผลการทดสอบ UniFi Protect (`v{ver}` | `{len(cams)}` กล้อง)**\n"
                + "\n".join(rows)
            )
            await ctx.send(report[:1950])
        return

    # Single-camera snapshot (`!cam <target>`) or Live Peek (`!cam peek <target>`)
    is_peek = sub in ("peek", "live", "watch")
    target_query = " ".join(rest).strip() if is_peek else args
    if not target_query:
        await ctx.send("ระบุชื่อหรือหมายเลขกล้องด้วยนะคะ เช่น `!cam 1` หรือ `!cam peek 1` ค่ะ")
        return

    async with ctx.typing():
        try:
            cams = await list_cameras_async(force_refresh=False)
            cam_obj, err = resolve_camera_target(target_query, cams)
            if cam_obj is None:
                await ctx.send(err)
                return
            raw_b, meta = await fetch_camera_snapshot_async(cam_obj["id"], high_quality=True)
            view = CameraSnapshotView(cam_obj, raw_b, ctx.channel.id, auto_start_peek=is_peek)
            note = (
                f"**Live Peek:** รีเฟรชอัตโนมัติทุก `{int(LIVE_PEEK_INTERVAL_SEC)}s` (นาน `60s`)"
                if is_peek
                else ""
            )
            emb = _format_snapshot_embed(cam_obj, meta, peek_note=note)
            sent = await ctx.send(
                embed=emb,
                file=discord.File(io.BytesIO(raw_b), filename="snapshot.jpg"),
                view=view,
            )
            view.message = sent
            if is_peek:
                view.start_peek_loop()
        except Exception as e:
            await ctx.send(f"ดึงภาพจากกล้องไม่สำเร็จค่ะ {chat_error_line(e, 'CamSnapshot')}")
