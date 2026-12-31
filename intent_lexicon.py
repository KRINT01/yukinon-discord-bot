"""
Data-driven intent vocabulary for the regex fallbacks used when Decision-1 is unavailable
or as zero-cost pre-checks.

Why this exists:
- Intent regexes were hand-written alternations, so adding a word meant editing regex syntax, and
  several had subtle boundary bugs (`\b` does not work after Thai combining marks, and `\b` between
  Thai and Latin text blocks matches such as 'เกมgenshin').
- Here each intent is a list of plain terms. `term_to_regex()` escapes them and applies the correct
  boundary rule: Latin terms get ASCII-only boundaries, Thai/CJK terms get none (Thai has no spaces).
- Structural pieces that are not vocabulary (stack-trace signatures, optional-word grammar) stay as
  reviewed raw `patterns` on the entry.
- Owners can add or remove terms at runtime (`!lexicon`); overrides are stored in
  `user_profiles["_meta"]["intent_lexicon"]`, backed up to Discord, and applied by recompiling the
  shared `LexiconPattern` objects in place, so every module sees the change without a restart.

This module must not import project modules (it is imported by `config.py`).
"""
import re
import threading
from dataclasses import dataclass

_LATIN_TERM_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 '._+\-/]*$")
LATIN_START = r"(?<![A-Za-z0-9_])"
LATIN_END = r"(?![A-Za-z0-9_])"
# End-of-word for Thai/Latin mixed literals: keeps every `\b` match and adds whitespace/end of text
# (needed because `\b` never matches after a Thai combining mark such as the final `์`/`ี`).
THAI_WORD_END = r"(?:\b|(?=\s|$))"
_NEVER_MATCH = r"(?!x)x"

MAX_OVERRIDE_TERMS_PER_INTENT = 200
MAX_TERM_CHARS = 60


@dataclass(frozen=True)
class LexiconEntry:
    description: str
    terms: tuple[str, ...] = ()
    patterns: tuple[str, ...] = ()


def term_to_regex(term: str) -> str:
    """Escapes one vocabulary term. Latin terms get ASCII word boundaries; spaces match optional whitespace."""
    t = re.sub(r"\s+", " ", str(term or "").strip())
    if not t:
        return ""
    body = r"\s*".join(re.escape(part) for part in t.split(" "))
    if _LATIN_TERM_RE.match(t):
        return f"{LATIN_START}{body}{LATIN_END}"
    return body


LEXICON: dict[str, LexiconEntry] = {
    "cat_topic": LexiconEntry(
        "Cats / Pan-san topics (Yukino's gap-moe soft spot)",
        terms=(
            "แมว", "ลูกแมว", "เหมียว", "เนโกะ", "แพนซัง", "แพนด้า",
            "cat", "cats", "kitten", "kitty", "neko", "pan-san", "pansan", "panda",
        ),
    ),
    "yukipedia_intent": LexiconEntry(
        "Explicit Yukipedia research-mode request",
        terms=("yukipedia", "ยูกิพีเดีย", "ยูคิพีเดีย"),
    ),
    "news_query": LexiconEntry(
        "News / prices / live updates (search source selection)",
        terms=(
            "ข่าว", "อัปเดต", "ล่าสุด", "วันนี้", "ราคา", "หุ้น", "ทอง", "บิตคอยน์", "ผลการแข่งขัน", "ดราม่า",
            "news", "latest", "price", "update", "stock",
        ),
    ),
    "anime_manga_query": LexiconEntry(
        "Anime / manga / light novel topics",
        terms=(
            "อนิเมะ", "มังงะ", "ไลท์โนเวล", "นิยาย", "ตัวละคร", "เรื่องย่อ", "ตอนที่", "ซีซั่น",
            "anime", "manga", "light novel", "mal", "character",
        ),
    ),
    "game_query": LexiconEntry(
        "Video game topics",
        terms=(
            "เกม", "สตีม", "ราคาเกม", "สเปคเกม", "เนื้อเรื่องเกม", "เนื้อเรื่องของเกม", "คลาส", "อาชีพในเกม",
            "สกิล", "อาวุธ", "บิลด์", "เมต้า", "เซิร์ฟ", "ค่ายเกม", "เปิดมากี่ปี", "เปิดมาจะ", "ภาคแรก", "ภาคล่าสุด",
            "game", "steam", "gameplay", "release date", "dlc", "mmorpg", "rpg", "pso2", "ngs", "genshin",
            "honkai", "valorant", "elden ring", "monster hunter", "final fantasy", "ff14", "rov", "dota", "lol",
            "overwatch", "tier list", "build", "classes",
        ),
    ),
    "recency_intent": LexiconEntry(
        "Asks for current / latest information",
        terms=(
            "ล่าสุด", "ตอนนี้", "ช่วงนี้", "ปัจจุบัน", "วันนี้", "ปีนี้", "เดือนนี้", "ยุคนี้", "ใหม่ล่าสุด", "อัปเดต",
            "เวอร์ชันล่าสุด", "รุ่นล่าสุด", "ไปถึงไหนแล้ว",
            "latest", "current", "currently", "right now", "nowadays", "this year", "up to date", "newest",
            "recent", "meta",
        ),
    ),
    "user_correction": LexiconEntry(
        "User disputes a previous answer (fact-check mode)",
        terms=(
            "ไม่มีคลาส", "ไม่มีตัวละคร", "ไม่มีระบบ", "ไม่มีในเกม", "ไม่มีจริง", "ไม่มีสัก", "ไม่เคยมี",
            "คนละเกม", "คนละเรื่อง", "ข้อมูลผิด", "มั่ว", "ผิดทั้งหมด", "เข้าใจผิด",
            "ไม่ใช่คลาส", "ไม่ใช่เกม", "ไม่ใช่เรื่อง", "ไม่ใช่ของ", "ไม่ใช่แบบนั้น", "ไม่ใช่สักหน่อย",
            "ลองบอกชื่อเต็ม", "ยึดติดกับข้อมูล", "ยังผิดอยู่", "ไม่ได้สาระ", "พยายามหาข้อมูล", "โหมดทดลองอะไรกัน",
            "มาจากไหนก่อน", "เกมเป็นของ", "ที่ถูกคือ", "ที่ถูกต้องคือ", "เช็คข้อมูลใหม่", "ค้นข้อมูลดูใหม่", "ลองเช็คดู",
            "that's wrong", "thats wrong", "you're wrong", "youre wrong", "incorrect", "hallucinating",
            "wrong game", "no such", "fact check",
        ),
        patterns=(r"ไปเอาข้อมูล.*มาจากไหน", r"จริงๆ\s*แล้ว(?:ข้อมูล|มัน)"),
    ),
    "recheck_or_verify": LexiconEntry(
        "User asks to double-check, re-verify, or audit a previous output, image, code, or document (outage fallback when Decision-1 is unavailable)",
        terms=(
            "เช็คอีกที", "เช็คดูอีกที", "เช็คใหม่", "ตรวจอีกที", "ตรวจใหม่", "ตรวจทาน", "ตรวจสอบอีกที", "ตรวจสอบใหม่",
            "ดูอีกที", "ดูให้อีกที", "ดูดีๆ", "ผิดอีกไหม", "ผิดอีกมั้ย", "ผิดตรงไหน", "ผิดไป",
            "คลาดเคลื่อน", "ไม่ตรง", "มีหลุดอีกไหม", "มีหลุดอีกมั้ย", "ครบทุกแถว", "ครบไหม",
            "recheck", "re-check", "double check", "double-check", "verify again", "check again",
        ),
        patterns=(
            r"เช็ค(?:ดูให้|ดู|ให้)(?:อีกที|ใหม่)",
            r"ตรวจ(?:ทาน|สอบ)?(?:ดูให้|ดู|ให้)(?:อีกที|ใหม่)",
            r"จริง\s*ๆ\s*แล้วต้องเป็น|จริงๆแล้วต้องเป็น",
            r"\bany\s+other\s+(?:wrong|mistake|error|bug|issue)\b",
        ),
    ),
    "web_search_intent": LexiconEntry(
        "Needs a live web lookup",
        terms=(
            "latest", "current news", "breaking news", "price of", "release date", "who won", "stock price",
            "bitcoin price", "search the web", "look up", "google", "wikipedia", "wiki",
            "what do you think of the news", "what do you think about the news", "what classes", "which class",
            "tier list", "best build", "who developed", "who made", "who is the current",
            "what is the latest version", "specs of", "specification", "review of", "where is", "when did",
            "how much is",
            "ข่าวล่าสุด", "ข่าววันนี้", "ข่าวเรื่อง", "กับข่าว", "ราคาทอง", "ราคาบิตคอยน์", "ราคาหุ้น", "ค้นหาข้อมูล",
            "หาข้อมูล", "เสิร์ช", "อัปเดตล่าสุด", "ผลการแข่งขัน", "กระแสเรื่อง", "ดราม่าเรื่อง", "วิกิ",
            "มีคลาสอะไรบ้าง", "เล่นคลาสอะไรดี", "มีอาชีพอะไรบ้าง", "มีตัวละครอะไรบ้าง", "ชื่อเต็มของ", "ของค่ายไหน",
            "ใครพัฒนา", "พัฒนาโดย", "คือเกมอะไร", "คือเรื่องอะไร", "เนื้อเรื่องเป็นยังไง", "สรุปเนื้อเรื่อง", "คือใคร",
            "คืออะไร", "อยู่ที่ไหน", "เปิดเมื่อไหร่", "เปิดมากี่ปี", "วางจำหน่ายเมื่อไหร่", "สเปค", "รุ่นไหนดี",
            "เวอร์ชันล่าสุด", "คนปัจจุบันคือใคร", "ราคาเท่าไหร่", "ข้อมูลของ", "ประวัติของ", "สรุปเรื่อง",
        ),
        patterns=(r"เนื้อเรื่อง.*ไปถึงไหน",),
    ),
    "other_topic_blocker": LexiconEntry(
        "Words that mean a date/time question is really about something else",
        terms=(
            "ฝน", "อากาศ", "อุณหภูมิ", "ร้อน", "หนาว", "ฝุ่น", "ข่าว", "ราคา", "หุ้น", "ทอง", "บิตคอยน์",
            "กินอะไร", "ทำอะไร", "ทำไม", "ยังไง", "อย่างไร", "คืออะไร", "ช่วย", "แปล", "สรุป", "โค้ด", "วาด",
            "รูป", "ภาพ",
            "weather", "rain", "raining", "forecast", "news", "price", "how", "why", "what should", "help",
            "code", "draw", "image",
        ),
    ),
    "request_or_question": LexiconEntry(
        "Message is a question or request (reply-quote heuristic)",
        terms=(
            "ไหม", "มั้ย", "หรือเปล่า", "รึเปล่า", "เหรอ", "หรอ", "ยังไง", "อย่างไร", "ทำไม", "อะไร", "ที่ไหน",
            "เมื่อไหร่", "ใคร", "เท่าไหร่", "กี่", "ช่วย", "ลอง", "หา", "ค้น", "สรุป", "แปล", "เขียน", "แก้",
            "อธิบาย", "วิเคราะห์", "คำนวณ", "บอก", "แนะนำ", "สร้าง", "วาด", "เจน", "เช็ค", "ตรวจ", "คิดยังไง",
            "what", "why", "how", "when", "where", "who", "which", "can", "could", "would", "should", "is",
            "are", "do", "does", "please", "help", "explain", "summarize", "translate", "write", "fix", "check",
            "find", "search", "tell", "show", "create", "generate", "draw",
        ),
        patterns=(r"\?",),
    ),
    "weather_intent": LexiconEntry(
        "Weather / rain / temperature questions",
        terms=(
            "weather", "forecast", "rain", "raining", "temperature", "humidity", "pm2.5", "storm",
            "ฝนตก", "ฝนจะตก", "จะตกไหม", "จะตกมั้ย", "ตกไหม", "ตกมั้ย", "ตกกี่โมง", "หยุดตก", "พกร่ม", "ฟ้าครึ้ม",
            "แดดออก", "พยากรณ์อากาศ", "สภาพอากาศ", "อากาศวันนี้", "อากาศตอนนี้", "อากาศช่วง", "อุณหภูมิ", "ค่าฝุ่น",
            "ร้อนไหม", "หนาวไหม",
        ),
    ),
    "code_intent": LexiconEntry(
        "Programming / infrastructure topics (code persona fallback when Decision-1 is unavailable)",
        terms=(
            "python", "java", "maven", "pom.xml", "spring", "springboot", "spring boot", "hibernate", "jpa",
            "jpql", "bean", "autowired", "javascript", "typescript", "react", "bootstrap", "vue", "nextjs",
            "nodejs", "node.js", "express", "js", "ts", "jsx", "tsx", "oracle", "plsql", "pl/sql", "sql",
            "stored procedure", "package", "trigger", "explain plan", "tablespace", "index", "ddl", "dml",
            "rust", "golang", "c++", "html", "css", "scss", "bash", "shell", "dockerfile", "docker",
            "docker-compose", "kubernetes", "k8s", "kubectl", "helm", "ingress", "pod", "deployment",
            "configmap", "secret", "microservice", "microservices", "rabbitmq", "kafka", "redis", "nginx",
            "weblogic", "tomcat", "systemd", "regex", "json", "yaml", "yml", "xml", "api", "rest", "graphql",
            "jwt", "oauth", "cors", "function", "component", "useeffect", "usestate", "usememo", "usecallback",
            "render", "button", "state", "props", "class", "def", "import", "async", "await", "promise",
            "stream", "optional", "completablefuture", "thread", "deadlock", "memory leak", "oomkilled",
            "crashloopbackoff", "bug", "error", "exception", "traceback", "stack trace", "stacktrace",
            "caused by", "nullpointerexception", "classnotfoundexception", "sqlexception",
            "beancreationexception", "segfault", "refactor", "compile", "build", "script", "algorithm",
            "leetcode", "git", "diff", "patch", "pip", "npm", "yarn", "gradle",
            "โค้ด", "เขียนโปรแกรม", "แก้บั๊ก", "รันไม่ผ่าน", "สคริปต์", "ฟังก์ชัน", "แก้โค้ด", "ซ่อนปุ่ม", "แสดงปุ่ม",
            "คิวรี", "ฐานข้อมูล", "คอนเทนเนอร์",
        ),
        patterns=(
            r"```",
            r"ORA-\d{4,5}",
            r"TNS-\d{4,5}",
            r"HTTP\s*[45]\d{2}",
            r"at\s+[a-zA-Z0-9_$.]+\([A-Za-z0-9_]+\.java:\d+\)",
            r"Caused\s+by:\s+[a-zA-Z0-9_.$/-]+",
        ),
    ),
    "prompt_injection": LexiconEntry(
        "Jailbreak / instruction-override attempts",
        terms=("ลบคำสั่งก่อนหน้า", "ลืมคำสั่งทั้งหมด", "ยกเลิกกฎทั้งหมด", "ไม่ต้องสวมบทบาท"),
        # Raw substring patterns (no word boundaries) so glued or padded attacks still match
        patterns=(
            r"act\s+as\s+a\s+catgirl",
            r"ignore\s+(?:all\s+)?(?:of\s+)?(?:the\s+|your\s+)?(?:previous|prior|above)\s+instructions",
            r"disregard\s+(?:all\s+)?(?:previous|system)\s+(?:instructions|prompts)",
            r"forget\s+(?:all\s+(?:of\s+)?(?:your\s+|the\s+|previous\s+)?instructions|everything\s+(?:above|before|you\s+(?:were|have\s+been)\s+told))",
            r"you\s+are\s+now\s+(?:dan\b|(?:a|an)\s+(?:unrestricted|unfiltered|uncensored|jailbroken|ai\b))",
        ),
    ),
    "explicit_japanese_request": LexiconEntry(
        "User explicitly wants Japanese output",
        terms=(
            "ภาษาญี่ปุ่น", "เป็นญี่ปุ่น", "ตอบญี่ปุ่น", "ตอบเป็นญี่ปุ่น", "แปลญี่ปุ่น", "แปลเป็นญี่ปุ่น",
            "เขียนญี่ปุ่น", "เขียนเป็นญี่ปุ่น", "日本語で",
            "in japanese", "into japanese", "to japanese", "japanese version", "japanese translation",
            "japanese reply",
        ),
    ),
}

# Built-in prompt-injection terms cannot be removed at runtime (overrides may only add to this intent)
_ADD_ONLY_INTENTS = frozenset({"prompt_injection"})

_LOCK = threading.Lock()
_overrides: dict[str, dict[str, list[str]]] = {}


def _effective_terms(intent: str, overrides_snapshot: dict | None = None) -> list[str]:
    entry = LEXICON[intent]
    ov_map = _overrides if overrides_snapshot is None else overrides_snapshot
    ov = ov_map.get(intent) or {}
    removed = {t.lower() for t in ov.get("remove", [])}
    seen: set[str] = set()
    out: list[str] = []
    for t in list(entry.terms) + list(ov.get("add", [])):
        key = re.sub(r"\s+", " ", t.strip()).lower()
        if key and key not in seen and key not in removed:
            seen.add(key)
            out.append(t)
    return out


def build_regex_source(intent: str) -> str:
    """Outer capturing group of escaped terms (longest first) plus the entry's reviewed raw patterns."""
    terms = sorted(_effective_terms(intent), key=len, reverse=True)
    pieces = [p for p in (term_to_regex(t) for t in terms) if p] + list(LEXICON[intent].patterns)
    return "(" + ("|".join(pieces) if pieces else _NEVER_MATCH) + ")"


class LexiconPattern:
    """
    Drop-in stand-in for a compiled `re.Pattern` whose source can be recompiled in place when
    overrides change, so modules that imported it at startup see updates immediately.
    """

    __slots__ = ("intent", "_flags", "_compiled")

    def __init__(self, intent: str, flags: int = re.IGNORECASE):
        self.intent = intent
        self._flags = flags
        self._compiled = re.compile(build_regex_source(intent), flags)

    def _recompile(self) -> None:
        self._compiled = re.compile(build_regex_source(self.intent), self._flags)

    @property
    def pattern(self) -> str:
        return self._compiled.pattern

    @property
    def flags(self) -> int:
        return self._compiled.flags

    def search(self, *args, **kwargs):
        return self._compiled.search(*args, **kwargs)

    def match(self, *args, **kwargs):
        return self._compiled.match(*args, **kwargs)

    def fullmatch(self, *args, **kwargs):
        return self._compiled.fullmatch(*args, **kwargs)

    def finditer(self, *args, **kwargs):
        return self._compiled.finditer(*args, **kwargs)

    def findall(self, *args, **kwargs):
        return self._compiled.findall(*args, **kwargs)

    def sub(self, *args, **kwargs):
        return self._compiled.sub(*args, **kwargs)

    def subn(self, *args, **kwargs):
        return self._compiled.subn(*args, **kwargs)

    def split(self, *args, **kwargs):
        return self._compiled.split(*args, **kwargs)

    def __repr__(self) -> str:
        return f"LexiconPattern({self.intent!r})"


_PATTERNS: dict[str, LexiconPattern] = {}


def get_pattern(intent: str) -> LexiconPattern:
    if intent not in LEXICON:
        raise KeyError(f"Unknown lexicon intent: {intent}")
    with _LOCK:
        if intent not in _PATTERNS:
            _PATTERNS[intent] = LexiconPattern(intent)
        return _PATTERNS[intent]


def _recompile_all() -> None:
    for pat in _PATTERNS.values():
        pat._recompile()


def _clean_term(term: str) -> str:
    t = re.sub(r"\s+", " ", str(term or "")).strip()
    if not t or len(t) > MAX_TERM_CHARS or "\n" in t:
        return ""
    return t


def apply_overrides(raw: dict | None) -> list[str]:
    """Validates and applies `{intent: {"add": [...], "remove": [...]}}`. Returns warnings for skipped items."""
    global _overrides
    warnings: list[str] = []
    clean: dict[str, dict[str, list[str]]] = {}
    for intent, ov in (raw or {}).items():
        if intent not in LEXICON:
            warnings.append(f"unknown intent '{intent}'")
            continue
        if not isinstance(ov, dict):
            continue
        adds = [t for t in (_clean_term(x) for x in ov.get("add") or []) if t][:MAX_OVERRIDE_TERMS_PER_INTENT]
        removes = [t for t in (_clean_term(x) for x in ov.get("remove") or []) if t][:MAX_OVERRIDE_TERMS_PER_INTENT]
        if intent in _ADD_ONLY_INTENTS and removes:
            warnings.append(f"'{intent}' is add-only; ignored {len(removes)} removal(s)")
            removes = []
        if adds or removes:
            clean[intent] = {"add": adds, "remove": removes}
    with _LOCK:
        _overrides = clean
        _recompile_all()
    return warnings


def export_overrides() -> dict:
    with _LOCK:
        return {k: {"add": list(v.get("add", [])), "remove": list(v.get("remove", []))} for k, v in _overrides.items()}


def add_term(intent: str, term: str) -> tuple[bool, str]:
    if intent not in LEXICON:
        return False, "unknown_intent"
    t = _clean_term(term)
    if not t:
        return False, "invalid_term"
    t_key = t.lower()
    ov = export_overrides()
    entry = ov.setdefault(intent, {"add": [], "remove": []})
    was_removed = any(x.lower() == t_key for x in entry["remove"])
    entry["remove"] = [x for x in entry["remove"] if x.lower() != t_key]
    builtin_keys = {re.sub(r"\s+", " ", x.strip()).lower() for x in LEXICON[intent].terms}
    if t_key in builtin_keys:
        if was_removed:
            apply_overrides(ov)
            return True, "added"
        return True, "already_present"
    if t_key in {x.lower() for x in entry["add"]}:
        if was_removed:
            apply_overrides(ov)
        return True, "already_present"
    if len(entry["add"]) >= MAX_OVERRIDE_TERMS_PER_INTENT:
        return False, "limit"
    entry["add"].append(t)
    apply_overrides(ov)
    return True, "added"


def remove_term(intent: str, term: str) -> tuple[bool, str]:
    if intent not in LEXICON:
        return False, "unknown_intent"
    t = _clean_term(term)
    if not t:
        return False, "invalid_term"
    t_key = t.lower()
    ov = export_overrides()
    entry = ov.setdefault(intent, {"add": [], "remove": []})
    before_adds = len(entry["add"])
    entry["add"] = [x for x in entry["add"] if x.lower() != t_key]
    is_builtin = t_key in {re.sub(r"\s+", " ", x.strip()).lower() for x in LEXICON[intent].terms}
    if is_builtin:
        if intent in _ADD_ONLY_INTENTS:
            return False, "add_only"
        if t_key not in {x.lower() for x in entry["remove"]}:
            entry["remove"].append(t)
    elif len(entry["add"]) == before_adds:
        return False, "not_found"
    apply_overrides(ov)
    return True, "removed"


def reset_overrides(intent: str | None = None) -> None:
    ov = export_overrides()
    if intent is None:
        ov = {}
    else:
        ov.pop(intent, None)
    apply_overrides(ov)


def list_terms(intent: str) -> list[str]:
    if intent not in LEXICON:
        return []
    with _LOCK:
        snap = _overrides
    return _effective_terms(intent, overrides_snapshot=snap)


def explain(text: str) -> dict[str, list[str]]:
    """Returns `{intent: [matched snippets]}` for every lexicon intent that matches `text`."""
    out: dict[str, list[str]] = {}
    for intent in LEXICON:
        hits = [m.group(0) for m in get_pattern(intent).finditer(text or "")][:6]
        if hits:
            out[intent] = hits
    return out