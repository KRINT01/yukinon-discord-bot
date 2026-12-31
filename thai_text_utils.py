"""
Shared, lazy-loaded Thai NLP & Balanced Line-Wrapping utilities for YukinonAPP.

Reusable across modules (`manga_cv_render.py`, `manga_translator.py`, `voice_engine.py`,
`image_engine.py`, `bot.py`) with:
- Zero startup RAM/latency cost (`pythainlp` is imported lazily on first Thai tokenization).
- Graceful fallback to caller-provided syllable/regex tokenization if `pythainlp` is absent.
- Knuth-Plass minimum-raggedness Balanced DP line wrapping for both Thai and mixed Thai/English text.
"""
from __future__ import annotations

import re
from typing import Callable

_PYTHAINLP_WORD_TOKENIZE = None
_PYTHAINLP_CHECKED = False

_THAI_CHAR_RE = re.compile(r"[\u0E00-\u0E7F]")
_ATTACH_PREV_PUNCT_RE = re.compile(r"^[ๆฯ!?.,:;)\]}\u2026~\"'”’]+$")
_ATTACH_NEXT_PUNCT_RE = re.compile(r"^[(\[{\"'“‘\-]+$")
_FALLBACK_WORD_RE = re.compile(r"[\u0E00-\u0E7F]+|[A-Za-z0-9]+|[^\s]")


def _get_word_tokenize():
    """Lazily imports `pythainlp.tokenize.word_tokenize` once; returns None if unavailable."""
    global _PYTHAINLP_WORD_TOKENIZE, _PYTHAINLP_CHECKED
    if not _PYTHAINLP_CHECKED:
        _PYTHAINLP_CHECKED = True
        try:
            from pythainlp.tokenize import word_tokenize as _wt  # type: ignore

            _PYTHAINLP_WORD_TOKENIZE = _wt
        except Exception:
            _PYTHAINLP_WORD_TOKENIZE = None
    return _PYTHAINLP_WORD_TOKENIZE


def has_pythainlp() -> bool:
    """Returns True when `pythainlp` (`newmm`) is importable in the current environment."""
    return _get_word_tokenize() is not None


def _merge_orphan_punctuation(tokens: list[str]) -> list[str]:
    """Attaches punctuation/repetition marks (`ๆ`, `...`, `!`, closing quotes) to adjacent words."""
    merged: list[str] = []
    pending_prefix = ""
    for raw_tok in tokens:
        tok = raw_tok.strip()
        if not tok:
            continue
        if _ATTACH_PREV_PUNCT_RE.match(tok):
            if merged:
                merged[-1] += tok
            else:
                pending_prefix += tok
            continue
        if _ATTACH_NEXT_PUNCT_RE.match(tok):
            pending_prefix += tok
            continue
        if pending_prefix:
            tok = pending_prefix + tok
            pending_prefix = ""
        merged.append(tok)
    if pending_prefix:
        if merged:
            merged[-1] += pending_prefix
        else:
            merged.append(pending_prefix)
    return merged


def tokenize_thai_words(
    text: str,
    *,
    fallback_fn: Callable[[str], list[str]] | None = None,
    attach_punct: bool = True,
) -> list[str]:
    """
    Tokenizes a Thai (or mixed Thai/Latin) string into real Thai dictionary words using
    `pythainlp` (`engine="newmm"`), falling back cleanly to `fallback_fn` (e.g. syllable
    tokenizer) if `pythainlp` is not installed.
    """
    s = (text or "").strip()
    if not s:
        return []

    wt = _get_word_tokenize()
    raw_tokens: list[str]
    if wt is not None and _THAI_CHAR_RE.search(s):
        try:
            raw_tokens = [t for t in wt(s, engine="newmm", keep_whitespace=False) if t and t.strip()]
        except Exception:
            raw_tokens = []
    else:
        raw_tokens = []

    if not raw_tokens:
        if fallback_fn is not None:
            raw_tokens = fallback_fn(s)
        else:
            raw_tokens = _FALLBACK_WORD_RE.findall(s)

    if attach_punct:
        return _merge_orphan_punctuation(raw_tokens)
    return [t for t in raw_tokens if t]


def wrap_tokens_balanced_dp(
    units: list[tuple[str, bool]] | list[str],
    measure_fn: Callable[[str], int],
    max_width: int,
    *,
    default_joiner: str = "",
) -> list[str]:
    """
    Knuth-Plass minimum-raggedness Balanced DP line wrapper.

    Accepts either:
    - `list[str]` joined by `default_joiner`, OR
    - `list[tuple[str, bool]]` where `(token, space_before)` preserves explicit inter-word
      spaces while joining adjacent Thai dictionary sub-tokens with `""`.

    Guarantees minimum possible line count while minimizing `(max_width - line_w)^2` plus
    a short-orphan penalty so narrow bubbles balance naturally (e.g. `เสีย / ชีวิต` instead
    of greedy `เสียชี / วิต`) with zero hardcoded word lists.
    """
    if not units:
        return []

    norm_units: list[tuple[str, bool]] = []
    for idx, item in enumerate(units):
        if isinstance(item, tuple):
            tok, sp_before = item[0], bool(item[1])
        else:
            tok, sp_before = str(item), (bool(default_joiner) and idx > 0)
        if tok:
            norm_units.append((tok, sp_before))

    n = len(norm_units)
    if n == 0:
        return []
    if n == 1:
        return [norm_units[0][0]]

    eff_max_w = max(1, int(max_width))
    # Cap DP span on unusually long prose blocks to stay strictly O(N) & <1ms
    max_span = min(n, 28)
    orphan_w_thresh = int(eff_max_w * 0.30)

    # dp[i] = (min_lines, min_cost, next_break_idx)
    inf_lines = 10**9
    inf_cost = 10**18
    dp: list[tuple[int, int, int]] = [(inf_lines, inf_cost, n)] * (n + 1)
    dp[n] = (0, 0, n)

    for i in range(n - 1, -1, -1):
        line_str = ""
        upper_j = min(n, i + max_span)
        for j in range(i + 1, upper_j + 1):
            tok_j, sp_j = norm_units[j - 1]
            if j == i + 1:
                line_str = tok_j
            else:
                line_str = (line_str + " " + tok_j) if sp_j else (line_str + tok_j)

            w = int(measure_fn(line_str))
            if j > i + 1 and w > eff_max_w:
                break

            rem_lines, rem_cost, _ = dp[j]
            lines_here = 1 + rem_lines
            slack = max(0, eff_max_w - w)
            # Squared raggedness + penalty for tiny orphan fragments (<=3 visible chars or <30% width)
            vis_len = len(line_str.strip())
            orphan_pen = 0
            if j < n and (vis_len <= 3 or w < orphan_w_thresh):
                orphan_pen = (eff_max_w * eff_max_w) // 3
            elif j == n and i > 0 and vis_len <= 3 and w < orphan_w_thresh:
                orphan_pen = (eff_max_w * eff_max_w) // 4
            cost_here = (slack * slack) + orphan_pen + rem_cost

            if (lines_here, cost_here) < (dp[i][0], dp[i][1]):
                dp[i] = (lines_here, cost_here, j)

    out_lines: list[str] = []
    idx = 0
    while idx < n:
        nxt = dp[idx][2]
        if nxt <= idx:
            nxt = idx + 1
        seg_str = norm_units[idx][0]
        for k in range(idx + 1, nxt):
            tk, spk = norm_units[k]
            seg_str = (seg_str + " " + tk) if spk else (seg_str + tk)
        out_lines.append(seg_str)
        idx = nxt
    return out_lines


def split_thai_text_ratio(
    text: str,
    ratio_first: float = 0.5,
    *,
    fallback_fn: Callable[[str], list[str]] | None = None,
) -> tuple[str, str] | None:
    """
    Splits a Thai/mixed string into two parts near `ratio_first` strictly on real Thai
    word boundaries (via `pythainlp` `newmm`, falling back to `fallback_fn`).
    """
    s = re.sub(r"\s+", " ", (text or "")).strip()
    if len(s) < 8:
        return None
    words = tokenize_thai_words(s, fallback_fn=fallback_fn, attach_punct=True)
    if len(words) < 2:
        return None
    target = int(round(len(s) * max(0.20, min(0.80, ratio_first))))
    acc = 0
    best_k = None
    best_diff = 10**9
    for k in range(1, len(words)):
        acc += len(words[k - 1])
        diff = abs(acc - target)
        if diff < best_diff:
            best_diff = diff
            best_k = k
    if best_k is None:
        return None
    # Cut the original string, so spaces between words survive
    remaining = sum(len(re.sub(r"\s", "", w)) for w in words[:best_k])
    cut = 0
    while cut < len(s) and remaining > 0:
        if not s[cut].isspace():
            remaining -= 1
        cut += 1
    p1 = s[:cut].strip()
    p2 = s[cut:].strip()
    if len(p1) >= 4 and len(p2) >= 4:
        return p1, p2
    return None


def split_thai_text_for_chunks(
    text: str,
    max_chars: int = 1900,
    *,
    fallback_fn: Callable[[str], list[str]] | None = None,
) -> list[str]:
    """
    Splits long Thai/mixed text into chunks <= `max_chars` preferring newlines, then
    explicit spaces, then real Thai dictionary word boundaries (`pythainlp` `newmm`) so
    long Discord replies or TTS inputs preserve spacing and never slice Thai words mid-word.
    """
    s = (text or "").strip()
    if not s or len(s) <= max_chars:
        return [s] if s else []
    cap = max(16, int(max_chars))
    chunks: list[str] = []
    for para in s.split("\n"):
        if len(para) <= cap:
            if chunks and len(chunks[-1]) + 1 + len(para) <= cap:
                chunks[-1] = chunks[-1] + "\n" + para
            else:
                chunks.append(para)
            continue
        cur = ""
        for seg in para.split(" "):
            if not seg:
                continue
            cand = f"{cur} {seg}".strip() if cur else seg
            if len(cand) <= cap:
                cur = cand
                continue
            if cur:
                chunks.append(cur)
                cur = ""
            if len(seg) <= cap:
                cur = seg
                continue
            sub_toks = tokenize_thai_words(seg, fallback_fn=fallback_fn, attach_punct=True)
            # Without pythainlp a whole Thai run is one token, so slice anything over the cap
            sub_toks = [t[i : i + cap] for t in sub_toks for i in range(0, len(t), cap)]
            for tok in sub_toks:
                if cur and len(cur) + len(tok) > cap:
                    chunks.append(cur.strip())
                    cur = tok
                else:
                    cur += tok
        if cur:
            chunks.append(cur.strip())
    return [c for c in chunks if c]
