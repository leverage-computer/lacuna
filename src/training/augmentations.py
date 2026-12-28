"""Reusable label-preserving online stochastic invariance augmentations for Lacuna training.

Replaces one-off surface-form patches with systemic surface-form & boundary invariance
across every epoch:
  1. Leading-symbol & punctuation-rich password perturbation on generic password spans
     (`!`, `@`, `#`, `$`, `%`, `^`, `&`, `*`, `~`, `&&`) so CRF `B-` onset and the
     UTF-8 byte-boundary head never treat symbol-leading secrets as always `O`.
  2. Symmetric non-span context-word typo & CJK punctuation jitter (`key->kye`,
     `secret->scret`, `password->pasword`, `:` <-> `：`) strictly outside secret spans,
     code syntax, and decoy/placeholder words.
  3. Symmetric chat / Markdown wrappers (`> `, `- `, `**val**`, `` `val` ``) on short
     single-line inputs (explicitly excluding `<...>` to preserve placeholder decoys).
  4. Symmetric inline operational tag / comment suffixes (`#prod`, `#ops`, `[prod]`,
     `(prod)`, `# prod`, `// prod`, `; prod`) — never decoy words (`#test`/`#fake`) —
     so the model decorrelates `#tag` from benign polarity and preserves exact right
     span boundaries.
  5. Mild delimiter / terminal-punctuation jitter on single-line prose inputs.
  6. Whitespace / newline invariance (trailing `\\n`, `\\r\\n`, space, or leading `\\n`)
     composed LAST so `echo '...' | lacuna` matches `lacuna -t '...'` even after tags.

Every transform is deterministic under `rng`, strictly label-preserving, and verified
for exact character-offset & UTF-8 alignment.
"""

from __future__ import annotations

import random
import re
from dataclasses import replace

from training.synthetic_webdev import TrainExample, TrainSpan

_LEADING_SYMBOLS: tuple[str, ...] = ("!", "@", "#", "$", "%", "^", "&", "*", "~")
_INFIX_SYMBOLS: tuple[str, ...] = ("&&", "!#", "@$", "#&")

_UUID_OR_HEX_RE = re.compile(
    r"^(?:[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}|[0-9a-fA-F]{16,})$"
)
_FIXED_PREFIX_RE = re.compile(
    r"^(?:AKIA|ASIA|gh[pousr]_|sk[-_]|rk_|pk_|whsec_|xox[baprs]-|AIza|eyJ|-----BEGIN|postgres|mysql|mongo|redis|amqp|http|ftp|shpat_|glpat-|npm_|pypi-)",
    re.I,
)
_STRUCTURED_CHARS = frozenset("{}[]<>")
_CODE_LINE_PREFIXES: tuple[str, ...] = (
    "-----BEGIN",
    "{",
    "[",
    "<",
    "$ ",
    "diff ",
    "commit ",
    "@@",
    "+++",
    "---",
    "import ",
    "from ",
    "def ",
    "class ",
    "func ",
    "package ",
    "SELECT ",
    "INSERT ",
    "UPDATE ",
    "CREATE ",
)

# Operational / neutral inline tags & comments (NEVER decoy-polarity words like #test/#dummy/#fake)
_INLINE_TAG_SUFFIXES: tuple[str, ...] = (
    " #prod",
    " #ops",
    " #live",
    " #staging",
    " #infra",
    " #note",
    " [prod]",
    " (prod)",
    " # prod",
    "  # prod",
    " // prod",
    " ; prod",
)

# Words that must NEVER receive typo edits because mutating them can alter decoy/placeholder semantics
_PROTECTED_DECOY_WORDS: frozenset[str] = frozenset(
    {
        "dummy",
        "fake",
        "example",
        "test",
        "tests",
        "testing",
        "sample",
        "placeholder",
        "redacted",
        "changeme",
        "replace",
        "mock",
        "stub",
        "demo",
        "todo",
        "fixme",
        "none",
        "null",
        "true",
        "false",
        "public",
        "pubkey",
        "localhost",
        "noreply",
        "examplekey",
        "invalid",
        "expired",
        "revoked",
        "disabled",
        "template",
        "schema",
        "hardware",
        "brass",
        "silver",
        "poster",
        "logo",
        "door",
        "chest",
        "growth",
        "not",
        "never",
        "without",
        "avoid",
        "dont",
    }
)

# Plain Latin-script words (including accented European letters) eligible for 1-edit typo jitter
_LATIN_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿĀ-ž]{3,18}")
_VALUE_TOKEN_RE = re.compile(r"(?<=\s)[A-Za-z0-9][A-Za-z0-9._-]{4,36}(?=(?:\s|$))")


def _shift_spans(spans: tuple[TrainSpan, ...], pos: int, delta: int) -> tuple[TrainSpan, ...]:
    """Shift all spans strictly at/after `pos` by `delta` characters."""
    if delta == 0:
        return spans
    out: list[TrainSpan] = []
    for sp in spans:
        if sp.start >= pos:
            out.append(TrainSpan(start=sp.start + delta, end=sp.end + delta, label=sp.label))
        elif sp.end > pos:
            out.append(TrainSpan(start=sp.start, end=sp.end + delta, label=sp.label))
        else:
            out.append(sp)
    return tuple(out)


def _is_short_single_line_safe(text: str) -> bool:
    """Return True when `text` is a short single-line non-structured input safe for chat/tag transforms."""
    body = text[:-1] if text.endswith("\n") else text
    if not body or "\n" in body or len(body) < 8 or len(body) > 260:
        return False
    stripped = body.lstrip()
    if any(stripped.startswith(p) for p in _CODE_LINE_PREFIXES):
        return False
    if any(ch in body for ch in "{}<>"):
        return False
    return True


def _is_mutable_generic_password(text: str, sp: TrainSpan) -> bool:
    """Return True only when `sp` is a standalone generic password safe to symbol-perturb."""
    if sp.label != "GENERIC_PASSWORD_SECRET":
        return False
    val = text[sp.start : sp.end]
    if len(val) < 6 or len(val) > 40:
        return False
    if any(ch.isspace() for ch in val):
        return False
    if _UUID_OR_HEX_RE.match(val) or _FIXED_PREFIX_RE.match(val):
        return False
    # Avoid breaking JSON/XML/YAML/quote syntax right next to an unescaped quote or backslash
    if '"' in val or "'" in val or "\\" in val:
        return False
    return True


def _perturb_generic_password_span(
    text: str,
    spans: tuple[TrainSpan, ...],
    rng: random.Random,
) -> tuple[str, tuple[TrainSpan, ...]]:
    """Inject a leading symbol (`!`, `@`, `#`, ...) or `&&` infix into one generic password span."""
    candidates = [i for i, sp in enumerate(spans) if _is_mutable_generic_password(text, sp)]
    if not candidates:
        return text, spans
    idx = rng.choice(candidates)
    sp = spans[idx]
    val = text[sp.start : sp.end]

    # Avoid colliding with YAML/JSON/code comment tokens or unquoted syntax where leading `#` starts a comment
    prev_char = text[sp.start - 1] if sp.start > 0 else ""
    in_quotes = prev_char in ('"', "'", "`")
    if rng.random() < 0.72:
        allowed_syms = _LEADING_SYMBOLS if in_quotes else ("!", "@", "$", "%", "^", "*", "~")
        # Never double up if already starts with punctuation
        if val[0].isalnum():
            sym = rng.choice(allowed_syms)
            new_val = sym + val
        else:
            return text, spans
    else:
        mid = max(2, min(len(val) - 2, rng.randint(2, max(2, len(val) - 2))))
        infix = rng.choice(_INFIX_SYMBOLS if in_quotes else ("&&", "!$", "@&"))
        new_val = val[:mid] + infix + val[mid:]

    delta = len(new_val) - len(val)
    new_text = text[: sp.start] + new_val + text[sp.end :]
    new_spans: list[TrainSpan] = []
    for i, cur in enumerate(spans):
        if i < idx:
            new_spans.append(cur)
        elif i == idx:
            new_spans.append(TrainSpan(start=cur.start, end=cur.end + delta, label=cur.label))
        else:
            new_spans.append(TrainSpan(start=cur.start + delta, end=cur.end + delta, label=cur.label))
    return new_text, tuple(new_spans)


def _apply_one_edit_typo(word: str, rng: random.Random) -> str:
    """Apply a realistic single-character typo (adjacent transpose or interior deletion) to a prose word."""
    n = len(word)
    if n == 3:
        # Adjacent swap on last two chars (e.g. key->kye, pin->pni, the->teh)
        return word[0] + word[2] + word[1] if word[1] != word[2] else word[1] + word[0] + word[2]
    # Prefer interior swap or interior deletion (preserves first char, matching human typing errors)
    if rng.random() < 0.55:
        pos = rng.randint(1, n - 2)
        if word[pos] != word[pos + 1]:
            return word[:pos] + word[pos + 1] + word[pos] + word[pos + 2 :]
    # Single character deletion (avoid deleting first char so word stays recognizable)
    del_pos = rng.randint(1, n - 1)
    return word[:del_pos] + word[del_pos + 1 :]


def _perturb_context_typo(
    text: str,
    spans: tuple[TrainSpan, ...],
    rng: random.Random,
    language: str = "en",
) -> tuple[str, tuple[TrainSpan, ...]]:
    """Apply a symmetric 1-edit typo on a non-span, non-decoy prose word (or CJK colon/space jitter)."""
    if not _is_short_single_line_safe(text):
        return text, spans

    # CJK scripts: jitter ASCII/fullwidth colon or colon spacing outside spans
    lang = (language or "en").strip().lower()
    if lang in ("ja", "zh", "ko"):
        for old, new in ((": ", "："), ("：", ": "), (": ", ":")):
            idx = text.find(old)
            if idx != -1 and not any(sp.start < idx + len(old) and sp.end > idx for sp in spans):
                delta = len(new) - len(old)
                new_text = text[:idx] + new + text[idx + len(old) :]
                return new_text, _shift_spans(spans, idx + len(old), delta)
        return text, spans

    # Find eligible plain prose words strictly outside secret spans and code identifiers
    n = len(text)
    candidates: list[tuple[int, int, str]] = []
    for m in _LATIN_WORD_RE.finditer(text):
        s, e = m.start(), m.end()
        w = m.group(0)
        wl = w.lower()
        if wl in _PROTECTED_DECOY_WORDS:
            continue
        # Skip 3-letter stopwords except common credential/ID nouns (`key`, `pin`, `the`, `api`)
        if len(w) == 3 and wl not in ("key", "pin", "api", "the"):
            continue
        # Never touch words overlapping or immediately touching any secret span
        if any(not (e <= sp.start or s >= sp.end) for sp in spans):
            continue
        # Skip identifiers, paths, URLs, flags, env vars, quoted keys, digit-adjacent, camelCase, and ALL_CAPS
        prev_ch = text[s - 1] if s > 0 else " "
        next_ch = text[e] if e < n else " "
        if prev_ch in "_/.@$#-=:\\\"'" or next_ch in "_/.@=\\\"'" or prev_ch.isdigit() or next_ch.isdigit():
            continue
        if w.isupper() and len(w) >= 3:
            continue
        if any(c.isupper() for c in w[1:]):
            continue
        candidates.append((s, e, w))

    if not candidates:
        return text, spans

    s, e, word = rng.choice(candidates)
    typo = _apply_one_edit_typo(word, rng)
    if typo == word:
        return text, spans
    delta = len(typo) - len(word)
    new_text = text[:s] + typo + text[e:]
    return new_text, _shift_spans(spans, e, delta)


def _perturb_chat_wrapper(
    text: str,
    spans: tuple[TrainSpan, ...],
    rng: random.Random,
) -> tuple[str, tuple[TrainSpan, ...]]:
    """Symmetrically wrap a short single-line input in Slack/Markdown/value-emphasis framing."""
    if not _is_short_single_line_safe(text):
        return text, spans

    stripped = text.lstrip()
    if stripped.startswith(("> ", "- ", "* ")):
        return text, spans

    r = rng.random()
    if r < 0.34:
        # Slack/email quote prefix `> `
        return "> " + text, _shift_spans(spans, 0, 2)
    if r < 0.64:
        # Markdown bullet prefix `- `
        return "- " + text, _shift_spans(spans, 0, 2)

    # Markdown bold `**val**` or inline backticks `` `val` `` around ONE standalone value token
    marker = "**" if r < 0.82 else "`"
    mlen = len(marker)
    if spans:
        # Choose a single unquoted, single-line span with no conflicting markdown markers inside
        eligible = [
            i
            for i, sp in enumerate(spans)
            if "\n" not in text[sp.start : sp.end]
            and marker not in text[sp.start : sp.end]
            and (sp.start == 0 or text[sp.start - 1] in " \t:=")
            and (sp.end == len(text) or text[sp.end] in " \t\r\n.,;")
        ]
        if not eligible:
            return text, spans
        idx = rng.choice(eligible)
        sp = spans[idx]
        new_text = text[: sp.start] + marker + text[sp.start : sp.end] + marker + text[sp.end :]
        new_spans: list[TrainSpan] = []
        for i, cur in enumerate(spans):
            if i < idx:
                new_spans.append(cur)
            elif i == idx:
                new_spans.append(TrainSpan(start=cur.start + mlen, end=cur.end + mlen, label=cur.label))
            else:
                new_spans.append(TrainSpan(start=cur.start + 2 * mlen, end=cur.end + 2 * mlen, label=cur.label))
        return new_text, tuple(new_spans)

    # Negative symmetry: wrap one standalone value-like token on benign lines identically
    val_matches = [
        m
        for m in _VALUE_TOKEN_RE.finditer(text)
        if m.group(0).lower() not in _PROTECTED_DECOY_WORDS and marker not in m.group(0)
    ]
    if not val_matches:
        return text, spans
    m = rng.choice(val_matches)
    new_text = text[: m.start()] + marker + m.group(0) + marker + text[m.end() :]
    return new_text, spans


def _perturb_inline_tag(
    text: str,
    spans: tuple[TrainSpan, ...],
    rng: random.Random,
) -> tuple[str, tuple[TrainSpan, ...]]:
    """Symmetrically append an operational inline tag/comment (`#prod`, `[prod]`, `# prod`, `// prod`)."""
    if not _is_short_single_line_safe(text):
        return text, spans

    has_nl = text.endswith("\n")
    body = text[:-1] if has_nl else text
    # Don't double-append onto lines that already have inline comments or tags
    if " #" in body or " //" in body or body.rstrip().endswith(("]", ")")):
        return text, spans
    # Avoid breaking quoted code lines with trailing commas/semicolons
    if body.rstrip().endswith((",", "{", "}", ";")):
        return text, spans

    suffix = rng.choice(_INLINE_TAG_SUFFIXES)
    new_text = body + suffix + ("\n" if has_nl else "")
    return new_text, spans


def _perturb_whitespace_and_newline(
    text: str,
    spans: tuple[TrainSpan, ...],
    rng: random.Random,
) -> tuple[str, tuple[TrainSpan, ...]]:
    """Apply symmetric trailing/leading newline or trailing-space invariance on single-line inputs."""
    if not text:
        return text, spans
    r = rng.random()
    if r < 0.70:
        # Most common CLI pipe shape: `echo '...' | lacuna` appends `\n`
        if not text.endswith("\n"):
            return text + "\n", spans
        return text, spans
    elif r < 0.82:
        if not text.endswith(("\n", "\r\n")):
            return text + "\r\n", spans
        return text, spans
    elif r < 0.92:
        if not text.endswith((" ", "\t", "\n")):
            return text + " ", spans
        return text, spans
    else:
        if not text.startswith("\n"):
            return "\n" + text, _shift_spans(spans, 0, 1)
        return text, spans


def _perturb_terminal_punct(
    text: str,
    spans: tuple[TrainSpan, ...],
    rng: random.Random,
) -> tuple[str, tuple[TrainSpan, ...]]:
    """Mildly vary terminal period on single-line natural-language prose without touching structured code."""
    if "\n" in text or any(ch in text for ch in _STRUCTURED_CHARS) or "=" in text:
        return text, spans
    if not text or len(text) < 12:
        return text, spans
    if text.endswith(".") and not any(sp.end == len(text) for sp in spans):
        return text[:-1], spans
    if text[-1].isalnum() and rng.random() < 0.5:
        return text + ".", spans
    return text, spans


class OnlineInvarianceAugmentor:
    """Deterministic-per-epoch label-preserving augmentor for `TrainExample` lists."""

    def __init__(
        self,
        p_newline: float = 0.35,
        p_symbol_pw: float = 0.18,
        p_punct: float = 0.10,
        p_typo: float = 0.0,
        p_inline_tag: float = 0.0,
        p_wrapper: float = 0.0,
    ) -> None:
        self.p_newline = p_newline
        self.p_symbol_pw = p_symbol_pw
        self.p_punct = p_punct
        self.p_typo = p_typo
        self.p_inline_tag = p_inline_tag
        self.p_wrapper = p_wrapper

    @classmethod
    def full_invariance(
        cls,
        *,
        p_newline: float = 0.22,
        p_symbol_pw: float = 0.06,
        p_punct: float = 0.04,
        p_typo: float = 0.12,
        p_inline_tag: float = 0.14,
        p_wrapper: float = 0.12,
    ) -> "OnlineInvarianceAugmentor":
        """Factory with all 6 surface-form & boundary invariance channels enabled."""
        return cls(
            p_newline=p_newline,
            p_symbol_pw=p_symbol_pw,
            p_punct=p_punct,
            p_typo=p_typo,
            p_inline_tag=p_inline_tag,
            p_wrapper=p_wrapper,
        )

    def augment_example_with_meta(
        self,
        ex: TrainExample,
        rng: random.Random,
    ) -> tuple[TrainExample, bool]:
        """Return `(augmented_example, was_perturbed)` with strict offset & integrity verification."""
        text = ex.text
        spans = tuple(ex.spans)
        orig_spans = spans
        appended_inline = False

        # 1. Generic password leading-symbol / infix-punctuation perturbation (positives only)
        if spans and self.p_symbol_pw > 0.0 and rng.random() < self.p_symbol_pw:
            text, spans = _perturb_generic_password_span(text, spans, rng)

        # 2. Symmetric 1-edit context-word typo / CJK punctuation jitter (outside spans & decoys)
        if self.p_typo > 0.0 and rng.random() < self.p_typo:
            text, spans = _perturb_context_typo(text, spans, rng, language=ex.language)

        # 3. Symmetric chat / Markdown wrapper (`> `, `- `, `**val**`, `` `val` ``)
        if self.p_wrapper > 0.0 and rng.random() < self.p_wrapper:
            text, spans = _perturb_chat_wrapper(text, spans, rng)

        # 4. Symmetric operational inline tag / comment suffix (`#prod`, `[prod]`, `# prod`, `// prod`)
        if self.p_inline_tag > 0.0 and rng.random() < self.p_inline_tag:
            before_tag = text
            text, spans = _perturb_inline_tag(text, spans, rng)
            appended_inline = text != before_tag

        # 5. Mild prose terminal-punctuation jitter (symmetric on pos & neg; skip if inline tag added)
        if not appended_inline and self.p_punct > 0.0 and rng.random() < self.p_punct:
            text, spans = _perturb_terminal_punct(text, spans, rng)

        # 6. Whitespace / trailing-newline invariance composed LAST (so `#prod\n` / `> ... #prod\n` occur)
        body = text[:-1] if text.endswith("\n") else text
        is_single_line = "\n" not in body
        if is_single_line and self.p_newline > 0.0 and rng.random() < self.p_newline:
            text, spans = _perturb_whitespace_and_newline(text, spans, rng)

        # Strict span integrity check
        n = len(text)
        for sp in spans:
            if not (0 <= sp.start < sp.end <= n):
                raise ValueError(f"Invalid augmented span {sp} for text len {n}: {text!r}")

        if text == ex.text and spans == orig_spans:
            return ex, False
        return replace(ex, text=text, spans=spans), True

    def augment_example(self, ex: TrainExample, rng: random.Random) -> TrainExample:
        aug_ex, _ = self.augment_example_with_meta(ex, rng)
        return aug_ex

    def augment_corpus_with_flags(
        self,
        examples: list[TrainExample],
        seed: int,
    ) -> list[tuple[TrainExample, bool]]:
        rng = random.Random(seed)
        return [self.augment_example_with_meta(ex, rng) for ex in examples]

    def augment_corpus(self, examples: list[TrainExample], seed: int) -> list[TrainExample]:
        rng = random.Random(seed)
        return [self.augment_example(ex, rng) for ex in examples]
