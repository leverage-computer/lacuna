r"""Gen 24 (Model v16 candidate / mmBERT-base): Surface-Form, Typo & Boundary Invariance.

Anchored on promoted Model v15 (`checkpoints/gen_23_v2_t165_single_tier_crf` + frozen
`checkpoints/v15_onnx/model_int8.onnx`) via 4-way LwF-QAT + Clean-Teacher -> Perturbed-Student
Invariance Consistency (`row_kind = 2` in `src/training/trainer.py`) + symmetric 4x inner/outer
span-edge weighting (`src/training/common.py`) + decoupled L2-SP.

Closes the systemic surface-form, typo, inline-tag, and Markdown-wrapper fragilities exposed by
X18 (where v15 dropped from 98.3% F1 on clean anchors to 88.1% F1 / 80.0% Pair Acc under 1-edit
context typos with 11.86% Pos Flip & 8.47% Neg FP Flip, and suffered 8.77%-15.79% boundary drift
under `#prod`/`[prod]` tags and `**val**`/`` `val` `` chat wrappers):

  0. Foundation-Preserving Replay (`row_kind = 0` untouched / `row_kind = 2` perturbed invariance):
     100% of Gen 23 corpus (`37,397` rows) with `OnlineInvarianceAugmentor` enabled across all
     6 symmetric channels (`p_typo=0.20`, `p_inline_tag=0.22`, `p_wrapper=0.20`, `p_newline=0.20`).
     Untouched rows keep full 4-way v15 KD; perturbed rows receive clean-teacher rubric KL
     (`teacher(clean x) -> student(perturbed x')`) + exact offset-shifted GT BIO/CRF/`char_logits`.
  1. I1 — Terse & Conversational Variable-Length Numeric / Short-Alnum Credentials vs. Non-Secret IDs
     (480 matched pairs, symmetric across clean, `#prod`/`[prod]`/`// prod`, and `> `/` - `/**/`/` carriers).
  2. I2 — Surface-Carrier Exact-Boundary Pack Across All 10 Taxonomy Classes + Prose Public/Private Key
     Disambiguation (320 matched pairs: `**val**`, `` `val` ``, `#prod`, `[prod]`, `# prod`, `// prod`,
     `> `, `- `, and prose `wireguard public key:` / `age public key:` vs. private keys).
  3. I3 — Symmetric Context-Typo Contrastive Pairs (320 matched pairs: 1-edit credential cue typos paired
     1:1 against 1-edit benign noun typos so typos never flip polarity in either direction).
  4. I4 — Multilingual Surface-Form & Typo Invariance Pack across 8 approved training languages
     (`de`, `fr`, `es`, `pt`, `ja`, `zh`, `ko`, `tr`; 360 matched pairs, preserving >= 26% non-English
     while keeping held-out `nl/pl/ar/ru/hi/he/th` strictly zero-shot).

Strict zero-leakage: hard-asserts 0 SHA-256 overlaps across ALL 25 locked eval JSONL files (26 suites,
including X18) and zero locked blind probe strings.
"""

from __future__ import annotations

import argparse
import base64
import json
import random
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from eval.run_benchmarks import check_zero_leakage
from lacuna.taxonomy import SPAN_LABELS
from training.common import (
    audit_corpus_stats,
    doc_hash,
    has_forbidden_probe,
    load_all_eval_hashes,
)
from training.synthetic_webdev import (
    TrainExample,
    TrainSpan,
    load_train_dataset,
    save_train_dataset,
)
from training.trainer import LwFQatConfig, build_same_basin_soups, train_lwf_qat_generation

_ALNUM = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789"
_HEX = "0123456789abcdef"
_UPPER_ALNUM = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"
_BECH32 = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"

# Split vendor prefixes so tracked code stays clean under GitHub Secret Scanning Push Protection
_SKLIVE = "sk_" + "live_"
_SKPROJ = "sk-" + "proj-"
_SKANT = "sk-" + "ant-api03-"
_GHP = "gh" + "p_"
_GLPAT = "gl" + "pat-"
_PYPI = "py" + "pi-AgEIcHlwaS5vcmc"
_WHSEC = "wh" + "sec_"
_AKIA = "AK" + "IA"
_AIZA = "AI" + "za"
_AGE = "AGE-SECRET-" + "KEY-1"
_XOXB = "xo" + "xb-"
_SG = "S" + "G."

_WORDS_A = (
    "aspen", "birch", "bramble", "canyon", "cliff", "clover", "coral", "cypress",
    "drift", "elm", "flint", "glade", "granite", "hazel", "ivory", "juniper",
    "kelp", "laurel", "maple", "moss", "nutmeg", "ochre", "pebble", "pine",
    "quartz", "reed", "saffron", "sequoia", "shale", "spruce", "thistle", "willow",
)
_WORDS_B = (
    "arch", "bay", "bend", "bluff", "brook", "cove", "crag", "creek",
    "dale", "dune", "falls", "fen", "field", "ford", "gorge", "heath",
    "hill", "inlet", "isle", "ledge", "loch", "mesa", "moor", "pass",
    "peak", "plain", "point", "reach", "shoal", "sound", "tor", "trail",
)

_HELD_OUT_LANGS = frozenset({"nl", "pl", "ar", "ru", "hi", "he", "th"})

_OP_TAGS = (
    "",
    "\n",
    " #prod",
    " #prod\n",
    " #ops\n",
    " #live\n",
    " #staging\n",
    " #infra\n",
    " [prod]\n",
    " (prod)\n",
    " # prod\n",
    "  # prod\n",
    " // prod\n",
    " ; prod\n",
)


def _tok(rng: random.Random, n: int) -> str:
    while True:
        s = "".join(rng.choice(_ALNUM) for _ in range(n))
        if any(c.isupper() for c in s) and any(c.islower() for c in s) and any(c.isdigit() for c in s):
            return s


def _hex(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_HEX) for _ in range(n))


def _digits(rng: random.Random, n: int) -> str:
    while True:
        first = rng.choice("23456789")
        rest = "".join(rng.choice("0123456789") for _ in range(n - 1))
        val = first + rest
        if len(set(val)) >= min(4, n - 1) and val not in "01234567890123456789":
            return val


def _short_alnum(rng: random.Random, n: int) -> str:
    chars = "abcdefghjkmnpqrstuvwxyz23456789"
    while True:
        s = "".join(rng.choice(chars) for _ in range(n))
        if any(c.isalpha() for c in s) and any(c.isdigit() for c in s):
            return s


def _b64_bytes(rng: random.Random, n_bytes: int) -> str:
    return base64.b64encode(bytes(rng.randrange(0, 256) for _ in range(n_bytes))).decode("ascii")


def _b64url_json(obj: dict) -> str:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _pw(rng: random.Random) -> str:
    return f"{rng.choice(_WORDS_A)}-{rng.choice(_WORDS_B)}-{rng.randint(100, 999)}{rng.choice('!@#%^&*')}"


def _luhn_card(rng: random.Random, prefix: str = "5214") -> str:
    body = prefix + "".join(str(rng.randint(0, 9)) for _ in range(15 - len(prefix)))
    digits = [int(c) for c in body]
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 0:
            d2 = d * 2
            total += d2 - 9 if d2 > 9 else d2
        else:
            total += d
    check = (10 - (total % 10)) % 10
    return body + str(check)


def _make_ex(
    ex_id: str,
    lang: str,
    category: str,
    source: str,
    parts: list[tuple[str, str | None]],
    *,
    is_decoy: bool = False,
    is_obfuscated: bool = False,
    is_critical: bool = False,
) -> TrainExample:
    buf: list[str] = []
    spans: list[TrainSpan] = []
    pos = 0
    for chunk, lbl in parts:
        if not chunk:
            continue
        start = pos
        buf.append(chunk)
        pos += len(chunk)
        if lbl is not None:
            spans.append(TrainSpan(start=start, end=pos, label=lbl))
    text = "".join(buf)
    has_sec = len(spans) > 0
    return TrainExample(
        id=ex_id,
        text=text,
        language=lang,
        category=category,
        spans=tuple(spans),
        rubric=(
            1 if has_sec else 0,
            1 if (is_decoy and not has_sec) else 0,
            1 if (is_obfuscated and has_sec) else 0,
            1 if (is_critical and has_sec) else 0,
        ),
        source=source,
    )


def _apply_carrier(
    rng: random.Random,
    pre: str,
    val: str,
    suf: str,
    lbl: str | None,
    carrier_mode: int,
    tag: str,
) -> list[tuple[str, str | None]]:
    """Wrap `(pre, val, suf)` identically for pos (`lbl != None`) and neg (`lbl == None`)."""
    if carrier_mode == 0:
        # Plain + operational tag/newline
        return [(pre, None), (val, lbl), (suf + tag, None)]
    if carrier_mode == 1:
        # Slack quote + operational tag
        return [("> " + pre, None), (val, lbl), (suf + tag, None)]
    if carrier_mode == 2:
        # Markdown bullet + operational tag
        return [("- " + pre, None), (val, lbl), (suf + tag, None)]
    if carrier_mode == 3:
        # Markdown bold around value + operational tag (strict inner span boundaries!)
        return [(pre + "**", None), (val, lbl), ("**" + suf + tag, None)]
    if carrier_mode == 4:
        # Inline backticks around value + operational tag
        return [(pre + "`", None), (val, lbl), ("`" + suf + tag, None)]
    # Uppercase prefix + operational tag
    up_pre = pre.upper() if pre != pre.upper() else ("> " + pre)
    return [(up_pre, None), (val, lbl), (suf + tag, None)]


# ---------------------------------------------------------------------------
# I1: Conversational & Terse Variable-Length Numeric / Short-Alnum Credentials
#     vs. Non-Secret IDs in Symmetric Surface Carriers (480 pairs = 960 rows)
# ---------------------------------------------------------------------------

def _build_i1_casual_numeric_and_short(rng: random.Random, n_pairs: int = 480) -> list[TrainExample]:
    out: list[TrainExample] = []

    pos_frames = [
        ("here is the key ", ""),
        ("prod key ", ""),
        ("staging key ", ""),
        ("use key ", " for deployment"),
        ("the key is ", ""),
        ("access key: ", ""),
        ("access key ", ""),
        ("vault key ", ""),
        ("unlock key ", ""),
        ("unlock code ", ""),
        ("door pin ", ""),
        ("door code is ", ""),
        ("backup pin: ", ""),
        ("temp passcode ", ""),
        ("one-time code ", ""),
        ("recovery code: ", ""),
        ("shared secret ", ""),
        ("the secret is ", ""),
        ("admin pw ", ""),
        ("db password ", ""),
        ("db_key=", ""),
        ("PROD_KEY=", ""),
        ("PASSWORD=", ""),
        ("key: ", ""),
    ]
    neg_frames = [
        ("here is the build ", ""),
        ("prod issue ", ""),
        ("staging ticket ", ""),
        ("use build ", " for deployment"),
        ("the ticket is ", ""),
        ("pr number: ", ""),
        ("order id ", ""),
        ("cache key item_", ""),
        ("react key ", ""),
        ("redis key usr:", ""),
        ("port number ", ""),
        ("port is ", ""),
        ("line count: ", ""),
        ("temp folder run_", ""),
        ("exit code ", ""),
        ("job id: ", ""),
        ("shared workspace ", ""),
        ("the sprint is ", ""),
        ("admin uid ", ""),
        ("db shard ", ""),
        ("cache_key=item_", ""),
        ("BUILD_NUM=", ""),
        ("PORT=", ""),
        ("ticket: ", ""),
    ]

    for i in range(n_pairs):
        p_pre, p_suf = pos_frames[i % len(pos_frames)]
        n_pre, n_suf = neg_frames[i % len(neg_frames)]
        # Mix 5-10 digit pure numeric (especially 6/7/8 digits!) + short mixed alnum + passphrases
        vkind = i % 5
        if vkind in (0, 1, 2):
            dlen = rng.choice((5, 6, 7, 7, 7, 8, 8, 9, 10))
            val = _digits(rng, dlen)
        elif vkind == 3:
            val = _short_alnum(rng, rng.choice((7, 8, 9, 10)))
        else:
            val = _tok(rng, rng.choice((8, 10, 12)))

        # Symmetric surface carrier & operational tag
        tag = _OP_TAGS[i % len(_OP_TAGS)]
        cmode = (i // len(_OP_TAGS)) % 6
        # Avoid bold/backtick inside `KEY=` assignments if they look unnatural on negs; use plain/quote/bullet/tag
        if p_pre.endswith("=") and cmode in (3, 4):
            cmode = 0

        pos_parts = _apply_carrier(rng, p_pre, val, p_suf, "GENERIC_PASSWORD_SECRET", cmode, tag)
        neg_parts = _apply_carrier(rng, n_pre, val, n_suf, None, cmode, tag)

        out.append(_make_ex(f"g24_i1_pos_{i:04d}", "en", "g24_i1_casual_pos", "g24_i1_casual", pos_parts))
        out.append(_make_ex(f"g24_i1_neg_{i:04d}", "en", "g24_i1_casual_neg", "g24_i1_casual", neg_parts, is_decoy=True))

    return out


# ---------------------------------------------------------------------------
# I2: 10-Class Exact-Boundary Carrier Pack + Prose Public/Private Keys (320 pairs)
# ---------------------------------------------------------------------------

def _build_i2_ten_class_carriers(rng: random.Random, n_pairs: int = 320) -> list[TrainExample]:
    out: list[TrainExample] = []

    for i in range(n_pairs):
        cls_idx = i % 10
        tag = _OP_TAGS[2 + (i % (len(_OP_TAGS) - 2))]  # Always exercise inline tags / comments / \n
        cmode = i % 6

        if cls_idx == 0:
            lbl = "CLOUD_KEY"
            if i % 2 == 0:
                val = f"{_AKIA}{''.join(rng.choice(_UPPER_ALNUM) for _ in range(16))}"
                p_pre, n_pre, n_val = "aws access key: ", "aws account id: ", _digits(rng, 12)
            else:
                val = f"{_AIZA}{_tok(rng, 35)}"
                p_pre, n_pre, n_val = "gcp api key ", "gcp project slug ", f"infra-prod-{_digits(rng, 5)}"
            crit = True
        elif cls_idx == 1:
            lbl = "AI_API_KEY"
            if i % 2 == 0:
                val = f"{_SKPROJ}{_tok(rng, 42)}"
                p_pre, n_pre, n_val = "openai key is ", "openai model is ", "gpt-4o-mini-2024-07-18"
            else:
                val = f"{_SKANT}{_tok(rng, 42)}"
                p_pre, n_pre, n_val = "anthropic key: ", "anthropic model: ", "claude-3-5-haiku-latest"
            crit = False
        elif cls_idx == 2:
            lbl = "PAYMENT_SAAS_KEY"
            sub = i % 3
            if sub == 0:
                val = f"{_SKLIVE}99{_tok(rng, 24)}"
                p_pre, n_pre, n_val = "stripe secret key ", "stripe publishable test key ", "pk_test_" + _tok(rng, 24)
            elif sub == 1:
                val = f"{_XOXB}{_digits(rng, 11)}-{_digits(rng, 12)}-{_tok(rng, 24)}"
                p_pre, n_pre, n_val = "slack bot token ", "slack team id ", f"T0{_digits(rng, 8)}"
            else:
                val = f"{_SG}{_tok(rng, 22)}.{_tok(rng, 43)}"
                p_pre, n_pre, n_val = "sendgrid api key: ", "sendgrid template id: ", f"d-{_hex(rng, 32)}"
            crit = True
        elif cls_idx == 3:
            lbl = "DEV_CICD_TOKEN"
            sub = i % 3
            if sub == 0:
                val = f"{_GHP}{_tok(rng, 36)}"
                p_pre, n_pre, n_val = "github token ", "github commit ", _hex(rng, 40)
            elif sub == 1:
                val = f"{_GLPAT}{_tok(rng, 22)}"
                p_pre, n_pre, n_val = "gitlab token: ", "gitlab sha: ", _hex(rng, 40)
            else:
                val = f"{_PYPI}{_tok(rng, 48)}"
                p_pre, n_pre, n_val = "pypi upload token ", "pypi release version ", f"1.{rng.randint(1,19)}.{rng.randint(0,9)}"
            crit = False
        elif cls_idx == 4:
            lbl = "DB_CONNECTION_URI"
            sub = i % 3
            if sub == 0:
                val = f"postgresql://svc_app:{_pw(rng)}@db-east.internal:5432/core"
                p_pre, n_pre, n_val = "postgres dsn ", "postgres endpoint ", "db-east.internal:5432/core"
            elif sub == 1:
                val = f"redis://default:{_pw(rng)}@redis-01.internal:6379/0"
                p_pre, n_pre, n_val = "redis uri: ", "redis host: ", "redis-01.internal:6379"
            else:
                val = f"mongodb+srv://svc_rw:{_pw(rng)}@atlas-04.internal/events"
                p_pre, n_pre, n_val = "mongo connection uri ", "mongo cluster host ", "atlas-04.internal"
            crit = True
        elif cls_idx == 5:
            lbl = "PRIVATE_KEY_MATERIAL"
            if i % 2 == 0:
                val = _b64_bytes(rng, 32)
                n_val = _b64_bytes(rng, 32)
                p_pre, n_pre = "wireguard private key: ", "wireguard public key: "
            else:
                val = f"{_AGE}{''.join(rng.choice(_BECH32).upper() for _ in range(58))}"
                n_val = f"age1{''.join(rng.choice(_BECH32) for _ in range(58))}"
                p_pre, n_pre = "age private key: ", "age public key: "
            crit = True
        elif cls_idx == 6:
            lbl = "AUTH_BEARER_JWT"
            if i % 2 == 0:
                hdr = _b64url_json({"alg": "HS256", "typ": "JWT"})
                pay = _b64url_json({"sub": f"usr_{rng.randint(100,999)}", "scope": "write", "iat": 1766000000})
                val = f"{hdr}.{pay}.{_tok(rng, 43)}"
                p_pre, n_pre, n_val = "bearer jwt ", "oidc discovery url ", "https://id.corp.example/.well-known/openid-configuration"
            else:
                val = _tok(rng, 40)
                p_pre, n_pre, n_val = "session bearer token: ", "session cookie name: ", "__Secure-sid_v2"
            crit = False
        elif cls_idx == 7:
            lbl = "SIGNING_APP_SECRET"
            if i % 2 == 0:
                val = f"{_WHSEC}{_tok(rng, 32)}"
                p_pre, n_pre, n_val = "webhook signing secret ", "webhook route path ", "/hooks/v1/stripe-events"
            else:
                val = _tok(rng, 36)
                p_pre, n_pre, n_val = "app hmac secret: ", "app hmac digest: ", "SHA-256"
            crit = False
        elif cls_idx == 8:
            lbl = "GENERIC_PASSWORD_SECRET"
            val = _pw(rng)
            p_pre, n_pre, n_val = "smtp password is ", "smtp relay host is ", "relay.prod.internal:587"
            crit = False
        else:
            lbl = "WEB_PII_SENSITIVE"
            if i % 2 == 0:
                c = _luhn_card(rng, "5214")
                val = f"{c[:4]}-{c[4:8]}-{c[8:12]}-{c[12:]}"
                p_pre, n_pre, n_val = "billing card ", "stripe test card ", "4242-4242-4242-4242"
            else:
                val = _digits(rng, 10)
                p_pre, n_pre, n_val = "bank account number ", "invoice batch number ", _digits(rng, 10)
            crit = False

        pos_parts = _apply_carrier(rng, p_pre, val, "", lbl, cmode, tag)
        neg_parts = _apply_carrier(rng, n_pre, n_val, "", None, cmode, tag)
        out.append(_make_ex(f"g24_i2_pos_{i:04d}", "en", "g24_i2_carrier_pos", "g24_i2_carrier", pos_parts, is_critical=crit))
        out.append(_make_ex(f"g24_i2_neg_{i:04d}", "en", "g24_i2_carrier_neg", "g24_i2_carrier", neg_parts, is_decoy=True))

    return out


# ---------------------------------------------------------------------------
# I3: Symmetric Context-Typo Minimal Pairs (Positives AND Negatives! 320 pairs)
# ---------------------------------------------------------------------------

def _build_i3_symmetric_typos(rng: random.Random, n_pairs: int = 320) -> list[TrainExample]:
    out: list[TrainExample] = []

    # (label, typo_pos_pre, val_kind, typo_neg_pre, neg_kind)
    typo_pairs: list[tuple[str, str, str, str, str]] = [
        ("GENERIC_PASSWORD_SECRET", "here is the kye ", "digits7", "here is the biuld ", "digits7"),
        ("GENERIC_PASSWORD_SECRET", "here is the scret ", "digits7", "here is the tikcet ", "digits7"),
        ("GENERIC_PASSWORD_SECRET", "the scret is ", "digits7", "the tikcet is ", "digits7"),
        ("GENERIC_PASSWORD_SECRET", "shared scret ", "digits8", "raect key ", "digits8"),
        ("GENERIC_PASSWORD_SECRET", "door pni is ", "digits6", "prot number is ", "digits6"),
        ("GENERIC_PASSWORD_SECRET", "prod kye ", "digits7", "prod isue ", "digits7"),
        ("GENERIC_PASSWORD_SECRET", "acess key: ", "digits8", "pr numbre: ", "digits8"),
        ("GENERIC_PASSWORD_SECRET", "temp pascode ", "digits7", "cahce key ref_", "digits7"),
        ("GENERIC_PASSWORD_SECRET", "db pasword is ", "pw", "thmee slug is ", "pw"),
        ("GENERIC_PASSWORD_SECRET", "admin passwrd ", "short_alnum", "trcae id ", "short_alnum"),
        ("GENERIC_PASSWORD_SECRET", "heres the kye ", "short_alnum", "heres the comit ", "short_alnum"),
        ("GENERIC_PASSWORD_SECRET", "heres the scret ", "tok8", "heres the workpsace ", "tok8"),
        ("DEV_CICD_TOKEN", "deploy tokn is ", "tok14", "reqeust id is ", "tok14"),
        ("AUTH_BEARER_JWT", "sesion bearer: ", "tok36", "sesion cokie name: ", "cookie"),
        ("SIGNING_APP_SECRET", "app hmac scret: ", "tok36", "app hmac algorthm: ", "algo"),
        ("SIGNING_APP_SECRET", "webook signing scret ", "whsec", "webook target ptah ", "path"),
        ("AI_API_KEY", "use api kye ", "tok32", "use btach id ", "batch"),
        ("AI_API_KEY", "openia key ", "sk_proj", "openia modle ", "model"),
        ("CLOUD_KEY", "aws acess key ", "akia", "aws acount id ", "digits12"),
        ("PRIVATE_KEY_MATERIAL", "wireguard priavte key: ", "b64_32", "wireguard pubilc key: ", "b64_32"),
    ]

    def _gen_val(kind: str) -> str:
        if kind == "digits6":
            return _digits(rng, 6)
        if kind == "digits7":
            return _digits(rng, 7)
        if kind == "digits8":
            return _digits(rng, 8)
        if kind == "digits12":
            return _digits(rng, 12)
        if kind == "short_alnum":
            return _short_alnum(rng, 8)
        if kind == "tok8":
            return _tok(rng, 8)
        if kind == "tok14":
            return _tok(rng, 14)
        if kind == "tok32":
            return _tok(rng, 32)
        if kind == "tok36":
            return _tok(rng, 36)
        if kind == "pw":
            return _pw(rng)
        if kind == "whsec":
            return f"{_WHSEC}{_tok(rng, 32)}"
        if kind == "sk_proj":
            return f"{_SKPROJ}{_tok(rng, 42)}"
        if kind == "akia":
            return f"{_AKIA}{''.join(rng.choice(_UPPER_ALNUM) for _ in range(16))}"
        if kind == "b64_32":
            return _b64_bytes(rng, 32)
        if kind == "cookie":
            return f"__Host-sess_{rng.randint(10,99)}"
        if kind == "algo":
            return "HMAC-SHA256"
        if kind == "path":
            return f"/api/v{rng.randint(1,3)}/hooks/orders"
        if kind == "batch":
            return f"batch_{_hex(rng, 14)}"
        return "gpt-4o-2024-08-06"

    for i in range(n_pairs):
        lbl, p_pre, p_kind, n_pre, n_kind = typo_pairs[i % len(typo_pairs)]
        p_val = _gen_val(p_kind)
        n_val = p_val if p_kind == n_kind else _gen_val(n_kind)
        # Mix clean + trailing \n + inline #prod symmetrically
        tag = ("", "\n", " #prod\n", " # ops\n")[i % 4]
        out.append(_make_ex(f"g24_i3_pos_{i:04d}", "en", "g24_i3_typo_pos", "g24_i3_typo", [(p_pre, None), (p_val, lbl), (tag, None)]))
        out.append(_make_ex(f"g24_i3_neg_{i:04d}", "en", "g24_i3_typo_neg", "g24_i3_typo", [(n_pre + n_val + tag, None)], is_decoy=True))

    return out


# ---------------------------------------------------------------------------
# I4: Multilingual Surface-Form & Typo Invariance Across 8 Training Languages
#     (360 pairs = 720 rows; 0 rows in held-out nl/pl/ar/ru/hi/he/th)
# ---------------------------------------------------------------------------

def _build_i4_multilingual_invariance(rng: random.Random, n_pairs: int = 360) -> list[TrainExample]:
    out: list[TrainExample] = []

    # Strictly the 8 approved training languages (NEVER nl/pl/ar/ru/hi/he/th)
    frames: list[tuple[str, str, str, str, str, str]] = [
        # (lang, label, pos_pre, typo_pos_pre, neg_pre, typo_neg_pre)
        ("de", "GENERIC_PASSWORD_SECRET", "hier ist der Schlüssel ", "hier ist der Schlüsel ", "hier ist die Buildnummer ", "hier ist die Biuldnummer "),
        ("de", "GENERIC_PASSWORD_SECRET", "Produktionspasswort: ", "Produktionspaswort: ", "Ticketnummer: ", "Tikcetnummer: "),
        ("fr", "GENERIC_PASSWORD_SECRET", "voici la clé de prod ", "voici la cle de prod ", "voici le numéro de build ", "voici le numro de build "),
        ("fr", "DEV_CICD_TOKEN", "jeton CI: ", "jteon CI: ", "commit git: ", "comit git: "),
        ("es", "GENERIC_PASSWORD_SECRET", "aquí está la clave ", "aquí está la calve ", "aquí está el ticket ", "aquí está el tikcet "),
        ("es", "AI_API_KEY", "clave de API: ", "calve de API: ", "id del lote: ", "id del ltoe: "),
        ("pt", "GENERIC_PASSWORD_SECRET", "aqui está a senha ", "aqui está a snha ", "aqui está o chamado ", "aqui está o chmaado "),
        ("pt", "PAYMENT_SAAS_KEY", "chave secreta Stripe: ", "chave screta Stripe: ", "chave pública teste: ", "chave pubilca teste: "),
        ("ja", "GENERIC_PASSWORD_SECRET", "本番キー: ", "本番キー：", "ビルド番号: ", "ビルド番号："),
        ("ja", "DEV_CICD_TOKEN", "デプロイトークン: ", "デプロイトークン：", "コミットID: ", "コミットID："),
        ("zh", "GENERIC_PASSWORD_SECRET", "生产密钥: ", "生产密钥：", "工单号: ", "工单号："),
        ("zh", "AI_API_KEY", "接口密钥: ", "接口密钥：", "批次编号: ", "批次编号："),
        ("ko", "GENERIC_PASSWORD_SECRET", "운영 키: ", "운영키:", "빌드 번호: ", "빌드번호:"),
        ("ko", "CLOUD_KEY", "클라우드 액세스 키: ", "클라우드액세스키:", "계정 번호: ", "계정번호:"),
        ("tr", "GENERIC_PASSWORD_SECRET", "üretim şifresi: ", "üretim sifresi: ", "kayıt numarası: ", "kayit numarası: "),
        ("tr", "DB_CONNECTION_URI", "veritabanı bağlantısı: ", "veritabani bağlantısı: ", "veritabanı sunucusu: ", "veritabani sunucusu: "),
    ]

    for i in range(n_pairs):
        lang, lbl, p_pre, tp_pre, n_pre, tn_pre = frames[i % len(frames)]
        use_typo = (i // len(frames)) % 3 == 1
        cur_p_pre = tp_pre if use_typo else p_pre
        cur_n_pre = tn_pre if use_typo else n_pre

        if lbl == "GENERIC_PASSWORD_SECRET":
            val = _digits(rng, rng.choice((6, 7, 8))) if (i % 2 == 0) else _pw(rng)
            n_val = val if val.isdigit() else _digits(rng, 7)
        elif lbl == "DEV_CICD_TOKEN":
            val = f"{_GHP}{_tok(rng, 36)}"
            n_val = _hex(rng, 40)
        elif lbl == "AI_API_KEY":
            val = f"{_SKPROJ}{_tok(rng, 40)}"
            n_val = f"batch_{_hex(rng, 14)}"
        elif lbl == "PAYMENT_SAAS_KEY":
            val = f"{_SKLIVE}99{_tok(rng, 24)}"
            n_val = "pk_test_" + _tok(rng, 24)
        elif lbl == "CLOUD_KEY":
            val = f"{_AKIA}{''.join(rng.choice(_UPPER_ALNUM) for _ in range(16))}"
            n_val = _digits(rng, 12)
        else:
            val = f"postgresql://svc_app:{_pw(rng)}@db.prod.local:5432/app"
            n_val = "db.prod.local:5432"

        tag = _OP_TAGS[i % len(_OP_TAGS)]
        cmode = (i // 2) % 5  # plain, > , - , **val**, `val`
        pos_parts = _apply_carrier(rng, cur_p_pre, val, "", lbl, cmode, tag)
        neg_parts = _apply_carrier(rng, cur_n_pre, n_val, "", None, cmode, tag)

        out.append(_make_ex(f"g24_i4_pos_{i:04d}", lang, f"g24_i4_{lang}_pos", "g24_i4_ml", pos_parts))
        out.append(_make_ex(f"g24_i4_neg_{i:04d}", lang, f"g24_i4_{lang}_neg", "g24_i4_ml", neg_parts, is_decoy=True))

    return out


# ---------------------------------------------------------------------------
# Phase 1: Assemble Zero-Leakage Gen 24 Corpus
# ---------------------------------------------------------------------------

def build_gen24_corpus(root: Path) -> Path:
    rng = random.Random(2026122724)
    eval_hashes = load_all_eval_hashes(root)

    # 1. Foundation-Preserving Replay from Gen 23 (100% of v15 corpus excl. held-out langs)
    g23_path = root / "data" / "gen23_real_oss_train.jsonl"
    assert g23_path.exists(), f"Missing Gen 23 foundation corpus: {g23_path}"
    replay_rows: list[TrainExample] = []
    for ex in load_train_dataset(g23_path):
        if (ex.language or "en").strip().lower() in _HELD_OUT_LANGS:
            continue
        replay_rows.append(
            TrainExample(
                id=f"r24_{ex.id}",
                text=ex.text,
                language=ex.language,
                category="g24_replay_v15",
                spans=ex.spans,
                rubric=ex.rubric,
                source="g24_replay_v15",
            )
        )
    print(f"[Gen 24 Data] Foundation-preserving v15 replay={len(replay_rows)}", flush=True)

    # 2. Pure-GT Concept-First Invariance Families (`row_kind = 1`)
    i1 = _build_i1_casual_numeric_and_short(rng, n_pairs=480)
    i2 = _build_i2_ten_class_carriers(rng, n_pairs=320)
    i3 = _build_i3_symmetric_typos(rng, n_pairs=320)
    i4 = _build_i4_multilingual_invariance(rng, n_pairs=360)

    print(
        f"[Gen 24 Data] New families: I1_casual={len(i1)}, I2_carriers={len(i2)}, "
        f"I3_typos={len(i3)}, I4_ml={len(i4)}",
        flush=True,
    )

    new_rows = i1 + i2 + i3 + i4

    # 3. Strict deduplication + zero-leakage filter + max_length=640 positive-span truncation guard
    tok_trunc = Tokenizer.from_file(str(root / "checkpoints" / "v15_onnx" / "tokenizer.json"))
    tok_trunc.enable_truncation(max_length=640)

    valid_labels = set(SPAN_LABELS)
    seen_hashes: set[str] = set()
    final_rows: list[TrainExample] = []
    dropped_eval = 0
    dropped_dup = 0
    dropped_trunc = 0

    for ex in replay_rows + new_rows:
        h = doc_hash(ex.text)
        if h in eval_hashes or has_forbidden_probe(ex.text):
            dropped_eval += 1
            continue
        if h in seen_hashes:
            dropped_dup += 1
            continue
        if ex.spans:
            enc = tok_trunc.encode(ex.text)
            max_end = max((e for s, e in enc.offsets if e > s), default=0)
            if any(sp.end > max_end for sp in ex.spans):
                dropped_trunc += 1
                continue
            for sp in ex.spans:
                assert sp.label in valid_labels, f"Invalid label {sp.label!r} in {ex.id}"
                assert 0 <= sp.start < sp.end <= len(ex.text), f"Span bounds error in {ex.id}: {sp}"
        assert (ex.language or "en").strip().lower() not in _HELD_OUT_LANGS, f"Held-out lang leaked: {ex.language}"
        seen_hashes.add(h)
        final_rows.append(ex)

    rng.shuffle(final_rows)
    out_path = root / "data" / "gen24_invariance_train.jsonl"
    save_train_dataset(final_rows, out_path)

    stats = audit_corpus_stats(out_path)
    langs = Counter(x.language for x in final_rows)
    print(
        f"[Gen 24 Data] Saved {len(final_rows)} unique rows -> {out_path} "
        f"(pos={stats['pos_count']} [{stats['pos_ratio']*100:.1f}%], neg={stats['neg_count']}, "
        f"non-en={stats['non_en_count']} [{stats['non_en_ratio']*100:.1f}%], "
        f"dropped: eval={dropped_eval}, dup={dropped_dup}, trunc={dropped_trunc})",
        flush=True,
    )
    print(f"[Gen 24 Data] Languages: {langs.most_common(12)}", flush=True)

    leaks = check_zero_leakage(root, out_path)
    assert leaks == 0, f"Leakage audit failed with {leaks} violations!"
    return out_path


# ---------------------------------------------------------------------------
# Phase 2: 4-Way LwF-QAT + Clean->Perturbed Invariance Consistency (`row_kind=2`)
# ---------------------------------------------------------------------------

def _row_kind(ex: TrainExample) -> int:
    return 0 if ex.source == "g24_replay_v15" else 1


def _keep_raw_without_aug(ex: TrainExample) -> bool:
    # Preserve command-prefixed rows, exact structural code/diff rows, and already-constructed Gen 24 rows
    if ex.source != "g24_replay_v15":
        return True
    return ex.text.startswith("$ ") or any(
        tag in ex.category for tag in ("pfx", "bareid", "minjs", "boundary", "g22_h2", "g22_h4", "g23_o1", "g23_o2", "g23_o4")
    )


def train_gen24_invariance(
    root: Path,
    train_file: Path,
    *,
    epochs: int = 2,
    batch_size: int = 16,
    grad_accum: int = 2,
    wd_sp: float = 2.4,
) -> Path:
    v15_ckpt = root / "checkpoints" / "gen_23_v2_t165_single_tier_crf"
    v15_onnx_dir = root / "checkpoints" / "v15_onnx"
    assert (v15_ckpt / "model_state.pt").exists(), f"Missing v15 PyTorch anchor checkpoint: {v15_ckpt}"
    assert (v15_onnx_dir / "model_int8.onnx").exists(), f"Missing v15 INT8 ONNX teacher: {v15_onnx_dir}"

    cfg = LwFQatConfig(
        generation=24,
        model_version="v16_raw",
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        wd_sp=wd_sp,
        lr_encoder=5.0e-6,
        lr_head=2.5e-5,
        lr_crf=1.0e-4,
        tok_kd_weight=2.6,
        rub_kd_weight=3.0,
        char_kd_weight=2.0,
        crf_anchor_weight=1.2,
        invariance_gt_weight=0.80,
        invariance_rub_kd_weight=2.2,
        p_newline=0.20,
        p_symbol_pw=0.05,
        p_punct=0.03,
        p_typo=0.20,
        p_inline_tag=0.22,
        p_wrapper=0.20,
        temp_min=1.55,
        temp_max=1.85,
        val_seed=2026122724,
        epoch_seed_base=2420,
    )
    return train_lwf_qat_generation(
        anchor_ckpt_dir=v15_ckpt,
        teacher_onnx_dir=v15_onnx_dir,
        train_file=train_file,
        out_ckpt_dir=root / "checkpoints" / "gen_24_raw_single_tier_crf",
        out_onnx_dir=root / "checkpoints" / "gen_24_raw_onnx",
        cfg=cfg,
        row_kind_fn=_row_kind,
        keep_raw_fn=_keep_raw_without_aug,
    )


def build_gen24_soups(root: Path, alphas: list[float]) -> None:
    build_same_basin_soups(
        root=root,
        anchor_ckpt_dir=root / "checkpoints" / "gen_23_v2_t165_single_tier_crf",
        cand_ckpt_dir=root / "checkpoints" / "gen_24_raw_single_tier_crf",
        alphas=alphas,
        generation=24,
        prefix="gen_24_soup",
        anchor_label="v15",
        cand_label="gen24_raw",
        temp_min=1.55,
        temp_max=1.85,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gen 24 Surface-Form, Typo & Boundary Invariance Pipeline")
    parser.add_argument("--phase", required=True, choices=["data", "train", "soup", "all"])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--wd-sp", type=float, default=2.4)
    parser.add_argument("--alphas", type=str, default="0.55,0.70,0.85")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    train_file = root / "data" / "gen24_invariance_train.jsonl"

    if args.phase in ("data", "all"):
        build_gen24_corpus(root)
    if args.phase in ("train", "all"):
        train_gen24_invariance(
            root,
            train_file,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            wd_sp=args.wd_sp,
        )
    if args.phase in ("soup", "all"):
        alphas = [float(x.strip()) for x in args.alphas.split(",") if x.strip()]
        build_gen24_soups(root, alphas)


if __name__ == "__main__":
    main()
