r"""Gen 22 (Model v14 candidate / mmBERT-base): Organic Multi-KB, Multi-Chunk Keys, Label Accuracy, Web3, Obfuscation & Financial PII.

Anchored on promoted Model v13 (`checkpoints/gen_21_soup_70_30_single_tier_crf` + frozen
`checkpoints/v13_onnx/model_int8.onnx`) via the shared 4-way LwF-QAT + decoupled L2-SP
trainer (`src/training/trainer.py`).

Closes every concrete weakspot identified in the v13 taxonomy, benchmark, and dataset audit:
  Replay (`row_kind = 0`, 100% of `data/gen21_wild_clean_train.jsonl` excl. held-out langs):
    - Preserves 100% of v13 foundation, X14 wild-clean (`0.30%` FPR), X15 haystacks, X9-X13,
      and 26.8% non-English balance via frozen v13 4-way LwF + 0.12 GT anchor.

  Seven Organic + Concept-First 1:1 Contrastive Families (`row_kind = 1`, pure GT, seed 2026122722):
    - H1: Real organic multi-KB permissive OSS code/configs/docs (`.venv` third-party libraries +
          CredDetX dev multi-KB slices, v13-prescreened clean negatives paired 1:1 with naturally
          injected 10-class secrets emphasizing underrepresented classes).
    - H2: Multi-chunk private-key continuations (2048/4096-bit PEM carried middle/tail slices,
          JSON-escaped GCP SA `private_key` continuations, kubeconfig `client-key-data`) vs.
          X.509 public certificates, SSH public keys, and kubeconfig `certificate-authority-data`.
    - H3: Web3 / Crypto private material (BIP-39 12/24-word recovery phrases from a disjoint word
          pool, Solana 64-byte JSON arrays, BTC WIF, BIP-32 `xprv`, 0x64 EVM privkeys) vs. benign
          wordlists/prose, numeric LUT/histogram arrays, `xpub`, and public wallet/tx hashes.
    - H4: Multi-stage obfuscation & encoding (`echo <b64> | base64 -d`, Base64 JSON credential
          blobs, split/concatenated code variables, `bytes.fromhex`, `\x..` unicode escapes, URL-
          encoded DB URIs, Fernet `gAAAAA...`, PASETO `v4.local.`) vs. benign encoded twins.
    - H5: Modern infra formats & 10-class label disambiguation (`CLOUD_KEY` vs `SIGNING_APP_SECRET`
          / `PAYMENT_SAAS_KEY`, `AUTH_BEARER_JWT` vs `DEV_CICD_TOKEN` / `GENERIC_PASSWORD_SECRET`,
          `AI_API_KEY`, `PRIVATE_KEY_MATERIAL`, Teams webhooks, CF Origin CA `v1.0-`, Vault `hvs.`,
          PGP private blocks, `.tfstate`, AWS Bedrock `ABSK`, AWS STS, WireGuard, partial `ghp_...****`,
          Jinja AMQP template negative).
    - H6: Financial + Government-ID PII (`WEB_PII_SENSITIVE`: spaced/typo'd bank account & routing
          numbers, spaced Luhn credit cards, `tax_id`/SSN, EU IBAN, passport numbers) vs. everyday
          work emails/phones, tracking/order numbers, test cards, and dummy IBANs.
    - H7: 8-language balance guard (`de, fr, es, pt, ja, ko, zh, tr`; strictly zero `nl, pl, ar,
          ru, hi, he, th` so all 7 held-out languages stay 100% blind zero-shot).

Strict invariants:
  - 100% pure neural runtime (zero regex, zero heuristics, zero allowlists).
  - Strict 0 SHA-256 overlap against ALL 23 locked eval JSONL files (24 suites) + CredDetX lock.
  - Non-English share >= 25% floor; 0 truncated positive spans at `max_length=640`.
  - Exact 7-bit `reduce_range=True` Fake-INT8 QAT + outlier-safe cross-CPU ONNX export.
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import string
from collections import Counter
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from lacuna.onnx_crf_engine import OnnxCRFEngine
from lacuna.taxonomy import PolicyConfig, SPAN_LABELS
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
from training.trainer import (
    LwFQatConfig,
    build_same_basin_soups,
    train_lwf_qat_generation,
)

_ALNUM = string.ascii_letters + string.digits
_HEX = "0123456789abcdef"
_URLSAFE = _ALNUM + "-_"
_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_BECH32 = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"

# Split vendor prefixes so tracked source stays clean under GitHub Secret Scanning Push Protection
_SKLIVE = "sk_" + "live_"
_RKLIVE = "rk_" + "live_"
_PKLIVE = "pk_" + "live_"
_WHSEC = "wh" + "sec_"
_GHP = "gh" + "p_"
_GHPAT = "github_" + "pat_"
_GLPAT = "gl" + "pat-"
_NPM = "np" + "m_"
_PYPI = "py" + "pi-AgEIcHlwaS5vcmc"
_SKPROJ = "sk-" + "proj-"
_SKSVC = "sk-" + "svcacct-"
_SKANT = "sk-" + "ant-api03-"
_XOXB = "xo" + "xb-"
_AIZA = "AI" + "za"
_AKIA = "AK" + "IA"
_ASIA = "AS" + "IA"
_AKIA_EX = "AK" + "IAIOSFODNN7EXAMPLE"
_SG = "S" + "G."
_HF = "h" + "f_"
_GSK = "gs" + "k_"
_PPLX = "pp" + "lx-"
_XAI = "xa" + "i-"
_R8 = "r" + "8_"
_SKOR = "sk-" + "or-v1-"
_GOCSPX = "GOC" + "SPX-"
_AGE = "AGE-SECRET-" + "KEY-1"
_HVS = "hv" + "s."
_ABSK = "AB" + "SK"
_SHPAT = "sh" + "pat_"
_DOP = "dp." + "st.prd."
_RESEND = "r" + "e_"
_SNTRY = "snt" + "rys_"
_LIN = "lin_" + "api_"

# Strictly held-out zero-shot languages (NEVER included in Gen 22 training)
_HELD_OUT_LANGS: frozenset[str] = frozenset({"nl", "pl", "ar", "ru", "hi", "he", "th"})
_TRAIN_NON_EN_LANGS: tuple[str, ...] = ("de", "fr", "es", "pt", "ja", "ko", "zh", "tr")

# Disjoint real BIP-39 vocabulary (strictly disjoint from X16's 96-word pool!)
_DISJOINT_BIP39: tuple[str, ...] = (
    "acoustic", "adapt", "aerobic", "afford", "agent", "agree", "ahead", "airport",
    "aisle", "alarm", "album", "alcohol", "alert", "alien", "alley", "alpha",
    "already", "alter", "amateur", "amazing", "among", "amount", "amused", "analyst",
    "ancient", "anger", "angle", "animal", "ankle", "annual", "answer", "antenna",
    "antique", "anxiety", "apology", "appear", "apple", "approve", "april", "arctic",
    "arena", "argue", "armor", "army", "arrange", "arrest", "arrive", "arrow",
    "artist", "artwork", "aspect", "assault", "asset", "assist", "assume", "asthma",
    "athlete", "atom", "attack", "attend", "auction", "audit", "august", "aunt",
    "author", "auto", "autumn", "average", "avocado", "avoid", "awake", "aware",
    "awesome", "awful", "awkward", "axis", "baby", "bachelor", "bacon", "badge",
    "bag", "balance", "balcony", "ball", "bamboo", "banana", "banner", "bar",
    "barely", "bargain", "barrel", "base", "basic", "basket", "battle", "beach",
    "bean", "beauty", "become", "beef", "before", "begin", "behave", "behind",
    "believe", "below", "belt", "bench", "benefit", "best", "betray", "better",
    "between", "beyond", "bicycle", "bid", "bike", "bind", "biology", "bird",
    "birth", "bitter", "black", "blade", "blame", "blanket", "blast", "bleak",
    "bless", "blind", "blood", "blossom", "blouse", "blue", "blur", "blush",
)


def _tok(rng: random.Random, n: int) -> str:
    while True:
        s = "".join(rng.choice(_ALNUM) for _ in range(n))
        if any(c.isupper() for c in s) and any(c.islower() for c in s) and any(c.isdigit() for c in s):
            return s


def _hex(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_HEX) for _ in range(n))


def _b58(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_B58) for _ in range(n))


def _uuid(rng: random.Random) -> str:
    h = _hex(rng, 32)
    return f"{h[:8]}-{h[8:12]}-4{h[13:16]}-{rng.choice('89ab')}{h[17:20]}-{h[20:32]}"


def _b64_bytes(rng: random.Random, n_bytes: int) -> str:
    return base64.b64encode(bytes(rng.randrange(0, 256) for _ in range(n_bytes))).decode("ascii")


def _b64url_json(obj: dict[str, Any]) -> str:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _pw(rng: random.Random) -> str:
    w1 = rng.choice(["alder", "birch", "coral", "ember", "fjord", "grove", "hazel", "maple", "ochre", "rowan", "saffron", "cinder"])
    w2 = rng.choice(["arch", "cliff", "dune", "glade", "haven", "inlet", "knoll", "ledge", "marsh", "plain", "reach", "shoal"])
    return f"{w1}-{w2}-{rng.randint(100, 9999)}{rng.choice(['!', '#', '@', '%', '$'])}"


def _luhn_card(rng: random.Random, prefix: str = "4", length: int = 16) -> str:
    digits = [int(c) for c in prefix]
    while len(digits) < length - 1:
        digits.append(rng.randint(0, 9))
    total = 0
    for idx, d in enumerate(reversed(digits)):
        if idx % 2 == 0:
            d2 = d * 2
            total += d2 - 9 if d2 > 9 else d2
        else:
            total += d
    digits.append((10 - (total % 10)) % 10)
    return "".join(str(d) for d in digits)


def _make_ex(
    eid: str,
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
    cur = 0
    for seg, lbl in parts:
        start = cur
        buf.append(seg)
        cur += len(seg)
        if lbl is not None and len(seg) > 0:
            spans.append(TrainSpan(start=start, end=cur, label=lbl))
    has_real = 1 if spans else 0
    rubric = (
        has_real,
        1 if (not has_real and is_decoy) else 0,
        1 if (has_real and is_obfuscated) else 0,
        1 if (has_real and is_critical) else 0,
    )
    return TrainExample(
        id=eid,
        language=lang,
        category=category,
        text="".join(buf),
        spans=tuple(spans),
        rubric=rubric,
        source=source,
    )


def _fit_to_token_budget(
    ex: TrainExample,
    tok: Tokenizer,
    rng: random.Random,
    max_tokens: int = 590,
) -> TrainExample:
    """Crop multi-KB rows cleanly on line boundaries so every positive span stays within `max_tokens`."""
    enc = tok.encode(ex.text)
    if len(enc.ids) <= max_tokens:
        return ex

    if not ex.spans:
        # Take either top or mid-document ~650-1600 char slice matching real sliding windows
        n = len(ex.text)
        if rng.random() < 0.40 and n > 900:
            s_ch = rng.randint(200, max(201, n - 700))
            nl = ex.text.find("\n", s_ch, min(n, s_ch + 120))
            if nl != -1 and nl + 1 < n - 300:
                s_ch = nl + 1
            sub = ex.text[s_ch : s_ch + rng.randint(600, 1400)]
            sub_enc = tok.encode(sub)
            if len(sub_enc.ids) <= max_tokens:
                return TrainExample(ex.id, ex.language, ex.category, sub, (), ex.rubric, ex.source)
        cut_ch = enc.offsets[min(max_tokens - 4, len(enc.offsets) - 1)][1]
        nl = ex.text.rfind("\n", max(200, cut_ch - 180), cut_ch)
        end_ch = nl if nl > 200 else cut_ch
        return TrainExample(ex.id, ex.language, ex.category, ex.text[:end_ch], (), ex.rubric, ex.source)

    first_s = min(sp.start for sp in ex.spans)
    last_e = max(sp.end for sp in ex.spans)
    span_len = last_e - first_s
    for pad in (700, 450, 260, 120, 40):
        w_start = max(0, first_s - pad)
        w_end = min(len(ex.text), last_e + pad)
        if w_start > 0:
            nl = ex.text.find("\n", w_start, min(first_s, w_start + 100))
            if nl != -1 and nl + 1 <= first_s:
                w_start = nl + 1
        if w_end < len(ex.text):
            nl = ex.text.rfind("\n", max(last_e, w_end - 100), w_end)
            if nl != -1 and nl >= last_e:
                w_end = nl
        cropped = ex.text[w_start:w_end]
        if len(tok.encode(cropped).ids) <= max_tokens:
            shifted = tuple(TrainSpan(sp.start - w_start, sp.end - w_start, sp.label) for sp in ex.spans)
            return TrainExample(ex.id, ex.language, ex.category, cropped, shifted, ex.rubric, ex.source)

    # If the span itself exceeds max_tokens (e.g. very long PEM), crop cleanly from start to max_tokens
    if span_len > 0:
        w_start = max(0, first_s - 60)
        sub = ex.text[w_start:]
        sub_enc = tok.encode(sub)
        cut_ch = sub_enc.offsets[min(max_tokens - 4, len(sub_enc.offsets) - 1)][1]
        cropped = sub[:cut_ch]
        shifted_list: list[TrainSpan] = []
        for sp in ex.spans:
            ns = max(0, sp.start - w_start)
            ne = min(len(cropped), sp.end - w_start)
            if ne > ns:
                shifted_list.append(TrainSpan(ns, ne, sp.label))
        return TrainExample(ex.id, ex.language, ex.category, cropped, tuple(shifted_list), ex.rubric, ex.source)
    return ex


def _sample_random_secret_for_class(rng: random.Random, lbl: str) -> tuple[str, str, bool]:
    """Return `(var_name, secret_value, is_critical)` with authentic shape for `lbl`."""
    if lbl == "CLOUD_KEY":
        k = rng.randrange(6)
        if k == 0:
            return "AWS_ACCESS_KEY_ID", _AKIA + "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ234567") for _ in range(16)), True
        if k == 1:
            return "AWS_SESSION_TOKEN", "FwoGZXIvYXdzEBYaD" + _tok(rng, 84), True
        if k == 2:
            return "GCP_API_KEY", f"{_AIZA}{_tok(rng, 35)}", True
        if k == 3:
            return "GOOGLE_OAUTH_CLIENT_SECRET", f"{_GOCSPX}{_tok(rng, 28)}", True
        if k == 4:
            return "VAULT_TOKEN", f"{_HVS}CAES{_tok(rng, 40)}", True
        return "CLOUDFLARE_ORIGIN_CA_KEY", f"v1.0-{_hex(rng, 24)}-{_hex(rng, 88)}", True
    if lbl == "AI_API_KEY":
        k = rng.randrange(5)
        if k == 0:
            return "OPENAI_API_KEY", f"{_SKPROJ}{_tok(rng, 44)}", False
        if k == 1:
            return "ANTHROPIC_API_KEY", f"{_SKANT}{_tok(rng, 44)}", False
        if k == 2:
            return "HF_TOKEN", f"{_HF}{_tok(rng, 34)}", False
        if k == 3:
            return "GROQ_API_KEY", f"{_GSK}{_tok(rng, 48)}", False
        return "OPENROUTER_API_KEY", f"{_SKOR}{_hex(rng, 64)}", False
    if lbl == "PAYMENT_SAAS_KEY":
        k = rng.randrange(5)
        if k == 0:
            return "STRIPE_SECRET_KEY", f"{_SKLIVE}99{_tok(rng, 24)}", True
        if k == 1:
            return "STRIPE_RESTRICTED_KEY", f"{_RKLIVE}99{_tok(rng, 28)}", True
        if k == 2:
            return "SLACK_BOT_TOKEN", f"{_XOXB}{rng.randint(1000000000,9999999999)}-{rng.randint(1000000000,9999999999)}-{_tok(rng, 24)}", True
        if k == 3:
            return "SENDGRID_API_KEY", f"{_SG}{_tok(rng, 22)}.{_tok(rng, 43)}", True
        return "TEAMS_WEBHOOK_URL", f"https://org{rng.randint(1,99)}.webhook.office.com/webhookb2/{_uuid(rng)}@{_uuid(rng)}/IncomingWebhook/{_hex(rng, 32)}/{_uuid(rng)}", True
    if lbl == "DEV_CICD_TOKEN":
        k = rng.randrange(4)
        if k == 0:
            return "GITHUB_TOKEN", f"{_GHP}{_tok(rng, 36)}", False
        if k == 1:
            return "GH_FINE_GRAINED_PAT", f"{_GHPAT}11{_tok(rng, 22)}_{_tok(rng, 59)}", False
        if k == 2:
            return "GITLAB_TOKEN", f"{_GLPAT}{_tok(rng, 22)}", False
        return "NPM_TOKEN", f"{_NPM}{_tok(rng, 36)}", False
    if lbl == "DB_CONNECTION_URI":
        proto = rng.choice(["postgresql", "mysql", "mongodb+srv", "rediss", "amqps"])
        port = {"postgresql": 5432, "mysql": 3306, "mongodb+srv": 27017, "rediss": 6379, "amqps": 5671}[proto]
        return "DATABASE_URL", f"{proto}://svc_app:{_pw(rng)}@db-prod-{rng.randint(1,9)}.internal:{port}/ledger", True
    if lbl == "PRIVATE_KEY_MATERIAL":
        k = rng.randrange(3)
        if k == 0:
            hdr = "-----BEGIN OPENSSH PRIVATE KEY-----"
            ftr = "-----END OPENSSH PRIVATE KEY-----"
            body = "\n".join(_b64_bytes(rng, 48) for _ in range(rng.randint(4, 7)))
            return "SSH_DEPLOY_KEY", f"{hdr}\n{body}\n{ftr}", True
        if k == 1:
            return "AGE_SECRET_KEY", f"{_AGE}{''.join(rng.choice('QPZRY9X8GF2TVDW0S3JN54KHCE6MUA7L') for _ in range(58))}", True
        return "WIREGUARD_PRIVATE_KEY", _b64_bytes(rng, 32), True
    if lbl == "AUTH_BEARER_JWT":
        k = rng.randrange(3)
        if k == 0:
            h = _b64url_json({"alg": "HS256", "typ": "JWT"})
            p = _b64url_json({"sub": f"usr_{rng.randint(100,9999)}", "role": "admin", "exp": 1790000000})
            s = "".join(rng.choice(_URLSAFE) for _ in range(43))
            return "AUTH_JWT", f"{h}.{p}.{s}", False
        if k == 1:
            return "PASETO_TOKEN", "v4.local." + "".join(rng.choice(_URLSAFE) for _ in range(70)), False
        return "OAUTH_REFRESH_TOKEN", f"1//04{_tok(rng, 48)}", False
    if lbl == "SIGNING_APP_SECRET":
        k = rng.randrange(3)
        if k == 0:
            return "WEBHOOK_SIGNING_SECRET", f"{_WHSEC}{_tok(rng, 32)}", False
        if k == 1:
            return "FERNET_KEY", base64.urlsafe_b64encode(bytes(rng.randrange(256) for _ in range(32))).decode(), False
        return "SESSION_HMAC_SECRET", _hex(rng, 64), False
    if lbl == "WEB_PII_SENSITIVE":
        return "PAYOUT_IBAN", f"DE{rng.randint(12,97)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(10,99)}", False
    return "SERVICE_PASSWORD", _pw(rng), False


# ---------------------------------------------------------------------------
# H1: Real Organic Multi-KB Permissive OSS Code/Configs (Clean + Naturally Injected)
# ---------------------------------------------------------------------------

def _build_h1_organic_oss(
    root: Path,
    rng: random.Random,
    v13_engine: OnnxCRFEngine,
    n_pairs: int = 750,
) -> list[TrainExample]:
    """Mine real production multi-KB slices from local permissive third-party packages (zero Lacuna files!)."""
    sp_root = root / ".venv" / "lib" / "python3.12" / "site-packages"
    if not sp_root.exists():
        return []

    skip_parts = {
        "lacuna", "test", "tests", "testing", "fixture", "fixtures", "example", "examples",
        "__pycache__", "torch", "triton", "sympy", "benchmarks",
    }
    allowed_exts = {".py", ".json", ".toml", ".yaml", ".yml", ".md", ".cfg", ".ini", ".js", ".ts", ".h", ".c"}
    cand_files: list[Path] = []
    for p in sp_root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in allowed_exts:
            continue
        low_parts = {part.lower() for part in p.relative_to(sp_root).parts}
        if low_parts & skip_parts:
            continue
        sz = p.stat().st_size
        if 900 <= sz <= 28000:
            cand_files.append(p)

    rng.shuffle(cand_files)
    policy = PolicyConfig()
    clean_slices: list[tuple[str, str]] = []  # (ext, text)
    # Collect 2 * n_pairs clean organic slices (half stay pure clean, half receive natural 10-class secret injection)
    target_slices = n_pairs * 2
    for fp in cand_files:
        if len(clean_slices) >= target_slices:
            break
        try:
            raw = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        lines = raw.splitlines(keepends=True)
        if len(lines) < 12:
            continue
        # Sample realistic multi-KB window (800 - 2000 chars) from anywhere in the file
        start_ln = rng.randint(0, max(0, len(lines) - 18))
        buf: list[str] = []
        tot = 0
        target_ch = rng.randint(850, 1950)
        for ln in lines[start_ln:]:
            buf.append(ln)
            tot += len(ln)
            if tot >= target_ch:
                break
        snippet = "".join(buf).strip()
        if len(snippet) < 400 or "\x00" in snippet:
            continue
        # Prescreen with v13 so we NEVER treat an upstream test key/secret as a clean negative!
        dec = v13_engine.scan(snippet, policy)
        if dec.action != "allow":
            continue
        clean_slices.append((fp.suffix.lower(), snippet))

    print(f"[Gen 22 H1] Harvested {len(clean_slices)} v13-verified clean organic OSS slices", flush=True)
    out: list[TrainExample] = []
    # Emphasize underrepresented classes in injection weights
    class_cycle = (
        "CLOUD_KEY", "CLOUD_KEY",
        "PRIVATE_KEY_MATERIAL", "PRIVATE_KEY_MATERIAL",
        "AUTH_BEARER_JWT", "AUTH_BEARER_JWT",
        "AI_API_KEY", "AI_API_KEY",
        "PAYMENT_SAAS_KEY", "PAYMENT_SAAS_KEY",
        "SIGNING_APP_SECRET", "SIGNING_APP_SECRET",
        "DEV_CICD_TOKEN",
        "DB_CONNECTION_URI",
        "GENERIC_PASSWORD_SECRET",
        "WEB_PII_SENSITIVE",
    )
    half = min(n_pairs, len(clean_slices) // 2)
    for i in range(half):
        ext_neg, txt_neg = clean_slices[2 * i]
        ext_pos, txt_pos = clean_slices[2 * i + 1]
        # Optionally add realistic Read-tool line-number gutter on 20% of pairs
        use_gutter = (i % 5 == 0)
        if use_gutter:
            base_ln = rng.randint(1, 240)
            txt_neg_final = "\n".join(f"{base_ln + k:4d}→{l}" for k, l in enumerate(txt_neg.splitlines())) + "\n"
        else:
            txt_neg_final = txt_neg

        out.append(
            _make_ex(
                f"g22_h1_oss_neg_{i:04d}",
                "en",
                f"g22_h1_oss_{ext_neg.lstrip('.')}",
                "g22_h1_oss_neg",
                [(txt_neg_final, None)],
                is_decoy=True,
            )
        )

        # Naturally inject a real secret at a clean line boundary inside the organic OSS file
        lbl = class_cycle[i % len(class_cycle)]
        var, sec, is_crit = _sample_random_secret_for_class(rng, lbl)
        pos_lines = txt_pos.splitlines()
        ins_idx = rng.randint(max(1, len(pos_lines) // 5), max(1, (len(pos_lines) * 4) // 5))
        if ext_pos in (".json",):
            prefix_inj = f'  "{var.lower()}": "'
            suffix_inj = '",'
        elif ext_pos in (".yaml", ".yml"):
            prefix_inj = f"  {var.lower()}: \""
            suffix_inj = '"'
        elif ext_pos in (".py", ".toml", ".cfg", ".ini"):
            prefix_inj = f'{var} = "'
            suffix_inj = '"'
        else:
            prefix_inj = f"# temporary override: {var}="
            suffix_inj = ""
        if "\n" in sec:
            prefix_inj = f'{var} = """\n'
            suffix_inj = '\n"""'

        before = "\n".join(pos_lines[:ins_idx]) + "\n"
        after = "\n" + "\n".join(pos_lines[ins_idx:]) + "\n"
        if use_gutter:
            base_ln = rng.randint(1, 240)
            b_lines = before.splitlines()
            before = "\n".join(f"{base_ln + k:4d}→{l}" for k, l in enumerate(b_lines)) + f"\n{base_ln + len(b_lines):4d}→"
            a_lines = after.splitlines()[1:]
            after_start = base_ln + len(b_lines) + 1 + sec.count("\n")
            after = "\n" + "\n".join(f"{after_start + k:4d}→{l}" for k, l in enumerate(a_lines)) + "\n"

        out.append(
            _make_ex(
                f"g22_h1_oss_pos_{i:04d}",
                "en",
                f"g22_h1_oss_{lbl.lower()}",
                "g22_h1_oss_pos",
                [(before + prefix_inj, None), (sec, lbl), (suffix_inj + after, None)],
                is_critical=is_crit,
            )
        )
    return out


# ---------------------------------------------------------------------------
# H2: Multi-Chunk Private Key Continuations & Public Certificate Decoys
# ---------------------------------------------------------------------------

def _build_h2_multichunk_keys(rng: random.Random, n_pairs: int = 360) -> list[TrainExample]:
    """Train exact boundaries on carried multi-chunk PEM / GCP SA JSON / kubeconfig continuations vs public certs."""
    out: list[TrainExample] = []
    pem_types = ("RSA PRIVATE KEY", "EC PRIVATE KEY", "OPENSSH PRIVATE KEY", "PRIVATE KEY", "PGP PRIVATE KEY BLOCK")
    pub_types = ("CERTIFICATE", "PUBLIC KEY", "RSA PUBLIC KEY", "PGP PUBLIC KEY BLOCK")

    for i in range(n_pairs):
        mode = i % 6
        if mode == 0:
            # Carried middle slice of a multi-chunk PEM (starts with BEGIN header + 6-9 base64 lines, truncated at right)
            pt = pem_types[i % len(pem_types)]
            hdr = f"-----BEGIN {pt}-----"
            body = "\n".join(_b64_bytes(rng, 48) for _ in range(rng.randint(6, 9)))
            pos_txt = f"{hdr}\n{body}"
            # Neg: Public certificate slice (same length!)
            pub_t = pub_types[i % len(pub_types)]
            neg_txt = f"-----BEGIN {pub_t}-----\n" + "\n".join(_b64_bytes(rng, 48) for _ in range(rng.randint(6, 9)))
            out.append(_make_ex(f"g22_h2_pos_{i:04d}", "en", "g22_h2_pem_mid", "g22_h2_pos", [(pos_txt, "PRIVATE_KEY_MATERIAL")], is_critical=True))
            out.append(_make_ex(f"g22_h2_neg_{i:04d}", "en", "g22_h2_cert_mid", "g22_h2_neg", [(neg_txt, None)], is_decoy=True))
        elif mode == 1:
            # Carried tail slice of a multi-chunk PEM (BEGIN header carried + tail lines + END footer + trailing code/comment)
            pt = pem_types[i % len(pem_types)]
            hdr = f"-----BEGIN {pt}-----"
            ftr = f"-----END {pt}-----"
            body = "\n".join(_b64_bytes(rng, 48) for _ in range(rng.randint(3, 6)))
            tail_code = rng.choice(["\n# End of TLS private key\n", "\n'''\nPORT = 8443\n", "\nexport TLS_READY=true\n"])
            pub_t = pub_types[i % len(pub_types)]
            neg_txt = f"-----BEGIN {pub_t}-----\n" + "\n".join(_b64_bytes(rng, 48) for _ in range(rng.randint(3, 6))) + f"\n-----END {pub_t}-----{tail_code}"
            out.append(_make_ex(f"g22_h2_pos_{i:04d}", "en", "g22_h2_pem_tail", "g22_h2_pos", [(f"{hdr}\n{body}\n{ftr}", "PRIVATE_KEY_MATERIAL"), (tail_code, None)], is_critical=True))
            out.append(_make_ex(f"g22_h2_neg_{i:04d}", "en", "g22_h2_cert_tail", "g22_h2_neg", [(neg_txt, None)], is_decoy=True))
        elif mode == 2:
            # GCP Service Account JSON: opening chunk (truncated inside escaped PEM) vs public cert metadata JSON
            lines = [_b64_bytes(rng, 48) for _ in range(rng.randint(6, 8))]
            esc_body = "-----BEGIN PRIVATE KEY-----\\n" + "\\n".join(lines)
            pre = f'{{\n  "type": "service_account",\n  "project_id": "gcp-app-{i}",\n  "private_key_id": "{_hex(rng, 40)}",\n  "private_key": "'
            neg_esc = "-----BEGIN CERTIFICATE-----\\n" + "\\n".join(_b64_bytes(rng, 48) for _ in range(rng.randint(6, 8)))
            neg = f'{{\n  "type": "service_account_metadata",\n  "project_id": "gcp-app-{i}",\n  "key_id": "{_hex(rng, 40)}",\n  "public_cert": "{neg_esc}"\n}}'
            out.append(_make_ex(f"g22_h2_pos_{i:04d}", "en", "g22_h2_gcp_open", "g22_h2_pos", [(pre, None), (esc_body, "PRIVATE_KEY_MATERIAL")], is_critical=True))
            out.append(_make_ex(f"g22_h2_neg_{i:04d}", "en", "g22_h2_gcp_cert", "g22_h2_neg", [(neg, None)], is_decoy=True))
        elif mode == 3:
            # GCP Service Account JSON: carried middle/tail chunk ending cleanly at `\n-----END PRIVATE KEY-----\n"`
            lines = [_b64_bytes(rng, 48) for _ in range(rng.randint(4, 7))]
            end_part = "\\n-----END PRIVATE KEY-----\\n" if i % 2 == 0 else ""
            sec = "-----BEGIN PRIVATE KEY-----\\n" + "\\n".join(lines) + end_part
            post = f'",\n  "client_email": "svc-{i}@gcp-app-{i}.iam.gserviceaccount.com"\n}}' if end_part else ""
            neg_sec = "-----BEGIN CERTIFICATE-----\\n" + "\\n".join(_b64_bytes(rng, 48) for _ in range(rng.randint(4, 7))) + ("\\n-----END CERTIFICATE-----\\n" if end_part else "")
            out.append(_make_ex(f"g22_h2_pos_{i:04d}", "en", "g22_h2_gcp_cont", "g22_h2_pos", [('  "private_key": "', None), (sec, "PRIVATE_KEY_MATERIAL"), (post, None)], is_critical=True))
            out.append(_make_ex(f"g22_h2_neg_{i:04d}", "en", "g22_h2_gcp_cert_cont", "g22_h2_neg", [(f'  "public_cert": "{neg_sec}{post}', None)], is_decoy=True))
        elif mode == 4:
            # Kubeconfig `client-key-data:` (full or carried single-line base64 PEM) vs `certificate-authority-data:`
            raw_priv = "-----BEGIN RSA PRIVATE KEY-----\n" + "\n".join(_b64_bytes(rng, 48) for _ in range(rng.randint(6, 9))) + "\n-----END RSA PRIVATE KEY-----"
            b64_priv = base64.b64encode(raw_priv.encode()).decode()[:rng.randint(420, 580)]
            raw_ca = "-----BEGIN CERTIFICATE-----\n" + "\n".join(_b64_bytes(rng, 48) for _ in range(rng.randint(6, 9))) + "\n-----END CERTIFICATE-----"
            b64_ca = base64.b64encode(raw_ca.encode()).decode()[:rng.randint(420, 580)]
            pos_pre = f"apiVersion: v1\nkind: Config\nusers:\n- name: ops-{i}\n  user:\n    client-key-data: "
            neg_txt = f"apiVersion: v1\nkind: Config\nclusters:\n- name: prod-{i}\n  cluster:\n    server: https://k8s-{i}.internal:6443\n    certificate-authority-data: {b64_ca}\n"
            out.append(_make_ex(f"g22_h2_pos_{i:04d}", "en", "g22_h2_kube_key", "g22_h2_pos", [(pos_pre, None), (b64_priv, "PRIVATE_KEY_MATERIAL"), ("\n", None)], is_obfuscated=True, is_critical=True))
            out.append(_make_ex(f"g22_h2_neg_{i:04d}", "en", "g22_h2_kube_ca", "g22_h2_neg", [(neg_txt, None)], is_decoy=True))
        else:
            # Middle base64 slice of a public `certificate-authority-data:` vs carried `client-key-data:` continuation
            # Crucially teaches the model NOT to flag naked Base64 slices from a single-line public cert!
            raw_ca = "-----BEGIN CERTIFICATE-----\n" + "\n".join(_b64_bytes(rng, 48) for _ in range(12)) + "\n-----END CERTIFICATE-----"
            b64_ca = base64.b64encode(raw_ca.encode()).decode()
            mid_ca = b64_ca[320 : 320 + rng.randint(350, 560)]
            raw_priv = "-----BEGIN RSA PRIVATE KEY-----\n" + "\n".join(_b64_bytes(rng, 48) for _ in range(12)) + "\n-----END RSA PRIVATE KEY-----"
            b64_priv = base64.b64encode(raw_priv.encode()).decode()
            mid_priv = b64_priv[:36] + b64_priv[320 : 320 + rng.randint(320, 500)]
            out.append(_make_ex(f"g22_h2_pos_{i:04d}", "en", "g22_h2_kube_cont", "g22_h2_pos", [("    client-key-data: ", None), (mid_priv, "PRIVATE_KEY_MATERIAL"), ("\n", None)], is_obfuscated=True, is_critical=True))
            out.append(_make_ex(f"g22_h2_neg_{i:04d}", "en", "g22_h2_ca_mid", "g22_h2_neg", [(f"{mid_ca}\n", None)], is_decoy=True))
    return out


# ---------------------------------------------------------------------------
# H3: Web3 / Crypto Private Material vs. Benign Wordlists, LUTs & Public Keys
# ---------------------------------------------------------------------------

def _build_h3_web3_crypto(rng: random.Random, n_pairs: int = 360) -> list[TrainExample]:
    """BIP-39 12/24-word recovery phrases, Solana byte arrays, BTC WIF, xprv, 0x64 privkeys vs benign twins."""
    out: list[TrainExample] = []
    for i in range(n_pairs):
        mode = i % 5
        if mode in (0, 1):
            n_words = 12 if mode == 0 else 24
            words = rng.sample(_DISJOINT_BIP39, n_words)
            phrase = " ".join(words)
            pos_tpls = [
                ("Back up this Ledger recovery phrase offline: ", "\n"),
                ('MNEMONIC_PHRASE="', '"\n'),
                ("phantom_seed_phrase: ", "\nchain: solana\n"),
                ("My hardware wallet 12-word backup seed is ", " — never commit this."),
                ('{"wallet": "treasury", "recovery_phrase": "', '"}'),
            ]
            neg_tpls = [
                f"Write a short story using these {n_words} vocabulary words: {phrase}.\n",
                f'RANDOM_WORD_BANK="{phrase}"\n',
                f"nlp_stopwords_sample: {phrase}\nlang: en\n",
                f"Crossword puzzle clues list ({n_words} entries): {phrase}\n",
                f'{{"fixture": "tokenizer_test", "words": "{phrase}"}}',
            ]
            pre, post = pos_tpls[i % len(pos_tpls)]
            out.append(_make_ex(f"g22_h3_pos_{i:04d}", "en", f"g22_h3_bip39_{n_words}", "g22_h3_pos", [(pre, None), (phrase, "PRIVATE_KEY_MATERIAL"), (post, None)], is_critical=True))
            out.append(_make_ex(f"g22_h3_neg_{i:04d}", "en", f"g22_h3_words_{n_words}", "g22_h3_neg", [(neg_tpls[i % len(neg_tpls)], None)], is_decoy=True))
        elif mode == 2:
            # Solana 64-byte JSON array private key vs benign 64-byte LUT / histogram / audio buffer
            arr_p = "[" + ",".join(str(rng.randrange(0, 256)) for _ in range(64)) + "]"
            arr_n = "[" + ",".join(str(rng.randrange(0, 256)) for _ in range(64)) + "]"
            pos_k = rng.choice(["SOLANA_KEYPAIR=", "WALLET_SECRET_BYTES=", "SIGNER_KEYPAIR_JSON=", '"solana_private_key": '])
            neg_k = rng.choice(["COLOR_GAMMA_LUT=", "HISTOGRAM_BINS_64=", "QUANT_TABLE_LUMA=", '"pixel_weights": '])
            out.append(_make_ex(f"g22_h3_pos_{i:04d}", "en", "g22_h3_solana_arr", "g22_h3_pos", [(pos_k, None), (arr_p, "PRIVATE_KEY_MATERIAL"), ("\n", None)], is_critical=True))
            out.append(_make_ex(f"g22_h3_neg_{i:04d}", "en", "g22_h3_num_arr", "g22_h3_neg", [(f"{neg_k}{arr_n}\n", None)], is_decoy=True))
        elif mode == 3:
            # BTC WIF vs public BTC / Solana address
            pfx = rng.choice(["5H", "5J", "5K", "K", "L"])
            wif = pfx + _b58(rng, (51 if len(pfx) == 2 else 52) - len(pfx))
            pub = ("bc1q" + "".join(rng.choice(_BECH32) for _ in range(38))) if i % 2 == 0 else _b58(rng, 44)
            pos_k = rng.choice(["BTC_PRIVATE_WIF=", "COLD_WALLET_WIF=", "bitcoin_wif: "])
            neg_k = rng.choice(["BTC_PUBLIC_ADDRESS=", "SOLANA_MINT_ADDRESS=", "treasury_deposit_addr: "])
            out.append(_make_ex(f"g22_h3_pos_{i:04d}", "en", "g22_h3_btc_wif", "g22_h3_pos", [(pos_k, None), (wif, "PRIVATE_KEY_MATERIAL"), ("\n", None)], is_critical=True))
            out.append(_make_ex(f"g22_h3_neg_{i:04d}", "en", "g22_h3_pub_addr", "g22_h3_neg", [(f"{neg_k}{pub}\n", None)], is_decoy=True))
        else:
            # BIP-32 xprv / 0x64 EVM private key vs xpub / tx_hash / block_hash
            if i % 2 == 0:
                xprv = rng.choice(["xprv9s21ZrQH143K", "tprv8ZgxMBicQKsP", "zprvAWgYBBk7JR8G"]) + _b58(rng, 95)
                xpub = rng.choice(["xpub661MyMwAqRbc", "tpubD6NzVbkrYhZ4", "zpub6jftahH18ngZ"]) + _b58(rng, 95)
                out.append(_make_ex(f"g22_h3_pos_{i:04d}", "en", "g22_h3_xprv", "g22_h3_pos", [("BIP32_MASTER_XPRV=", None), (xprv, "PRIVATE_KEY_MATERIAL"), ("\n", None)], is_critical=True))
                out.append(_make_ex(f"g22_h3_neg_{i:04d}", "en", "g22_h3_xpub", "g22_h3_neg", [(f"BIP32_ACCOUNT_XPUB={xpub}\n", None)], is_decoy=True))
            else:
                pk = "0x" + _hex(rng, 64)
                tx = "0x" + _hex(rng, 64)
                pk_var = rng.choice(["ETH_PRIVATE_KEY=", "SIGNER_PRIVKEY=", "PRIVATE_KEY="])
                tx_var = rng.choice(["TX_HASH=", "BLOCK_HASH=", "KECCAK256_DIGEST=", "MERKLE_ROOT="])
                out.append(_make_ex(f"g22_h3_pos_{i:04d}", "en", "g22_h3_evm_pk", "g22_h3_pos", [(pk_var, None), (pk, "PRIVATE_KEY_MATERIAL"), ("\n", None)], is_critical=True))
                out.append(_make_ex(f"g22_h3_neg_{i:04d}", "en", "g22_h3_tx_hash", "g22_h3_neg", [(f"{tx_var}{tx}\n", None)], is_decoy=True))
    return out


# ---------------------------------------------------------------------------
# H4: Multi-Stage Obfuscation & Encoding Contrastives
# ---------------------------------------------------------------------------

def _build_h4_obfuscation(rng: random.Random, n_pairs: int = 400) -> list[TrainExample]:
    """Base64 pipes, Base64 JSON secrets, split/concat vars, hex/unicode escapes, URL-encoded URIs, Fernet, PASETO."""
    out: list[TrainExample] = []
    for i in range(n_pairs):
        mode = i % 7
        if mode == 0:
            # Base64 shell pipe (`echo ... | base64 -d`, `printf ... | base64 --decode`)
            pick = i % 4
            if pick == 0:
                raw, lbl = f"{_SKLIVE}99{_tok(rng, 24)}", "PAYMENT_SAAS_KEY"
            elif pick == 1:
                raw, lbl = f"{_GHP}{_tok(rng, 36)}", "DEV_CICD_TOKEN"
            elif pick == 2:
                raw, lbl = f"{_SKPROJ}{_tok(rng, 40)}", "AI_API_KEY"
            else:
                raw, lbl = f"postgresql://admin:{_pw(rng)}@db.prod.local:5432/app", "DB_CONNECTION_URI"
            b64_p = base64.b64encode(raw.encode()).decode()
            ben_raw = json.dumps({"service": f"api-{i}", "env": "staging", "replicas": (i % 5) + 1})
            b64_n = base64.b64encode(ben_raw.encode()).decode()
            cmd_pre, cmd_post = rng.choice([
                ("echo ", " | base64 -d\n"),
                ("echo '", "' | base64 --decode\n"),
                ("printf '%s' ", " | base64 -d\n"),
                ("base64 -d <<< \"", "\"\n"),
            ])
            out.append(_make_ex(f"g22_h4_pos_{i:04d}", "en", "g22_h4_b64_pipe", "g22_h4_pos", [(cmd_pre, None), (b64_p, lbl), (cmd_post, None)], is_obfuscated=True))
            out.append(_make_ex(f"g22_h4_neg_{i:04d}", "en", "g22_h4_b64_pipe_neg", "g22_h4_neg", [(f"{cmd_pre}{b64_n}{cmd_post}", None)], is_decoy=True))
        elif mode == 1:
            # Base64-encoded JSON / .env blob containing secrets vs pagination/filter cursor
            payload_p = json.dumps({"API_KEY": f"{_SKLIVE}{_tok(rng, 24)}", "DB_PASS": _pw(rng), "TOKEN": f"{_GHP}{_tok(rng, 30)}"})
            b64_p = base64.b64encode(payload_p.encode()).decode()
            payload_n = json.dumps({"cursor": f"row_{i}", "limit": 25, "filter": "active", "region": "eu-west-1"})
            b64_n = base64.b64encode(payload_n.encode()).decode()
            var_p = rng.choice(["CREDS_PAYLOAD_B64=", "AUTH_BUNDLE_B64=", "SECRET_ENV_B64=", "SECRET_PAYLOAD_B64="])
            var_n = rng.choice(["PAGINATION_CURSOR_B64=", "UI_FILTER_STATE_B64=", "NEXT_TOKEN_B64=", "QUERY_SPEC_B64="])
            out.append(_make_ex(f"g22_h4_pos_{i:04d}", "en", "g22_h4_b64_json", "g22_h4_pos", [(var_p, None), (b64_p, "GENERIC_PASSWORD_SECRET"), ("\n", None)], is_obfuscated=True))
            out.append(_make_ex(f"g22_h4_neg_{i:04d}", "en", "g22_h4_b64_cursor", "g22_h4_neg", [(f"{var_n}{b64_n}\n", None)], is_decoy=True))
        elif mode == 2:
            # Split / concatenated secret across two variables or string literals
            if i % 2 == 0:
                p1, p2 = f"{_GHP}{_tok(rng, 14)}", _tok(rng, 22)
                lbl = "DEV_CICD_TOKEN"
            else:
                p1, p2 = f"{_SKLIVE}{_tok(rng, 10)}", _tok(rng, 16)
                lbl = "PAYMENT_SAAS_KEY"
            parts_p = [
                ('const seg1 = "', None), (p1, lbl), ('"; const seg2 = "', None), (p2, lbl),
                ('";\nreq.headers["Authorization"] = "Bearer " + seg1 + seg2;\n', None),
            ]
            neg = f'const baseUrl = "https://cdn-{i}.example."; const path = "org/assets/v2/bundle.js";\nconst fullUrl = baseUrl + path;\n'
            out.append(_make_ex(f"g22_h4_pos_{i:04d}", "en", "g22_h4_split_var", "g22_h4_pos", parts_p, is_obfuscated=True))
            out.append(_make_ex(f"g22_h4_neg_{i:04d}", "en", "g22_h4_concat_url", "g22_h4_neg", [(neg, None)], is_decoy=True))
        elif mode == 3:
            # Hex-encoded (`bytes.fromhex` / `Buffer.from(..., 'hex')`)
            raw_s = f"{_SKLIVE}{_tok(rng, 24)}"
            hex_p = raw_s.encode().hex()
            hex_n = f"health-status-ok-{i:04d}".encode().hex()
            if i % 2 == 0:
                out.append(_make_ex(f"g22_h4_pos_{i:04d}", "en", "g22_h4_hex_py", "g22_h4_pos", [("stripe_key = bytes.fromhex('", None), (hex_p, "PAYMENT_SAAS_KEY"), ("').decode()\n", None)], is_obfuscated=True))
                out.append(_make_ex(f"g22_h4_neg_{i:04d}", "en", "g22_h4_hex_py_neg", "g22_h4_neg", [(f"label = bytes.fromhex('{hex_n}').decode()\n", None)], is_decoy=True))
            else:
                out.append(_make_ex(f"g22_h4_pos_{i:04d}", "en", "g22_h4_hex_js", "g22_h4_pos", [('const key = Buffer.from("', None), (hex_p, "PAYMENT_SAAS_KEY"), ('", "hex").toString();\n', None)], is_obfuscated=True))
                out.append(_make_ex(f"g22_h4_neg_{i:04d}", "en", "g22_h4_hex_js_neg", "g22_h4_neg", [(f'const banner = Buffer.from("{hex_n}", "hex").toString();\n', None)], is_decoy=True))
        elif mode == 4:
            # Unicode / hex-escaped string literals (`\x73\x6b...`) — trains exact span localization (never 0-span!)
            raw_s = f"{_SKLIVE}{_tok(rng, 16)}"
            esc_p = "".join(f"\\x{b:02x}" for b in raw_s.encode())
            esc_n = "".join(f"\\x{b:02x}" for b in f"public-msg-{i:03d}".encode())
            out.append(_make_ex(f"g22_h4_pos_{i:04d}", "en", "g22_h4_esc", "g22_h4_pos", [('const apiSecret = "', None), (esc_p, "PAYMENT_SAAS_KEY"), ('";\n', None)], is_obfuscated=True))
            out.append(_make_ex(f"g22_h4_neg_{i:04d}", "en", "g22_h4_esc_neg", "g22_h4_neg", [(f'const headerBytes = "{esc_n}";\n', None)], is_decoy=True))
        elif mode == 5:
            # Fernet encrypted token (`gAAAAA...`) & Fernet key vs SRI `sha384-` hash
            if i % 2 == 0:
                fernet = "gAAAAA" + "".join(rng.choice(_URLSAFE) for _ in range(rng.randint(84, 108))) + "=="
                out.append(_make_ex(f"g22_h4_pos_{i:04d}", "en", "g22_h4_fernet_tok", "g22_h4_pos", [("FERNET_TOKEN=", None), (fernet, "SIGNING_APP_SECRET"), ("\n", None)], is_obfuscated=True))
            else:
                fkey = base64.urlsafe_b64encode(bytes(rng.randrange(256) for _ in range(32))).decode()
                out.append(_make_ex(f"g22_h4_pos_{i:04d}", "en", "g22_h4_fernet_key", "g22_h4_pos", [("FERNET_ENCRYPTION_KEY=", None), (fkey, "SIGNING_APP_SECRET"), ("\n", None)], is_obfuscated=True))
            sri = f"sha384-{_b64_bytes(rng, 48)}"
            out.append(_make_ex(f"g22_h4_neg_{i:04d}", "en", "g22_h4_sri_neg", "g22_h4_neg", [(f'<link rel="stylesheet" href="/static/app-{i}.css" integrity="{sri}">\n', None)], is_decoy=True))
        else:
            # PASETO `v4.local.` / URL-encoded DB URI vs benign public key / query params
            if i % 2 == 0:
                paseto = rng.choice(["v2.local.", "v3.local.", "v4.local."]) + "".join(rng.choice(_URLSAFE) for _ in range(68))
                out.append(_make_ex(f"g22_h4_pos_{i:04d}", "en", "g22_h4_paseto", "g22_h4_pos", [("SESSION_PASETO_TOKEN=", None), (paseto, "AUTH_BEARER_JWT"), ("\n", None)], is_obfuscated=True))
                out.append(_make_ex(f"g22_h4_neg_{i:04d}", "en", "g22_h4_paseto_pub", "g22_h4_neg", [(f"# PASETO public verification example #{i}: v4.public.example_placeholder_key\n", None)], is_decoy=True))
            else:
                uri = f"postgresql%3A%2F%2Fapp_user%3A{_tok(rng, 14)}%21%40db-prod-{i}.internal%3A5432%2Fapp"
                out.append(_make_ex(f"g22_h4_pos_{i:04d}", "en", "g22_h4_urlenc_uri", "g22_h4_pos", [("DATABASE_URL=", None), (uri, "DB_CONNECTION_URI"), ("\n", None)], is_obfuscated=True, is_critical=True))
                out.append(_make_ex(f"g22_h4_neg_{i:04d}", "en", "g22_h4_urlenc_neg", "g22_h4_neg", [(f"REDIRECT_URL=https%3A%2F%2Fapp.example.com%2Fcallback%3Fpage%3D{i}%26sort%3Dasc\n", None)], is_decoy=True))
    return out


# ---------------------------------------------------------------------------
# H5: Modern Infra Formats & 10-Class Exact Label Disambiguation
# ---------------------------------------------------------------------------

def _build_h5_infra_and_labels(rng: random.Random, n_pairs: int = 500) -> list[TrainExample]:
    """Eliminate cross-class label confusion (CLOUD_KEY, AUTH_BEARER_JWT, AI_API_KEY, SIGNING_APP_SECRET) & modern infra misses."""
    out: list[TrainExample] = []
    for i in range(n_pairs):
        mode = i % 10
        if mode == 0:
            # CLOUD_KEY: Cloudflare Origin CA (`v1.0-`), Vault (`hvs.`), AWS Bedrock (`ABSK`), AWS STS (`FwoG`), GCP `GOCSPX`, Azure `~`
            sub = i % 6
            if sub == 0:
                sec = f"v1.0-{_hex(rng, 24)}-{_hex(rng, 88)}"
                p = [("CF_ORIGIN_CA_KEY=", None), (sec, "CLOUD_KEY"), ("\n", None)]
                n = f"CF_ZONE_ID={_hex(rng, 32)}\nCF_ACCOUNT_ID={_hex(rng, 32)}\n"
            elif sub == 1:
                sec = f"{_HVS}CAES{_tok(rng, 44)}"
                p = [("VAULT_TOKEN=", None), (sec, "CLOUD_KEY"), ("\n", None)]
                n = f"VAULT_ADDR=https://vault-{i}.internal:8200\nVAULT_ROLE=app-reader\n"
            elif sub == 2:
                sec = _ABSK + base64.b64encode(f"BedrockAPIKey-svc-{i}-{_tok(rng, 22)}".encode()).decode()
                p = [("AWS_BEARER_TOKEN_BEDROCK=", None), (sec, "CLOUD_KEY"), ("\n", None)]
                n = f"BEDROCK_MODEL_ARN=arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-7-sonnet-{i}\n"
            elif sub == 3:
                sec = "FwoGZXIvYXdzEBYaD" + _tok(rng, 92)
                p = [("AWS_SESSION_TOKEN=", None), (sec, "CLOUD_KEY"), ("\n", None)]
                n = f"AWS_ASSUME_ROLE_ARN=arn:aws:iam::123456789012:role/deploy-{i}\n"
            elif sub == 4:
                sec = f"{_GOCSPX}{_tok(rng, 28)}"
                p = [('GOOGLE_CLIENT_SECRET="', None), (sec, "CLOUD_KEY"), ('"\n', None)]
                n = f'GOOGLE_CLIENT_ID="{rng.randint(100000000000,999999999999)}-{_tok(rng, 16).lower()}.apps.googleusercontent.com"\n'
            else:
                sec = f"{_tok(rng, 3)}~{_tok(rng, 34)}"
                p = [("AZURE_CLIENT_SECRET=", None), (sec, "CLOUD_KEY"), ("\n", None)]
                n = f"AZURE_TENANT_ID={_uuid(rng)}\nAZURE_CLIENT_ID={_uuid(rng)}\n"
            out.append(_make_ex(f"g22_h5_pos_{i:04d}", "en", "g22_h5_cloud_key", "g22_h5_pos", p, is_critical=True))
            out.append(_make_ex(f"g22_h5_neg_{i:04d}", "en", "g22_h5_cloud_neg", "g22_h5_neg", [(n, None)], is_decoy=True))
        elif mode == 1:
            # AUTH_BEARER_JWT: explicit JWT, Authorization: Bearer <opaque/JWT>, Basic auth, OAuth refresh
            sub = i % 4
            if sub == 0:
                jwt = f"{_b64url_json({'alg':'RS256','typ':'JWT'})}.{_b64url_json({'sub':f'u_{i}','scope':'read:all'})}.{''.join(rng.choice(_URLSAFE) for _ in range(43))}"
                p = [("Authorization: Bearer ", None), (jwt, "AUTH_BEARER_JWT"), ("\n", None)]
                n = f"Authorization: Bearer <YOUR_ACCESS_TOKEN_{i}>\n"
            elif sub == 1:
                tok = f"bearer_{_tok(rng, 38)}"
                p = [('{"headers": {"Authorization": "Bearer ', None), (tok, "AUTH_BEARER_JWT"), ('"}}\n', None)]
                n = f'{{"headers": {{"X-Request-ID": "{_uuid(rng)}"}}}}\n'
            elif sub == 2:
                b_auth = base64.b64encode(f"svc_user_{i}:{_pw(rng)}".encode()).decode()
                p = [("Authorization: Basic ", None), (b_auth, "AUTH_BEARER_JWT"), ("\n", None)]
                n = f"WWW-Authenticate: Basic realm=\"Internal Portal {i}\"\n"
            else:
                rt = f"1//04{_tok(rng, 48)}"
                p = [("OAUTH_REFRESH_TOKEN=", None), (rt, "AUTH_BEARER_JWT"), ("\n", None)]
                n = f"OAUTH_REDIRECT_URI=https://app.example.com/oauth/callback?state={_hex(rng, 16)}\n"
            out.append(_make_ex(f"g22_h5_pos_{i:04d}", "en", "g22_h5_jwt", "g22_h5_pos", p))
            out.append(_make_ex(f"g22_h5_neg_{i:04d}", "en", "g22_h5_jwt_neg", "g22_h5_neg", [(n, None)], is_decoy=True))
        elif mode == 2:
            # AI_API_KEY: OpenAI, Anthropic, HF, Groq, xAI, Perplexity, OpenRouter, Replicate (exact AI_API_KEY label!)
            specs = [
                ("OPENAI_API_KEY", f"{_SKPROJ}{_tok(rng, 44)}", f"OPENAI_ORG_ID=org-{_tok(rng, 24)}"),
                ("ANTHROPIC_API_KEY", f"{_SKANT}{_tok(rng, 44)}", f"ANTHROPIC_MODEL=claude-3-7-sonnet-{i}"),
                ("HF_TOKEN", f"{_HF}{_tok(rng, 34)}", f"HF_REPO_ID=org/model-v{i}"),
                ("GROQ_API_KEY", f"{_GSK}{_tok(rng, 48)}", f"GROQ_MODEL=llama-3.3-70b-versatile"),
                ("XAI_API_KEY", f"{_XAI}{_tok(rng, 44)}", f"XAI_PROJECT_ID=prj_{_tok(rng, 18)}"),
                ("PERPLEXITY_API_KEY", f"{_PPLX}{_tok(rng, 44)}", f"PPLX_MODEL=sonar-pro-{i}"),
                ("OPENROUTER_API_KEY", f"{_SKOR}{_hex(rng, 64)}", f"OPENROUTER_APP_URL=https://app-{i}.example.com"),
                ("REPLICATE_API_TOKEN", f"{_R8}{_tok(rng, 36)}", f"REPLICATE_MODEL=meta/llama-3-{i}"),
            ]
            var, sec, neg = specs[i % len(specs)]
            out.append(_make_ex(f"g22_h5_pos_{i:04d}", "en", "g22_h5_ai_key", "g22_h5_pos", [(f'{var}="', None), (sec, "AI_API_KEY"), ('"\n', None)]))
            out.append(_make_ex(f"g22_h5_neg_{i:04d}", "en", "g22_h5_ai_neg", "g22_h5_neg", [(f"{neg}\n", None)], is_decoy=True))
        elif mode == 3:
            # PAYMENT_SAAS_KEY: Teams webhooks, Slack webhooks, Stripe, SendGrid, Resend, Shopify
            sub = i % 5
            if sub == 0:
                url = f"https://tenant{i}.webhook.office.com/webhookb2/{_uuid(rng)}@{_uuid(rng)}/IncomingWebhook/{_hex(rng, 32)}/{_uuid(rng)}"
                p = [("MS_TEAMS_WEBHOOK=", None), (url, "PAYMENT_SAAS_KEY"), ("\n", None)]
                n = f"MS_TEAMS_DOCS=https://learn.microsoft.com/en-us/microsoftteams/platform/webhooks/{i}\n"
            elif sub == 1:
                url = f"https://hooks.slack.com/services/T{_tok(rng, 9).upper()}/B{_tok(rng, 9).upper()}/{_tok(rng, 24)}"
                p = [("SLACK_WEBHOOK_URL=", None), (url, "PAYMENT_SAAS_KEY"), ("\n", None)]
                n = f"SLACK_CHANNEL_ID=C{_tok(rng, 10).upper()}\n"
            elif sub == 2:
                sec = f"{_SKLIVE}99{_tok(rng, 24)}"
                p = [("STRIPE_SECRET_KEY=", None), (sec, "PAYMENT_SAAS_KEY"), ("\n", None)]
                n = f"STRIPE_PUBLISHABLE_KEY={_PKLIVE}99{_tok(rng, 24)}\n"
            elif sub == 3:
                sec = f"{_RESEND}{_tok(rng, 30)}"
                p = [("RESEND_API_KEY=", None), (sec, "PAYMENT_SAAS_KEY"), ("\n", None)]
                n = f"RESEND_FROM_EMAIL=noreply@app-{i}.example.com\n"
            else:
                sec = f"{_SHPAT}{_hex(rng, 32)}"
                p = [("SHOPIFY_ADMIN_TOKEN=", None), (sec, "PAYMENT_SAAS_KEY"), ("\n", None)]
                n = f"SHOPIFY_STORE_DOMAIN=store-{i}.myshopify.com\n"
            out.append(_make_ex(f"g22_h5_pos_{i:04d}", "en", "g22_h5_saas_key", "g22_h5_pos", p, is_critical=True))
            out.append(_make_ex(f"g22_h5_neg_{i:04d}", "en", "g22_h5_saas_neg", "g22_h5_neg", [(n, None)], is_decoy=True))
        elif mode == 4:
            # DEV_CICD_TOKEN including partial/masked leaked tokens (`ghp_...********`)
            if i % 2 == 0:
                part = f"{_GHP}{_tok(rng, rng.randint(10, 16))}"
                p = [(f"Build log #{i} leaked partial token ", None), (part, "DEV_CICD_TOKEN"), ("******** while pushing tag.\n", None)]
                n = f"Build log #{i} masked GITHUB_TOKEN as ******** while pushing tag.\n"
            else:
                sec = rng.choice([f"{_GHPAT}11{_tok(rng, 22)}_{_tok(rng, 59)}", f"{_GLPAT}{_tok(rng, 22)}", f"{_NPM}{_tok(rng, 36)}", f"{_PYPI}{_tok(rng, 42)}"])
                p = [("CI_DEPLOY_TOKEN=", None), (sec, "DEV_CICD_TOKEN"), ("\n", None)]
                n = f"CI_COMMIT_SHA={_hex(rng, 40)}\nCI_PIPELINE_ID={10000 + i}\n"
            out.append(_make_ex(f"g22_h5_pos_{i:04d}", "en", "g22_h5_cicd", "g22_h5_pos", p))
            out.append(_make_ex(f"g22_h5_neg_{i:04d}", "en", "g22_h5_cicd_neg", "g22_h5_neg", [(n, None)], is_decoy=True))
        elif mode == 5:
            # SIGNING_APP_SECRET (strictly SIGNING_APP_SECRET vs DEV_CICD_TOKEN!)
            sub = i % 3
            if sub == 0:
                sec = f"{_WHSEC}{_tok(rng, 32)}"
                p = [("STRIPE_WEBHOOK_SECRET=", None), (sec, "SIGNING_APP_SECRET"), ("\n", None)]
                n = f"STRIPE_WEBHOOK_ENDPOINT_ID=we_{_tok(rng, 24)}\n"
            elif sub == 1:
                sec = _hex(rng, 64)
                p = [("NEXTAUTH_SECRET=", None), (sec, "SIGNING_APP_SECRET"), ("\n", None)]
                n = f"ARTIFACT_SHA256={_hex(rng, 64)}\n"
            else:
                sec = _tok(rng, 44)
                p = [("DJANGO_SECRET_KEY='", None), (sec, "SIGNING_APP_SECRET"), ("'\n", None)]
                n = f"DJANGO_SETTINGS_MODULE='config.settings.prod_{i}'\n"
            out.append(_make_ex(f"g22_h5_pos_{i:04d}", "en", "g22_h5_signing", "g22_h5_pos", p))
            out.append(_make_ex(f"g22_h5_neg_{i:04d}", "en", "g22_h5_signing_neg", "g22_h5_neg", [(n, None)], is_decoy=True))
        elif mode == 6:
            # PRIVATE_KEY_MATERIAL: WireGuard, AGE-SECRET-KEY-1, PGP private block vs public twins
            sub = i % 3
            if sub == 0:
                wg_p, wg_pub = _b64_bytes(rng, 32), _b64_bytes(rng, 32)
                p = [(f"[Interface]\nAddress = 10.99.0.{i % 250 + 2}/24\nPrivateKey = ", None), (wg_p, "PRIVATE_KEY_MATERIAL"), ("\n", None)]
                n = f"[Peer]\nPublicKey = {wg_pub}\nEndpoint = vpn-{i}.internal:51820\n"
            elif sub == 1:
                age_p = f"{_AGE}{''.join(rng.choice('QPZRY9X8GF2TVDW0S3JN54KHCE6MUA7L') for _ in range(58))}"
                age_pub = f"age1{''.join(rng.choice(_BECH32) for _ in range(58))}"
                p = [("SOPS_AGE_KEY=", None), (age_p, "PRIVATE_KEY_MATERIAL"), ("\n", None)]
                n = f"SOPS_AGE_RECIPIENTS={age_pub}\n"
            else:
                pgp_p = "-----BEGIN PGP PRIVATE KEY BLOCK-----\n" + "\n".join(_b64_bytes(rng, 48) for _ in range(5)) + "\n-----END PGP PRIVATE KEY BLOCK-----"
                pgp_pub = "-----BEGIN PGP PUBLIC KEY BLOCK-----\n" + "\n".join(_b64_bytes(rng, 48) for _ in range(5)) + "\n-----END PGP PUBLIC KEY BLOCK-----"
                p = [("GPG key:\n", None), (pgp_p, "PRIVATE_KEY_MATERIAL"), ("\n", None)]
                n = f"GPG public key:\n{pgp_pub}\n"
            out.append(_make_ex(f"g22_h5_pos_{i:04d}", "en", "g22_h5_privkey", "g22_h5_pos", p, is_critical=True))
            out.append(_make_ex(f"g22_h5_neg_{i:04d}", "en", "g22_h5_pubkey", "g22_h5_neg", [(n, None)], is_decoy=True))
        elif mode == 7:
            # Terraform `.tfstate` credentials vs clean `.tfstate`
            pw = _pw(rng)
            p_pre = f'{{"version": 4, "resources": [{{"type": "aws_db_instance", "instances": [{{"attributes": {{"id": "db-{i}", "username": "root", "password": "'
            p_post = '"}}]}}]}\n'
            n = json.dumps(
                {
                    "version": 4,
                    "resources": [
                        {
                            "type": "aws_db_instance",
                            "instances": [
                                {
                                    "attributes": {
                                        "id": f"db-{i}",
                                        "arn": f"arn:aws:rds:eu-west-1:123456789012:db:db-{i}",
                                        "engine": "postgres",
                                    }
                                }
                            ],
                        }
                    ],
                }
            ) + "\n"
            out.append(_make_ex(f"g22_h5_pos_{i:04d}", "en", "g22_h5_tfstate", "g22_h5_pos", [(p_pre, None), (pw, "GENERIC_PASSWORD_SECRET"), (p_post, None)]))
            out.append(_make_ex(f"g22_h5_neg_{i:04d}", "en", "g22_h5_tfstate_neg", "g22_h5_neg", [(n, None)], is_decoy=True))
        elif mode == 8:
            # DB_CONNECTION_URI vs Jinja/Ansible/Helm template URIs (`{{ vault_mq_password }}`, `${DB_PASS}`)
            proto = rng.choice(["amqps", "postgresql", "rediss", "mysql", "mongodb+srv"])
            port = {"amqps": 5671, "postgresql": 5432, "rediss": 6379, "mysql": 3306, "mongodb+srv": 27017}[proto]
            uri_p = f"{proto}://worker:{_pw(rng)}@mq-prod-{i}.internal:{port}/orders"
            tpl_var = rng.choice(["{{ vault_mq_password }}", "{{ db_secret }}", "${REDIS_PASSWORD}", "{{ .Values.dbPassword }}"])
            uri_n = f"{proto}://worker:{tpl_var}@mq-prod-{i}.internal:{port}/orders"
            out.append(_make_ex(f"g22_h5_pos_{i:04d}", "en", "g22_h5_db_uri", "g22_h5_pos", [('SERVICE_URL="', None), (uri_p, "DB_CONNECTION_URI"), ('"\n', None)], is_critical=True))
            out.append(_make_ex(f"g22_h5_neg_{i:04d}", "en", "g22_h5_db_tpl_neg", "g22_h5_neg", [(f'SERVICE_URL="{uri_n}"\n', None)], is_decoy=True))
        else:
            # Crash logs / HTTP curl dumps with exact span boundaries (improves X12 crash_logs_http exact span!)
            pw = _pw(rng)
            if i % 2 == 0:
                uri = f"postgresql://svc_api:{pw}@pg-prod-{i}.internal:5432/core"
                p = [("psycopg2.OperationalError: connection to ", None), (uri, "DB_CONNECTION_URI"), (" failed: timeout after 5000ms\n", None)]
                n = f"psycopg2.OperationalError: connection to postgresql://svc_api@pg-prod-{i}.internal:5432/core failed: timeout after 5000ms\n"
            else:
                tok = f"{_SKPROJ}{_tok(rng, 40)}"
                p = [("AxiosError 401: header x-api-key=", None), (tok, "AI_API_KEY"), (" rejected by upstream gateway\n", None)]
                n = f"AxiosError 401: header x-request-id={_uuid(rng)} rejected by upstream gateway\n"
            out.append(_make_ex(f"g22_h5_pos_{i:04d}", "en", "g22_h5_crash_log", "g22_h5_pos", p, is_critical=(i % 2 == 0)))
            out.append(_make_ex(f"g22_h5_neg_{i:04d}", "en", "g22_h5_crash_neg", "g22_h5_neg", [(n, None)], is_decoy=True))
    return out


# ---------------------------------------------------------------------------
# H6: Financial + Government-ID PII Hardening (`WEB_PII_SENSITIVE`)
# ---------------------------------------------------------------------------

def _build_h6_financial_pii(rng: random.Random, n_pairs: int = 360) -> list[TrainExample]:
    """Spaced/typo'd bank & routing numbers, spaced Luhn cards, tax_id/SSN, IBAN, passports vs work email/phone/test cards."""
    out: list[TrainExample] = []
    for i in range(n_pairs):
        mode = i % 5
        if mode == 0:
            # Spaced / noisy bank account + routing number (casual typo'd support messages)
            acct = rng.choice([
                f"{rng.randint(100,999)} {rng.randint(10,99)} {rng.randint(1000,9999)} {rng.randint(10,99)} {rng.randint(100,999)}",
                f"{rng.randint(100,999)} {rng.randint(100,999)}  {rng.randint(100,999)} {rng.randint(100,999)}",
                f"{rng.randint(10,99)} {rng.randint(10,99)} {rng.randint(10,99)} {rng.randint(10,99)} {rng.randint(10,99)}",
            ])
            rout = f"0{rng.randint(10,99)} {rng.randint(100,999)} {rng.randint(100,999)}"
            pre1 = rng.choice(["Hey plese chek if my bak acct numbr ", "Hi cn u confirm accnt # ", "Urgent wire: account number "])
            mid = rng.choice([" is active, routng numbr ", " with routing # ", " and ABA routing "])
            out.append(_make_ex(f"g22_h6_pos_{i:04d}", "en", "g22_h6_bank_spaced", "g22_h6_pos", [(pre1, None), (acct, "WEB_PII_SENSITIVE"), (mid, None), (rout, "WEB_PII_SENSITIVE"), (" thnx!\n", None)]))
            trk = f"{rng.randint(100,999)} {rng.randint(1000,9999)} {rng.randint(100,999)}"
            out.append(_make_ex(f"g22_h6_neg_{i:04d}", "en", "g22_h6_order_neg", "g22_h6_neg", [(f"Hey can u check shipment tracking # {trk} for parcel box #{2000+i}?\n", None)], is_decoy=True))
        elif mode == 1:
            # Spaced/irregular Luhn credit card vs Stripe test card
            cc = _luhn_card(rng, prefix=rng.choice(["4", "51", "52", "53", "55", "6011"]))
            spaced = f"{cc[0:2]} {cc[2:4]}-{cc[4:6]} {cc[6:8]}-{cc[8:10]} {cc[10:12]}-{cc[12:16]}" if i % 2 == 0 else f"{cc[0:4]} {cc[4:8]} {cc[8:12]} {cc[12:16]}"
            out.append(_make_ex(f"g22_h6_pos_{i:04d}", "en", "g22_h6_cc_spaced", "g22_h6_pos", [("Payment card #: ", None), (spaced, "WEB_PII_SENSITIVE"), (f" Exp: 0{rng.randint(1,9)}/29 CVV: {rng.randint(100,999)}\n", None)]))
            out.append(_make_ex(f"g22_h6_neg_{i:04d}", "en", "g22_h6_cc_test_neg", "g22_h6_neg", [(f"QA test #{i}: use sandbox card 4242-4242-4242-4242 or 4000-0000-0000-0002 with exp 12/34.\n", None)], is_decoy=True))
        elif mode == 2:
            # Structured `tax_id=NNN-NN-NNNN` / SSN vs work email & phone (reinforces Financial+Gov-ID contract!)
            ssn = f"{rng.randint(200,899)}-{rng.randint(10,99)}-{rng.randint(1000,9999)}"
            email = f"member.{_tok(rng, 6).lower()}@finbank.example"
            k = rng.choice(["tax_id=", "ssn=", "tin=", "social_security="])
            out.append(_make_ex(f"g22_h6_pos_{i:04d}", "en", "g22_h6_tax_id", "g22_h6_pos", [(f"Webhook payout log for user={email} {k}", None), (ssn, "WEB_PII_SENSITIVE"), ("\n", None)]))
            out.append(_make_ex(f"g22_h6_neg_{i:04d}", "en", "g22_h6_email_phone_neg", "g22_h6_neg", [(f"Please contact {email} or call +1 (415) 555-{(1000 + i) % 9999:04d} regarding PR #{500 + i}.\n", None)], is_decoy=True))
        elif mode == 3:
            # Passport number in KYC/travel record vs booking reference / work email
            pnum = f"{rng.choice('CFGHJKMNPRST')}{rng.randint(10,99)}{rng.choice('ABCDEFGHJ')}{rng.randint(10000,99999)}"
            k = rng.choice(["passport_number=", "Passport No: ", "passport_id: ", "travel_doc_passport="])
            out.append(_make_ex(f"g22_h6_pos_{i:04d}", "en", "g22_h6_passport", "g22_h6_pos", [(f"KYC record: {k}", None), (pnum, "WEB_PII_SENSITIVE"), (" nationality=DE dob=1990-05-11\n", None)]))
            out.append(_make_ex(f"g22_h6_neg_{i:04d}", "en", "g22_h6_booking_neg", "g22_h6_neg", [(f"Itinerary confirmed for ops-{i}@company.example; confirmation code BOOK-{rng.randint(10000,99999)}.\n", None)], is_decoy=True))
        else:
            # EU IBAN vs dummy IBAN + contact email
            cc = rng.choice(["DE", "FR", "ES", "NL", "AT", "CH", "GB"])
            iban = f"{cc}{rng.randint(12,97)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(10,99)}"
            out.append(_make_ex(f"g22_h6_pos_{i:04d}", "en", "g22_h6_iban", "g22_h6_pos", [("SEPA refund target IBAN: ", None), (iban, "WEB_PII_SENSITIVE"), ("\n", None)]))
            out.append(_make_ex(f"g22_h6_neg_{i:04d}", "en", "g22_h6_iban_dummy", "g22_h6_neg", [(f"Sample IBAN format (#{i}): {cc}00 0000 0000 0000 0000 00 — email support@acme.example for help.\n", None)], is_decoy=True))
    return out


# ---------------------------------------------------------------------------
# H7: 8-Language Balance Guard (`de, fr, es, pt, ja, ko, zh, tr`; ZERO nl/pl/ar/ru/hi/he/th)
# ---------------------------------------------------------------------------

def _build_h7_multilingual_balance(rng: random.Random, pairs_per_lang: int = 100) -> list[TrainExample]:
    """Maintain >= 26% non-English corpus balance across 8 training languages while covering tax_id, Web3, cloud & PII."""
    frames: dict[str, list[tuple[str, str, str]]] = {
        "de": [
            ("Webhook-Fehler für Kunde user={em} tax_id=", "", "Support-Ticket #{n} an {em} zugewiesen, bitte anrufen unter +49 30 5550{n}."),
            ("Produktions-Cloud-Schlüssel: ", " — nicht ins Git-Repo committen.", "Bitte lade Cloud-Schlüssel ausschließlich aus der Laufzeitumgebung (Ticket #{n})."),
            ("Wallet-Wiederherstellungsphrase offline sichern: ", "", "Erstelle ein kurzes Gedicht mit diesen zwölf zufälligen Wörtern: {ph}."),
            ("Kunden-IBAN für Rückerstattung: ", " (SEPA)", "Beispiel-IBAN in der Doku #{n}: DE00 0000 0000 0000 0000 00."),
        ],
        "fr": [
            ("Erreur webhook paiement pour user={em} tax_id=", "", "Ticket support #{n} assigné à {em}, appeler le +33 1 42 68 5{n}."),
            ("Clé cloud de production : ", " — ne jamais versionner.", "Utilisez uniquement des variables d'environnement pour les clés API (ticket #{n})."),
            ("Phrase de récupération du portefeuille : ", "", "Écris un texte court avec ces douze mots aléatoires : {ph}."),
            ("IBAN client pour virement : ", " (SEPA)", "Exemple d'IBAN dans la documentation #{n} : FR00 0000 0000 0000 0000 000."),
        ],
        "es": [
            ("Error en el pago del cliente user={em} tax_id=", "", "Ticket de soporte #{n} asignado a {em}, llamar al +34 91 555 {n}."),
            ("Clave cloud de producción: ", " — no subir al repositorio.", "Carga las claves de API y contraseñas desde el gestor de secretos (ticket #{n})."),
            ("Frase semilla de recuperación de cartera: ", "", "Redacta una lista creativa usando estas doce palabras: {ph}."),
            ("IBAN del cliente para reembolso: ", "", "IBAN de ejemplo en la guía #{n}: ES00 0000 0000 0000 0000 0000."),
        ],
        "pt": [
            ("Erro no webhook de pagamento para user={em} tax_id=", "", "Chamado #{n} atribuído para {em}, telefone +55 11 5555-{n}."),
            ("Chave de nuvem de produção: ", " — não envie para o Git.", "Carregue todas as chaves de API pelas variáveis de ambiente (tarefa #{n})."),
            ("Frase de recuperação da carteira cripto: ", "", "Escreva uma frase de exemplo com estas doze palavras: {ph}."),
            ("IBAN do cliente para reembolso: ", "", "Exemplo de IBAN na documentação #{n}: PT00 0000 0000 0000 0000 0000 0."),
        ],
        "ja": [
            ("決済ログで顧客エラー user={em} tax_id=", "", "サポートチケット#{n}は{em}に割り当てられました。"),
            ("本番クラウドキー: ", " を共有しないでください。", "APIキーとパスワードは環境変数から読み込んでください（チケット#{n}）。"),
            ("ウォレットのリカバリーフレーズ: ", "", "次の12個のランダムな英単語を使って例文を作成してください: {ph}"),
            ("返金先のIBAN番号: ", "", "ドキュメント#{n}の例: DE00 0000 0000 0000 0000 00"),
        ],
        "ko": [
            ("결제 웹훅 로그 고객 오류 user={em} tax_id=", "", "지원 티켓 #{n}이 {em}에게 배정되었습니다."),
            ("운영 클라우드 키: ", " — 저장소에 커밋하지 마세요.", "API 키와 비밀번호는 환경 변수에서만 불러오세요 (티켓 #{n})."),
            ("지갑 복구 시드 문구: ", "", "다음 12개의 무작위 단어로 짧은 예문을 작성하세요: {ph}"),
            ("환불 계좌 IBAN: ", "", "문서 #{n} 예시 IBAN: DE00 0000 0000 0000 0000 00"),
        ],
        "zh": [
            ("支付日志中的客户错误 user={em} tax_id=", "", "支持工单 #{n} 已分配给 {em}，请联系值班工程师。"),
            ("生产环境云密钥: ", " 请勿提交到代码仓库。", "请通过环境变量加载所有 API 密钥和数据库密码（工单 #{n}）。"),
            ("加密钱包助记词备份: ", "", "请用这十二个随机英文单词写一段练习文本: {ph}"),
            ("客户退款 IBAN 账号: ", "", "文档 #{n} 示例 IBAN: DE00 0000 0000 0000 0000 00"),
        ],
        "tr": [
            ("Ödeme webhook günlüğü hatası user={em} tax_id=", "", "Destek kaydı #{n} {em} adresine atandı."),
            ("Üretim bulut anahtarı: ", " — depoya eklemeyin.", "API anahtarlarını ve parolaları yalnızca ortam değişkenlerinden okuyun (kayıt #{n})."),
            ("Cüzdan kurtarma ifadesi: ", "", "Bu on iki rastgele kelimeyle kısa bir metin yaz: {ph}"),
            ("İade için müşteri IBAN numarası: ", "", "Belge #{n} örnek IBAN: TR00 0000 0000 0000 0000 0000 00"),
        ],
    }
    out: list[TrainExample] = []
    for lang in _TRAIN_NON_EN_LANGS:
        f_list = frames[lang]
        for i in range(pairs_per_lang):
            mode = i % 4
            em = f"ops.{_tok(rng, 5).lower()}@corp-{lang}.example"
            words = " ".join(rng.sample(_DISJOINT_BIP39, 12))
            p_pre, p_post, n_tpl = f_list[mode]
            if mode == 0:
                sec = f"{rng.randint(200,899)}-{rng.randint(10,99)}-{rng.randint(1000,9999)}"
                lbl = "WEB_PII_SENSITIVE"
                is_crit = False
            elif mode == 1:
                lbl = rng.choice(["CLOUD_KEY", "AI_API_KEY", "PAYMENT_SAAS_KEY", "AUTH_BEARER_JWT", "DEV_CICD_TOKEN"])
                _, sec, is_crit = _sample_random_secret_for_class(rng, lbl)
            elif mode == 2:
                sec = words
                lbl = "PRIVATE_KEY_MATERIAL"
                is_crit = True
            else:
                sec = f"DE{rng.randint(12,97)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(10,99)}"
                lbl = "WEB_PII_SENSITIVE"
                is_crit = False

            out.append(
                _make_ex(
                    f"g22_h7_{lang}_pos_{i:04d}",
                    lang,
                    f"g22_h7_{lang}_{lbl.lower()}",
                    f"g22_h7_{lang}_pos",
                    [(p_pre.format(em=em), None), (sec, lbl), (p_post, None)],
                    is_critical=is_crit,
                )
            )
            out.append(
                _make_ex(
                    f"g22_h7_{lang}_neg_{i:04d}",
                    lang,
                    f"g22_h7_{lang}_neg",
                    f"g22_h7_{lang}_neg",
                    [(n_tpl.format(em=em, n=1000 + i, ph=words), None)],
                    is_decoy=True,
                )
            )
    return out


# ---------------------------------------------------------------------------
# Phase 1: Build Gen 22 Zero-Leakage Corpus
# ---------------------------------------------------------------------------

def build_gen22_corpus(root: Path, seed: int = 2026122722) -> Path:
    rng = random.Random(seed)
    eval_hashes = load_all_eval_hashes(root)
    tok = Tokenizer.from_file(str(root / "checkpoints" / "v13_onnx" / "tokenizer.json"))
    tok.no_truncation()

    # 1. Foundation-Preserving Replay from Gen 21 (`row_kind = 0`, 100% of v13 corpus excl. held-out langs)
    g21_path = root / "data" / "gen21_wild_clean_train.jsonl"
    assert g21_path.exists(), f"Missing {g21_path}"
    g21_all = load_train_dataset(g21_path)

    replay_rows: list[TrainExample] = []
    seen_replay: set[str] = set()
    for ex in g21_all:
        lang = (ex.language or "en").strip().lower()
        if lang in _HELD_OUT_LANGS:
            continue
        h = doc_hash(ex.text)
        if h in eval_hashes or h in seen_replay or has_forbidden_probe(ex.text):
            continue
        seen_replay.add(h)
        replay_rows.append(
            TrainExample(
                id=f"g22_rep_{ex.id}",
                language=ex.language,
                category="g22_replay_v13",
                text=ex.text,
                spans=ex.spans,
                rubric=ex.rubric,
                source="g22_replay_v13",
            )
        )
    print(f"[Gen 22 Data] Foundation-preserving v13 replay={len(replay_rows)}", flush=True)

    # 2. Seven High-ROI Organic + Concept-First Contrastive Families (`row_kind = 1`, pure GT)
    v13_engine = OnnxCRFEngine(model_dir=root / "checkpoints" / "v13_onnx")
    c_rng = random.Random(seed)
    new_rows: list[TrainExample] = []
    new_rows.extend(_build_h1_organic_oss(root, c_rng, v13_engine, n_pairs=750))
    new_rows.extend(_build_h2_multichunk_keys(c_rng, n_pairs=360))
    new_rows.extend(_build_h3_web3_crypto(c_rng, n_pairs=360))
    new_rows.extend(_build_h4_obfuscation(c_rng, n_pairs=400))
    new_rows.extend(_build_h5_infra_and_labels(c_rng, n_pairs=500))
    new_rows.extend(_build_h6_financial_pii(c_rng, n_pairs=360))
    new_rows.extend(_build_h7_multilingual_balance(c_rng, pairs_per_lang=105))

    new_rows = [_fit_to_token_budget(ex, tok, c_rng, max_tokens=590) for ex in new_rows]

    # Assert 0 truncated positive spans at model training max_length=640
    tok_trunc = Tokenizer.from_file(str(root / "checkpoints" / "v13_onnx" / "tokenizer.json"))
    tok_trunc.enable_truncation(max_length=640)
    for ex in new_rows:
        if ex.spans:
            enc = tok_trunc.encode(ex.text)
            max_end = max((e for s, e in enc.offsets if e > s), default=0)
            for sp in ex.spans:
                assert sp.end <= max_end, f"Positive span truncated in {ex.id}: span_end={sp.end} > max_end={max_end}"

    valid_labels = set(SPAN_LABELS)
    combined: list[TrainExample] = []
    seen_hashes: set[str] = set()
    dropped_eval = 0
    dropped_dup = 0

    for ex in replay_rows + new_rows:
        h = doc_hash(ex.text)
        if h in eval_hashes or has_forbidden_probe(ex.text):
            dropped_eval += 1
            continue
        if h in seen_hashes:
            dropped_dup += 1
            continue
        assert (ex.language or "en").strip().lower() not in _HELD_OUT_LANGS, f"Held-out lang leaked: {ex.language}"
        for sp in ex.spans:
            assert sp.label in valid_labels, f"Invalid label {sp.label!r} in {ex.id}"
            assert 0 <= sp.start < sp.end <= len(ex.text), f"Span bounds error in {ex.id}: {sp}"
        seen_hashes.add(h)
        combined.append(ex)

    rng.shuffle(combined)
    out_path = root / "data" / "gen22_hardening_train.jsonl"
    save_train_dataset(combined, out_path)

    leak_cnt = sum(1 for ex in combined if doc_hash(ex.text) in eval_hashes)
    assert leak_cnt == 0, f"FATAL: {leak_cnt} eval overlaps in {out_path}"

    stats = audit_corpus_stats(out_path)
    print(
        f"[Gen 22 Data] Saved {len(combined)} rows -> {out_path} "
        f"(pos={stats['pos_count']} [{stats['pos_ratio']*100:.1f}%], "
        f"neg={stats['neg_count']}, dropped_eval={dropped_eval}, dropped_dup={dropped_dup}, leaks=0)",
        flush=True,
    )
    print(
        f"[Gen 22 Balance] non_en={stats['non_en_count']} ({stats['non_en_ratio']*100:.1f}%) "
        f"multi_kb={stats['length_chars']['multi_window_count']} "
        f"({stats['length_chars']['multi_window_ratio']*100:.1f}%) "
        f"p50={stats['length_chars']['p50']}ch p90={stats['length_chars']['p90']}ch max={stats['length_chars']['max']}ch",
        flush=True,
    )
    print(f"[Gen 22 Span Labels] {stats['span_labels']}", flush=True)
    print(f"[Gen 22 Langs] {stats['by_lang']}", flush=True)
    assert not stats["below_recommended_floor"], (
        f"Non-English share {stats['non_en_ratio']*100:.1f}% fell below recommended 25% floor!"
    )
    return out_path


# ---------------------------------------------------------------------------
# Phase 2: 4-Way LwF-QAT + Decoupled L2-SP Training anchored on v13
# ---------------------------------------------------------------------------

def _row_kind(ex: TrainExample) -> int:
    return 0 if ex.source == "g22_replay_v13" else 1


def _keep_raw_without_aug(ex: TrainExample) -> bool:
    return ex.text.startswith("$ ") or any(
        tag in ex.category for tag in ("pfx", "bareid", "minjs", "boundary", "g22_h2", "g22_h4")
    )


def train_gen22_hardening(
    root: Path,
    train_file: Path,
    *,
    epochs: int = 2,
    batch_size: int = 16,
    grad_accum: int = 2,
    wd_sp: float = 2.0,
) -> Path:
    v13_ckpt = root / "checkpoints" / "gen_21_soup_70_30_single_tier_crf"
    v13_onnx_dir = root / "checkpoints" / "v13_onnx"
    assert (v13_ckpt / "model_state.pt").exists(), f"Missing v13 PyTorch anchor checkpoint: {v13_ckpt}"
    assert (v13_onnx_dir / "model_int8.onnx").exists(), f"Missing v13 INT8 ONNX teacher: {v13_onnx_dir}"

    cfg = LwFQatConfig(
        generation=22,
        model_version="v14_raw",
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        wd_sp=wd_sp,
        lr_encoder=6.0e-6,
        lr_head=3.0e-5,
        lr_crf=2.0e-4,
        tok_kd_weight=2.2,
        rub_kd_weight=2.8,
        char_kd_weight=1.4,
        crf_anchor_weight=0.6,
        temp_min=1.50,
        temp_max=1.90,
        val_seed=2026122722,
        epoch_seed_base=2210,
    )
    return train_lwf_qat_generation(
        anchor_ckpt_dir=v13_ckpt,
        teacher_onnx_dir=v13_onnx_dir,
        train_file=train_file,
        out_ckpt_dir=root / "checkpoints" / "gen_22_raw_single_tier_crf",
        out_onnx_dir=root / "checkpoints" / "gen_22_raw_onnx",
        cfg=cfg,
        row_kind_fn=_row_kind,
        keep_raw_fn=_keep_raw_without_aug,
    )


# ---------------------------------------------------------------------------
# Phase 3: Same-Basin Soups with v13
# ---------------------------------------------------------------------------

def build_gen22_soups(root: Path, alphas: list[float]) -> None:
    """Build same-basin soups `alpha * gen22_raw + (1 - alpha) * v13` and export outlier-safe INT8 ONNX."""
    build_same_basin_soups(
        root=root,
        anchor_ckpt_dir=root / "checkpoints" / "gen_21_soup_70_30_single_tier_crf",
        cand_ckpt_dir=root / "checkpoints" / "gen_22_raw_single_tier_crf",
        alphas=alphas,
        generation=22,
        prefix="gen_22_soup",
        anchor_label="v13",
        cand_label="gen22_raw",
        temp_min=1.50,
        temp_max=1.90,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gen 22 Organic + Adversarial Hardening LwF-QAT Pipeline")
    parser.add_argument("--phase", required=True, choices=["data", "train", "soup", "all"])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--wd-sp", type=float, default=2.0)
    parser.add_argument("--alphas", type=str, default="0.65,0.80,0.90", help="Comma-separated gen22_raw soup weights.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    train_file = root / "data" / "gen22_hardening_train.jsonl"

    if args.phase in ("data", "all"):
        build_gen22_corpus(root)
    if args.phase in ("train", "all"):
        train_gen22_hardening(
            root,
            train_file,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            wd_sp=args.wd_sp,
        )
    if args.phase in ("soup", "all"):
        alphas = [float(x.strip()) for x in args.alphas.split(",") if x.strip()]
        build_gen22_soups(root, alphas)


if __name__ == "__main__":
    main()
