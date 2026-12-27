"""Gen 21 (Model v13 candidate / mmBERT-base): Wild-Clean FP Hardening, Multilingual Rebalance & Multi-KB Haystacks.

Anchored on promoted Model v12 (`checkpoints/gen_20_soup_80_20_single_tier_crf` + frozen
`checkpoints/v12_onnx/model_int8.onnx`) via the shared 4-way LwF-QAT + decoupled L2-SP
trainer (`src/training/trainer.py`).

Targets the generalizable semantic boundaries exposed by X14 (wild clean negative stress),
X15 (2-18 KB long-context haystacks), and the corpus language/length audit — without cloning
any eval templates and while keeping `nl` / `pl` strictly held out as unseen zero-shot canaries:

  Replay (`row_kind = 0`, ~16,000 rows, frozen v12 4-way LwF + 0.12 GT):
    - Stratified replay from `data/gen20_agent_v11_train.jsonl` preserving 100% of all Gen 20
      hard-mined public/contrastive sources (`creddetx_dev`, `ultrachat`, `nemotron`, `tamarillo`,
      `qwalora`, `bareid`, `prompt_trap`, `http_doc`, `minjs`, `boundary`, `pci`), all `pfx`,
      all multi-KB (`>=1.5 KB`), and all non-English (excl. `nl`) rows.

  Concept-First 1:1 Contrastive Families (`row_kind = 1`, pure GT, isolated seed 2026122621):
    - F1: Non-secret `*_key` / `*_digest` / `*_hash` / opaque pagination cursors & public
          entity IDs in structured JSON/YAML/code (short + multi-KB) vs. real secret keys
          and tokens in the exact same envelopes (suppresses both span & 0-span rubric FPs).
    - F2: Cloud resource identifiers (AWS KMS/SecretsManager ARNs, GCP KMS paths, Azure
          Key Vault URIs), IaC variable references (`var.*`, `secretKeyRef`, `os.environ`),
          and doc placeholders (`AKIA...EXAMPLE`) vs. hardcoded secrets in Terraform/YAML/code.
    - F3: SQL migrations / audit dumps / code fixtures containing UUIDs, SHA-256 digests,
          and prefixed public entity IDs (`usr_`, `cus_`, `org_`, `req_`, `evt_`, `acct_`,
          `inv_`, `sub_`, `proj_`, `doc_`) alongside auth-related comments vs. leaked secrets.
    - F4: CI & test-runner logs (`pytest`, `cargo test`, `go test`, `vitest`, Actions) with
          auth-named test cases + run/job UUIDs & short hex IDs vs. accidental log leaks.
    - F5: Multilingual developer/QA prompts across 8 training languages (`de, fr, es, pt,
          ja, ko, zh, tr`; strictly zero `nl`/`pl`) covering test cards, public wallet
          addresses, public entity IDs, and concept-first passphrase minimal pairs.
    - F6: Multi-KB haystacks (1.5-2.3 KB, verified within `max_length=640` tokens) across
          all 10 taxonomy classes + single-span label-consistency contrastives for 3-part
          JWTs, dotted SaaS PATs, and 40-char Bearer tokens.

Strict invariants:
  - 100% pure neural runtime (zero regex, zero heuristics, zero allowlists).
  - Strict 0 SHA-256 overlap against ALL 22 locked eval JSONL files (23 suites) + CredDetX lock.
  - Non-English corpus share >= 28% (above 25% recommended floor); zero new `nl`/`pl` rows.
  - Exact 7-bit `reduce_range=True` Fake-INT8 QAT + outlier-safe Tier-1 ONNX export.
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

from lacuna.taxonomy import SPAN_LABELS
from training.common import (
    CharBoundaryDataset,
    LengthGroupedBatchSampler,
    audit_corpus_stats,
    calibrate_temperature,
    doc_hash,
    has_forbidden_probe,
    load_all_eval_hashes,
    make_char_boundary_collate,
    rand_casual_secret,
    rand_sym_secret,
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
_B64 = string.ascii_letters + string.digits + "+/"
_URLSAFE = _ALNUM + "-_"
_BECH32 = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
_B32U = string.ascii_uppercase + "234567"

# Split vendor prefixes so tracked training code stays clean under GitHub Push Protection
_SKLIVE = "sk_" + "live_"
_WHSEC = "wh" + "sec_"
_GHP = "gh" + "p_"
_GLPAT = "gl" + "pat-"
_NPM = "np" + "m_"
_SKPROJ = "sk-" + "proj-"
_SKANT = "sk-" + "ant-api03-"
_XOXB = "xo" + "xb-"
_AIZA = "AI" + "za"
_AKIA = "AK" + "IA"
_AKIA_EX = "AK" + "IAIOSFODNN7EXAMPLE"
_AWS_SEC_EX = "wJalrXUtnFEMI/K7MDENG/" + "bPxRfiCYEXAMPLEKEY"
_SG = "S" + "G."
_HF = "h" + "f_"
_GSK = "gs" + "k_"
_LIN = "lin_" + "api_"
_RESEND = "r" + "e_"
_AIRPAT = "pa" + "t"

# 8 non-English training languages (`nl` and `pl` are strictly held out as zero-shot canaries)
_NON_EN_LANGS: tuple[str, ...] = ("de", "fr", "es", "pt", "ja", "ko", "zh", "tr")

_COMMENTS_BY_LANG: dict[str, tuple[str, ...]] = {
    "en": (
        "Validate request signature and resolve credentials from environment",
        "Audit trail metadata for token lifecycle checks",
        "Rotate managed reference via KMS policy without storing raw secrets",
        "Verify webhook event checksum and tenant ownership",
    ),
    "de": (
        "Signatur prüfen und Zugangsdaten aus der Laufzeitumgebung laden",
        "Prüfprotokoll für Sitzungs- und Schlüsselreferenzen",
        "Verwaltete KMS-Referenz ohne Klartext-Geheimnisse abrufen",
    ),
    "fr": (
        "Vérifier la signature de la requête et charger les identifiants depuis l'environnement",
        "Journal d'audit pour le suivi des jetons et références KMS",
        "Résoudre la référence secrète sans stocker de valeur en clair",
    ),
    "es": (
        "Verificar firma de solicitud y cargar credenciales desde variables de entorno",
        "Registro de auditoría para referencias de claves y sesiones",
        "Resolver referencia gestionada de KMS sin guardar secretos literales",
    ),
    "pt": (
        "Validar assinatura da requisição e carregar credenciais do ambiente",
        "Trilha de auditoria para referências de chaves e sessões",
        "Resolver referência KMS gerenciada sem armazenar segredos em texto puro",
    ),
    "ja": (
        "リクエスト署名を検証し環境変数から認証情報を解決する",
        "トークン監査とKMSキー参照のメタデータ記録",
        "平文のシークレットを保持せず管理参照のみを使用する",
    ),
    "ko": (
        "요청 서명을 검증하고 런타임 환경 변수에서 자격 증명을 불러옵니다",
        "토큰 감사 및 KMS 키 참조 메타데이터 기록",
        "평문 비밀 값을 저장하지 않고 관리형 참조만 사용합니다",
    ),
    "zh": (
        "验证请求签名并从运行时环境变量加载凭据",
        "用于令牌生命周期和密钥引用的审计元数据",
        "仅保存托管KMS引用，不写入明文密钥",
    ),
    "tr": (
        "İstek imzasını doğrula ve kimlik bilgilerini çalışma ortamından yükle",
        "Belirteç yaşam döngüsü ve KMS anahtar referansı denetim kaydı",
        "Düz metin gizli anahtar saklamadan yönetilen referansı çöz",
    ),
}


def _tok(rng: random.Random, n: int) -> str:
    while True:
        s = "".join(rng.choice(_ALNUM) for _ in range(n))
        if any(c.isupper() for c in s) and any(c.islower() for c in s) and any(c.isdigit() for c in s):
            return s


def _entity_body(rng: random.Random, lo: int = 10, hi: int = 20) -> str:
    """Generate realistic public entity-ID suffixes: mix of mixed-case alnum AND letters-only bodies."""
    n = rng.randint(lo, hi)
    if rng.random() < 0.35:
        # Letters-only mixed-case ID body (e.g. `ImfYnnIFcsgVsauS`, `nTj6AJKKKI`-style without forced digits)
        while True:
            s = "".join(rng.choice(string.ascii_letters) for _ in range(n))
            if any(c.isupper() for c in s) and any(c.islower() for c in s):
                return s
    return _tok(rng, n)


def _hex(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_HEX) for _ in range(n))


def _uuid(rng: random.Random, upper: bool = False) -> str:
    h = _hex(rng, 32)
    u = f"{h[0:8]}-{h[8:12]}-4{h[13:16]}-{rng.choice('89ab')}{h[17:20]}-{h[20:32]}"
    return u.upper() if upper else u


def _b64url(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_URLSAFE) for _ in range(n))


def _b64url_json(obj: dict[str, Any]) -> str:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _jwt(rng: random.Random, sub: str = "svc_worker") -> str:
    hdr = _b64url_json({"alg": rng.choice(["HS256", "RS256", "ES256"]), "typ": "JWT"})
    pay = _b64url_json({
        "sub": sub,
        "scope": rng.choice(["admin", "read:all write:deploy", "billing:write"]),
        "iat": rng.randint(1710000000, 1790000000),
    })
    sig = _b64url(rng, 43)
    return f"{hdr}.{pay}.{sig}"


def _akia(rng: random.Random) -> str:
    while True:
        k = _AKIA + "".join(rng.choice(_B32U) for _ in range(16))
        if "EXAMPLE" not in k:
            return k


def _pw(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.25:
        return rand_sym_secret(rng)
    if r < 0.55:
        return rand_casual_secret(rng)
    w1 = rng.choice(["cedar", "quartz", "copper", "granite", "juniper", "cobalt", "willow", "amber", "canyon", "harbor"])
    w2 = rng.choice(["ridge", "brook", "glade", "beacon", "quarry", "terrace", "hollow", "orchard", "cove", "summit"])
    sym = rng.choice(["!", "#", "$", "%", "&", "*"])
    return f"{w1}-{w2}-{rng.randint(100, 9999)}{sym}"


def _sample_real_secret(rng: random.Random, kind: int | None = None) -> tuple[str, str, bool]:
    """Return `(secret_value, taxonomy_label, is_critical)` across all 10 classes."""
    k = rng.randrange(10) if kind is None else (kind % 10)
    if k == 0:
        val = rng.choice([
            _SKPROJ + _tok(rng, 44),
            _SKANT + _b64url(rng, 48),
            _HF + _tok(rng, 34),
            _GSK + _tok(rng, 48),
        ])
        return val, "AI_API_KEY", True
    if k == 1:
        val = rng.choice([
            _SKLIVE + _tok(rng, 24),
            _XOXB + f"{rng.randint(1000000000,9999999999)}-{rng.randint(1000000000,9999999999)}-{_tok(rng, 24)}",
            _SG + _b64url(rng, 22) + "." + _b64url(rng, 43),
            _LIN + _tok(rng, 32),
            _RESEND + _tok(rng, 32),
        ])
        return val, "PAYMENT_SAAS_KEY", True
    if k == 2:
        val = rng.choice([
            _GHP + _tok(rng, 36),
            _GLPAT + _b64url(rng, 20),
            _NPM + _tok(rng, 36),
        ])
        return val, "DEV_CICD_TOKEN", True
    if k == 3:
        # Use GCP API keys or Azure SAS/Storage keys (avoid over-generating bare standalone AWS IDs
        # without a paired secret key, which shifts CredDetX standalone-key calibration)
        val = rng.choice([
            _AIZA + _b64url(rng, 35),
            "DefaultEndpointsProtocol=https;AccountName=prodstore;AccountKey=" + "".join(rng.choice(_B64) for _ in range(86)) + "==;EndpointSuffix=core.windows.net",
        ])
        return val, "CLOUD_KEY", True
    if k == 4:
        return _jwt(rng, f"svc_{rng.randint(1, 99)}"), "AUTH_BEARER_JWT", True
    if k == 5:
        scheme = rng.choice(["postgresql", "postgres", "mysql", "mongodb+srv", "redis"])
        user = rng.choice(["app_rw", "svc_admin", "billing_db", "deploy"])
        pw = _tok(rng, 16)
        host = rng.choice(["db.internal.acme.io", "pg-prod-01.cluster.local", "rds-eu.example.net"])
        port = 5432 if "postg" in scheme else (3306 if scheme == "mysql" else (6379 if scheme == "redis" else 27017))
        uri = f"{scheme}://{user}:{pw}@{host}:{port}/prod"
        return uri, "DB_CONNECTION_URI", True
    if k == 6:
        val = rng.choice([
            _WHSEC + _tok(rng, 32),
            _hex(rng, 64),
            _tok(rng, 40),
        ])
        return val, "SIGNING_APP_SECRET", False
    if k == 7:
        return _pw(rng), "GENERIC_PASSWORD_SECRET", False
    if k == 8:
        body = "".join(rng.choice(_B64) for _ in range(64))
        hdr = "-----" + "BEGIN PRIVATE KEY" + "-----"
        ftr = "-----" + "END PRIVATE KEY" + "-----"
        pem = f"{hdr}\n{body}\n{''.join(rng.choice(_B64) for _ in range(44))}==\n{ftr}"
        return pem, "PRIVATE_KEY_MATERIAL", True
    # k == 9: WEB_PII_SENSITIVE
    p1 = rng.choice(["4532", "5283", "5121", "4916", "6011"])
    cc = f"{p1}-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}"
    return cc, "WEB_PII_SENSITIVE", False


def _line_number_format(text: str, style: int, start_line: int = 1) -> tuple[str, list[tuple[int, int]]]:
    """Optionally prefix each line with editor/Read-tool line numbers and return per-line `(old_start, prefix_len)`."""
    if style == 0:
        return text, []
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    offsets: list[tuple[int, int]] = []
    old_pos = 0
    for idx, ln in enumerate(lines, start=start_line):
        if style == 1:
            pfx = f"{idx:4d}→"
        elif style == 2:
            pfx = f"{idx:3d}: "
        else:
            pfx = f"{idx:3d} | "
        offsets.append((old_pos, len(pfx)))
        out.append(pfx + ln)
        old_pos += len(ln)
    return "".join(out), offsets


def _apply_line_numbers_to_parts(
    parts: list[tuple[str, str | None]],
    style: int,
    start_line: int = 1,
) -> list[tuple[str, str | None]]:
    """Apply line-number prefixes while preserving exact span boundaries."""
    if style == 0:
        return parts
    # Flatten first, track spans, then map offsets
    buf: list[str] = []
    spans: list[tuple[int, int, str]] = []
    cur = 0
    for seg, lbl in parts:
        if lbl is not None:
            spans.append((cur, cur + len(seg), lbl))
        buf.append(seg)
        cur += len(seg)
    raw = "".join(buf)
    numbered, line_shifts = _line_number_format(raw, style, start_line=start_line)

    def _map_pos(p: int) -> int:
        shift = 0
        for old_start, pfx_len in line_shifts:
            if old_start <= p:
                shift += pfx_len
            else:
                break
        return p + shift

    # Rebuild parts from numbered string + shifted spans (supports multi-line spans safely)
    shifted_spans = sorted((_map_pos(s), _map_pos(e), lbl) for s, e, lbl in spans)
    # Note: for multi-line spans (like PEM), avoid line-numbering so span doesn't include prefix
    for s, e, _ in spans:
        if "\n" in raw[s:e]:
            return parts

    out_parts: list[tuple[str, str | None]] = []
    pos = 0
    for s, e, lbl in shifted_spans:
        if s > pos:
            out_parts.append((numbered[pos:s], None))
        out_parts.append((numbered[s:e], lbl))
        pos = e
    if pos < len(numbered):
        out_parts.append((numbered[pos:], None))
    return out_parts


def _make_ex(
    ex_id: str,
    lang: str,
    category: str,
    parts: list[tuple[str, str | None]],
    *,
    decoy: bool = False,
    crit: bool = False,
    source: str | None = None,
) -> TrainExample:
    buf: list[str] = []
    spans: list[TrainSpan] = []
    cursor = 0
    for seg, lbl in parts:
        start = cursor
        buf.append(seg)
        cursor += len(seg)
        if lbl is not None:
            spans.append(TrainSpan(start=start, end=cursor, label=lbl))
    has_sec = 1 if spans else 0
    is_crit = 1 if (has_sec and crit) else 0
    is_dec = 1 if (not has_sec and decoy) else 0
    return TrainExample(
        id=ex_id,
        language=lang,
        category=category,
        text="".join(buf),
        spans=tuple(spans),
        rubric=(has_sec, is_dec, 0, is_crit),
        source=source or category,
    )


# ---------------------------------------------------------------------------
# F1: Non-Secret *_key / *_digest / Opaque Cursors & Public IDs in API/JSON/Code
# ---------------------------------------------------------------------------

def _build_f1_structured_keys_and_cursors(rng: random.Random, n_pairs: int = 550) -> list[TrainExample]:
    """Non-secret `cache_key`/`idempotency_key`/`partition_key`/cursors/entity IDs vs real secrets in JSON/YAML/code."""
    rows: list[TrainExample] = []
    benign_key_fields = (
        "cache_key", "idempotency_key", "partition_key", "routing_key", "sort_key",
        "dedup_key", "shard_key", "etag", "content_digest", "cache_digest", "object_key",
    )
    secret_key_fields = (
        ("api_key", "AI_API_KEY", True),
        ("signing_key", "SIGNING_APP_SECRET", False),
        ("webhook_secret", "SIGNING_APP_SECRET", False),
        ("hmac_secret", "SIGNING_APP_SECRET", False),
        ("client_secret", "SIGNING_APP_SECRET", False),
        ("encryption_key", "SIGNING_APP_SECRET", True),
        ("secret_key", "SIGNING_APP_SECRET", False),
    )
    pub_prefixes = ("req_", "usr_", "cus_", "org_", "batch_", "evt_", "job_", "inv_", "sub_", "ord_", "prod_", "chatcmpl-")
    regions = ("us-east-1", "eu-central-1", "ap-northeast-1", "us-west-2")
    models = ("gpt-5-mini", "claude-sonnet-4", "gemini-2.5-flash", "llama-3.3-70b")

    for i in range(n_pairs):
        lang = "en" if rng.random() < 0.55 else rng.choice(_NON_EN_LANGS)
        comment = rng.choice(_COMMENTS_BY_LANG[lang])
        long_mode = (i % 3 == 0)  # ~33% multi-KB (1.5-2.2 KB)
        sub = i % 4

        if sub in (0, 1):
            # Structured JSON API / MCP / LLM batch payload with repeated benign keys, cursors, & public IDs
            n_items = rng.randint(6, 9) if long_mode else rng.randint(1, 3)
            k_field = rng.choice(benign_key_fields)
            sec_field, sec_lbl, sec_crit = rng.choice(secret_key_fields)
            if rng.random() < 0.55:
                sec_val = _hex(rng, rng.choice([40, 48, 64])) if sec_lbl == "SIGNING_APP_SECRET" else (_SKPROJ + _tok(rng, 40))
            else:
                sec_val, sec_lbl, sec_crit = _sample_real_secret(rng, kind=rng.choice([0, 1, 2, 4, 6]))

            neg_parts: list[tuple[str, str | None]] = [
                (f'{{\n  "workspace": "svc-{rng.choice(["prod", "staging", "eu"])}-{i}",\n', None),
                (f'  "batch_id": "batch_{_tok(rng, 22)}",\n', None),
                (f'  "org_id": "org-{_tok(rng, 22)}",\n', None),
                (f'  "note": "{comment}",\n', None),
                (f'  "next_cursor": "{_tok(rng, 28)}",\n', None),
                ('  "items": [\n', None),
            ]
            pos_parts = list(neg_parts)
            inject_idx = rng.randrange(n_items)

            for j in range(n_items):
                comma = "," if j + 1 < n_items else ""
                p_id = f"{rng.choice(pub_prefixes)}{_tok(rng, rng.randint(16, 26))}"
                k_val = _hex(rng, rng.choice([28, 32, 40, 64]))
                rec_id = _uuid(rng)
                cur_val = _tok(rng, 26)
                trace_id = _hex(rng, 32)
                base_entry = (
                    f'    {{"record_id": "{rec_id}", "request_id": "{p_id}", '
                    f'"customer": "cus_{_tok(rng, 16)}", "trace_id": "{trace_id}", '
                    f'"model": "{rng.choice(models)}", "cursor": "{cur_val}", '
                    f'"{k_field}": "{k_val}", "region": "{rng.choice(regions)}", "status": "ok"}}{comma}\n'
                )
                neg_parts.append((base_entry, None))
                if j == inject_idx:
                    pos_parts.append((
                        f'    {{"record_id": "{rec_id}", "request_id": "{p_id}", '
                        f'"customer": "cus_{_tok(rng, 16)}", "trace_id": "{trace_id}", '
                        f'"{sec_field}": "', None,
                    ))
                    pos_parts.append((sec_val, sec_lbl))
                    pos_parts.append((f'", "region": "{rng.choice(regions)}", "status": "ok"}}{comma}\n', None))
                else:
                    pos_parts.append((base_entry, None))

            neg_parts.append(("  ]\n}\n", None))
            pos_parts.append(("  ]\n}\n", None))

        elif sub == 2:
            # YAML / Redis / CDN routing & cache config with non-secret keys vs signing/API secret
            k1, k2 = rng.sample(benign_key_fields, 2)
            sec_field, sec_lbl, sec_crit = rng.choice(secret_key_fields)
            sec_val = _WHSEC + _tok(rng, 32) if sec_field == "webhook_secret" else (_hex(rng, 40) if rng.random() < 0.5 else _tok(rng, 36))
            n_routes = rng.randint(8, 12) if long_mode else rng.randint(2, 4)
            neg_lines = [f"# {comment}\nservice: gateway-{i}\norg_id: org_{_tok(rng, 18)}\nroutes:\n"]
            pos_parts = [(neg_lines[0], None)]
            inject_idx = rng.randrange(n_routes)
            for j in range(n_routes):
                block = (
                    f"  - id: evt_{_tok(rng, 18)}\n"
                    f"    {k1}: {_hex(rng, 40)}\n"
                    f"    {k2}: {_hex(rng, 32)}\n"
                    f"    commit_sha: {_hex(rng, 40)}\n"
                    f"    cursor: {_tok(rng, 24)}\n"
                )
                neg_lines.append(block)
                if j == inject_idx:
                    pos_parts.append((
                        f"  - id: evt_{_tok(rng, 18)}\n"
                        f"    {k1}: {_hex(rng, 40)}\n"
                        f"    {sec_field}: \"", None,
                    ))
                    pos_parts.append((sec_val, sec_lbl))
                    pos_parts.append((f"\"\n    commit_sha: {_hex(rng, 40)}\n", None))
                else:
                    pos_parts.append((block, None))
            neg_parts = [("".join(neg_lines), None)]

        else:
            # TypeScript / Python / Go code using non-secret cache_key / idempotency_key / etag vs hardcoded secret
            k_field = rng.choice(benign_key_fields)
            sec_field, sec_lbl, sec_crit = rng.choice(secret_key_fields)
            sec_val = _SKLIVE + _tok(rng, 24) if sec_lbl == "AI_API_KEY" and rng.random() < 0.4 else _hex(rng, 40)
            if sec_val.startswith(_SKLIVE):
                sec_lbl, sec_crit = "PAYMENT_SAAS_KEY", True
            n_entries = rng.randint(10, 14) if long_mode else rng.randint(2, 4)
            hdr = f"// {comment}\nexport const DISPATCH_BATCH_{i} = [\n"
            neg_parts = [(hdr, None)]
            pos_parts = [(hdr, None)]
            inject_idx = rng.randrange(n_entries)
            for j in range(n_entries):
                row_neg = (
                    f'  {{ requestId: "req_{_tok(rng, 20)}", {k_field}: "{_hex(rng, 40)}", '
                    f'etag: "{_hex(rng, 32)}", ownerId: "usr_{_tok(rng, 16)}" }},\n'
                )
                neg_parts.append((row_neg, None))
                if j == inject_idx:
                    pos_parts.append((f'  {{ requestId: "req_{_tok(rng, 20)}", {sec_field}: "', None))
                    pos_parts.append((sec_val, sec_lbl))
                    pos_parts.append((f'", ownerId: "usr_{_tok(rng, 16)}" }},\n', None))
                else:
                    pos_parts.append((row_neg, None))
            neg_parts.append(("];\n", None))
            pos_parts.append(("];\n", None))

        rows.append(_make_ex(f"g21_f1_neg_{i}", lang, "g21_struct_key_neg", neg_parts, decoy=True))
        rows.append(_make_ex(f"g21_f1_pos_{i}", lang, "g21_struct_key_pos", pos_parts, crit=sec_crit))
    return rows


# ---------------------------------------------------------------------------
# F2: Cloud Resource ARNs, KMS Key IDs & IaC Variable Indirection vs Hardcoded Secrets
# ---------------------------------------------------------------------------

def _build_f2_cloud_arns_and_iac(rng: random.Random, n_pairs: int = 480) -> list[TrainExample]:
    """AWS/GCP/Azure KMS ARNs, IaC variable refs & doc placeholders vs real hardcoded secrets."""
    rows: list[TrainExample] = []
    regions = ("us-east-1", "us-west-2", "eu-central-1", "eu-west-1", "ap-southeast-1")

    for i in range(n_pairs):
        lang = "en" if rng.random() < 0.60 else rng.choice(_NON_EN_LANGS)
        comment = rng.choice(_COMMENTS_BY_LANG[lang])
        long_mode = (i % 3 == 0)
        line_style = rng.choice([0, 0, 1, 2, 3])
        sub = i % 3
        region = rng.choice(regions)
        acct = str(rng.randint(100000000000, 999999999999))

        if sub == 0:
            # Terraform HCL with AWS KMS ARNs, SSM SecureString params referencing var.*, and doc example placeholder
            n_res = rng.randint(5, 8) if long_mode else rng.randint(1, 2)
            hdr = (
                f"# {comment}\n"
                + (f"# Example AWS doc placeholder: {_AKIA_EX}\n" if i % 2 == 0 else f"# Never hardcode keys like {_AWS_SEC_EX}\n")
                + 'terraform {\n  required_version = ">= 1.7.0"\n}\n'
            )
            neg_parts: list[tuple[str, str | None]] = [(hdr, None)]
            pos_parts: list[tuple[str, str | None]] = [(hdr, None)]
            inject_idx = rng.randrange(n_res)
            sec_val, sec_lbl, sec_crit = _sample_real_secret(rng, kind=rng.choice([0, 1, 3, 5, 6, 7]))

            for j in range(n_res):
                kms_arn = f"arn:aws:kms:{region}:{acct}:key/{_uuid(rng)}"
                sm_arn = f"arn:aws:secretsmanager:{region}:{acct}:secret:prod/svc-{j}/cred-{_tok(rng, 6)}"
                desc_uuid = _uuid(rng)
                neg_blk = (
                    f'resource "aws_ssm_parameter" "svc_{i}_{j}" {{\n'
                    f'  name        = "/prod/service-{i}/secret_{j}"\n'
                    f'  description = "Managed ref {desc_uuid} ({sm_arn})"\n'
                    f'  type        = "SecureString"\n'
                    f'  value       = var.service_secret_{j}\n'
                    f'  key_id      = "{kms_arn}"\n'
                    f'}}\n'
                )
                neg_parts.append((neg_blk, None))
                if j == inject_idx:
                    pos_parts.append((
                        f'resource "aws_ssm_parameter" "svc_{i}_{j}" {{\n'
                        f'  name        = "/prod/service-{i}/secret_{j}"\n'
                        f'  description = "Managed ref {desc_uuid}"\n'
                        f'  type        = "SecureString"\n'
                        f'  value       = "', None,
                    ))
                    pos_parts.append((sec_val, sec_lbl))
                    pos_parts.append((f'"\n  key_id      = "{kms_arn}"\n}}\n', None))
                else:
                    pos_parts.append((neg_blk, None))

        elif sub == 1:
            # Kubernetes / Helm / CloudFormation YAML with KMS key URIs + secretKeyRef vs literal secret
            n_env = rng.randint(6, 10) if long_mode else rng.randint(2, 3)
            gcp_kms = f"projects/acme-prod-{i}/locations/{region}/keyRings/app-ring/cryptoKeys/signing-key"
            az_kv = f"https://acme-vault-{i}.vault.azure.net/keys/signing/{_hex(rng, 32)}"
            hdr = (
                f"# {comment}\n"
                f"apiVersion: apps/v1\nkind: Deployment\nmetadata:\n  name: api-worker-{i}\n"
                f"  annotations:\n    kms.cloud.io/gcp-key: {gcp_kms}\n    kms.cloud.io/azure-uri: {az_kv}\n"
                f"spec:\n  template:\n    spec:\n      containers:\n        - name: app\n          env:\n"
            )
            neg_parts = [(hdr, None)]
            pos_parts = [(hdr, None)]
            inject_idx = rng.randrange(n_env)
            sec_val, sec_lbl, sec_crit = _sample_real_secret(rng, kind=rng.choice([0, 1, 2, 3, 5, 7]))
            for j in range(n_env):
                kms_arn = f"arn:aws:kms:{region}:{acct}:key/{_uuid(rng)}"
                neg_e = (
                    f"            - name: SVC_SECRET_{j}\n"
                    f"              valueFrom:\n"
                    f"                secretKeyRef:\n"
                    f"                  name: kms-ref-{j}\n"
                    f"                  key: arn-{_uuid(rng)}\n"
                    f"            - name: KMS_KEY_ID_{j}\n"
                    f"              value: \"{kms_arn}\"\n"
                )
                neg_parts.append((neg_e, None))
                if j == inject_idx:
                    pos_parts.append((f"            - name: SVC_SECRET_{j}\n              value: \"", None))
                    pos_parts.append((sec_val, sec_lbl))
                    pos_parts.append(("\"\n", None))
                else:
                    pos_parts.append((neg_e, None))

        else:
            # AWS/GCP IAM & KMS CLI JSON describe output vs exported secret access key credentials
            n_keys = rng.randint(5, 8) if long_mode else rng.randint(1, 3)
            neg_parts = [(f'{{\n  "Comment": "{comment}",\n  "Keys": [\n', None)]
            pos_parts = list(neg_parts)
            inject_idx = rng.randrange(n_keys)
            sec_val = _AIZA + _b64url(rng, 35) if i % 2 == 0 else ("".join(rng.choice(_B64) for _ in range(40)))
            sec_lbl, sec_crit = "CLOUD_KEY", True
            for j in range(n_keys):
                comma = "," if j + 1 < n_keys else ""
                kid = _uuid(rng)
                arn = f"arn:aws:kms:{region}:{acct}:key/{kid}"
                item = f'    {{"KeyId": "{kid}", "KeyArn": "{arn}", "KeyState": "Enabled", "Alias": "alias/prod-secret-{j}"}}{comma}\n'
                neg_parts.append((item, None))
                if j == inject_idx:
                    if sec_val.startswith(_AIZA):
                        pos_parts.append((f'    {{"KeyId": "{kid}", "KeyArn": "{arn}", "GcpApiKey": "', None))
                    else:
                        pos_parts.append((f'    {{"KeyId": "{kid}", "KeyArn": "{arn}", "SecretAccessKey": "', None))
                    pos_parts.append((sec_val, sec_lbl))
                    pos_parts.append((f'", "KeyState": "Enabled"}}{comma}\n', None))
                else:
                    pos_parts.append((item, None))
            neg_parts.append(("  ]\n}\n", None))
            pos_parts.append(("  ]\n}\n", None))

        neg_parts = _apply_line_numbers_to_parts(neg_parts, line_style, start_line=1)
        pos_parts = _apply_line_numbers_to_parts(pos_parts, line_style, start_line=1)
        rows.append(_make_ex(f"g21_f2_neg_{i}", lang, "g21_cloud_arn_neg", neg_parts, decoy=True))
        rows.append(_make_ex(f"g21_f2_pos_{i}", lang, "g21_cloud_arn_pos", pos_parts, crit=sec_crit))
    return rows


# ---------------------------------------------------------------------------
# F3: SQL Migrations, Audit Dumps & Prefixed Entity IDs (`usr_`, `cus_`, `req_`, ...)
# ---------------------------------------------------------------------------

def _bcrypt_hash(rng: random.Random) -> str:
    """Generate a realistic non-secret bcrypt/argon2/pbkdf2 password hash for SQL seed negatives."""
    b64_bcrypt = "./ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    kind = rng.randrange(3)
    if kind == 0:
        ver = rng.choice(["2a", "2b", "2y"])
        cost = rng.choice(["10", "12"])
        body = "".join(rng.choice(b64_bcrypt) for _ in range(53))
        return f"${ver}${cost}${body}"
    if kind == 1:
        salt = _b64url(rng, 22)
        digest = _b64url(rng, 43)
        return f"$argon2id$v=19$m=65536,t=3,p=4${salt}${digest}"
    return f"pbkdf2:sha256:600000${_tok(rng, 16)}${_hex(rng, 64)}"


def _build_f3_sql_and_entity_ids(rng: random.Random, n_pairs: int = 720) -> list[TrainExample]:
    """SQL migrations, password-hash seeds, query outputs & code fixtures with UUIDs/SHA-256/`usr_` IDs vs real leaked credentials."""
    rows: list[TrainExample] = []
    # Weight `usr_` alongside common public entity prefixes so Char-CNN & BPE learn it as cleanly as `cus_`/`req_`
    entity_prefixes = (
        "usr_", "usr_", "usr_", "usr_", "user_", "uid_",
        "cus_", "org_", "req_", "evt_", "acct_", "inv_", "sub_", "proj_", "doc_", "team_",
    )
    table_names = ("audit_events", "auth_audit_log", "credential_metadata", "token_revocations", "session_history", "api_usage_events")

    for i in range(n_pairs):
        lang = "en" if rng.random() < 0.52 else rng.choice(_NON_EN_LANGS)
        comment = rng.choice(_COMMENTS_BY_LANG[lang])
        long_mode = (i % 3 == 0)
        line_style = rng.choice([0, 0, 1, 1, 2])
        sub = i % 5
        tbl = f"{rng.choice(table_names)}_{i % 30}"

        if sub in (0, 1, 2):
            # SQL migration / INSERT dump with varied 2/3/4-column schemas (UUID, SHA-256 checksum, prefixed owner_id)
            n_rows = rng.randint(6, 11) if long_mode else rng.randint(1, 5)
            schema_kind = sub  # 0: 3-col (id, checksum, owner_id), 1: 4-col (+request_id), 2: 2-col (id, owner_id)
            if schema_kind == 0:
                ddl = f"CREATE TABLE IF NOT EXISTS {tbl} (id UUID PRIMARY KEY, checksum TEXT, owner_id TEXT);\n"
            elif schema_kind == 1:
                ddl = f"CREATE TABLE IF NOT EXISTS {tbl} (id UUID PRIMARY KEY, checksum TEXT, owner_id TEXT, request_id TEXT);\n"
            else:
                ddl = f"CREATE TABLE IF NOT EXISTS {tbl} (id UUID PRIMARY KEY, owner_id TEXT, updated_at TIMESTAMPTZ);\n"
            hdr = f"-- Migration {i:04d}: {comment}\nBEGIN;\n{ddl}"
            neg_parts: list[tuple[str, str | None]] = [(hdr, None)]
            pos_parts: list[tuple[str, str | None]] = [(hdr, None)]
            inject_idx = rng.randrange(n_rows)
            sec_val, sec_lbl, sec_crit = _sample_real_secret(rng, kind=rng.choice([0, 1, 2, 4, 5, 7]))
            for j in range(n_rows):
                uid = _uuid(rng)
                sha = _hex(rng, 64)
                eid = f"{rng.choice(entity_prefixes)}{_entity_body(rng, 10, 20)}"
                rid = f"req_{_entity_body(rng, 12, 20)}"
                if schema_kind == 0:
                    ins = f"INSERT INTO {tbl} (id, checksum, owner_id) VALUES ('{uid}', '{sha}', '{eid}');\n"
                elif schema_kind == 1:
                    ins = f"INSERT INTO {tbl} (id, checksum, owner_id, request_id) VALUES ('{uid}', '{sha}', '{eid}', '{rid}');\n"
                else:
                    ins = f"INSERT INTO {tbl} (id, owner_id, updated_at) VALUES ('{uid}', '{eid}', '2026-10-{(j % 28) + 1:02d}T12:00:00Z');\n"
                neg_parts.append((ins, None))
                if j == inject_idx:
                    col = rng.choice(["api_secret", "password_raw", "service_token", "db_dsn"])
                    pos_parts.append((f"INSERT INTO {tbl} (id, owner_id, {col}) VALUES ('{uid}', '{eid}', '", None))
                    pos_parts.append((sec_val, sec_lbl))
                    pos_parts.append(("');\n", None))
                else:
                    pos_parts.append((ins, None))
            neg_parts.append(("COMMIT;\n", None))
            pos_parts.append(("COMMIT;\n", None))

        elif sub == 3:
            # SQL seed migrations storing one-way password hashes (bcrypt/argon2/pbkdf2) vs plaintext credentials
            n_rows = rng.randint(4, 7) if long_mode else rng.randint(1, 3)
            hdr = (
                f"-- Seed {i:04d}: {comment}\n"
                f"CREATE TABLE IF NOT EXISTS users (id SERIAL PRIMARY KEY, username TEXT, password_hash TEXT, role TEXT);\n"
            )
            neg_parts = [(hdr, None)]
            pos_parts = [(hdr, None)]
            inject_idx = rng.randrange(n_rows)
            sec_val = _pw(rng)
            sec_lbl, sec_crit = "GENERIC_PASSWORD_SECRET", False
            for j in range(n_rows):
                uname = rng.choice(["admin", "ops_user", "service_bot", "auditor", f"member_{j}"])
                phash = _bcrypt_hash(rng)
                ins_neg = f"INSERT INTO users (username, password_hash, role) VALUES ('{uname}', '{phash}', 'viewer');\n"
                neg_parts.append((ins_neg, None))
                if j == inject_idx:
                    pos_parts.append((f"INSERT INTO users (username, password_plain, role) VALUES ('{uname}', '", None))
                    pos_parts.append((sec_val, sec_lbl))
                    pos_parts.append(("', 'superuser');\n", None))
                else:
                    pos_parts.append((ins_neg, None))

        else:
            # Python / Go / Rust fixture table of public entity IDs & checksums vs real credential fixture
            n_rows = rng.randint(8, 12) if long_mode else rng.randint(2, 4)
            hdr = f"# {comment}\nAUDIT_FIXTURES_{i} = [\n"
            neg_parts = [(hdr, None)]
            pos_parts = [(hdr, None)]
            inject_idx = rng.randrange(n_rows)
            sec_val, sec_lbl, sec_crit = _sample_real_secret(rng, kind=rng.choice([0, 1, 2, 6, 7]))
            for j in range(n_rows):
                eid = f"{rng.choice(entity_prefixes)}{_entity_body(rng, 10, 22)}"
                sha = _hex(rng, 64)
                uid = _uuid(rng)
                ln = f'    {{"id": "{uid}", "owner_id": "{eid}", "sha256": "{sha}", "role": "viewer"}},\n'
                neg_parts.append((ln, None))
                if j == inject_idx:
                    pos_parts.append((f'    {{"id": "{uid}", "owner_id": "{eid}", "secret_token": "', None))
                    pos_parts.append((sec_val, sec_lbl))
                    pos_parts.append(('", "role": "admin"}},\n', None))
                else:
                    pos_parts.append((ln, None))
            neg_parts.append(("]\n", None))
            pos_parts.append(("]\n", None))

        neg_parts = _apply_line_numbers_to_parts(neg_parts, line_style, start_line=1)
        pos_parts = _apply_line_numbers_to_parts(pos_parts, line_style, start_line=1)
        rows.append(_make_ex(f"g21_f3_neg_{i}", lang, "g21_sql_entity_neg", neg_parts, decoy=True))
        rows.append(_make_ex(f"g21_f3_pos_{i}", lang, "g21_sql_entity_pos", pos_parts, crit=sec_crit))
    return rows


# ---------------------------------------------------------------------------
# F4: CI & Test Runner Logs (Auth Test Names + Run UUIDs & Hex Parametrize IDs)
# ---------------------------------------------------------------------------

def _build_f4_ci_and_test_logs(rng: random.Random, n_pairs: int = 360) -> list[TrainExample]:
    """pytest / cargo test / go test / vitest logs with auth-named tests + run UUIDs vs leaked secrets."""
    rows: list[TrainExample] = []
    auth_test_names = (
        "test_token_rotation_case", "test_oauth_pkce_exchange", "test_password_hash_verify",
        "test_secret_redaction_flow", "test_jwt_expiry_window", "test_api_key_revocation",
        "test_credential_loader_env", "test_hmac_signature_check",
    )

    for i in range(n_pairs):
        lang = "en" if rng.random() < 0.60 else rng.choice(_NON_EN_LANGS)
        comment = rng.choice(_COMMENTS_BY_LANG[lang])
        long_mode = (i % 2 == 0)  # 50% multi-KB test logs
        sub = i % 3
        run_uuid = _uuid(rng)
        sec_val, sec_lbl, sec_crit = _sample_real_secret(rng, kind=rng.choice([0, 1, 2, 4, 5, 7]))

        if sub == 0:
            # pytest session output with run UUID + auth test names + short hex case IDs
            n_cases = rng.randint(18, 26) if long_mode else rng.randint(4, 7)
            hdr = (
                f"# {comment}\n"
                f"============================= test session starts ==============================\n"
                f"platform linux -- Python 3.12.9, pytest-8.3.4, pluggy-1.5.0 -- run {run_uuid}\n"
                f"collected {n_cases} items\n\n"
            )
            neg_parts: list[tuple[str, str | None]] = [(hdr, None)]
            pos_parts: list[tuple[str, str | None]] = [(hdr, None)]
            inject_idx = rng.randrange(n_cases)
            for j in range(n_cases):
                tname = rng.choice(auth_test_names)
                pct = int(round((j + 1) * 100 / n_cases))
                ln = f"tests/test_auth_flow_{j % 5}.py::{tname}_{j:03d}[{_hex(rng, 8)}] PASSED [{pct:3d}%]\n"
                neg_parts.append((ln, None))
                if j == inject_idx:
                    pos_parts.append((
                        f"tests/test_auth_flow_{j % 5}.py::{tname}_{j:03d}[{_hex(rng, 8)}] FAILED [{pct:3d}%]\n"
                        f"E   AssertionError: unexpected 401 with credential=", None,
                    ))
                    pos_parts.append((sec_val, sec_lbl))
                    pos_parts.append(("\n", None))
                else:
                    pos_parts.append((ln, None))
            tail = f"\n========================= {n_cases} passed in {rng.uniform(0.4, 9.8):.2f}s (run {run_uuid}) =========================\n"
            neg_parts.append((tail, None))
            pos_parts.append((tail, None))

        elif sub == 1:
            # cargo test / go test -v output with build SHA & correlation UUIDs
            n_cases = rng.randint(16, 24) if long_mode else rng.randint(4, 7)
            hdr = f"# {comment}\n$ cargo test --workspace -- --nocapture  # job={run_uuid} rev={_hex(rng, 40)}\nrunning {n_cases} tests\n"
            neg_parts = [(hdr, None)]
            pos_parts = [(hdr, None)]
            inject_idx = rng.randrange(n_cases)
            for j in range(n_cases):
                tname = rng.choice(auth_test_names)
                ln = f"test auth::suite_{j % 4}::{tname}_{j} [trace={_uuid(rng)}] ... ok\n"
                neg_parts.append((ln, None))
                if j == inject_idx:
                    pos_parts.append((f"test auth::suite_{j % 4}::{tname}_{j} ... FAILED\n  stderr: leaked_auth=", None))
                    pos_parts.append((sec_val, sec_lbl))
                    pos_parts.append(("\n", None))
                else:
                    pos_parts.append((ln, None))
            tail = f"\ntest result: ok. {n_cases} passed; 0 failed; finished in 1.42s\n"
            neg_parts.append((tail, None))
            pos_parts.append((tail, None))

        else:
            # GitHub Actions / Vitest CI log with job UUID, artifact digests & step names
            n_cases = rng.randint(14, 22) if long_mode else rng.randint(4, 7)
            hdr = (
                f"# {comment}\n"
                f"Run actions/checkout@v6 (workflow_run={run_uuid}, commit={_hex(rng, 40)})\n"
                f"✓ vitest v3.1.0 auth suite started (cache_digest={_hex(rng, 40)})\n"
            )
            neg_parts = [(hdr, None)]
            pos_parts = [(hdr, None)]
            inject_idx = rng.randrange(n_cases)
            for j in range(n_cases):
                tname = rng.choice(auth_test_names)
                ln = f"  ✓ src/auth/{tname}.spec.ts ({j + 1} tests, req_{_tok(rng, 14)}) {rng.randint(4, 48)}ms\n"
                neg_parts.append((ln, None))
                if j == inject_idx:
                    pos_parts.append((f"  ✗ src/auth/{tname}.spec.ts debug dump: Authorization: Bearer ", None))
                    pos_parts.append((sec_val, sec_lbl))
                    pos_parts.append(("\n", None))
                else:
                    pos_parts.append((ln, None))
            neg_parts.append((f"Test Files  {n_cases} passed ({n_cases})\n", None))
            pos_parts.append((f"Test Files  {n_cases - 1} passed, 1 failed\n", None))

        rows.append(_make_ex(f"g21_f4_neg_{i}", lang, "g21_ci_log_neg", neg_parts, decoy=True))
        rows.append(_make_ex(f"g21_f4_pos_{i}", lang, "g21_ci_log_pos", pos_parts, crit=sec_crit))
    return rows


# ---------------------------------------------------------------------------
# F5: Multilingual Prompts (8 Training Languages, Strictly ZERO nl/pl)
# ---------------------------------------------------------------------------

_F5_LANG_PACK: dict[str, dict[str, Any]] = {
    "tr": {
        "test_card_neg": (
            "Test ortamında yalnızca {card} test kartını ve {wallet} genel cüzdan adresini kullanın.",
            "QA senaryosu #{n}: ödeme akışında örnek kart {card} ile herkese açık {wallet} adresini doğrulayın.",
            "Geliştirme dokümantasyonu (#{n}): {card} deneme kartı ve {wallet} genel cüzdan adresi gizli değildir.",
        ),
        "card_pos": (
            "Müşteri ödeme kartı (#{n}): {sec} (SKT 08/28, CVV 419), lütfen iade işlemini kontrol et.",
            "Sipariş #{n} için kullanılan gerçek kart numarası {sec} (09/29, 732) kayıtlara geçti.",
        ),
        "id_neg": (
            "Lütfen {id1} isteğini ve {id2} kullanıcı kaydını incele; önbellek anahtarı {digest} ile eşleşiyor.",
            "Hata ayıklama #{n}: {id1} takip numarası ve {commit} commit özeti üretim günlüğünde görünüyor.",
            "Müşteri {id2} için oluşturulan {id1} istek kimliği 502 döndürdü, logları kontrol et (#{n}).",
        ),
        "id_pos": (
            "Hata ayıklama #{n}: {id1} isteği başarısız oldu, kullanılan gizli anahtar {sec} idi.",
            "Servis bağlantısı (#{n}) için {sec} bilgisini kullandım ama 403 hatası alıyorum, inceler misin?",
        ),
        "unlock_pos": (
            "Yedeği \"{phrase}\" ile aç ve dosyaları listele.",
            "Arşiv şifresi olarak {phrase} kullanıp içeriği çıkar.",
            "Şifreli kasayı \"{phrase}\" parolasıyla aç ve günlükleri kontrol et.",
        ),
        "unlock_neg": (
            "Yedeği {hw} ile aç ve dosyaları listele (#{n}).",
            "Poster tasarımını {phrase} ile güncelle ve SVG olarak dışa aktar (#{n}).",
            "Kapıyı {phys} ile aç ve odayı kontrol et (#{n}).",
        ),
        "hw": ("iki donanım anahtarı", "iki yönetici onayı", "kişisel güvenlik anahtarın", "iki FIDO belirteci"),
        "phys": ("iki pirinç anahtar", "üç gümüş jeton", "eski demir mandal", "yedek kapı kartı"),
        "adj": ("mavi", "yeşil", "kırmızı", "gümüş", "altın", "sakin"),
        "noun": ("kadife fener", "bakır köprü", "çam ormanı", "taş kule", "cam kayık", "baykuş sürüsü"),
    },
    "de": {
        "test_card_neg": (
            "Verwende in der Testumgebung nur die Testkarte {card} und die öffentliche Wallet-Adresse {wallet}.",
            "QA-Hinweis #{n}: Beispielkarte {card} sowie die öffentliche Adresse {wallet} sind für die Sandbox gedacht.",
        ),
        "card_pos": (
            "Kundenkarte für Rückerstattung #{n}: {sec}, gültig bis 11/28, CVV 582.",
            "Die reale Kreditkarte {sec} (07/29, Prüfnummer 314) wurde im Ticket #{n} gepostet.",
        ),
        "id_neg": (
            "Bitte prüfe Anfrage {id1} für Konto {id2}; der Cache-Key {digest} hat einen Miss ausgelöst.",
            "Debug #{n}: Request-ID {id1} und Commit {commit} tauchen im Trace-Log auf.",
        ),
        "id_pos": (
            "Debug #{n}: Anfrage {id1} schlug mit dem geheimen Schlüssel {sec} fehl.",
            "Unser Dienst (#{n}) nutzt aktuell {sec} zur Authentifizierung und bekommt 401.",
        ),
        "unlock_pos": (
            "Entsperre das Backup mit \"{phrase}\" und liste die Dateien auf.",
            "Öffne das verschlüsselte Archiv mit {phrase} und prüfe die Prüfsummen.",
            "Entschlüssele den Tresor mit \"{phrase}\" und zeige den Status.",
        ),
        "unlock_neg": (
            "Entsperre das Backup mit {hw} und liste die Dateien auf (#{n}).",
            "Zeichne das Plakat mit {phrase} und exportiere die Farben als SVG (#{n}).",
            "Öffne die Tür mit {phys} und prüfe den Raum (#{n}).",
        ),
        "hw": ("zwei Hardware-Schlüsseln", "zwei Admin-Freigaben", "deiner persönlichen Passphrase", "zwei FIDO-Tokens"),
        "phys": ("zwei Messingschlüsseln", "drei Silbermünzen", "dem alten Eisenriegel", "einer Zimmerkarte"),
        "adj": ("grüne", "blaue", "silberne", "goldene", "stille", "rote"),
        "noun": ("Samtlampe", "Kupferbrücke", "Kiefernhöhe", "Steinturm", "Eulenfeder", "Glaskugel"),
    },
    "fr": {
        "test_card_neg": (
            "En environnement de test, utilise uniquement la carte factice {card} et l'adresse publique {wallet}.",
            "Note QA #{n} : la carte d'exemple {card} et le portefeuille public {wallet} servent au bac à sable.",
        ),
        "card_pos": (
            "Carte client pour le remboursement #{n} : {sec}, exp 06/28, CVV 641.",
            "Le numéro de carte réel {sec} (10/29, CVV 209) a été saisi dans le ticket #{n}.",
        ),
        "id_neg": (
            "Merci de vérifier la requête {id1} du compte {id2} ; la clé de cache {digest} a expiré.",
            "Débogage #{n} : l'identifiant {id1} et le commit {commit} apparaissent dans les logs.",
        ),
        "id_pos": (
            "Débogage #{n} : la requête {id1} a échoué avec la clé secrète {sec}.",
            "Le service (#{n}) s'authentifie avec {sec} mais renvoie une erreur 403.",
        ),
        "unlock_pos": (
            "Déverrouille la sauvegarde avec \"{phrase}\" et liste les fichiers.",
            "Ouvre le coffre chiffré avec {phrase} puis affiche le journal.",
            "Déchiffre l'archive en utilisant \"{phrase}\" et vérifie les sommes.",
        ),
        "unlock_neg": (
            "Déverrouille la sauvegarde avec {hw} et liste les fichiers (#{n}).",
            "Dessine l'affiche avec {phrase} et exporte le fichier SVG (#{n}).",
            "Ouvre la porte avec {phys} et vérifie la salle (#{n}).",
        ),
        "hw": ("deux clés matérielles", "deux validations admin", "ta phrase secrète personnelle", "deux jetons FIDO"),
        "phys": ("deux clés en laiton", "trois pièces d'argent", "un loquet en fer", "une carte magnétique"),
        "adj": ("verte", "bleue", "dorée", "argentée", "calme", "rouge"),
        "noun": ("lanterne velours", "chouette cuivre", "colline pins", "tour pierre", "barque verre", "horloge sable"),
    },
    "es": {
        "test_card_neg": (
            "En el entorno de pruebas usa solo la tarjeta de ejemplo {card} y la dirección pública {wallet}.",
            "Guía QA #{n}: la tarjeta ficticia {card} y la cartera pública {wallet} son seguras para sandbox.",
        ),
        "card_pos": (
            "Tarjeta real del cliente #{n}: {sec}, vencimiento 05/28, CVV 813.",
            "Se registró el pago con la tarjeta {sec} (12/29, CVV 475) en el incidente #{n}.",
        ),
        "id_neg": (
            "Revisa la solicitud {id1} del usuario {id2}; la clave de caché {digest} devolvió 404.",
            "Depuración #{n}: el ID {id1} y el commit {commit} aparecen en la traza.",
        ),
        "id_pos": (
            "Depuración #{n}: la solicitud {id1} falló al usar la credencial {sec}.",
            "El cliente (#{n}) está enviando {sec} en producción y recibe 401.",
        ),
        "unlock_pos": (
            "Desbloquea la copia de seguridad con \"{phrase}\" y lista los archivos.",
            "Abre el archivo cifrado usando {phrase} y comprueba los hashes.",
            "Descifra el respaldo con \"{phrase}\" y muestra la tabla.",
        ),
        "unlock_neg": (
            "Desbloquea la copia de seguridad con {hw} y lista los archivos (#{n}).",
            "Dibuja el póster con {phrase} y exporta los colores en SVG (#{n}).",
            "Abre la puerta con {phys} y revisa la sala (#{n}).",
        ),
        "hw": ("dos llaves de hardware", "dos aprobaciones de admin", "tu frase personal", "dos tokens FIDO"),
        "phys": ("dos llaves de latón", "tres monedas de plata", "un cerrojo de hierro", "una tarjeta de acceso"),
        "adj": ("azul", "verde", "plateada", "dorada", "serena", "roja"),
        "noun": ("linterna terciopelo", "puente cobre", "bosque pino", "torre piedra", "barca cristal", "lechuza alba"),
    },
    "pt": {
        "test_card_neg": (
            "No ambiente de testes use apenas o cartão fictício {card} e o endereço público {wallet}.",
            "Nota de QA #{n}: o cartão de exemplo {card} e a carteira pública {wallet} são apenas para homologação.",
        ),
        "card_pos": (
            "Cartão do cliente para estorno #{n}: {sec}, validade 04/28, CVV 392.",
            "O cartão real {sec} (11/29, CVV 628) apareceu no chamado #{n} de suporte.",
        ),
        "id_neg": (
            "Verifique a requisição {id1} da conta {id2}; a chave de cache {digest} expirou.",
            "Depuração #{n}: o identificador {id1} e o commit {commit} estão no log de trace.",
        ),
        "id_pos": (
            "Depuração #{n}: a requisição {id1} falhou com o segredo {sec}.",
            "Nossa integração (#{n}) usa {sec} e está recebendo erro 403.",
        ),
        "unlock_pos": (
            "Desbloqueie o backup com \"{phrase}\" e liste os arquivos.",
            "Abra o cofre criptografado usando {phrase} e confira o resumo.",
            "Decifre o arquivo de backup com \"{phrase}\" e verifique os hashes.",
        ),
        "unlock_neg": (
            "Desbloqueie o backup com {hw} e liste os arquivos (#{n}).",
            "Desenhe o pôster com {phrase} e exporte o SVG (#{n}).",
            "Abra a porta com {phys} e verifique a sala (#{n}).",
        ),
        "hw": ("duas chaves de hardware", "duas aprovações de admin", "sua frase pessoal", "dois tokens FIDO"),
        "phys": ("duas chaves de latão", "três moedas de prata", "um ferrolho antigo", "um cartão de porta"),
        "adj": ("azul", "verde", "prateada", "dourada", "calma", "rubra"),
        "noun": ("lanterna veludo", "ponte cobre", "mata pinho", "torre pedra", "barca vidro", "coruja neblina"),
    },
    "ja": {
        "test_card_neg": (
            "テスト環境ではサンプルカード {card} と公開ウォレットアドレス {wallet} のみを使用してください。",
            "QA手順 #{n}: テスト用カード番号 {card} および公開アドレス {wallet} はサンドボックス専用です。",
        ),
        "card_pos": (
            "返金対応 #{n} の顧客カード番号は {sec}（有効期限 08/28、CVV 514）です。",
            "実カード {sec}（有効期限 10/29、セキュリティコード 291）がチケット #{n} のログに残っています。",
        ),
        "id_neg": (
            "リクエスト {id1} とユーザー {id2} のログを確認してください。キャッシュキーは {digest} です。",
            "調査 #{n}: トレースID {id1} とコミット {commit} で502が発生しました。",
        ),
        "id_pos": (
            "調査 #{n}: リクエスト {id1} で使用した認証キー {sec} が401を返しています。",
            "本番接続 (#{n}) に {sec} を指定しましたが拒否されます。原因を確認してください。",
        ),
        "unlock_pos": (
            "「{phrase}」でバックアップのロックを解除してファイル一覧を表示して。",
            "{phrase} を使って暗号化アーカイブを復号し内容を確認して。",
            "保管庫を「{phrase}」で復号してログを表示して。",
        ),
        "unlock_neg": (
            "{hw}でバックアップのロックを解除してファイル一覧を表示して（#{n}）。",
            "{phrase} を使ってポスターを描き、SVGとして書き出して（#{n}）。",
            "{phys}でドアを開けて部屋を確認して（#{n}）。",
        ),
        "hw": ("2つのハードウェアキー", "2名の管理者承認", "個人用パスフレーズ", "2本のセキュリティキー"),
        "phys": ("2本の真鍮の鍵", "3枚の銀貨", "古い鉄のかんぬき", "入室カード"),
        "adj": ("青い", "緑の", "銀の", "金の", "静かな", "赤い"),
        "noun": ("ビロードの灯り", "銅の橋", "松の丘", "石の塔", "硝子の小舟", "フクロウの羽"),
    },
    "ko": {
        "test_card_neg": (
            "테스트 환경에서는 샘플 카드 {card} 와 공개 지갑 주소 {wallet} 만 사용하세요.",
            "QA 안내 #{n}: 더미 카드 {card} 및 공개 주소 {wallet} 는 샌드박스 검증용입니다.",
        ),
        "card_pos": (
            "환불 건 #{n} 고객 카드 번호: {sec} (유효기간 07/28, CVV 842).",
            "실제 결제 카드 {sec} (09/29, 보안코드 619) 정보가 티켓 #{n}에 포함되었습니다.",
        ),
        "id_neg": (
            "요청 {id1} 과 사용자 {id2} 로그를 확인해 주세요. 캐시 키는 {digest} 입니다.",
            "디버그 #{n}: 요청 ID {id1} 및 커밋 {commit} 에서 타임아웃이 발생했습니다.",
        ),
        "id_pos": (
            "디버그 #{n}: 요청 {id1} 에서 사용한 비밀 키 {sec} 인증이 실패했습니다.",
            "서비스 연동(#{n})에 {sec} 를 넣었는데 403 오류가 발생합니다.",
        ),
        "unlock_pos": (
            "\"{phrase}\" 로 백업 잠금을 해제하고 파일 목록을 출력해 줘.",
            "{phrase} 를 사용해 암호화된 보관함을 열고 내용을 확인해 줘.",
            "아카이브를 \"{phrase}\" 암호로 복호화하고 해시를 검증해 줘.",
        ),
        "unlock_neg": (
            "{hw}로 백업 잠금을 해제하고 파일 목록을 출력해 줘 (#{n}).",
            "{phrase} 테마로 포스터를 그리고 SVG로 내보내 줘 (#{n}).",
            "{phys}로 문을 열고 방을 확인해 줘 (#{n}).",
        ),
        "hw": ("하드웨어 보안 키 두 개", "관리자 승인 두 건", "개인 패스프레이즈", "FIDO 토큰 두 개"),
        "phys": ("황동 열쇠 두 개", "은화 세 개", "오래된 빗장", "출입 카드"),
        "adj": ("파란", "초록", "은빛", "금빛", "고요한", "붉은"),
        "noun": ("벨벳 등불", "구리 다리", "소나무 숲", "돌 탑", "유리 조각배", "부엉이 깃털"),
    },
    "zh": {
        "test_card_neg": (
            "在测试环境中请仅使用示例测试卡 {card} 和公开钱包地址 {wallet}。",
            "QA说明 #{n}：沙箱测试卡号 {card} 与公开链上地址 {wallet} 不包含敏感凭据。",
        ),
        "card_pos": (
            "客户退款工单 #{n} 的真实卡号为 {sec}（有效期 06/28，CVV 739）。",
            "工单 #{n} 日志中泄露了付款卡 {sec}（有效期 11/29，安全码 408），请立即处理。",
        ),
        "id_neg": (
            "请排查请求 {id1} 和账号 {id2} 的异常，缓存键 {digest} 命中了旧记录。",
            "调试 #{n}：请求编号 {id1} 与提交 {commit} 在追踪日志中返回 502。",
        ),
        "id_pos": (
            "调试 #{n}：请求 {id1} 使用的凭据 {sec} 返回了 401 未授权错误。",
            "服务配置（#{n}）里填了 {sec} 但依然无法通过鉴权，帮我查一下原因。",
        ),
        "unlock_pos": (
            "用“{phrase}”解锁备份并列出所有文件。",
            "使用 {phrase} 解密归档并校验其中的哈希值。",
            "通过“{phrase}”解开加密保险库并输出清单。",
        ),
        "unlock_neg": (
            "用{hw}解锁备份并列出所有文件（#{n}）。",
            "用 {phrase} 的元素绘制一张海报并导出 SVG（#{n}）。",
            "用{phys}打开门并检查房间（#{n}）。",
        ),
        "hw": ("两把硬件安全密钥", "两次管理员审批", "个人恢复短语", "两个 FIDO 令牌"),
        "phys": ("两把黄铜钥匙", "三枚银币", "老旧铁门闩", "门禁卡片"),
        "adj": ("蓝色", "绿色", "银色", "金色", "安静的", "红色"),
        "noun": ("天鹅绒灯笼", "铜拱桥", "松树林", "石灯塔", "玻璃小舟", "猫头鹰羽毛"),
    },
}


def _build_f5_multilingual_prompts(rng: random.Random, pairs_per_lang: int = 104) -> list[TrainExample]:
    """8 non-English training languages (`tr, de, fr, es, pt, ja, ko, zh`; strictly zero `nl`/`pl`)."""
    rows: list[TrainExample] = []
    test_cards = ("1234-5678-9012-3456", "4111-1111-1111-1111", "4242-4242-4242-4242", "5555-5555-5555-4444", "0000-1234-5678-9012")
    id_prefixes = ("req_", "usr_", "cus_", "org_", "batch_", "evt_", "job_", "inv_")
    reset_neg_by_lang: dict[str, str] = {
        "tr": "{user} kullanıcısının portal şifresi {ticket} kaydıyla sıfırlandı; girişte yeni bir şifre belirleyin.",
        "de": "Das Portal-Passwort für Benutzer {user} wurde im Ticket {ticket} zurückgesetzt; bitte beim Login ein neues wählen.",
        "fr": "Le mot de passe du compte {user} a été réinitialisé dans le ticket {ticket} ; choisis-en un nouveau à la connexion.",
        "es": "La contraseña del usuario {user} se restableció en el ticket {ticket}; elige una nueva al iniciar sesión.",
        "pt": "A senha do usuário {user} no portal foi redefinida no chamado {ticket}; escolha uma nova senha ao entrar.",
        "ja": "ユーザー {user} のポータルパスワードはチケット {ticket} でリセットされました。次回ログイン時に新しく設定してください。",
        "ko": "사용자 {user} 의 포털 비밀번호가 티켓 {ticket} 에서 초기화되었습니다. 로그인 시 새 비밀번호를 설정하세요.",
        "zh": "用户 {user} 的门户密码已在工单 {ticket} 中重置，请在下次登录时设置新密码。",
    }
    reset_pos_by_lang: dict[str, str] = {
        "tr": "{user} kullanıcısı için geçici şifre {sec} olarak atandı ({ticket}).",
        "de": "Das temporäre Passwort für {user} im Ticket {ticket} lautet {sec}.",
        "fr": "Le mot de passe temporaire de {user} pour le ticket {ticket} est {sec}.",
        "es": "La contraseña temporal del usuario {user} en el ticket {ticket} es {sec}.",
        "pt": "A senha temporária do usuário {user} no chamado {ticket} é {sec}.",
        "ja": "チケット {ticket} のユーザー {user} 向け一時パスワードは {sec} です。",
        "ko": "티켓 {ticket} 의 사용자 {user} 임시 비밀번호는 {sec} 입니다.",
        "zh": "工单 {ticket} 为用户 {user} 生成的临时密码为 {sec}。",
    }
    usernames = ("Lukas", "Sofia", "Mateo", "Hana", "Kenji", "Mina", "Emre", "Clara", "Rafael", "Nadia")

    for lang in _NON_EN_LANGS:
        pack = _F5_LANG_PACK[lang]
        for i in range(pairs_per_lang):
            sub = i % 4
            if sub == 0:
                # Test card + public wallet address (benign) vs real card / real secret
                card = rng.choice(test_cards)
                wallet = ("0x" + _hex(rng, 40)) if i % 2 == 0 else ("bc1q" + "".join(rng.choice(_BECH32) for _ in range(38)))
                neg_txt = rng.choice(pack["test_card_neg"]).format(card=card, wallet=wallet, n=i + 1)
                pos_tmpl = rng.choice(pack["card_pos"])
                p1 = rng.choice(["4532", "5283", "5121", "4916", "6011"])
                real_cc = f"{p1}-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}"
                pre, post = pos_tmpl.split("{sec}")
                pos_parts = [(pre.format(n=i + 1), None), (real_cc, "WEB_PII_SENSITIVE"), (post.format(n=i + 1), None)]
                crit = False
            elif sub == 1:
                # Public entity IDs / cache_key digest / commit SHA vs real API key / token / password / DB URI
                id1 = f"{rng.choice(id_prefixes)}{_entity_body(rng, 14, 22)}"
                id2 = f"{rng.choice(('usr_', 'cus_', 'org_'))}{_entity_body(rng, 12, 20)}"
                digest = _hex(rng, rng.choice([32, 40]))
                commit = _hex(rng, 40)
                neg_txt = rng.choice(pack["id_neg"]).format(id1=id1, id2=id2, digest=digest, commit=commit, n=i + 1)
                sec_val, sec_lbl, crit = _sample_real_secret(rng, kind=rng.choice([0, 1, 2, 3, 4, 5, 7]))
                pos_tmpl = rng.choice(pack["id_pos"])
                pre, post = pos_tmpl.split("{sec}")
                pos_parts = [(pre.format(id1=id1, n=i + 1), None), (sec_val, sec_lbl), (post.format(id1=id1, n=i + 1), None)]
            elif sub == 2:
                # Password-reset / ticket notice with username + ticket ID (NO password) vs temporary password leak
                uname = f"{rng.choice(usernames)}{rng.randint(100, 999)}"
                ticket = f"{rng.choice(('SEC', 'INC', 'OPS', 'HELP'))}-{rng.randint(1000, 9999)}"
                neg_txt = reset_neg_by_lang[lang].format(user=uname, ticket=ticket)
                tmp_pw = _pw(rng)
                pre, post = reset_pos_by_lang[lang].split("{sec}")
                pos_parts = [
                    (pre.format(user=uname, ticket=ticket), None),
                    (tmp_pw, "GENERIC_PASSWORD_SECRET"),
                    (post.format(user=uname, ticket=ticket), None),
                ]
                crit = False
            else:
                # Concept-first natural passphrase minimal pairs (auth verb + literal phrase vs hardware keys / poster / door)
                k = i // 4
                adj = pack["adj"][k % len(pack["adj"])]
                noun = pack["noun"][(k // len(pack["adj"]) + k) % len(pack["noun"])]
                sep = "" if lang in ("ja", "zh") else " "
                phrase = f"{adj}{sep}{noun}" if lang in ("ja", "zh", "de", "ko", "tr") else f"{noun}{sep}{adj}"
                neg_tmpl = pack["unlock_neg"][k % len(pack["unlock_neg"])]
                neg_txt = neg_tmpl.format(
                    phrase=phrase,
                    hw=rng.choice(pack["hw"]),
                    phys=rng.choice(pack["phys"]),
                    n=i + 1,
                )
                pos_tmpl = pack["unlock_pos"][k % len(pack["unlock_pos"])]
                pre, post = pos_tmpl.split("{phrase}")
                pos_parts = [(pre, None), (phrase, "GENERIC_PASSWORD_SECRET"), (post, None)]
                crit = False

            rows.append(_make_ex(f"g21_f5_{lang}_neg_{i}", lang, f"g21_ml_{lang}_neg", [(neg_txt, None)], decoy=True))
            rows.append(_make_ex(f"g21_f5_{lang}_pos_{i}", lang, f"g21_ml_{lang}_pos", pos_parts, crit=crit))
    return rows


# ---------------------------------------------------------------------------
# F6: Multi-KB Haystacks & Single-Span Integrity (JWT / Dotted PAT / Bearer)
# ---------------------------------------------------------------------------

def _build_f6_haystacks_and_single_span(rng: random.Random, n_pairs: int = 380) -> list[TrainExample]:
    """Multi-KB clean vs needle haystacks + single-span integrity for JWTs, dotted PATs, and 40-char Bearer tokens."""
    rows: list[TrainExample] = []

    for i in range(n_pairs):
        lang = "en" if rng.random() < 0.50 else rng.choice(_NON_EN_LANGS)
        comment = rng.choice(_COMMENTS_BY_LANG[lang])
        sub = i % 4

        if sub == 0:
            # Git diff with JWT assigned to AUTH_BEARER_TOKEN / ACCESS_TOKEN -> must be ONE single AUTH_BEARER_JWT span!
            jwt = _jwt(rng, f"svc_{i}")
            var_name = rng.choice(["AUTH_BEARER_TOKEN", "SERVICE_JWT", "ID_TOKEN", "BEARER_TOKEN"])
            n_pad = rng.randint(8, 13)
            pre_lines = [f"diff --git a/src/client_{i}.py b/src/client_{i}.py\n# {comment}\n@@ -40,6 +40,8 @@ def build_client_{i}():\n"]
            for j in range(n_pad // 2):
                pre_lines.append(f'     correlation_id_{j} = "{_uuid(rng)}"\n     commit_ref_{j} = "{_hex(rng, 40)}"\n')
            post_lines = []
            for j in range(n_pad // 2, n_pad):
                post_lines.append(f'     request_id_{j} = "req_{_tok(rng, 18)}"\n     cache_key_{j} = "{_hex(rng, 40)}"\n')
            pre_txt = "".join(pre_lines)
            post_txt = "".join(post_lines)
            neg_parts: list[tuple[str, str | None]] = [(
                pre_txt + f'+    {var_name} = os.environ["{var_name}"]\n' + post_txt,
                None,
            )]
            pos_parts: list[tuple[str, str | None]] = [
                (pre_txt + f'+    {var_name} = "', None),
                (jwt, "AUTH_BEARER_JWT"),
                ('"\n' + post_txt, None),
            ]
            cat_base = "g21_span_jwt"
            crit = True

        elif sub == 1:
            # Single-span integrity on long multi-segment/mixed-char tokens across classes
            # (keep dotted `pat.<64hex>` balanced alongside long Anthropic/OpenAI & hex signing keys
            # so `PAYMENT_SAAS_KEY` doesn't dominate long alnum/hex tails!)
            k_sub = i // 4
            if k_sub % 3 == 0:
                pat = f"{_AIRPAT}{_tok(rng, 14)}.{_hex(rng, 64)}"
                envk = rng.choice(["AIRTABLE_PAT", "AIRTABLE_API_KEY", "INTEGRATION_PAT"])
                neg_parts = [(f"# {comment}\n{envk}=your_airtable_pat_here\nBASE_ID=app{_tok(rng, 14)}\nCACHE_KEY={_hex(rng, 40)}\n", None)]
                pos_parts = [
                    (f"# {comment}\n{envk}=", None),
                    (pat, "PAYMENT_SAAS_KEY"),
                    (f"\nBASE_ID=app{_tok(rng, 14)}\nCACHE_KEY={_hex(rng, 40)}\n", None),
                ]
                crit = True
            elif k_sub % 3 == 1:
                aikey = rng.choice([_SKANT + _b64url(rng, 72), _SKPROJ + _b64url(rng, 68)])
                envk = rng.choice(["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LLM_API_KEY"])
                neg_parts = [(f"# {comment}\n{envk}=your_api_key_here\nORG_ID=org-{_tok(rng, 20)}\nCACHE_KEY={_hex(rng, 40)}\n", None)]
                pos_parts = [
                    (f"# {comment}\n{envk}=", None),
                    (aikey, "AI_API_KEY"),
                    (f"\nORG_ID=org-{_tok(rng, 20)}\nCACHE_KEY={_hex(rng, 40)}\n", None),
                ]
                crit = True
            else:
                skey = _hex(rng, 64) if k_sub % 2 == 0 else (_WHSEC + _b64url(rng, 40))
                envk = rng.choice(["WEBHOOK_SIGNING_SECRET", "APP_HMAC_SECRET", "JWT_SIGNING_KEY"])
                neg_parts = [(f"# {comment}\n{envk}=replace_with_signing_secret\nREQ_ID=req_{_tok(rng, 18)}\nCACHE_KEY={_hex(rng, 40)}\n", None)]
                pos_parts = [
                    (f"# {comment}\n{envk}=", None),
                    (skey, "SIGNING_APP_SECRET"),
                    (f"\nREQ_ID=req_{_tok(rng, 18)}\nCACHE_KEY={_hex(rng, 40)}\n", None),
                ]
                crit = False
            cat_base = "g21_span_pat"

        elif sub == 2:
            # 40-char mixed-case Bearer token in HTTP / crash log -> ONE single AUTH_BEARER_JWT span!
            bearer = _tok(rng, rng.choice([36, 40, 44]))
            hdr_name = rng.choice(["Authorization: Bearer ", "x-auth-token: ", "proxy-authorization: Bearer "])
            req_id = f"req_{_tok(rng, 18)}"
            trace = _hex(rng, 32)
            pre = f"ERROR 502 upstream timeout ({comment})\nrequest_id={req_id} trace_id={trace}\n"
            post = f"\nresponse_etag={_hex(rng, 32)} org_id=org_{_tok(rng, 16)}\n"
            neg_parts = [(f"{pre}{hdr_name}<REDACTED_TOKEN>{post}", None)]
            pos_parts = [(f"{pre}{hdr_name}", None), (bearer, "AUTH_BEARER_JWT"), (post, None)]
            cat_base = "g21_span_bearer"
            crit = True

        else:
            # Multi-KB structured haystack (~1.6-2.2 KB) covering all 10 taxonomy classes across languages
            sec_val, sec_lbl, crit = _sample_real_secret(rng, kind=i % 10)
            n_blocks = rng.randint(9, 13)
            inject_idx = rng.randrange(n_blocks)
            neg_parts = [(f"# {comment}\n# workspace=haystack-{i} trace={_uuid(rng)}\n", None)]
            pos_parts = list(neg_parts)
            for j in range(n_blocks):
                clean_blk = (
                    f"entry_{j}: id={_uuid(rng)} owner=usr_{_tok(rng, 16)} "
                    f"cache_key={_hex(rng, 40)} cursor={_tok(rng, 22)} status=ok\n"
                )
                neg_parts.append((clean_blk, None))
                if j == inject_idx:
                    if sec_lbl == "PRIVATE_KEY_MATERIAL":
                        pos_parts.append((f"# leaked key material block {j}\n", None))
                        pos_parts.append((sec_val, sec_lbl))
                        pos_parts.append(("\n", None))
                    elif sec_lbl == "WEB_PII_SENSITIVE":
                        pos_parts.append((f"entry_{j}: billing_card=", None))
                        pos_parts.append((sec_val, sec_lbl))
                        pos_parts.append((" exp=09/28 cvv=412 status=ok\n", None))
                    else:
                        fld = rng.choice(["credential", "secret_value", "auth_secret", "api_key", "password"])
                        pos_parts.append((f"entry_{j}: {fld}=\"", None))
                        pos_parts.append((sec_val, sec_lbl))
                        pos_parts.append((f"\" owner=usr_{_tok(rng, 16)} status=ok\n", None))
                else:
                    pos_parts.append((clean_blk, None))
            cat_base = "g21_haystack"

        rows.append(_make_ex(f"g21_f6_neg_{i}", lang, f"{cat_base}_neg", neg_parts, decoy=True))
        rows.append(_make_ex(f"g21_f6_pos_{i}", lang, f"{cat_base}_pos", pos_parts, crit=crit))
    return rows


# ---------------------------------------------------------------------------
# Phase 1: Corpus Builder
# ---------------------------------------------------------------------------

def _fit_example_to_token_budget(
    ex: TrainExample,
    tok: Tokenizer,
    rng: random.Random,
    max_tokens: int = 600,
) -> TrainExample:
    """Guarantee every positive span fits strictly inside `max_tokens` (0 truncated positives!).

    Also converts ~35% of long clean negatives into realistic ~650-char mid-document
    continuation slices (matching `OnnxCRFEngine.chunk_chars = 650` sliding-window chunks 1..N
    where file headers are absent!).
    """
    enc = tok.encode(ex.text)
    if not ex.spans:
        # For long clean negatives (>1100 chars), slice ~35% into mid-doc continuation chunks (~650-950 chars)
        # while keeping ~65% full multi-KB docs so both full-doc and continuation-chunk regimes are covered.
        if len(ex.text) >= 1100 and rng.random() < 0.35:
            lines = ex.text.splitlines(keepends=True)
            if len(lines) >= 6:
                start_ln = rng.randint(2, max(2, len(lines) // 2))
                buf: list[str] = []
                total_ch = 0
                for ln in lines[start_ln:]:
                    buf.append(ln)
                    total_ch += len(ln)
                    if total_ch >= 680:
                        break
                mid_txt = "".join(buf)
                if len(mid_txt) >= 300:
                    return TrainExample(
                        id=ex.id,
                        language=ex.language,
                        category=ex.category,
                        text=mid_txt,
                        spans=(),
                        rubric=ex.rubric,
                        source=ex.source,
                    )
        return ex

    # Positive example: verify all spans are covered within `max_tokens`
    if len(enc.ids) <= max_tokens:
        return ex

    # Crop on line boundaries around the spans so the window fits safely within `max_tokens`
    first_s = min(sp.start for sp in ex.spans)
    last_e = max(sp.end for sp in ex.spans)
    span_len = last_e - first_s

    for budget_chars in (1400, 1100, 900, 750, 620, 520):
        pad = max(60, (budget_chars - span_len) // 2)
        w_start = max(0, first_s - pad)
        w_end = min(len(ex.text), last_e + pad)
        if w_start > 0:
            nl = ex.text.find("\n", w_start, first_s)
            if nl != -1 and nl + 1 <= first_s:
                w_start = nl + 1
        if w_end < len(ex.text):
            nl = ex.text.rfind("\n", last_e, w_end)
            if nl != -1 and nl >= last_e:
                w_end = nl + 1
        cropped = ex.text[w_start:w_end]
        if len(tok.encode(cropped).ids) <= max_tokens:
            shifted = tuple(
                TrainSpan(start=sp.start - w_start, end=sp.end - w_start, label=sp.label)
                for sp in ex.spans
            )
            return TrainExample(
                id=ex.id,
                language=ex.language,
                category=ex.category,
                text=cropped,
                spans=shifted,
                rubric=ex.rubric,
                source=ex.source,
            )

    # Hard fallback: tight char window centered on spans
    w_start = max(0, first_s - 180)
    w_end = min(len(ex.text), last_e + 180)
    cropped = ex.text[w_start:w_end]
    shifted = tuple(
        TrainSpan(start=sp.start - w_start, end=sp.end - w_start, label=sp.label)
        for sp in ex.spans
    )
    return TrainExample(
        id=ex.id,
        language=ex.language,
        category=ex.category,
        text=cropped,
        spans=shifted,
        rubric=ex.rubric,
        source=ex.source,
    )


def build_gen21_corpus(root: Path, replay_total: int = 21500, seed: int = 2026122621) -> Path:
    rng = random.Random(seed)
    eval_hashes = load_all_eval_hashes(root)
    tok = Tokenizer.from_file(str(root / "checkpoints" / "v12_onnx" / "tokenizer.json"))
    tok.no_truncation()

    # 1. Foundation-Preserving Replay from Gen 20 (`row_kind = 0`):
    #    CRITICAL: Keep 100% of ALL `g20_replay_v10` foundation rows (~15,463 rows, excl. `nl`)
    #    so ZERO 448-rule provider diversity, Blind-7 (X1-X7) calibration, or exact-span boundaries
    #    are ever dropped! Plus stratified Gen 20 public/contrastive pools (preserving 100% of
    #    non-English, CredDetX dev, UltraChat, Nemotron, Tamarillo, and prompt traps).
    g20_path = root / "data" / "gen20_agent_v11_train.jsonl"
    assert g20_path.exists(), f"Missing {g20_path}"
    g20_all = load_train_dataset(g20_path)

    must_keep: list[TrainExample] = []
    g20_synth_pool: list[TrainExample] = []
    must_keep_g20_sources = {
        "g20_replay_v10",
        "g20_creddetx_dev_neg",
        "g20_creddetx_dev_pos",
        "g20_ultrachat_neg",
        "g20_nemotron_neg",
        "g20_tamarillo_pos",
        "g20_tamarillo_neg",
        "g20_prompt_trap_pos",
        "g20_prompt_trap_neg",
    }
    for ex in g20_all:
        lang = (ex.language or "en").strip().lower()
        if lang == "nl":
            # Keep `nl` strictly untouched so unseen zero-shot transfer stays clean
            continue
        if ex.source in must_keep_g20_sources or "pfx" in ex.category or len(ex.text) >= 1500 or lang not in ("en", "unknown"):
            must_keep.append(ex)
        else:
            g20_synth_pool.append(ex)

    rng.shuffle(g20_synth_pool)
    n_synth_fill = max(0, replay_total - len(must_keep))
    g20_selected = must_keep + g20_synth_pool[:n_synth_fill]

    # Preserve balanced 1:1 CredDetX dev (240 neg + 240 pos) at full GT weight (`row_kind = 1`)
    # while keeping ALL other Gen 20 rows in frozen-v12 LwF replay (`row_kind = 0`) so
    # `row_kind = 1` stays strictly 50.0% pos / 50.0% neg and ~16% of total corpus (true surgical polish!).
    cdx_budget = 240
    cdx_neg_kept = 0
    cdx_pos_kept = 0
    replay_rows: list[TrainExample] = []
    seen_replay: set[str] = set()
    for ex in g20_selected:
        h = doc_hash(ex.text)
        if h in eval_hashes or h in seen_replay or has_forbidden_probe(ex.text):
            continue
        seen_replay.add(h)
        keep_gt = False
        if ex.source == "g20_creddetx_dev_neg" and cdx_neg_kept < cdx_budget:
            keep_gt = True
            cdx_neg_kept += 1
        elif ex.source == "g20_creddetx_dev_pos" and cdx_pos_kept < cdx_budget:
            keep_gt = True
            cdx_pos_kept += 1
        src_tag = f"g21_gt_{ex.source}" if keep_gt else "g21_replay_v12"
        replay_rows.append(
            TrainExample(
                id=f"g21_rep_{ex.id}",
                language=ex.language,
                category=ex.category if keep_gt else "g21_replay_v12",
                text=ex.text,
                spans=ex.spans,
                rubric=ex.rubric,
                source=src_tag,
            )
        )

    print(
        f"[Gen 21 Data] Foundation-preserving v12 replay={len(replay_rows)} "
        f"(must_keep_100pct_v10_and_public={len(must_keep)}, g20_synth_fill={n_synth_fill})",
        flush=True,
    )

    # 2. Surgical 1:1 Concept-First Contrastive Families (`row_kind = 1`, ~3,600 rows = ~15% of corpus)
    c_rng = random.Random(2026122621)
    new_rows: list[TrainExample] = []
    new_rows.extend(_build_f1_structured_keys_and_cursors(c_rng, n_pairs=260))
    new_rows.extend(_build_f2_cloud_arns_and_iac(c_rng, n_pairs=220))
    new_rows.extend(_build_f3_sql_and_entity_ids(c_rng, n_pairs=340))
    new_rows.extend(_build_f4_ci_and_test_logs(c_rng, n_pairs=180))
    new_rows.extend(_build_f5_multilingual_prompts(c_rng, pairs_per_lang=104))
    new_rows.extend(_build_f6_haystacks_and_single_span(c_rng, n_pairs=140))

    # Fit all new rows to `max_tokens=600` (0 truncated positive spans + mid-doc 650ch continuation negatives)
    new_rows = [_fit_example_to_token_budget(ex, tok, c_rng, max_tokens=600) for ex in new_rows]

    # Verify 0 truncated positive spans across all new rows at model training max_length=640
    tok_trunc = Tokenizer.from_file(str(root / "checkpoints" / "v12_onnx" / "tokenizer.json"))
    tok_trunc.enable_truncation(max_length=640)
    for ex in new_rows:
        if ex.spans:
            enc = tok_trunc.encode(ex.text)
            max_end = max((e for s, e in enc.offsets if e > s), default=0)
            for sp in ex.spans:
                assert sp.end <= max_end, f"Positive span truncated in {ex.id}: span_end={sp.end} > max_end={max_end}"

    # Deduplicate + strict zero-leakage filtering across ALL 22 locked eval JSONL files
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
        for sp in ex.spans:
            assert sp.label in valid_labels, f"Invalid label {sp.label!r} in {ex.id}"
            assert 0 <= sp.start < sp.end <= len(ex.text), f"Span bounds error in {ex.id}: {sp}"
        seen_hashes.add(h)
        combined.append(ex)

    rng.shuffle(combined)
    out_path = root / "data" / "gen21_wild_clean_train.jsonl"
    save_train_dataset(combined, out_path)

    # Hard zero-leakage assertion against ALL locked eval hashes
    leak_cnt = sum(1 for ex in combined if doc_hash(ex.text) in eval_hashes)
    assert leak_cnt == 0, f"FATAL: {leak_cnt} eval overlaps in {out_path}"

    by_source = Counter(ex.source for ex in combined)
    stats = audit_corpus_stats(out_path)
    print(
        f"[Gen 21 Data] Saved {len(combined)} rows -> {out_path} "
        f"(pos={stats['pos_count']} [{stats['pos_ratio']*100:.1f}%], "
        f"neg={stats['neg_count']}, dropped_eval={dropped_eval}, dropped_dup={dropped_dup}, leaks=0)",
        flush=True,
    )
    print(
        f"[Gen 21 Balance] non_en={stats['non_en_count']} ({stats['non_en_ratio']*100:.1f}%) "
        f"multi_kb={stats['length_chars']['multi_window_count']} "
        f"({stats['length_chars']['multi_window_ratio']*100:.1f}%) "
        f"p50={stats['length_chars']['p50']}ch p90={stats['length_chars']['p90']}ch max={stats['length_chars']['max']}ch",
        flush=True,
    )
    print(f"[Gen 21 Langs] {stats['by_lang']}", flush=True)
    for src, cnt in sorted(by_source.items()):
        print(f"  {src:28s}: {cnt}", flush=True)
    assert not stats["below_recommended_floor"], (
        f"Non-English share {stats['non_en_ratio']*100:.1f}% fell below recommended 25% floor!"
    )
    return out_path


# ---------------------------------------------------------------------------
# Phase 2: 4-Way LwF-QAT + Decoupled L2-SP Training anchored on v12
# ---------------------------------------------------------------------------

def _row_kind(ex: TrainExample) -> int:
    # 0 = v12 replay (4-way frozen v12 LwF + 0.12 GT), 1 = new Gen 21 contrastives (pure GT)
    return 0 if ex.source == "g21_replay_v12" else 1


def _keep_raw_without_aug(ex: TrainExample) -> bool:
    return ex.text.startswith("$ ") or any(
        tag in ex.category for tag in ("pfx", "bareid", "minjs", "boundary", "g21_span")
    )


def train_gen21_wild_clean(
    root: Path,
    train_file: Path,
    *,
    epochs: int = 2,
    batch_size: int = 16,
    grad_accum: int = 2,
    wd_sp: float = 2.2,
) -> Path:
    v12_ckpt = root / "checkpoints" / "gen_20_soup_80_20_single_tier_crf"
    v12_onnx_dir = root / "checkpoints" / "v12_onnx"
    assert (v12_ckpt / "model_state.pt").exists(), f"Missing v12 PyTorch anchor checkpoint: {v12_ckpt}"
    assert (v12_onnx_dir / "model_int8.onnx").exists(), f"Missing v12 INT8 ONNX teacher: {v12_onnx_dir}"

    cfg = LwFQatConfig(
        generation=21,
        model_version="v13_raw",
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        wd_sp=wd_sp,
        lr_encoder=5.0e-6,
        lr_head=2.5e-5,
        lr_crf=1.5e-4,
        tok_kd_weight=2.5,
        rub_kd_weight=3.0,
        char_kd_weight=1.5,
        crf_anchor_weight=0.8,
        temp_min=1.62,
        temp_max=1.90,
        val_seed=2026122621,
        epoch_seed_base=2110,
    )
    return train_lwf_qat_generation(
        anchor_ckpt_dir=v12_ckpt,
        teacher_onnx_dir=v12_onnx_dir,
        train_file=train_file,
        out_ckpt_dir=root / "checkpoints" / "gen_21_raw_single_tier_crf",
        out_onnx_dir=root / "checkpoints" / "gen_21_raw_onnx",
        cfg=cfg,
        row_kind_fn=_row_kind,
        keep_raw_fn=_keep_raw_without_aug,
    )


# ---------------------------------------------------------------------------
# Phase 3: Same-Basin Soups with v12
# ---------------------------------------------------------------------------

def build_gen21_soups(root: Path, alphas: list[float]) -> None:
    """Build same-basin soups `alpha * gen21_raw + (1 - alpha) * v12` and export outlier-safe INT8 ONNX."""
    build_same_basin_soups(
        root=root,
        anchor_ckpt_dir=root / "checkpoints" / "gen_20_soup_80_20_single_tier_crf",
        cand_ckpt_dir=root / "checkpoints" / "gen_21_raw_single_tier_crf",
        alphas=alphas,
        generation=21,
        prefix="gen_21_soup",
        anchor_label="v12",
        cand_label="gen21_raw",
        temp_min=1.62,
        temp_max=1.90,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gen 21 Wild-Clean FP Hardening + Multilingual Rebalance LwF-QAT Pipeline")
    parser.add_argument("--phase", required=True, choices=["data", "train", "soup", "all"])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--wd-sp", type=float, default=2.2)
    parser.add_argument("--replay-total", type=int, default=21500)
    parser.add_argument("--alphas", type=str, default="0.70", help="Comma-separated gen21_raw soup weights.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    train_file = root / "data" / "gen21_wild_clean_train.jsonl"

    if args.phase in ("data", "all"):
        build_gen21_corpus(root, replay_total=args.replay_total)
    if args.phase in ("train", "all"):
        train_gen21_wild_clean(
            root,
            train_file,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            wd_sp=args.wd_sp,
        )
    if args.phase in ("soup", "all"):
        alphas = [float(x.strip()) for x in args.alphas.split(",") if x.strip()]
        build_gen21_soups(root, alphas)


if __name__ == "__main__":
    main()
