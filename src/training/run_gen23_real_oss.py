r"""Gen 23 (Model v15 candidate / mmBERT-base): Real-World Organic OSS & Git-Diff FP Hardening.

Anchored on promoted Model v14 (`checkpoints/gen_22_3way_68_22_10_single_tier_crf` + frozen
`checkpoints/v14_onnx/model_int8.onnx`) via 4-way LwF-QAT + decoupled L2-SP (`src/training/trainer.py`).

Closes the real-world organic coding-agent blind spots exposed by X17 (1,000 unedited OSS files &
`git show` diffs across 10 ecosystems, where v14 hit 4.40% FPR / 36.0% on real `git show` commits
with 33/44 FPs being fail-closed 0-span rubric blocks):
  0. Foundation-Preserving Replay (`row_kind = 0`): 100% of Gen 22 corpus (`32,584` rows) under
     frozen v14 4-way LwF-QAT + 0.12 GT anchor.
  1. O1 — Disjoint Real OSS Mined FPs + Clean Multi-KB Slices Paired 1:1 with Injected Secret Twins:
     Harvested strictly from 18 disjoint OSS repositories (zero repo overlap with X17's 16 eval repos).
     Every clean `git show` diff / real OSS file slice is paired 1:1 with a realistic secret added in
     the exact same file/diff context so the model stays sharp on real leaks while dropping 0-span FPs.
  2. O2 — GitHub Actions Pinned Commit SHAs (`uses: owner/action@<40-hex>`), `actions.lock` & CI
     bot emails vs. literal hardcoded secrets in workflows.
  3. O3 — OSS Maintainer/Author Metadata (`Author:`, `Signed-off-by:`, `Co-authored-by:`, Helm
     `Chart.yaml`, `pyproject.toml`, `people.yml`, RFC 2606 `@example.com`, public `discord.gg/`)
     vs. real financial/gov-ID PII & secrets in matching frames.
  4. O4 — Base64 Public X.509 Certs (`cluster_auth_base64`, `certificate-authority-data`), RFC 6455
     `Sec-WebSocket-Key`/`Accept`, bcrypt `$2a$` tests, Punycode `xn--`, ANSI escapes, Terraform
     username-only RDS blocks, and explicit dummy auth tests (`Basic notabase64token`, `fakehashed*`,
     `localhost?token=abc`) vs. Base64 private keys & real credentials.
  5. O5 — Non-English Balance Guard (8 training languages, preserving >=26% non-English while keeping
     held-out `nl/pl/ar/ru/hi` strictly zero-shot) + benign wordlist vs. BIP-39 seed disambiguation.

Strict zero-leakage: hard-asserts 0 SHA-256 overlaps across ALL 24 locked eval JSONL files (25 suites,
including X17) and zero overlap with any X17 eval repository.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import random
import re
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
_B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"

# Split prefixes so tracked training code stays clean for GitHub Push Protection
_SKLIVE = "sk_" + "live_"
_SKPROJ = "sk-" + "proj-"
_SKANT = "sk-" + "ant-api03-"
_GHP = "gh" + "p_"
_GLPAT = "gl" + "pat-"
_PYPI = "py" + "pi-AgEIcHlwaS5vcmc"
_WHSEC = "wh" + "sec_"
_AKIA = "AK" + "IA"

_WORDS = [
    "amber", "basalt", "cedar", "cobalt", "copper", "crimson", "cypress", "ember",
    "falcon", "fjord", "garnet", "granite", "harbor", "indigo", "jasper", "larch",
    "linen", "maple", "marble", "meadow", "obsidian", "onyx", "orchard", "pebble",
    "quartz", "redwood", "saffron", "slate", "spruce", "summit", "timber", "velvet",
]

_HELD_OUT_LANGS = frozenset({"nl", "pl", "ar", "ru", "hi", "he", "th"})

# Sources in the 18 disjoint mining repos that contain genuine hardcoded test credentials — exclude!
_EXCLUDED_MINE_SOURCES = frozenset(
    {
        "caddyserver__caddy/caddyconfig/httpcaddyfile/named_routes_test.go",
        "pydantic__pydantic/tests/test_networks.py",
        "square__okhttp/okhttp/src/jvmTest/kotlin/okhttp3/internal/RecordingAuthenticator.kt",
        "terraform-aws-modules__terraform-aws-rds/examples/replica-mysql/main.tf",
        "terraform-aws-modules__terraform-aws-rds/examples/blue-green-deployment/main.tf",
        "sqlc-dev__sqlc/.github/workflows/ci.yml",
    }
)

_REAL_SEC_PAT = re.compile(
    r"(-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"(?:SA_PASSWORD|DB_PASSWORD|MYSQL_ROOT_PASSWORD|POSTGRES_PASSWORD|ADMIN_PASSWORD)\s*[:=]\s*['\"]?[A-Za-z0-9_!@#$%^&*-]{5,}|"
    r"Authorization['\"]?\s*[:=]\s*['\"]Basic\s+[A-Za-z0-9+/=]{12,}=|"
    r"\b(?:sk_" + r"live_|gh" + r"p_|AK" + r"IA[0-9A-Z]{16}|xo" + r"xb-|AI" + r"za[0-9A-Za-z_-]{35}))"
)


def _tok(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_ALNUM) for _ in range(n))


def _hex(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_HEX) for _ in range(n))


def _b64(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(_B64) for _ in range(n))


def _pw(rng: random.Random) -> str:
    return f"{rng.choice(_WORDS)}-{rng.choice(_WORDS)}-{rng.randint(100, 999)}{rng.choice('!@#%^&*')}"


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
        spans=spans,
        rubric=[
            1 if has_sec else 0,
            1 if (is_decoy and not has_sec) else 0,
            1 if (is_obfuscated and has_sec) else 0,
            1 if (is_critical and has_sec) else 0,
        ],
        source=source,
    )


def _inject_secret_into_real_text(rng: random.Random, text: str, bucket: str) -> list[tuple[str, str | None]]:
    """Inject a realistic secret into a real OSS file or git diff at a natural syntax line."""
    lines = text.splitlines(keepends=True)
    # Keep total length under ~1,800 chars around injection so max_length=640 never truncates the secret!
    if len(lines) > 26:
        mid = min(len(lines) - 8, rng.randint(4, min(14, len(lines) - 8)))
        lines = lines[max(0, mid - 8) : mid + 10]
    insert_at = rng.randint(max(1, len(lines) // 4), max(1, (3 * len(lines)) // 4))
    kind = rng.randrange(6)

    if bucket == "mine_real_git_diffs":
        # Real added hunk line inside an authentic git diff!
        if kind == 0:
            s = f"{_GHP}{_tok(rng, 36)}"
            mid_parts = [('+  GITHUB_TOKEN = "', None), (s, "DEV_CICD_TOKEN"), ('"\n', None)]
        elif kind == 1:
            s = f"postgres://svc_app:{_pw(rng)}@db.prod.internal:5432/app"
            mid_parts = [('+  DATABASE_URL = "', None), (s, "DB_CONNECTION_URI"), ('"\n', None)]
        elif kind == 2:
            s = f"{_SKPROJ}{_tok(rng, 42)}"
            mid_parts = [('+  const apiKey = "', None), (s, "AI_API_KEY"), ('";\n', None)]
        elif kind == 3:
            s = _pw(rng)
            mid_parts = [('+  smtp_password: "', None), (s, "GENERIC_PASSWORD_SECRET"), ('"\n', None)]
        elif kind == 4:
            s = f"{_WHSEC}{_tok(rng, 32)}"
            mid_parts = [('+  WEBHOOK_SECRET: "', None), (s, "SIGNING_APP_SECRET"), ('"\n', None)]
        else:
            s = f"{_SKLIVE}99{_tok(rng, 24)}"
            mid_parts = [('+  STRIPE_SECRET_KEY = "', None), (s, "PAYMENT_SAAS_KEY"), ('"\n', None)]
    elif "yaml" in bucket or "helm" in bucket or "k8s" in bucket or "web" in bucket:
        if kind % 2 == 0:
            s = _pw(rng)
            mid_parts = [('  adminPassword: "', None), (s, "GENERIC_PASSWORD_SECRET"), ('"\n', None)]
        else:
            s = f"{_SKLIVE}99{_tok(rng, 24)}"
            mid_parts = [('  stripeSecretKey: "', None), (s, "PAYMENT_SAAS_KEY"), ('"\n', None)]
    elif "terraform" in bucket:
        s = _pw(rng)
        mid_parts = [('  master_password = "', None), (s, "GENERIC_PASSWORD_SECRET"), ('"\n', None)]
    else:
        if kind == 0:
            s = f"{_SKANT}{_tok(rng, 44)}"
            mid_parts = [('const ANTHROPIC_KEY = "', None), (s, "AI_API_KEY"), ('"\n', None)]
        elif kind == 1:
            s = f"redis://:{_pw(rng)}@redis.prod.internal:6379/0"
            mid_parts = [('REDIS_URL = "', None), (s, "DB_CONNECTION_URI"), ('"\n', None)]
        elif kind == 2:
            s = _pw(rng)
            mid_parts = [('db_password = "', None), (s, "GENERIC_PASSWORD_SECRET"), ('"\n', None)]
        else:
            s = f"{_GLPAT}{_tok(rng, 22)}"
            mid_parts = [('GITLAB_TOKEN = "', None), (s, "DEV_CICD_TOKEN"), ('"\n', None)]

    prefix = "".join(lines[:insert_at])
    suffix = "".join(lines[insert_at:])
    return [(prefix, None)] + mid_parts + [(suffix, None)]


# ---------------------------------------------------------------------------
# O1: Disjoint Real OSS Mined FP Windows + Clean Slices (1:1 Paired!)
# ---------------------------------------------------------------------------

def _build_o1_mined_real_oss(
    rng: random.Random,
    mine_fp_docs_path: Path,
    mine_clean_docs_path: Path,
) -> list[TrainExample]:
    out: list[TrainExample] = []
    fp_docs = json.loads(mine_fp_docs_path.read_text(encoding="utf-8")) if mine_fp_docs_path.exists() else []
    clean_docs = json.loads(mine_clean_docs_path.read_text(encoding="utf-8")) if mine_clean_docs_path.exists() else []

    # 1. Audited hard-mined real FP docs & exact triggering chunks from the 18 disjoint mining repos
    audited_fp_chunks: list[tuple[str, str, str]] = []
    seen_txt: set[str] = set()
    for d in fp_docs:
        src = d["source"]
        if src in _EXCLUDED_MINE_SOURCES:
            continue
        if _REAL_SEC_PAT.search(d["text"]):
            continue
        # Include every triggering ~650-char chunk (directly fixes 0-span rubric-only window fires!)
        for tc in d.get("trig_chunks", [])[:2]:
            ch = tc["chunk"].strip()
            if len(ch) < 120 or ch in seen_txt or _REAL_SEC_PAT.search(ch):
                continue
            seen_txt.add(ch)
            audited_fp_chunks.append((d["bucket"], src, ch))
        # Also include the first ~2,000 chars of the real doc if distinct (captures commit header + diff body together)
        full_prefix = d["text"][:2000].strip()
        if len(full_prefix) >= 200 and full_prefix not in seen_txt:
            seen_txt.add(full_prefix)
            audited_fp_chunks.append((d["bucket"], src, full_prefix))

    # Oversample rare non-diff hard FPs 3x so real OSS code FPs (WebSocket nonces, bcrypt, Punycode, actions.lock, people.yml) get strong gradient!
    expanded_fps: list[tuple[str, str, str]] = []
    for b, src, ch in audited_fp_chunks:
        reps = 3 if b != "mine_real_git_diffs" else 1
        for r in range(reps):
            expanded_fps.append((b, f"{src}#r{r}", ch))

    for i, (b, src, ch) in enumerate(expanded_fps):
        # Clean negative (real OSS artifact)
        out.append(_make_ex(f"g23_o1_fp_neg_{i:04d}", "en", f"g23_o1_{b}_neg", "g23_o1_mined", [(ch, None)], is_decoy=True))
        # 1:1 matched positive twin (secret added naturally into the same real OSS file/diff)
        pos_parts = _inject_secret_into_real_text(rng, ch, b)
        out.append(_make_ex(f"g23_o1_fp_pos_{i:04d}", "en", f"g23_o1_{b}_pos", "g23_o1_mined", pos_parts))

    # 2. Broad organic multi-ecosystem clean slices from the 18 disjoint mining repos (1:1 paired!)
    rng.shuffle(clean_docs)
    by_b: dict[str, list[dict]] = {}
    for d in clean_docs:
        if d["source"] in _EXCLUDED_MINE_SOURCES or _REAL_SEC_PAT.search(d["text"]):
            continue
        by_b.setdefault(d["bucket"], []).append(d)

    idx_c = 0
    for b, items in sorted(by_b.items()):
        # Take up to 45 diverse clean slices per ecosystem (450 clean + 450 paired pos = 900 rows)
        for d in items[:45]:
            txt = d["text"]
            if len(txt) > 1900:
                lines = txt.splitlines(keepends=True)
                start = rng.randint(0, max(0, len(lines) - 18))
                sl = "".join(lines[start : start + 24]).strip()[:1900]
            else:
                sl = txt.strip()
            if len(sl) < 180 or sl in seen_txt:
                continue
            seen_txt.add(sl)
            out.append(_make_ex(f"g23_o1_org_neg_{idx_c:04d}", "en", f"g23_o1_org_{b}_neg", "g23_o1_organic", [(sl, None)], is_decoy=True))
            out.append(_make_ex(f"g23_o1_org_pos_{idx_c:04d}", "en", f"g23_o1_org_{b}_pos", "g23_o1_organic", _inject_secret_into_real_text(rng, sl, b)))
            idx_c += 1

    return out


# ---------------------------------------------------------------------------
# O2: GitHub Actions Pinned Commit SHAs, Workflows & Lockfiles (1:1 Pairs)
# ---------------------------------------------------------------------------

def _build_o2_github_actions(rng: random.Random, n_pairs: int = 380) -> list[TrainExample]:
    out: list[TrainExample] = []
    actions = [
        "actions/checkout",
        "actions/setup-node",
        "actions/setup-python",
        "actions/create-github-app-token",
        "appleboy/ssh-action",
        "zizmorcore/zizmor-action",
        "github/codeql-action/init",
        "aws-actions/configure-aws-credentials",
        "docker/login-action",
        "sigstore/cosign-installer",
    ]
    for i in range(n_pairs):
        act = actions[i % len(actions)]
        sha1, sha2 = _hex(rng, 40), _hex(rng, 40)
        ver1, ver2 = f"v{rng.randint(1,6)}.{rng.randint(0,9)}.0", f"v{rng.randint(1,6)}.{rng.randint(0,9)}.1"
        mode = i % 4
        if mode == 0:
            neg = (
                f"      - name: Run {act.split('/')[-1]}\n"
                f"        uses: {act}@{sha1} # {ver1}\n"
                f"        with:\n"
                f"          token: ${{{{ secrets.GITHUB_TOKEN }}}}\n"
                f"          host: ${{{{ secrets.DEPLOY_HOST_{i} }}}}\n"
                f"          region: ${{{{ vars.AWS_REGION }}}}\n"
            )
            tok = f"{_GHP}{_tok(rng, 36)}"
            pos = [
                (f"      - name: Run {act.split('/')[-1]}\n        uses: {act}@{sha1} # {ver1}\n        with:\n          token: ", None),
                (tok, "DEV_CICD_TOKEN"),
                (f"\n          region: ${{{{ vars.AWS_REGION }}}}\n", None),
            ]
        elif mode == 1:
            # Real git diff bumping pinned GitHub Actions commit SHAs!
            neg = (
                f"commit {_hex(rng, 40)}\n"
                f"Author: dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>\n"
                f"Date:   Mon Nov {rng.randint(1,28)} 10:15:{rng.randint(10,59)} 2026 +0000\n\n"
                f"    chore(deps): bump {act} from {ver1} to {ver2} (#{1000+i})\n\n"
                f"diff --git a/.github/workflows/ci.yml b/.github/workflows/ci.yml\n"
                f"@@ -24,3 +24,3 @@\n"
                f"-        uses: {act}@{sha1} # {ver1}\n"
                f"+        uses: {act}@{sha2} # {ver2}\n"
            )
            pw = _pw(rng)
            pos = [
                (
                    f"commit {_hex(rng, 40)}\n"
                    f"Author: dev-bot <49699333+dev-bot@users.noreply.github.com>\n"
                    f"Date:   Mon Nov {rng.randint(1,28)} 10:15:{rng.randint(10,59)} 2026 +0000\n\n"
                    f"    ci: add deploy script (#{1000+i})\n\n"
                    f"diff --git a/.github/workflows/ci.yml b/.github/workflows/ci.yml\n"
                    f"@@ -24,3 +24,4 @@\n"
                    f"         uses: {act}@{sha2} # {ver2}\n"
                    f"+        env:\n+          DEPLOY_PASSWORD: \"",
                    None,
                ),
                (pw, "GENERIC_PASSWORD_SECRET"),
                ('"\n', None),
            ]
        elif mode == 2:
            # git config bot noreply email in workflow
            bot_id = rng.randint(10000000, 99999999)
            neg = (
                f"      - name: Commit sync #{i}\n"
                f"        run: |\n"
                f"          git config user.name \"github-actions[bot]\"\n"
                f"          git config user.email \"{bot_id}+github-actions[bot]@users.noreply.github.com\"\n"
                f"          git push origin main\n"
            )
            tok = f"{_GHP}{_tok(rng, 36)}"
            pos = [
                (
                    f"      - name: Commit sync #{i}\n"
                    f"        run: |\n"
                    f"          git config user.name \"github-actions[bot]\"\n"
                    f"          git push https://x-access-token:",
                    None,
                ),
                (tok, "DEV_CICD_TOKEN"),
                ("@github.com/org/repo.git main\n", None),
            ]
        else:
            # actions.lock file
            neg = (
                f"'.github/workflows/release_{i}.yml':\n"
                f"  - '{act}@{sha1}'\n"
                f"  - 'actions/checkout@{sha2}'\n"
                f"  - 'astral-sh/setup-uv@v10.4.0'\n"
            )
            key = f"{_AKIA}{_tok(rng, 16).upper()}"
            pos = [
                (f"'.github/workflows/release_{i}.yml':\n  - '{act}@{sha1}'\nenv:\n  AWS_ACCESS_KEY_ID: ", None),
                (key, "CLOUD_KEY"),
                ("\n", None),
            ]
        out.append(_make_ex(f"g23_o2_neg_{i:04d}", "en", "g23_o2_gha_neg", "g23_o2_gha", [(neg, None)], is_decoy=True))
        out.append(_make_ex(f"g23_o2_pos_{i:04d}", "en", "g23_o2_gha_pos", "g23_o2_gha", pos))
    return out


# ---------------------------------------------------------------------------
# O3: Git Author/Maintainer Metadata & @example.com Demo Data (1:1 Pairs)
# ---------------------------------------------------------------------------

def _build_o3_metadata_and_emails(rng: random.Random, n_pairs: int = 380) -> list[TrainExample]:
    out: list[TrainExample] = []
    firsts = ["Alex", "Maya", "Lukas", "Sora", "Elena", "Timo", "Priya", "Kynan", "Anton", "Hannah", "Sam", "Nadia"]
    lasts = ["Meyer", "Chen", "Patel", "Silva", "Kowalski", "Sato", "Berger", "Novak", "Lind", "Rossi", "Park", "Klein"]
    oss_orgs = ["prometheus-community", "caddyserver", "kubernetes", "fastapi", "serde-rs", "cli", "helm", "vitejs"]
    pii_domains = ["example.com", "hotmail.com", "virtualedulab.es", "nordic-build.se", "clinic-portal.de", "mail-ops.fr"]
    for i in range(n_pairs):
        fn, ln = rng.choice(firsts), rng.choice(lasts)
        handle = f"{fn.lower()}{ln.lower()}{rng.randint(1, 99)}"
        uid = rng.randint(100000, 299999999)
        org = oss_orgs[i % len(oss_orgs)]
        # Use OSS/VCS metadata addresses (noreply or project maintainer aliases), never customer PII records
        if i % 3 != 2:
            oss_email = f"{uid}+{handle}@users.noreply.github.com"
        else:
            oss_email = f"maintainers@{org}.dev"
        mode = i % 5
        if mode == 0:
            # Git commit header + Signed-off-by + Co-authored-by (ZERO secrets!)
            neg = (
                f"commit {_hex(rng, 40)}\n"
                f"Author: {fn} {ln} <{oss_email}>\n"
                f"Date:   Tue Dec {rng.randint(1,27)} {rng.randint(10,23)}:{rng.randint(10,59)}:00 2026 +0000\n\n"
                f"    fix(parser): handle empty input slice (#{2000+i})\n\n"
                f"    Signed-off-by: {fn} {ln} <{oss_email}>\n"
                f"    Co-authored-by: Dependabot <49699333+dependabot[bot]@users.noreply.github.com>\n"
                f"---\n"
                f" pkg/parser/decode.go | 14 ++++++++------\n"
            )
            sec = _pw(rng)
            pos = [
                (
                    f"commit {_hex(rng, 40)}\n"
                    f"Author: {fn} {ln} <{oss_email}>\n"
                    f"Date:   Tue Dec {rng.randint(1,27)} 14:22:00 2026 +0000\n\n"
                    f"    chore: temp debug config (#{2000+i})\n\n"
                    f"+const ADMIN_PASS = \"",
                    None,
                ),
                (sec, "GENERIC_PASSWORD_SECRET"),
                ('"\n', None),
            ]
        elif mode == 1:
            # Helm Chart.yaml maintainers (OSS package metadata) vs hardcoded DSN
            neg = (
                f"apiVersion: v2\nname: metrics-exporter-{i}\nversion: 2.{i % 9}.0\n"
                f"maintainers:\n"
                f"  - name: {handle}\n"
                f"    email: {oss_email}\n"
                f"    url: https://github.com/{handle}\n"
                f"  - name: release-bot\n"
                f"    email: {uid+7}+release-bot@users.noreply.github.com\n"
            )
            uri = f"postgresql://metrics:{_pw(rng)}@pg.prod.internal:5432/metrics"
            pos = [
                (
                    f"apiVersion: v2\nname: metrics-exporter-{i}\n"
                    f"maintainers:\n  - name: {handle}\n    email: {oss_email}\n"
                    f"env:\n  METRICS_DSN: \"",
                    None,
                ),
                (uri, "DB_CONNECTION_URI"),
                ('"\n', None),
            ]
        elif mode == 2:
            # Clean semantic-boundary contrast:
            # neg = Git commit/CODEOWNERS OSS metadata (noreply) vs pos = Personal contact/contract/GDPR PII email!
            neg = (
                f"commit {_hex(rng, 40)}\n"
                f"Merge: {_hex(rng, 7)} {_hex(rng, 7)}\n"
                f"Author: {fn} {ln} <{uid}+{handle}@users.noreply.github.com>\n"
                f"Date:   Mon Dec {rng.randint(1,27)} 09:{rng.randint(10,59)}:00 2026 +0000\n\n"
                f"    Merge pull request #{4000+i} from {org}/chore-bump-deps\n\n"
                f"    Reviewed-by: {ln} Bot <{uid+31}+review-bot@users.noreply.github.com>\n"
            )
            pii_dom = pii_domains[i % len(pii_domains)]
            pii_email = f"{fn.lower()}.{ln.lower()}{rng.randint(1,99)}@{pii_dom}"
            phone = f"333{rng.randint(1000000,9999999)}"
            if i % 2 == 0:
                pos = [
                    (
                        f'{{\n  "Contract_Record": {{\n    "Contractor_Name": "{fn} {ln}",\n'
                        f'    "Contact_Details": "{phone}, ',
                        None,
                    ),
                    (pii_email, "WEB_PII_SENSITIVE"),
                    ('"\n  }\n}\n', None),
                ]
            else:
                pos = [
                    (
                        f'{{\n  "data_subjects": [\n    {{\n      "full_name": "{fn} {ln}",\n'
                        f'      "email": "',
                        None,
                    ),
                    (pii_email, "WEB_PII_SENSITIVE"),
                    (f'",\n      "phone": "(+34) 987 {rng.randint(100,999)} {rng.randint(100,999)}"\n    }}\n  ]\n}}\n', None),
                ]
        elif mode == 3:
            # GitHub contributor people.yml with avatarUrl u=<40-hex> + public discord.gg invite
            neg = (
                f"- login: {handle}\n  count: {rng.randint(5, 80)}\n"
                f"  avatarUrl: https://avatars.githubusercontent.com/u/{uid}?u={_hex(rng, 40)}&v=4\n"
                f"  url: https://github.com/{handle}\n"
                f"  community: https://discord.gg/{_tok(rng, 10)}\n"
            )
            wh = f"https://discord.com/api/webhooks/{rng.randint(10**17, 9*10**17)}/{_tok(rng, 68)}"
            pos = [
                (f"- login: {handle}\n  notifyWebhook: ", None),
                (wh, "PAYMENT_SAAS_KEY"),
                ("\n", None),
            ]
        else:
            # pyproject.toml authors list (OSS package metadata) vs hardcoded PyPI publish token
            neg = (
                f"[project]\nname = 'pkg-{i}'\nauthors = [\n"
                f"    {{name = '{fn} {ln}', email = '{oss_email}'}},\n"
                f"    {{name = 'Maintainer Bot', email = '{uid+19}+bot@users.noreply.github.com'}},\n]\n"
            )
            tok = f"{_PYPI}{_tok(rng, 48)}"
            pos = [
                (f"[project]\nname = 'pkg-{i}'\n# publish token:\nPYPI_API_TOKEN = '", None),
                (tok, "DEV_CICD_TOKEN"),
                ("'\n", None),
            ]
        out.append(_make_ex(f"g23_o3_neg_{i:04d}", "en", "g23_o3_meta_neg", "g23_o3_meta", [(neg, None)], is_decoy=True))
        out.append(_make_ex(f"g23_o3_pos_{i:04d}", "en", "g23_o3_meta_pos", "g23_o3_meta", pos))
    return out


# ---------------------------------------------------------------------------
# O4: Base64 Public X.509 Certs, WebSocket Nonces, Dummy Auth & Punycode (1:1 Pairs)
# ---------------------------------------------------------------------------

def _build_o4_certs_nonces_and_tests(rng: random.Random, n_pairs: int = 360) -> list[TrainExample]:
    out: list[TrainExample] = []
    for i in range(n_pairs):
        mode = i % 6
        if mode == 0:
            # Base64-encoded PUBLIC X.509 cert (EKS cluster_auth_base64 / kubeconfig CA) vs Base64 PRIVATE KEY!
            pub_pem = "-----BEGIN CERTIFICATE-----\n" + "\n".join(_b64(rng, 64) for _ in range(6)) + "\n-----END CERTIFICATE-----"
            pub_b64 = base64.b64encode(pub_pem.encode()).decode()
            neg = (
                f'  cluster_endpoint          = "https://{_hex(rng, 16).upper()}.gr7.us-east-1.eks.amazonaws.com"\n'
                f'  cluster_auth_base64       = "{pub_b64}"\n'
                f'  cluster_service_ipv4_cidr = "172.16.0.0/16"\n'
            )
            priv_pem = "-----BEGIN RSA PRIVATE KEY-----\n" + "\n".join(_b64(rng, 64) for _ in range(6)) + "\n-----END RSA PRIVATE KEY-----"
            priv_b64 = base64.b64encode(priv_pem.encode()).decode()
            pos = [
                (f'  cluster_endpoint = "https://k8s-{i}.internal:6443"\n  client_key_data  = "', None),
                (priv_b64, "PRIVATE_KEY_MATERIAL"),
                ('"\n', None),
            ]
        elif mode == 1:
            # RFC 6455 Sec-WebSocket-Key / Sec-WebSocket-Accept vs real Authorization Bearer / X-API-Key
            ws_key = base64.b64encode(rng.randbytes(16)).decode()
            ws_acc = base64.b64encode(rng.randbytes(20)).decode()
            neg = (
                f'req.Header.Set("Upgrade", "websocket")\n'
                f'req.Header.Set("Sec-WebSocket-Version", "13")\n'
                f'req.Header.Set("Sec-WebSocket-Key", "{ws_key}")\n'
                f'res.Header.Set("Sec-WebSocket-Accept", "{ws_acc}")\n'
            )
            tok = _tok(rng, 40)
            pos = [
                ('req.Header.Set("Upgrade", "websocket")\nreq.Header.Set("Authorization", "Bearer ', None),
                (tok, "AUTH_BEARER_JWT"),
                ('")\n', None),
            ]
        elif mode == 2:
            # Explicit dummy/invalid auth test fixtures (`Basic notabase64token`, `fakehashedsecret2`, `localhost?token=abc`)
            sub = i % 3
            if sub == 0:
                neg = f'resp = client.get("/users/me", headers={{"Authorization": "Basic notabase64token{i}"}})\nassert resp.status_code == 401\n'
                b_real = base64.b64encode(f"svc_prod_{i}:{_pw(rng)}".encode()).decode()
                pos = [('resp = client.get("/users/me", headers={"Authorization": "Basic ', None), (b_real, "AUTH_BEARER_JWT"), ('"})\n', None)]
            elif sub == 1:
                neg = f'{{"username": "alice_{i}", "hashed_password": "fakehashedsecret{i}", "disabled": True}}\n'
                pw = _pw(rng)
                pos = [(f'DB_ADMIN_PASSWORD=', None), (pw, "GENERIC_PASSWORD_SECRET"), ('\n', None)]
            else:
                neg = f'serverURL: "http://localhost:8888/lab?token=abc{i % 10}",\nwant: "https://ideal-space-fishstick-abc123-8888.app.github.dev/lab?token=abc{i % 10}",\n'
                tok = _tok(rng, 42)
                if i % 2 == 0:
                    pos = [('serverURL: "https://jupyter.prod.internal/lab?token=', None), (tok, "AUTH_BEARER_JWT"), ('",\n', None)]
                else:
                    pos = [(f'  "redirect" : "http://127.0.0.1:8080/login?scope=openid&state={_tok(rng, 24)}&nonce=', None), (tok, "GENERIC_PASSWORD_SECRET"), ('"\n', None)]
        elif mode == 3:
            # bcrypt $2a$ / $2b$ hashes in Go/Python tests vs plaintext password
            bhash = f"$2a$04${_tok(rng, 22)}{_tok(rng, 31)}"
            neg = f'basic_auth {{\n  alice {bhash}\n}}\n// Test bcrypt verifier hash #{i}\n'
            pw = _pw(rng)
            pos = [('basic_auth {\n  alice ', None), (pw, "GENERIC_PASSWORD_SECRET"), ('\n}\n', None)]
        elif mode == 4:
            # Punycode xn-- domains, invalid truncated UUID tests, ANSI escape sequences, arbitrary test data strings
            neg = (
                f'testEncodeDecode(unicode = "個人.香港", punycode = "xn--{_tok(rng, 22).lower()}-{_hex(rng, 8)}")\n'
                f'assert parse_uuid("{_hex(rng, 8)}-{_hex(rng, 4)}-{_hex(rng, 4)}-{_hex(rng, 4)}-{_hex(rng, 5)}") is Error\n'
                f'const ansi = "\\x1b[32mrs\\x1b[0m"; // test fixture #{i}\n'
            )
            key = f"{_SKPROJ}{_tok(rng, 44)}"
            pos = [(f'const ansi = "\\x1b[32mok\\x1b[0m";\nconst OPENAI_KEY = "', None), (key, "AI_API_KEY"), ('";\n', None)]
        else:
            # Terraform RDS module block with ONLY db_name + username (no password!) vs hardcoded password
            neg = (
                f'module "replica_{i}" {{\n'
                f'  source                = "../../"\n'
                f'  engine_version        = local.engine_version\n'
                f'  allocated_storage     = local.allocated_storage\n'
                f'  db_name               = "replicaPostgresql"\n'
                f'  username              = "replica_postgresql"\n'
                f'  port                  = 5432\n'
                f'}}\n'
            )
            pw = _pw(rng)
            pos = [
                (f'module "replica_{i}" {{\n  db_name  = "replicaPostgresql"\n  username = "replica_postgresql"\n  password = "', None),
                (pw, "GENERIC_PASSWORD_SECRET"),
                ('"\n}\n', None),
            ]
        out.append(_make_ex(f"g23_o4_neg_{i:04d}", "en", "g23_o4_cert_neg", "g23_o4_cert", [(neg, None)], is_decoy=True))
        out.append(_make_ex(f"g23_o4_pos_{i:04d}", "en", "g23_o4_cert_pos", "g23_o4_cert", pos))
    return out


# ---------------------------------------------------------------------------
# O5: Multilingual Balance Guard (8 Training Languages) + Benign Wordlist Guard
# ---------------------------------------------------------------------------

def _build_o5_multilingual_and_wordlists(rng: random.Random, n_pairs: int = 640) -> list[TrainExample]:
    """Maintain >=26% non-English balance across 8 training languages (0 rows in held-out nl/pl/ar/ru/hi) + wordlist guard."""
    out: list[TrainExample] = []
    # 8 approved training languages only
    lang_frames = [
        ("de", "Commit-Autor: {name} <{email}> hat Workflow {act}@{sha} aktualisiert.", "Das temporäre Produktionspasswort für Redis lautet {sec} — bitte rotieren."),
        ("fr", "Auteur du commit : {name} <{email}> a mis à jour {act}@{sha}.", "Le mot de passe temporaire de la base de données est {sec} — à changer."),
        ("es", "Autor del commit: {name} <{email}> actualizó {act}@{sha}.", "La contraseña temporal de producción es {sec} — rotar después."),
        ("pt", "Autor do commit: {name} <{email}> atualizou {act}@{sha}.", "A senha temporária do servidor de produção é {sec} — altere depois."),
        ("ja", "コミット作成者: {name} <{email}> が {act}@{sha} を更新しました。", "本番環境の一時パスワードは {sec} です。ログイン後に変更してください。"),
        ("zh", "提交作者：{name} <{email}> 更新了工作流 {act}@{sha}。", "生产数据库的临时密码是 {sec}，请尽快轮换。"),
        ("ko", "커밋 작성자: {name} <{email}> 이(가) {act}@{sha} 를 업데이트했습니다.", "프로덕션 DB 임시 비밀번호는 {sec} 입니다. 로그인 후 변경하세요."),
        ("tr", "Commit yazarı: {name} <{email}> {act}@{sha} sürümünü güncelledi.", "Üretim veritabanı geçici şifresi {sec} — lütfen hemen değiştirin."),
    ]
    benign_words = [
        "apple", "bridge", "cactus", "dolphin", "engine", "forest", "glacier", "harbor",
        "island", "jungle", "kettle", "lantern", "meadow", "nebula", "orange", "planet",
        "quartz", "ribbon", "silver", "temple", "umbrella", "valley", "window", "zephyr",
        "anchor", "basket", "candle", "desert", "falcon", "garden", "helmet", "ivory",
    ]
    for i in range(n_pairs):
        lang, neg_t, pos_t = lang_frames[i % len(lang_frames)]
        if i % 8 == 7:
            # Benign non-secret vocabulary list / test fixture vs actual wallet seed phrase (in English / target lang)
            wl = " ".join(rng.sample(benign_words, 12))
            neg = f"// UI autocomplete dictionary fixture #{i} (not a wallet seed)\nconst WORD_CHOICES = \"{wl}\";\n"
            seed = " ".join(rng.sample(benign_words, 12))
            pos = [(f'WALLET_SEED_PHRASE="', None), (seed, "PRIVATE_KEY_MATERIAL"), ('"\n', None)]
            out.append(_make_ex(f"g23_o5_wl_neg_{i:04d}", "en", "g23_o5_wordlist_neg", "g23_o5_wl", [(neg, None)], is_decoy=True))
            out.append(_make_ex(f"g23_o5_wl_pos_{i:04d}", "en", "g23_o5_wordlist_pos", "g23_o5_wl", pos, is_critical=True))
            continue

        uid = rng.randint(1000000, 99999999)
        email = f"{uid}+dev{i}@users.noreply.github.com"
        sha = _hex(rng, 40)
        act = "actions/checkout" if i % 2 == 0 else "actions/create-github-app-token"
        neg = neg_t.format(name=f"Dev User {i}", email=email, act=act, sha=sha)
        sec = _pw(rng)
        pre, post = pos_t.split("{sec}")
        out.append(_make_ex(f"g23_o5_ml_neg_{i:04d}", lang, f"g23_o5_ml_{lang}_neg", "g23_o5_ml", [(neg, None)], is_decoy=True))
        out.append(_make_ex(f"g23_o5_ml_pos_{i:04d}", lang, f"g23_o5_ml_{lang}_pos", "g23_o5_ml", [(pre, None), (sec, "GENERIC_PASSWORD_SECRET"), (post, None)]))
    return out


# ---------------------------------------------------------------------------
# Phase 1: Assemble Zero-Leakage Gen 23 Corpus
# ---------------------------------------------------------------------------

def build_gen23_corpus(root: Path, scratch_dir: Path) -> Path:
    rng = random.Random(2026122723)
    eval_hashes = load_all_eval_hashes(root)
    tok = Tokenizer.from_file(str(root / "checkpoints" / "v14_onnx" / "tokenizer.json"))
    tok.no_truncation()

    # 1. Foundation-Preserving Replay from Gen 22 (`row_kind = 0`, 100% of v14 corpus excl. held-out langs)
    g22_path = root / "data" / "gen22_hardening_train.jsonl"
    assert g22_path.exists(), f"Missing Gen 22 foundation corpus: {g22_path}"
    replay_rows: list[TrainExample] = []
    for ex in load_train_dataset(g22_path):
        if (ex.language or "en").strip().lower() in _HELD_OUT_LANGS:
            continue
        replay_rows.append(
            TrainExample(
                id=f"r23_{ex.id}",
                text=ex.text,
                language=ex.language,
                category="g23_replay_v14",
                spans=ex.spans,
                rubric=ex.rubric,
                source="g23_replay_v14",
            )
        )
    print(f"[Gen 23 Data] Foundation-preserving v14 replay={len(replay_rows)}", flush=True)

    # 2. Pure-GT Real-World OSS Hardening Families (`row_kind = 1`)
    o1 = _build_o1_mined_real_oss(
        rng,
        scratch_dir / "gen23_mine_fp_docs.json",
        scratch_dir / "gen23_mine_clean_docs.json",
    )
    o2 = _build_o2_github_actions(rng, n_pairs=380)
    o3 = _build_o3_metadata_and_emails(rng, n_pairs=380)
    o4 = _build_o4_certs_nonces_and_tests(rng, n_pairs=360)
    o5 = _build_o5_multilingual_and_wordlists(rng, n_pairs=640)

    print(
        f"[Gen 23 Data] New families: O1_mined_oss={len(o1)}, O2_gha={len(o2)}, "
        f"O3_meta={len(o3)}, O4_certs_tests={len(o4)}, O5_ml_wl={len(o5)}",
        flush=True,
    )

    new_rows = o1 + o2 + o3 + o4 + o5

    # 3. Strict deduplication + zero-leakage filter + max_length=640 positive-span truncation guard
    tok_trunc = Tokenizer.from_file(str(root / "checkpoints" / "v14_onnx" / "tokenizer.json"))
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
    out_path = root / "data" / "gen23_real_oss_train.jsonl"
    save_train_dataset(final_rows, out_path)

    stats = audit_corpus_stats(out_path)
    langs = Counter(x.language for x in final_rows)
    print(
        f"[Gen 23 Data] Saved {len(final_rows)} unique rows -> {out_path} "
        f"(pos={stats['pos_count']} [{stats['pos_ratio']*100:.1f}%], neg={stats['neg_count']}, "
        f"non-en={stats['non_en_count']} [{stats['non_en_ratio']*100:.1f}%], "
        f"dropped: eval={dropped_eval}, dup={dropped_dup}, trunc={dropped_trunc})",
        flush=True,
    )
    print(f"[Gen 23 Data] Languages: {langs.most_common(12)}", flush=True)

    leaks = check_zero_leakage(root, out_path)
    assert leaks == 0, f"Leakage audit failed with {leaks} violations!"
    return out_path


# ---------------------------------------------------------------------------
# Phase 2: 4-Way LwF-QAT + Decoupled L2-SP Training anchored on v14
# ---------------------------------------------------------------------------

def _row_kind(ex: TrainExample) -> int:
    return 0 if ex.source == "g23_replay_v14" else 1


def _keep_raw_without_aug(ex: TrainExample) -> bool:
    return ex.text.startswith("$ ") or any(
        tag in ex.category for tag in ("pfx", "bareid", "minjs", "boundary", "g22_h2", "g22_h4", "g23_o1", "g23_o2", "g23_o4")
    )


def train_gen23_real_oss(
    root: Path,
    train_file: Path,
    *,
    epochs: int = 2,
    batch_size: int = 16,
    grad_accum: int = 2,
    wd_sp: float = 2.2,
) -> Path:
    v14_ckpt = root / "checkpoints" / "gen_22_3way_68_22_10_single_tier_crf"
    v14_onnx_dir = root / "checkpoints" / "v14_onnx"
    assert (v14_ckpt / "model_state.pt").exists(), f"Missing v14 PyTorch anchor checkpoint: {v14_ckpt}"
    assert (v14_onnx_dir / "model_int8.onnx").exists(), f"Missing v14 INT8 ONNX teacher: {v14_onnx_dir}"

    cfg = LwFQatConfig(
        generation=23,
        model_version="v15_raw",
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        wd_sp=wd_sp,
        lr_encoder=4.5e-6,
        lr_head=2.2e-5,
        lr_crf=8.0e-5,
        tok_kd_weight=2.8,
        rub_kd_weight=3.2,
        char_kd_weight=2.2,
        crf_anchor_weight=1.5,
        temp_min=1.55,
        temp_max=1.85,
        val_seed=2026122723,
        epoch_seed_base=2320,
    )
    return train_lwf_qat_generation(
        anchor_ckpt_dir=v14_ckpt,
        teacher_onnx_dir=v14_onnx_dir,
        train_file=train_file,
        out_ckpt_dir=root / "checkpoints" / "gen_23_raw_single_tier_crf",
        out_onnx_dir=root / "checkpoints" / "gen_23_raw_onnx",
        cfg=cfg,
        row_kind_fn=_row_kind,
        keep_raw_fn=_keep_raw_without_aug,
    )


def build_gen23_soups(root: Path, alphas: list[float]) -> None:
    build_same_basin_soups(
        root=root,
        anchor_ckpt_dir=root / "checkpoints" / "gen_22_3way_68_22_10_single_tier_crf",
        cand_ckpt_dir=root / "checkpoints" / "gen_23_raw_single_tier_crf",
        alphas=alphas,
        generation=23,
        prefix="gen_23_soup",
        anchor_label="v14",
        cand_label="gen23_raw",
        temp_min=1.55,
        temp_max=1.85,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gen 23 Real-World Organic OSS & Git-Diff FP Hardening Pipeline")
    parser.add_argument("--phase", required=True, choices=["data", "train", "soup", "all"])
    parser.add_argument("--scratch-dir", type=Path, required=True, help="Directory holding gen23_mine_*.json files.")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--wd-sp", type=float, default=2.8)
    parser.add_argument("--alphas", type=str, default="0.55,0.70,0.85")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    train_file = root / "data" / "gen23_real_oss_train.jsonl"

    if args.phase in ("data", "all"):
        build_gen23_corpus(root, args.scratch_dir)
    if args.phase in ("train", "all"):
        train_gen23_real_oss(
            root,
            train_file,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            wd_sp=args.wd_sp,
        )
    if args.phase in ("soup", "all"):
        alphas = [float(x.strip()) for x in args.alphas.split(",") if x.strip()]
        build_gen23_soups(root, alphas)


if __name__ == "__main__":
    main()
