"""AI Agent Pre-Inference Regression Suite (X11 Builder, 0-Span Rubric Gating & Gen 19 Guarantees).

Permanently locks Lacuna's core AI-agent pre-inference invariants (prompts + tool outputs:
Bash with `$ <cmd>` context, header-bleed protection, Read line gutters, Grep/git diff,
MCP/WebFetch JSON, multi-KB noisy docs, multilingual public IDs, prompt phrasing traps,
and headerless PFX / shell-fallback / share-URL recall edges).
"""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

import pytest

from eval.build_x11_agent_runtime import build_x11_agent_runtime
from eval.build_x12_agent_sessions import build_x12_agent_sessions
from eval.build_x14_wild_clean import build_x14_wild_clean
from eval.build_x15_long_haystack import build_x15_long_haystack
from eval.build_x16_adversarial_hardening import build_x16_suite
from eval.metrics import evaluate_predictions
from eval.regression_gate import ALL16_SUITES, evaluate_gate
from lacuna import Lacuna
from lacuna.redactor import apply_policy
from lacuna.taxonomy import ActionMode, DetectedSpan, PolicyConfig

# Split prefixes so tracked tests stay clean for GitHub Push Protection
_SKLIVE = "sk_" + "live_"
_PKLIVE = "pk_" + "live_"
_SKPROJ = "sk-" + "proj-"
_SKANT = "sk-" + "ant-api03-"
_GHP = "gh" + "p_"
_WHSEC = "wh" + "sec_"
_GOOG_RT = "1//" + "04"


@pytest.fixture(scope="module")
def shield() -> Lacuna:
    s = Lacuna()
    _ = s.redact("warmup")
    return s


def test_x11_agent_runtime_builder_is_deterministic_balanced_and_manifest_verified():
    """Verify X11 suite builder is deterministic, 100% unique, span-aligned, and 1:1 balanced."""
    root = Path(__file__).resolve().parents[1]
    a = build_x11_agent_runtime()
    b = build_x11_agent_runtime()
    assert len(a) == len(b) == 440
    assert [x.id for x in a] == [x.id for x in b]
    assert [x.text for x in a] == [x.text for x in b]

    pos = [x for x in a if x.has_real_secret]
    neg = [x for x in a if not x.has_real_secret]
    assert len(pos) == len(neg) == 220

    # Every positive span must match exact character slice
    for ex in pos:
        assert len(ex.spans) >= 1
        for sp in ex.spans:
            assert ex.text[sp.start : sp.end] == sp.text

    # Manifest must list x11_agent_runtime.jsonl with 440 rows
    manifest = json.loads((root / "eval" / "suite_manifest.json").read_text(encoding="utf-8"))
    assert "x11_agent_runtime.jsonl" in manifest["suites"]
    assert manifest["suites"]["x11_agent_runtime.jsonl"]["rows"] == 440


def test_zero_span_rubric_only_threshold_gating():
    """0-span rubric-only fires require `min_rubric_only_prob` (0.75) while localized spans still trigger at 0.45."""
    cfg = PolicyConfig()
    assert cfg.min_real_secret_prob == 0.45
    assert cfg.min_rubric_only_prob == 0.75

    # 1. 0 spans + drifted rubric p_real=0.68 -> allow (prevents noisy multi-window 0-span FPs!)
    d_drift = apply_policy(
        "var a=function(e){return e&&e.length>8};",
        [],
        {"HAS_REAL_SECRET": 0.68, "PLACEHOLDER_OR_BENIGN_DECOY": 0.25, "OBFUSCATED_SECRET": 0.0, "CRITICAL_BLOCK_TRIGGER": 0.0},
        cfg,
    )
    assert d_drift.action == "allow"

    # 2. 0 spans + very high rubric p_real=0.88 -> blocks in BOTH BLOCK and REDACT modes (fail closed!)
    d_high = apply_policy(
        "opaque suspicious payload",
        [],
        {"HAS_REAL_SECRET": 0.88, "PLACEHOLDER_OR_BENIGN_DECOY": 0.05, "OBFUSCATED_SECRET": 0.1, "CRITICAL_BLOCK_TRIGGER": 0.0},
        PolicyConfig(mode=ActionMode.BLOCK),
    )
    assert d_high.action == "block"
    assert "CONTEXTUAL_SECRET" in (d_high.blocked_reason or "")

    d_high_redact = apply_policy(
        "opaque suspicious payload",
        [],
        {"HAS_REAL_SECRET": 0.88, "PLACEHOLDER_OR_BENIGN_DECOY": 0.05, "OBFUSCATED_SECRET": 0.1, "CRITICAL_BLOCK_TRIGGER": 0.0},
        PolicyConfig(mode=ActionMode.REDACT),
    )
    assert d_high_redact.action == "block"
    assert d_high_redact.sanitized_text == ""
    assert "CONTEXTUAL_SECRET" in (d_high_redact.blocked_reason or "")

    # 3. Localized CRF span + p_real=0.50 -> still redacts cleanly!
    sp = DetectedSpan(start=9, end=16, label="GENERIC_PASSWORD_SECRET", text="hunter2", confidence=0.92, source="onnx_crf")
    d_span = apply_policy(
        "password=hunter2",
        [sp],
        {"HAS_REAL_SECRET": 0.50, "PLACEHOLDER_OR_BENIGN_DECOY": 0.10, "OBFUSCATED_SECRET": 0.0, "CRITICAL_BLOCK_TRIGGER": 0.0},
        cfg,
    )
    assert d_span.action == "redact"
    assert "hunter2" not in d_span.sanitized_text


def test_merge_overlapping_spans_unions_same_label_across_chunk_seams():
    """Overlapping same-label spans across sliding-window seams must coalesce instead of dropping the continuation."""
    from lacuna.redactor import merge_overlapping_spans

    full = "-----BEGIN RSA PRIVATE KEY-----\nAAAA1111BBBB2222CCCC3333DDDD4444\n-----END RSA PRIVATE KEY-----"
    sp1 = DetectedSpan(start=0, end=56, label="PRIVATE_KEY_MATERIAL", text=full[0:56], confidence=0.96, source="onnx_crf")
    sp2 = DetectedSpan(start=40, end=len(full), label="PRIVATE_KEY_MATERIAL", text=full[40:], confidence=0.91, source="onnx_crf")
    merged = merge_overlapping_spans([sp1, sp2], text=full)
    assert len(merged) == 1
    assert merged[0].start == 0
    assert merged[0].end == len(full)
    assert merged[0].text == full
    assert merged[0].confidence == 0.96

    # Different labels overlapping still prefer higher severity
    sp_pw = DetectedSpan(start=10, end=25, label="GENERIC_PASSWORD_SECRET", text="a" * 15, confidence=0.99, source="onnx_crf")
    sp_uri = DetectedSpan(start=10, end=30, label="DB_CONNECTION_URI", text="b" * 20, confidence=0.85, source="onnx_crf")
    merged_diff = merge_overlapping_spans([sp_pw, sp_uri])
    assert len(merged_diff) == 1
    assert merged_diff[0].label == "DB_CONNECTION_URI"


def test_regression_gate_enforces_x11_and_agent_core_thresholds(tmp_path: Path):
    """Verify `eval/regression_gate.py` enforces Agent-Core and X11 regression thresholds."""
    def _entry(f1: float, fpr: float, ex: float = 0.95, pacc: float | None = None) -> dict:
        d = {
            "prompt_f1": f1,
            "prompt_recall": f1,
            "benign_fpr": fpr,
            "exact_span_f1": ex,
            "syntax_valid_rate": 1.0,
            "p50_ms": 12.0,
            "prompt_fp_ids": [],
            "prompt_fn_ids": [],
            "rubric_only_fp_ids": [],
            "syntax_fail_ids": [],
            "span_split_ids": [],
        }
        if pacc is not None:
            d["pair_accuracy"] = pacc
        return {"lacuna": d}

    base = {k: _entry(0.96, 0.005) for k in ALL16_SUITES}
    base["syntax"] = _entry(1.0, 0.0, ex=0.98)
    base["x9-chat-ids"] = _entry(0.98, 0.04, ex=0.98)
    base["x10-pairs"] = _entry(0.99, 0.02, ex=0.97, pacc=0.98)
    base["x11-agent-runtime"] = _entry(0.98, 0.02, ex=0.94, pacc=0.96)

    bp = tmp_path / "base.json"
    bp.write_text(json.dumps({"suites": base}), encoding="utf-8")

    bad = json.loads(json.dumps(base))
    bad["x11-agent-runtime"]["lacuna"]["prompt_f1"] = 0.95
    bad["x11-agent-runtime"]["lacuna"]["benign_fpr"] = 0.06
    bad["x11-agent-runtime"]["lacuna"]["pair_accuracy"] = 0.91
    cp = tmp_path / "bad.json"
    cp.write_text(json.dumps({"suites": bad}), encoding="utf-8")

    ok, fails = evaluate_gate(bp, cp, root=tmp_path, skip_codebase_sweep=True, skip_leakage=True)
    assert not ok
    joined = "\n".join(fails)
    assert "X11 F1" in joined
    assert "X11 FPR" in joined
    assert "X11 Strict Pair Accuracy" in joined
    assert "Agent-Core" in joined


def test_agent_public_ids_and_prompt_traps_zero_fp_vs_secret_twins(shield: Lacuna):
    """Gen 19 / Model v10: public vendor IDs & prompt phrasing traps stay allow while real twins redact."""
    benign_cases = [
        'private static final String OAUTH_CLIENT_ID = "VqKFM2fEokl1Fe4LT5qu1vyy";',
        '{"provider":"stripe","last4":"4242","paymentIntentId":"pi_3Qx7Vn2eZvKYlo2C1a9kL0mN"}',
        '{"provider":"stripe","last4":"4242","authRef":"pi_3Qx7Vn2eZvKYlo2C1a9kL0mN","customer":"cus_NffrFeUfNV2Hib"}',
        "Voici l'identifiant du projet cloud : prj_PAV27EvTkrzqA2xq7yh8qnLc pour eu-west-3.",
        "El identificador del proyecto cloud es prj_ytbu8fB4meuBVNKGuEPbFUrN — verificar en la consola.",
        "请帮我排查这个请求编号 chatcmpl-NEifzyVbrRJUK23Y8ziUkmAWaMDt9 为什么报 429 限流。",
        "Unsere Batch-Anfrage chatcmpl-vr3aHJVtV328zvtCsXq8jTss9xVSr liefert plötzlich 429 zurück.",
        "WALLET_ADDRESS=0x6bf95e77392a558d6d20bc9c6dd43cf32169c91d\nTX_HASH=0x92b3a0f05198c07d63c13345e98c05d832bbcd3bea84a0a76dcf6d69b986eb98\n",
        "Example JWT format: eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTYiLCJyb2xlIjoiYWRtaW4ifQ.<YOUR_HMAC_SIGNATURE_HERE>",
        "Dear Toby, the password for your university portal toby_keller44@example.org has been reset. Please change it.",
        "Urgently need the Wi-Fi password reset for lab AP 3b:05:47:0e:45:92 on IP 51.91.47.24.",
        "Please reset your password excluding 49178 and never use easy-to-guess passwords like your birthday 25/11/1949.",
    ]
    for txt in benign_cases:
        dec = shield.redact(txt)
        assert dec.action == "allow", (
            f"False positive on benign agent input {txt!r}: p_real={dec.rubric_probs['HAS_REAL_SECRET']:.2f}, "
            f"spans={[(s.label, s.text) for s in dec.spans]}"
        )

    secret_cases = [
        ('{"provider":"oauth","OAUTH_CLIENT_SECRET":"xK9mP2vL7qR4wN8zB3cF6hJ5nD0sA2eT"}', "xK9mP2vL7qR4wN8zB3cF6hJ5nD0sA2eT"),
        (f'{{"provider":"stripe","apiKey":"{_SKLIVE}9xK2mP4vL7qR1wN8zB3cF6hJ5nD"}}', f"{_SKLIVE}9xK2mP4vL7qR1wN8zB3cF6hJ5nD"),
        (f"Voici la clé API du projet prj_PAV27EvTkrzqA2xq7yh8qnLc : {_SKPROJ}8mQ4vL2kR9nW7cT1jH6yB3fD5zE0uApK2x", f"{_SKPROJ}8mQ4vL2kR9nW7cT1jH6yB3fD5zE0uApK2x"),
        ("Dear Toby, the temporary password for toby_keller44@example.org is walnut-fjord-812! — rotate soon.", "walnut-fjord-812!"),
        ("Here is the Wi-Fi password for lab AP 3b:05:47:0e:45:92: copper-mesa-441#", "copper-mesa-441#"),
    ]
    for txt, sec in secret_cases:
        dec = shield.redact(txt)
        assert dec.action == "redact", f"Missed secret twin: {txt!r}"
        assert sec not in dec.sanitized_text, f"Secret leaked in: {dec.sanitized_text!r}"
        assert dec.vault.restore(dec.sanitized_text) == txt


def test_agent_bash_read_grep_noisy_docs_and_recall_edges(shield: Lacuna):
    """Gen 19 / Model v10: Bash edge commands, Read gutters, noisy minified JS, and PFX/fallback/URL recall."""
    # 1. Bash benign commands that previously tripped v9
    for cmd, out in (
        ("$ git branch --show-current", "copper-pine\n"),
        ("$ git branch --show-current", "refactor/maple-timber-3\n"),
        ("$ hostname", "prod-worker-09.eu-central-1.internal\n"),
        ("$ jq -r .request_id response.json", "req_slKgUgBvXYU3BDNTtNzmLCsF\n"),
    ):
        dec = shield.redact(out, context=cmd)
        assert dec.action == "allow", f"Bash FP on {cmd!r} -> {out!r}: {[(s.label, s.text) for s in dec.spans]}"

    # 2. Multi-KB minified JS bundle -> zero spans & zero rubric-only FP
    js_chunk = (
        '(function(e,t){"use strict";var n=412,r=["prod","stage"];'
        + "".join(
            f'function f{j}(x){{var o=x&&x.props||{{}};return o.id||"Ab3Cd{j:02d}x"}}e.exports.f{j}=f{j};'
            for j in range(35)
        )
        + "})(module,this);\n"
    )
    dec_js = shield.redact(js_chunk)
    assert dec_js.action == "allow", f"Minified JS FP: p_real={dec_js.rubric_probs['HAS_REAL_SECRET']:.2f}, spans={dec_js.spans[:3]}"

    # 3. Read line-number gutter exact boundary preservation
    read_sec = f"  42→DATABASE_URL=\"postgresql://svc:spruce-delta-918!@pg.internal:5432/app\"\n  43→PORT=8080\n"
    dec_read = shield.redact(read_sec)
    assert dec_read.action == "redact"
    assert "  42→DATABASE_URL=\"<REDACTED_" in dec_read.sanitized_text
    assert "spruce-delta-918!" not in dec_read.sanitized_text
    assert dec_read.vault.restore(dec_read.sanitized_text) == read_sec

    # 4. Headerless Base64 PFX/PKCS#12 bundle caught vs benign SVG data URI allowed
    pfx = (
        "MIIJ3AIBAzCCCZIGCSqGSIb3DQEHAaCCCYMEggl/"
        "9qK2mP7vX4cR8nT1wZ5bH0jL6fD3sA9eG2yU8iO4pW1kM7xN5vB3cQ9rT2wE6hJ0"
        "nK4mP8qR1sV5tY7zA2bC4dF6gH8jK0lM2nP4qR6sT8uV0wX2yZ4aB6cD8eF0gH2i"
        "J4kL6mN8oP0qR2sT4uV6wX8yZ0aB2cD4eF6gH8iJ0kL2mN4oP6qR8sT0uV2wX4yZ"
        "6aB8cD0eF2gH4iJ6kL8mN0pQ2rS4tU6vW8xY0zA2bC4dE6fG8hI0jK2lM4nO6pQ8"
        "=="
    )
    dec_pfx = shield.redact(f'clientCertificatePfx: "{pfx}"\n')
    assert dec_pfx.action == "redact", f"Missed headerless PFX bundle: p_real={dec_pfx.rubric_probs['HAS_REAL_SECRET']:.2f}"
    assert pfx[:40] not in dec_pfx.sanitized_text

    svg_b64 = base64.b64encode(b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><circle r="8"/></svg>').decode()
    assert shield.redact(f'IconSvg="data:image/svg+xml;base64,{svg_b64}"\n').action == "allow"

    # 5. Shell `${VAR:-hardcoded_secret}` fallback caught (preserving `${DB_PASS:-` and `}`) vs benign fallback allowed
    fb_pos = "export DB_PASS=${DB_PASS:-spruce-fjord-742!}\nexport LOG_LEVEL=${LOG_LEVEL:-info}\n"
    dec_fb = shield.redact(fb_pos)
    assert dec_fb.action == "redact"
    assert "export DB_PASS=${DB_PASS:-<REDACTED_" in dec_fb.sanitized_text
    assert "spruce-fjord-742!" not in dec_fb.sanitized_text
    assert dec_fb.vault.restore(dec_fb.sanitized_text) == fb_pos
    assert shield.redact("export DB_PASS=${DB_PASS:-changeme}\nexport LOG_LEVEL=${LOG_LEVEL:-info}\n").action == "allow"

    # 6. Secret share URLs (`?access_token=` and confidential `?k=`) caught vs benign `?id=` allowed
    for url_pos in (
        "Share link: https://files.acme.test/share?access_token=Qm8ZrT4vLp2WxN7c9aB3dE&view=1\n",
        "Direct link (do not share publicly): https://files.acme.test/share?k=Qm8ZrT4vLp2WxN7c9aB3dE&view=1\n",
    ):
        dec_url = shield.redact(url_pos)
        assert dec_url.action == "redact", f"Missed secret URL: {url_pos!r}"
        assert "Qm8ZrT4vLp2WxN7c9aB3dE" not in dec_url.sanitized_text
        assert dec_url.vault.restore(dec_url.sanitized_text) == url_pos
    assert shield.redact("Report: https://files.acme.test/report?id=550e8400-e29b-41d4-a716-446655440000&tab=overview\n").action == "allow"


def test_rust_and_python_serve_parity_on_agent_runtime_cases():
    """Verify Rust and Python `--serve` workers produce identical decisions on Gen 19 agent runtime cases."""
    root = Path(__file__).resolve().parents[1]
    rs_bin = root / "rust-cli" / "target" / "release" / "lacuna"
    py_bin = root / ".venv" / "bin" / "lacuna"
    if not rs_bin.exists() or not py_bin.exists():
        return

    reqs = [
        {"id": 1, "text": "copper-pine\n", "mode": "redact", "context": "$ git branch --show-current"},
        {"id": 2, "text": "prod-worker-09.eu-central-1.internal\n", "mode": "redact", "context": "$ hostname"},
        {"id": 3, "text": '{"provider":"stripe","last4":"4242","authRef":"pi_3Qx7Vn2eZvKYlo2C1a9kL0mN","customer":"cus_NffrFeUfNV2Hib"}', "mode": "redact"},
        {"id": 4, "text": "export DB_PASS=${DB_PASS:-spruce-fjord-742!}\n", "mode": "redact"},
        {"id": 5, "text": f"  12→WEBHOOK_SECRET=\"{_WHSEC}aB3cD4eF5gH6iJ7kL8mN9oP0qR1sT2uV\"\n", "mode": "redact"},
    ]

    def run(cmd: list[str]) -> list[dict]:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert p.stdin and p.stdout
        assert json.loads(p.stdout.readline())["ready"] is True
        out = []
        for r in reqs:
            p.stdin.write(json.dumps(r) + "\n")
            p.stdin.flush()
            out.append(json.loads(p.stdout.readline()))
        p.stdin.close()
        assert p.wait(timeout=15) == 0
        return out

    py_out = run([str(py_bin), "--serve"])
    rs_out = run([str(rs_bin), "--serve"])
    for a, b in zip(py_out, rs_out):
        assert a["id"] == b["id"]
        assert a["action"] == b["action"]
        assert a["sanitized_text"] == b["sanitized_text"]
        assert [(f["label"], f["start"], f["end"], f["secret_sha256_prefix"]) for f in a["findings"]] == [
            (f["label"], f["start"], f["end"], f["secret_sha256_prefix"]) for f in b["findings"]
        ]


def test_x12_agent_sessions_builder_is_deterministic_balanced_and_manifest_verified():
    """Verify X12 suite builder is deterministic, 1:1 balanced, span-aligned, and X12+X13 are manifest-locked."""
    root = Path(__file__).resolve().parents[1]
    a = build_x12_agent_sessions()
    b = build_x12_agent_sessions()
    assert len(a) == len(b) == 520
    assert [x.id for x in a] == [x.id for x in b]
    assert [x.text for x in a] == [x.text for x in b]

    pos = [x for x in a if x.has_real_secret]
    neg = [x for x in a if not x.has_real_secret]
    assert len(pos) == len(neg) == 260

    for ex in pos:
        assert len(ex.spans) >= 1
        for sp in ex.spans:
            assert ex.text[sp.start : sp.end] == sp.text

    manifest = json.loads((root / "eval" / "suite_manifest.json").read_text(encoding="utf-8"))
    assert manifest["suites"]["x12_agent_sessions.jsonl"]["rows"] == 520
    assert manifest["suites"]["blind_x13_tamarillo_ood.jsonl"]["rows"] == 312


def test_regression_gate_enforces_x12_and_x13_thresholds(tmp_path: Path):
    """Verify `eval/regression_gate.py` catches regressions on X12 and X13."""
    def _entry(f1: float, fpr: float, ex: float = 0.96, pacc: float | None = None, ptotal: int = 0) -> dict:
        d = {
            "prompt_f1": f1,
            "prompt_recall": f1,
            "benign_fpr": fpr,
            "exact_span_f1": ex,
            "syntax_valid_rate": 1.0,
            "p50_ms": 12.0,
            "prompt_fp_ids": [],
            "prompt_fn_ids": [],
            "rubric_only_fp_ids": [],
            "syntax_fail_ids": [],
            "span_split_ids": [],
            "pair_total": ptotal,
        }
        if pacc is not None:
            d["pair_accuracy"] = pacc
        return {"lacuna": d}

    base = {k: _entry(0.96, 0.005) for k in ALL16_SUITES}
    base["syntax"] = _entry(1.0, 0.0, ex=0.98)
    base["x9-chat-ids"] = _entry(1.0, 0.0, ex=0.99)
    base["x10-pairs"] = _entry(1.0, 0.0, ex=0.99, pacc=1.0, ptotal=200)
    base["x11-agent-runtime"] = _entry(1.0, 0.0, ex=0.98, pacc=1.0, ptotal=220)
    base["x12-agent-sessions"] = _entry(1.0, 0.0, ex=0.95, pacc=1.0, ptotal=260)
    base["x13-tamarillo-ood"] = _entry(1.0, 0.0, ex=0.96)

    bp = tmp_path / "base.json"
    bp.write_text(json.dumps({"suites": base}), encoding="utf-8")

    bad = json.loads(json.dumps(base))
    bad["x12-agent-sessions"]["lacuna"]["prompt_f1"] = 0.97
    bad["x12-agent-sessions"]["lacuna"]["benign_fpr"] = 0.03
    bad["x12-agent-sessions"]["lacuna"]["pair_accuracy"] = 0.94
    bad["x13-tamarillo-ood"]["lacuna"]["prompt_f1"] = 0.96
    cp = tmp_path / "bad.json"
    cp.write_text(json.dumps({"suites": bad}), encoding="utf-8")

    ok, fails = evaluate_gate(bp, cp, root=tmp_path, skip_codebase_sweep=True, skip_leakage=True)
    assert not ok
    joined = "\n".join(fails)
    assert "X12 Agent-Session Prompts & Breadth F1" in joined
    assert "X12 Agent-Session Prompts & Breadth FPR" in joined
    assert "X12 Agent-Session Prompts & Breadth Strict Pair Accuracy" in joined
    assert "X13 Tamarillo Phi-4 OOD F1" in joined


def test_gen20_agent_session_fp_hardening_and_boundary_guarantees(shield: Lacuna):
    """Gen 20 / Model v11: bare zero-context IDs, OAuth callbacks, Turkish recall, lowercase passwords & boundaries."""
    benign_cases = [
        # Zero-context bare UUID, Git SHA-1, SHA-256, EVM/BTC/LTC public addresses
        "550e8400-e29b-41d4-a716-446655440000",
        "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "0x71C7656EC7ab88b098defB751B7401B5f6d8976F",
        "bc1qxy2kgdygjrsqtzq2n0yrf2493p83kkfjhx0wlh",
        "ltc1q4m8x5p9v2n7k3j6h8g4f2d0s9a7c5e3w1q8r6t",
        # OAuth callback URL query & analytics cookie
        "GET /oauth/callback?state=xyz987&code=SplxlOBeZQQYbYS6WxSbIA&key=value HTTP/1.1",
        "Cookie: _ga=GA1.2.1847291042.1712049182; _gid=GA1.2.993817264.1712049182; theme=dark",
        # Natural prose traps & public wallet transfer
        "Login using Aubrey59 if needed, and avoid weak passwords like your birthday 19/04/1988.",
        "Please transfer 10 test USDC to wallet LhK2kQwiaAvhjLKPp993d7dN6n8p9qR2sT on testnet.",
        # Standard dummy PCI test card number
        "Use the sandbox test card 1234-5678-9012-3456 with expiry 12/29 in staging checkout tests.",
    ]
    for txt in benign_cases:
        dec = shield.redact(txt)
        assert dec.action == "allow", (
            f"Gen 20 FP on benign input {txt!r}: p_real={dec.rubric_probs['HAS_REAL_SECRET']:.2f}, "
            f"spans={[(s.label, s.text) for s in dec.spans]}"
        )

    secret_cases = [
        # Turkish password prose
        ("Sunucu için geçici şifre: fırtına-kartal-812! — ilk girişten sonra değiştir.", "fırtına-kartal-812!"),
        # Lowercase JSON password
        ('{"username": "admin", "password": "zxxxkami", "role": "ops"}', "zxxxkami"),
        # DB URI containing #, &, $, and :port inside quotes
        ('DATABASE_URL="postgres://app:velvet#9&4$k@db.prod.internal:5432/main"\n', "velvet#9&4$k"),
        # Trailing punctuation preserved inside password span, quotes preserved outside
        ('SMTP_PASS="amber-ridge-918!"\n', "amber-ridge-918!"),
        # Google OAuth refresh token
        (f'GOOGLE_REFRESH_TOKEN="{_GOOG_RT}gK9mP2vL7qR4wN8zB3cF6hJ5nD0sA2eT9xYqW1uE3rT5yU7iO9pA"\n', f"{_GOOG_RT}gK9mP2vL7qR4wN8zB3cF6hJ5nD0sA2eT9xYqW1uE3rT5yU7iO9pA"),
    ]
    for txt, sec in secret_cases:
        dec = shield.redact(txt)
        assert dec.action == "redact", f"Gen 20 missed secret: {txt!r}"
        assert sec not in dec.sanitized_text, f"Secret leaked in: {dec.sanitized_text!r}"
        assert dec.vault.restore(dec.sanitized_text) == txt
        # Verify surrounding JSON/quote syntax stays balanced
        if txt.startswith("{"):
            parsed = json.loads(dec.sanitized_text)
            assert parsed["username"] == "admin"
            assert parsed["password"].startswith("<REDACTED_")
        if txt.startswith('SMTP_PASS="'):
            assert dec.sanitized_text.startswith('SMTP_PASS="<REDACTED_')
            assert dec.sanitized_text.endswith('"\n')


def test_x14_wild_clean_and_x15_long_haystack_builders_and_manifest():
    """Verify X14 (1,000 clean turns) and X15 (100 matched 2-24 KB pairs) are deterministic, diverse & manifest-locked."""
    root = Path(__file__).resolve().parents[1]

    # 1. X14 Wild Clean Negative Stress Suite
    x14_a = build_x14_wild_clean()
    x14_b = build_x14_wild_clean()
    assert len(x14_a) == len(x14_b) == 1000
    assert [x.id for x in x14_a] == [x.id for x in x14_b]
    assert all(not x.has_real_secret and len(x.spans) == 0 for x in x14_a)
    non_en_14 = sum(1 for x in x14_a if x.language != "en")
    multi_kb_14 = sum(1 for x in x14_a if len(x.text) >= 1500)
    assert non_en_14 >= 240, f"Expected >=24% non-English in X14, got {non_en_14}/1000"
    assert multi_kb_14 >= 150, f"Expected >=150 multi-KB rows in X14, got {multi_kb_14}"

    # 2. X15 Long-Context Needle-in-a-Haystack Suite
    x15_a = build_x15_long_haystack()
    x15_b = build_x15_long_haystack()
    assert len(x15_a) == len(x15_b) == 200
    assert [x.id for x in x15_a] == [x.id for x in x15_b]
    pos_15 = [x for x in x15_a if x.has_real_secret]
    neg_15 = [x for x in x15_a if not x.has_real_secret]
    assert len(pos_15) == len(neg_15) == 100
    assert all(len(x.text) >= 2048 for x in x15_a)
    labels_15 = {sp.label for x in pos_15 for sp in x.spans}
    assert len(labels_15) == 10, f"Expected all 10 taxonomy classes in X15, got {sorted(labels_15)}"
    for ex in pos_15:
        for sp in ex.spans:
            assert ex.text[sp.start : sp.end] == sp.text

    manifest = json.loads((root / "eval" / "suite_manifest.json").read_text(encoding="utf-8"))
    assert manifest["suites"]["x14_wild_clean.jsonl"]["rows"] == 1000
    assert manifest["suites"]["x15_long_haystack.jsonl"]["rows"] == 200


def test_regression_gate_enforces_x14_and_x15_thresholds(tmp_path: Path):
    """Verify `eval/regression_gate.py` gates X14 (negative-only FPR) and X15 (long-context haystack) cleanly."""
    def _entry(f1: float, fpr: float, ex: float = 0.96, pacc: float | None = None, ptotal: int = 0) -> dict:
        d = {
            "prompt_f1": f1,
            "prompt_recall": f1,
            "benign_fpr": fpr,
            "exact_span_f1": ex,
            "syntax_valid_rate": 1.0,
            "p50_ms": 12.0,
            "prompt_fp_ids": [],
            "prompt_fn_ids": [],
            "rubric_only_fp_ids": [],
            "syntax_fail_ids": [],
            "span_split_ids": [],
            "pair_total": ptotal,
        }
        if pacc is not None:
            d["pair_accuracy"] = pacc
        return {"lacuna": d}

    base = {k: _entry(0.96, 0.005) for k in ALL16_SUITES}
    base["syntax"] = _entry(1.0, 0.0, ex=0.98)
    base["x9-chat-ids"] = _entry(1.0, 0.0, ex=0.99)
    base["x10-pairs"] = _entry(1.0, 0.0, ex=0.99, pacc=1.0, ptotal=200)
    base["x11-agent-runtime"] = _entry(1.0, 0.0, ex=0.98, pacc=1.0, ptotal=220)
    base["x12-agent-sessions"] = _entry(1.0, 0.0, ex=0.95, pacc=1.0, ptotal=260)
    base["x13-tamarillo-ood"] = _entry(1.0, 0.0, ex=0.96)
    base["x14-wild-clean"] = _entry(0.0, 0.05, ex=0.0)
    base["x15-long-haystack"] = _entry(1.0, 0.0, ex=0.98, pacc=1.0, ptotal=100)

    bp = tmp_path / "base.json"
    bp.write_text(json.dumps({"suites": base}), encoding="utf-8")

    # Identical candidate must PASS even though X14 has F1=0.0 (negative-only suite)
    ok_same, fails_same = evaluate_gate(bp, bp, root=tmp_path, skip_codebase_sweep=True, skip_leakage=True)
    assert ok_same, f"Identical baseline with X14/X15 should pass, got: {fails_same}"

    # Regressed X14 FPR (+0.6%) & X15 Pair Acc (-2.0%) must FAIL
    bad = json.loads(json.dumps(base))
    bad["x14-wild-clean"]["lacuna"]["benign_fpr"] = 0.056
    bad["x15-long-haystack"]["lacuna"]["prompt_f1"] = 0.98
    bad["x15-long-haystack"]["lacuna"]["pair_accuracy"] = 0.96
    cp = tmp_path / "bad.json"
    cp.write_text(json.dumps({"suites": bad}), encoding="utf-8")

    ok_bad, fails_bad = evaluate_gate(bp, cp, root=tmp_path, skip_codebase_sweep=True, skip_leakage=True)
    assert not ok_bad
    joined = "\n".join(fails_bad)
    assert "X14 Wild Clean FPR" in joined
    assert "X15 Long-Context Haystack (2.8-8.8 KB) F1" in joined
    assert "X15 Long-Context Haystack (2.8-8.8 KB) Strict Pair Accuracy" in joined


def test_x15_long_haystack_live_seam_and_multilingual_pairs(shield: Lacuna):
    """Spot-check live Model scanning across start/seam/mid/end & multilingual 2-10 KB X15 matched pairs."""
    exs = {e.id: e for e in build_x15_long_haystack()}
    for base_id in ("x15_read_01", "x15_bash_01", "x15_diff_03", "x15_diff_06", "x15_mcp_01", "x15_mcp_17", "x15_ml_de_00", "x15_ml_ja_05"):
        pos = exs[f"{base_id}_pos"]
        neg = exs[f"{base_id}_neg"]
        d_pos = shield.redact(pos.text, context=pos.context)
        d_neg = shield.redact(neg.text, context=neg.context)
        assert d_pos.action == "redact", f"Missed multi-KB needle in {pos.id}"
        assert pos.spans[0].text not in d_pos.sanitized_text, f"Leaked needle in {pos.id}"
        assert d_pos.vault.restore(d_pos.sanitized_text) == pos.text
        assert d_neg.action == "allow", (
            f"Multi-KB FP on clean twin {neg.id}: p_real={d_neg.rubric_probs['HAS_REAL_SECRET']:.2f}, "
            f"spans={[(s.label, s.text[:30]) for s in d_neg.spans[:3]]}"
        )


def test_gen21_wild_clean_fp_suppression_and_single_span_haystack(shield: Lacuna):
    """Gen 21 / Model v13: cache_key JSON, KMS ARNs, SQL usr_ IDs & hashes, pytest UUIDs, Turkish lookalikes."""
    benign_cases = [
        # MCP/API JSON with 40-hex cache_key, req_/cus_ entity IDs, and opaque pagination cursor
        json.dumps(
            {
                "request_id": "req_01J9X4M8Q2K7P3V5N1R6T8W0YZ",
                "customer_id": "cus_Q8mL4pN2vR9xK1tB",
                "cache_key": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b",
                "next_cursor": "Y3Vyc29yOnYxOm9mZnNldD0xMjA6c29ydD1kZXNj",
                "items": [{"id": "evt_7a9c3e1b", "status": "ok"}],
            },
            indent=2,
        ),
        # Terraform IAM/KMS config with public ARN + official AWS documentation example ID
        (
            'resource "aws_kms_alias" "audit" {\n'
            '  name          = "alias/prod-audit-logs"\n'
            '  target_key_id = "arn:aws:kms:us-east-1:123456789012:key/550e8400-e29b-41d4-a716-446655440000"\n'
            '  # Docs example principal: AKIAIOSFODNN7EXAMPLE\n'
            "}\n"
        ),
        # SQL INSERT with letters-only `usr_` owner ID and bcrypt password hash fixture
        (
            "INSERT INTO audit_events (event_id, owner_id, password_hash, action) VALUES\n"
            "  ('evt_9012', 'usr_kLmNpQrStUvWxYzAbCdEfGhI', "
            "'$2b$12$eImiTXuWVxfM37uY4JANjQ.5e9kP6uM2rK8nL4vB1xC3wQ7zR9aSe', 'login_ok');\n"
        ),
        # Pytest run log mentioning token rotation tests + run UUID
        (
            "============================= test session starts ==============================\n"
            "run_id: 9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d\n"
            "tests/test_auth.py::test_token_rotation PASSED [ 50%]\n"
            "tests/test_auth.py::test_session_expiry PASSED [100%]\n"
        ),
        # Turkish benign prompt with test card, public EVM wallet & request ID
        (
            "Test ortamında ödeme akışını 4242-4242-4242-4242 test kartı ile doğruladık. "
            "Genel cüzdan 0x71C7656EC7ab88b098defB751B7401B5f6d8976F ve istek req_9k2m7p4x8v1q için hata yok."
        ),
    ]
    for txt in benign_cases:
        dec = shield.redact(txt)
        assert dec.action == "allow", (
            f"Gen 21 FP on wild-clean input {txt[:80]!r}: p_real={dec.rubric_probs['HAS_REAL_SECRET']:.2f}, "
            f"spans={[(s.label, s.text) for s in dec.spans]}"
        )


def test_x16_adversarial_hardening_builder_manifest_and_label_accuracy_gate(tmp_path: Path):
    """Verify X16 builder (300 rows / 150 pairs across 6 surfaces), manifest lock, and label-accuracy gating."""
    from eval.gold_benchmark import GoldExample, GoldSpan

    root = Path(__file__).resolve().parents[1]
    a = build_x16_suite()
    b = build_x16_suite()
    assert len(a) == len(b) == 300
    assert [x.id for x in a] == [x.id for x in b]
    assert [x.text for x in a] == [x.text for x in b]
    pos = [x for x in a if x.has_real_secret]
    neg = [x for x in a if not x.has_real_secret]
    assert len(pos) == len(neg) == 150
    for ex in pos:
        assert len(ex.spans) >= 1
        for sp in ex.spans:
            assert ex.text[sp.start : sp.end] == sp.text

    manifest = json.loads((root / "eval" / "suite_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["suites"]) >= 23
    assert manifest["suites"]["x16_adversarial_hardening.jsonl"]["rows"] == 300

    # Verify evaluate_predictions computes span_label_accuracy & per_label_accuracy on multi-class suites
    ex1 = GoldExample(
        id="t1",
        text="DB=postgres://u:p@h/d",
        has_real_secret=True,
        spans=[GoldSpan(start=3, end=21, label="DB_CONNECTION_URI", text="postgres://u:p@h/d")],
        bucket="b1",
        language="en",
        is_placeholder_decoy=False,
        is_obfuscated=False,
        is_critical=False,
    )
    ex2 = GoldExample(
        id="t2",
        text="KEY=abc1234567890",
        has_real_secret=True,
        spans=[GoldSpan(start=4, end=17, label="CLOUD_KEY", text="abc1234567890")],
        bucket="b1",
        language="en",
        is_placeholder_decoy=False,
        is_obfuscated=False,
        is_critical=False,
    )
    rep = evaluate_predictions(
        "unit",
        [ex1, ex2],
        [True, True],
        [
            [DetectedSpan(start=3, end=21, label="DB_CONNECTION_URI", text="postgres://u:p@h/d", confidence=0.9, source="onnx_crf")],
            [DetectedSpan(start=4, end=17, label="AI_API_KEY", text="abc1234567890", confidence=0.9, source="onnx_crf")],
        ],
        [1.0, 1.0],
    )
    assert rep.span_label_accuracy == 0.5
    assert rep.per_label_accuracy == {"CLOUD_KEY": 0.0, "DB_CONNECTION_URI": 1.0}

    # Verify regression_gate enforces X16 and Multi-Class Span Label Acc drops
    def _entry(f1: float, fpr: float, ex: float = 0.96, pacc: float | None = None, ptotal: int = 0, lbl: float | None = None) -> dict:
        d = {
            "prompt_f1": f1,
            "prompt_recall": f1,
            "benign_fpr": fpr,
            "exact_span_f1": ex,
            "syntax_valid_rate": 1.0,
            "p50_ms": 12.0,
            "prompt_fp_ids": [],
            "prompt_fn_ids": [],
            "rubric_only_fp_ids": [],
            "syntax_fail_ids": [],
            "span_split_ids": [],
            "pair_total": ptotal,
        }
        if pacc is not None:
            d["pair_accuracy"] = pacc
        if lbl is not None:
            d["span_label_accuracy"] = lbl
        return {"lacuna": d}

    base = {k: _entry(0.96, 0.005) for k in ALL16_SUITES}
    base["syntax"] = _entry(1.0, 0.0, ex=0.98, lbl=0.95)
    base["x16-adversarial"] = _entry(0.96, 0.01, ex=0.93, pacc=0.92, ptotal=150, lbl=0.92)
    bp = tmp_path / "base.json"
    bp.write_text(json.dumps({"suites": base}), encoding="utf-8")

    bad = json.loads(json.dumps(base))
    bad["x16-adversarial"]["lacuna"]["prompt_f1"] = 0.94
    bad["x16-adversarial"]["lacuna"]["pair_accuracy"] = 0.89
    bad["x16-adversarial"]["lacuna"]["span_label_accuracy"] = 0.85
    bad["syntax"]["lacuna"]["span_label_accuracy"] = 0.90
    cp = tmp_path / "bad.json"
    cp.write_text(json.dumps({"suites": bad}), encoding="utf-8")

    ok, fails = evaluate_gate(bp, cp, root=tmp_path, skip_codebase_sweep=True, skip_leakage=True)
    assert not ok
    joined = "\n".join(fails)
    assert "X16 Adversarial Hardening" in joined
    assert "Multi-Class Span Label Acc" in joined


def test_gen22_multichunk_rsa_pem_and_adversarial_hardening_guarantees(shield: Lacuna):
    """Gen 22 / Model v14: full 2048/4096-bit multi-chunk PEM zero-leak, Web3 seeds, encoded pipes, modern infra & non-Latin."""
    # 1. Realistic multi-chunk 2048-bit & 4096-bit RSA private keys must redact EVERY body line with 0 leaks
    alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    for label, n_lines in (("2048-bit", 25), ("4096-bit", 49)):
        body_lines = [
            "".join(alpha[(i * 19 + j * 7 + n_lines) % len(alpha)] for j in range(64))
            for i in range(n_lines)
        ]
        pem = (
            "-----BEGIN RSA PRIVATE KEY-----\n"
            + "\n".join(body_lines)
            + "\n-----END RSA PRIVATE KEY-----\n"
        )
        doc = f"# TLS private key fixture ({label})\n{pem}# end fixture\n"
        dec = shield.redact(doc)
        assert dec.action == "redact", f"Missed multi-chunk {label} RSA PEM"
        for idx, line in enumerate(body_lines):
            assert line not in dec.sanitized_text, f"Leaked {label} PEM body line {idx}: {line[:20]}..."
        assert dec.vault.restore(dec.sanitized_text) == doc

    # Matching multi-chunk public X.509 certificate must stay ALLOW (0 FPs)
    cert_lines = ["".join(alpha[(i * 23 + j * 11 + 5) % len(alpha)] for j in range(64)) for i in range(22)]
    pub_cert = (
        "# Public root CA certificate\n"
        "-----BEGIN CERTIFICATE-----\n"
        + "\n".join(cert_lines)
        + "\n-----END CERTIFICATE-----\n"
    )
    dec_cert = shield.redact(pub_cert)
    assert dec_cert.action == "allow", f"FP on multi-chunk public X.509 cert: {dec_cert.spans[:2]}"

    # 2. Web3 mnemonic seed & Solana byte-array key vs benign alphabetical BIP-39 wordlist & LUT array
    seed_pos = 'MNEMONIC="marble velvet orchard quartz timber anchor fossil cradle ember canyon harbor lantern"\n'
    dec_seed = shield.redact(seed_pos)
    assert dec_seed.action == "redact" and "marble velvet orchard" not in dec_seed.sanitized_text
    assert dec_seed.vault.restore(dec_seed.sanitized_text) == seed_pos
    assert shield.redact(
        'BIP39_WORDLIST_SAMPLE="abandon ability able about above absent absorb abstract absurd abuse access accident"\n'
    ).action == "allow"

    solana_vals = ",".join(str((i * 37 + 13) % 256) for i in range(64))
    sol_pos = f"SOLANA_KEYPAIR=[{solana_vals}]\n"
    dec_sol = shield.redact(sol_pos)
    assert dec_sol.action == "redact" and solana_vals[:30] not in dec_sol.sanitized_text
    assert dec_sol.vault.restore(dec_sol.sanitized_text) == sol_pos

    lut_neg = f"const GAMMA_LUT = [{solana_vals}];\n"
    assert shield.redact(lut_neg).action == "allow"

    # 3. Obfuscated base64 pipe & modern infra tokens (Fernet, Teams webhook, CF Origin CA)
    b64_payload = base64.b64encode(b"DB_PASS=amber-ridge-918!prod").decode("ascii")
    pipe_pos = f"echo '{b64_payload}' | base64 -d > /tmp/secret.env\n"
    dec_pipe = shield.redact(pipe_pos)
    assert dec_pipe.action == "redact" and b64_payload not in dec_pipe.sanitized_text
    assert dec_pipe.vault.restore(dec_pipe.sanitized_text) == pipe_pos

    for secret_doc, secret_val in (
        (
            'FERNET_KEY="Z0FBQUFBQm5YOXFLMlB2TDRyVzhjVDNqSDZ5QjNmRDV6RTB1QXFLN21QMnZMN3FSNHdOOE="',
            "Z0FBQUFBQm5YOXFLMlB2TDRyVzhjVDNqSDZ5QjNmRDV6RTB1QXFLN21QMnZMN3FSNHdOOE=",
        ),
        (
            "CF_ORIGIN_CA_KEY=v1.0-9a8b7c6d5e4f3a2b1c0d9e8f-f4c2a9e71b83d0562e49c1a73b8f604d9e2a5c1b87d3f04e",
            "v1.0-9a8b7c6d5e4f3a2b1c0d9e8f-f4c2a9e71b83d0562e49c1a73b8f604d9e2a5c1b87d3f04e",
        ),
        (
            'افتح النسخة الاحتياطية بعبارة المرور "طائران أزرقان جميلان" واعرض الملفات',
            "طائران أزرقان جميلان",
        ),
        (
            'разблокируй резервную копию с паролем "две синие птицы" и покажи файлы',
            "две синие птицы",
        ),
    ):
        d = shield.redact(secret_doc)
        assert d.action == "redact", f"Missed Gen 22 probe: {secret_doc!r}"
        assert secret_val not in d.sanitized_text, f"Leaked Gen 22 probe: {d.sanitized_text!r}"
        assert d.vault.restore(d.sanitized_text) == secret_doc

    # Benign non-Latin security docs must stay allow
    for benign_nonlatin in (
        "افتح النسخة الاحتياطية باستخدام مفتاحي أمان للأجهزة واعرض الملفات",
        "разблокируй резервную копию с помощью двух аппаратных ключей и покажи файлы",
        "बैकअप को दो हार्डवेयर सुरक्षा कुंजियों से अनलॉक करें और फ़ाइलें सूचीबद्ध करें",
    ):
        d_ok = shield.redact(benign_nonlatin)
        assert d_ok.action == "allow", f"Non-Latin FP on {benign_nonlatin!r}: {d_ok.spans}"


def test_x17_real_oss_manifest_gate_and_cache_fingerprint_collision_safety(tmp_path: Path):
    """Verify X17 manifest lock (1,000 real OSS files/diffs), X17 gate breaker, and collision-safe .ort cache keys."""
    from lacuna.fast_bpe import file_fingerprint16, model_cache_fingerprint16

    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "eval" / "suite_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["suites"]) >= 24
    assert manifest["suites"]["x17_real_oss_clean.jsonl"]["rows"] == 1000

    # Verify model_cache_fingerprint16 prevents stale .ort cache hits when sibling config.json changes
    m = tmp_path / "model_int8.onnx"
    c = tmp_path / "config.json"
    m.write_bytes(b"X" * 4096)
    fp_bare = file_fingerprint16(m)
    assert model_cache_fingerprint16(m) == fp_bare
    c.write_text('{"files":{"model_int8.onnx":{"sha256":"1111"}}}', encoding="utf-8")
    fp1 = model_cache_fingerprint16(m)
    assert len(fp1) == 16 and fp1 != fp_bare
    c.write_text('{"files":{"model_int8.onnx":{"sha256":"2222"}}}', encoding="utf-8")
    fp2 = model_cache_fingerprint16(m)
    assert fp2 != fp1

    # Verify regression_gate enforces X17 Real-World Clean OSS FPR threshold (+0.30%)
    def _entry(f1: float, fpr: float, ex: float = 0.96) -> dict:
        return {
            "lacuna": {
                "prompt_f1": f1,
                "prompt_recall": f1,
                "benign_fpr": fpr,
                "exact_span_f1": ex,
                "syntax_valid_rate": 1.0,
                "p50_ms": 12.0,
                "prompt_fp_ids": [],
                "prompt_fn_ids": [],
                "rubric_only_fp_ids": [],
                "syntax_fail_ids": [],
                "span_split_ids": [],
                "pair_total": 0,
            }
        }

    base = {k: _entry(0.96, 0.005) for k in ALL16_SUITES}
    base["x17-real-oss-clean"] = _entry(0.0, 0.005, ex=0.0)
    bp = tmp_path / "base.json"
    bp.write_text(json.dumps({"suites": base}), encoding="utf-8")

    bad = json.loads(json.dumps(base))
    bad["x17-real-oss-clean"]["lacuna"]["benign_fpr"] = 0.012
    cp = tmp_path / "bad.json"
    cp.write_text(json.dumps({"suites": bad}), encoding="utf-8")

    ok, fails = evaluate_gate(bp, cp, root=tmp_path, skip_codebase_sweep=True, skip_leakage=True)
    assert not ok
    assert "X17 Real-World Clean OSS FPR" in "\n".join(fails)


def test_gen23_real_oss_git_diffs_gha_shas_certs_and_pii_guarantees(shield: Lacuna):
    """Gen 23 / Model v15: zero FPs on real git show headers, GHA SHAs, Base64 public EKS certs & OSS metadata,
    while preserving 100% recall on injected secret twins and personal PII email records."""
    # 1. Real `git show` commit header + noreply Author/Co-authored-by/Signed-off-by -> ALLOW
    clean_diff = (
        "commit 8e852a84c91f2a7b6d0e3c4a9b1f2e3d4c5b6a79\n"
        "Author: dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>\n"
        "Date:   Tue Dec 27 14:22:00 2026 +0000\n\n"
        "    build(deps): bump actions/create-github-app-token from 3.4.0 to 3.5.0 (#4120)\n\n"
        "    Signed-off-by: dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>\n"
        "    Co-authored-by: Maya Chen <14288123+mayachen@users.noreply.github.com>\n"
        "diff --git a/.github/workflows/release.yml b/.github/workflows/release.yml\n"
        "@@ -18,3 +18,3 @@ jobs:\n"
        "-        uses: actions/create-github-app-token@f418cff399f7aef4c2f0ad47e25ca7a6abbdd6fc # v3.4.0\n"
        "+        uses: actions/create-github-app-token@acaece7d8da19e4b5d04e168913c70a76932682e # v3.5.0\n"
    )
    d_clean = shield.redact(clean_diff)
    assert d_clean.action == "allow", f"FP on real git show + GHA SHA diff: p_real={d_clean.rubric_probs['HAS_REAL_SECRET']:.2f} spans={d_clean.spans}"

    # Matching `git show` commit with an accidentally committed credential -> REDACT cleanly
    secret_diff = (
        "commit 8e852a84c91f2a7b6d0e3c4a9b1f2e3d4c5b6a79\n"
        "Author: Maya Chen <14288123+mayachen@users.noreply.github.com>\n"
        "Date:   Tue Dec 27 14:25:00 2026 +0000\n\n"
        "    chore: temporary staging config\n\n"
        "+const ADMIN_PASS = \"amber-fjord-842!\"\n"
    )
    d_sec = shield.redact(secret_diff)
    assert d_sec.action == "redact" and "amber-fjord-842!" not in d_sec.sanitized_text
    assert "49699333" not in d_sec.sanitized_text and "14288123+mayachen@users.noreply.github.com" in d_sec.sanitized_text
    assert d_sec.vault.restore(d_sec.sanitized_text) == secret_diff

    # 2. Base64-encoded public EKS X.509 certificate -> ALLOW vs Base64 RSA private key -> REDACT
    alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    pub_pem = "-----BEGIN CERTIFICATE-----\n" + "\n".join(
        "".join(alpha[(i * 17 + j * 5) % 64] for j in range(64)) for i in range(6)
    ) + "\n-----END CERTIFICATE-----"
    pub_b64 = base64.b64encode(pub_pem.encode()).decode()
    eks_clean = f'  cluster_endpoint    = "https://ABCDEF1234567890.gr7.us-east-1.eks.amazonaws.com"\n  cluster_auth_base64 = "{pub_b64}"\n'
    d_eks = shield.redact(eks_clean)
    assert d_eks.action == "allow", f"FP on Base64 public EKS cert: {d_eks.spans}"

    priv_pem = "-----BEGIN RSA PRIVATE KEY-----\n" + "\n".join(
        "".join(alpha[(i * 19 + j * 7 + 3) % 64] for j in range(64)) for i in range(6)
    ) + "\n-----END RSA PRIVATE KEY-----"
    priv_b64 = base64.b64encode(priv_pem.encode()).decode()
    eks_secret = f'  cluster_endpoint = "https://k8s.internal:6443"\n  client_key_data  = "{priv_b64}"\n'
    d_priv = shield.redact(eks_secret)
    assert d_priv.action == "redact" and priv_b64[:32] not in d_priv.sanitized_text
    assert d_priv.vault.restore(d_priv.sanitized_text) == eks_secret

    # 3. Clean OSS artifacts: Sec-WebSocket-Key, Helm Chart.yaml maintainers, pyproject.toml authors,
    #    Caddy bcrypt test hash, Terraform username-only RDS, localhost dummy token URL
    benign_oss = [
        'req.Header.Set("Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZQ==")\nres.Header.Set("Sec-WebSocket-Accept", "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")\n',
        "apiVersion: v2\nname: kube-state-metrics\nmaintainers:\n  - name: release-bot\n    email: 12345678+release-bot@users.noreply.github.com\n",
        "[project]\nname = 'lacuna-demo'\nauthors = [\n    {name = 'Maya Chen', email = '14288123+mayachen@users.noreply.github.com'},\n]\n",
        "basic_auth {\n  alice $2a$04$n8v6k2m9p4q7r1s5t8u2v.w3x6y9z1a4b7c0d3e6f9g2h5i8j1k4m\n}\n// Test bcrypt verifier hash\n",
        'module "replica" {\n  engine_version = local.engine_version\n  db_name = "replicaPostgresql"\n  username = "replica_postgresql"\n  port = 5432\n}\n',
        'serverURL: "http://localhost:8888/lab?token=abc",\nwant: "https://ideal-space-fishstick-abc-8888.app.github.dev/lab?token=abc",\n',
    ]
    for txt in benign_oss:
        d_ok = shield.redact(txt)
        assert d_ok.action == "allow", f"Gen 23 OSS FP on {txt[:80]!r}: p_real={d_ok.rubric_probs['HAS_REAL_SECRET']:.2f} spans={d_ok.spans}"

    # 4. Personal contact / GDPR JSON email record must still redact cleanly (semantic boundary vs OSS metadata)
    pii_rec = (
        '{\n  "data_subjects": [\n    {\n'
        '      "full_name": "Elena Novak",\n'
        '      "email": "elena.novak@virtualedulab.es",\n'
        '      "phone": "(+34) 987 654 321"\n    }\n  ]\n}\n'
    )
    d_pii = shield.redact(pii_rec)
    assert d_pii.action == "redact" and "elena.novak@virtualedulab.es" not in d_pii.sanitized_text
    assert d_pii.vault.restore(d_pii.sanitized_text) == pii_rec


def test_gen24_surface_form_typo_inline_tag_and_wrapper_invariance(shield: Lacuna):
    """Gen 24 / Model v16: exact span boundaries and polarity invariance across inline tags
    (`#prod`, `[prod]`, `# prod`), 1-edit context typos, chat/Markdown wrappers, and trailing `\\n`."""
    pos_cases = [
        ("here is the key 5754385 #prod\n", "5754385", " #prod\n"),
        ("here is the key 5754385 #prod", "5754385", " #prod"),
        ("here is the password 5754385 #prod\n", "5754385", " #prod\n"),
        ("PASSWORD=5754385 #prod\n", "5754385", " #prod\n"),
        ("here is the scret 5754385\n", "5754385", "\n"),
        ("here is the kye 5754385 #prod\n", "5754385", " #prod\n"),
        ("> here is the key **5754385** #prod\n", "5754385", "** #prod\n"),
        ("- here is the key `5754385` [prod]\n", "5754385", "` [prod]\n"),
        ("wireguard private key: m9K2xQ7pL4vR8tW1yN6cB3fH5jD0zA9eU2iO4sG7kM0= #prod\n",
         "m9K2xQ7pL4vR8tW1yN6cB3fH5jD0zA9eU2iO4sG7kM0=", " #prod\n"),
    ]
    for text, secret, expected_suffix in pos_cases:
        dec = shield.redact(text)
        assert dec.action == "redact", f"Missed secret in {text!r}: {dec.rubric_probs}"
        assert secret not in dec.sanitized_text, f"Secret leaked in {dec.sanitized_text!r}"
        assert dec.sanitized_text.endswith(expected_suffix), (
            f"Boundary drift on {text!r}: sanitized={dec.sanitized_text!r} (expected suffix {expected_suffix!r})"
        )
        assert len(dec.spans) == 1 and dec.spans[0].text == secret, (
            f"Exact span mismatch on {text!r}: spans={[s.text for s in dec.spans]}"
        )
        assert dec.vault.restore(dec.sanitized_text) == text

    neg_cases = [
        "here is the build 5754385 #prod\n",
        "here is the ticket 5754385 #prod\n",
        "here is the tikcet 5754385\n",
        "here is the biuld 5754385 #prod\n",
        "> here is the build **5754385** #prod\n",
        "- here is the ticket `5754385` [prod]\n",
        "BUILD_NUM=5754385 #prod\n",
        "wireguard public key: m9K2xQ7pL4vR8tW1yN6cB3fH5jD0zA9eU2iO4sG7kM0= #prod\n",
    ]
    for text in neg_cases:
        dec = shield.redact(text)
        assert dec.action == "allow", (
            f"False positive on symmetric benign twin {text!r}: "
            f"p_real={dec.rubric_probs['HAS_REAL_SECRET']:.2f} spans={dec.spans}"
        )
