"""Surgical reversible span redactor, Block/Redact/Audit policy engine, and zero-leak SHA-256 auditing."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from lacuna.taxonomy import (
    ActionMode,
    DetectedSpan,
    PolicyConfig,
    SEVERITY_RANK,
    Severity,
)


def merge_overlapping_spans(
    spans: list[DetectedSpan],
    text: str | None = None,
) -> list[DetectedSpan]:
    """Coalesce overlapping same-label spans across window seams, then resolve cross-label overlaps by severity/confidence."""
    valid = [s for s in spans if s.start < s.end]
    if not valid:
        return []

    # Phase 1: Union overlapping or directly touching spans with identical labels (prevents
    # multi-chunk long secrets like 2048/4096-bit PEMs from dropping continuation windows).
    by_label = sorted(valid, key=lambda s: (s.label, s.start, -s.end))
    coalesced: list[DetectedSpan] = []
    for cand in by_label:
        if coalesced and coalesced[-1].label == cand.label and cand.start <= coalesced[-1].end:
            prev = coalesced[-1]
            new_end = max(prev.end, cand.end)
            if text is not None and 0 <= prev.start < new_end <= len(text):
                new_text = text[prev.start:new_end]
            elif new_end > prev.end:
                overlap = prev.end - cand.start
                new_text = prev.text + cand.text[overlap:]
            else:
                new_text = prev.text
            coalesced[-1] = DetectedSpan(
                start=prev.start,
                end=new_end,
                label=prev.label,
                text=new_text,
                confidence=max(prev.confidence, cand.confidence),
                source=prev.source,
                rule_id=prev.rule_id or cand.rule_id,
                encoding=prev.encoding,
            )
        else:
            coalesced.append(cand)

    # Phase 2: Resolve remaining cross-label overlaps by severity, confidence, then span length.
    ordered = sorted(
        coalesced,
        key=lambda s: (
            -SEVERITY_RANK[s.severity],
            -s.confidence,
            -(s.end - s.start),
            s.start,
        ),
    )
    kept: list[DetectedSpan] = []
    for cand in ordered:
        overlaps = any(not (cand.end <= k.start or cand.start >= k.end) for k in kept)
        if not overlaps:
            kept.append(cand)
    return sorted(kept, key=lambda s: s.start)


@dataclass
class RedactionVault:
    """In-memory reversible vault mapping `<REDACTED_LABEL_N>` <-> original secret value."""

    token_to_secret: dict[str, str] = field(default_factory=dict)
    secret_to_token: dict[str, str] = field(default_factory=dict)
    _counters: dict[str, int] = field(default_factory=dict)

    def register(self, label: str, secret_value: str) -> str:
        existing = self.secret_to_token.get(secret_value)
        if existing is not None:
            return existing
        count = self._counters.get(label, 0) + 1
        self._counters[label] = count
        token = f"<REDACTED_{label}_{count}>"
        self.token_to_secret[token] = secret_value
        self.secret_to_token[secret_value] = token
        return token

    def restore(self, text: str) -> str:
        restored = text
        for token, secret in self.token_to_secret.items():
            restored = restored.replace(token, secret)
        return restored


@dataclass(frozen=True)
class AuditFinding:
    label: str
    severity: str
    start: int
    end: int
    confidence: float
    source: str
    encoding: str
    secret_sha256_prefix: str  # Never logs raw secret text!


@dataclass
class LacunaDecision:
    action: str  # "allow" | "redact" | "block" | "audit_flagged"
    sanitized_text: str
    spans: list[DetectedSpan]
    rubric_probs: dict[str, float]
    audit_findings: list[AuditFinding]
    vault: RedactionVault
    latency_ms: float = 0.0
    blocked_reason: str | None = None


def _hash_secret(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()[:16]


def apply_policy(
    original_text: str,
    spans: list[DetectedSpan],
    rubric_probs: dict[str, float],
    policy: PolicyConfig | None = None,
) -> LacunaDecision:
    cfg = policy or PolicyConfig()
    filtered = [s for s in spans if s.confidence >= cfg.min_span_confidence]
    merged = merge_overlapping_spans(filtered, text=original_text)

    vault = RedactionVault()
    audit_findings = [
        AuditFinding(
            label=s.label,
            severity=s.severity.value,
            start=s.start,
            end=s.end,
            confidence=round(s.confidence, 4),
            source=s.source,
            encoding=s.encoding,
            secret_sha256_prefix=_hash_secret(s.text),
        )
        for s in merged
    ]

    has_secret = bool(merged) or rubric_probs.get("HAS_REAL_SECRET", 0.0) >= cfg.min_rubric_only_prob
    if not has_secret:
        return LacunaDecision(
            action="allow",
            sanitized_text=original_text,
            spans=[],
            rubric_probs=rubric_probs,
            audit_findings=[],
            vault=vault,
        )

    if cfg.mode == ActionMode.AUDIT:
        return LacunaDecision(
            action="audit_flagged",
            sanitized_text=original_text,
            spans=merged,
            rubric_probs=rubric_probs,
            audit_findings=audit_findings,
            vault=vault,
        )

    # Fail closed if a contextual secret was flagged without localizable spans (cannot surgically redact)
    should_block = (
        cfg.mode == ActionMode.BLOCK
        or not merged
        or (
            cfg.block_on_critical
            and (
                any(s.label in cfg.block_labels or s.severity == Severity.CRITICAL for s in merged)
                or rubric_probs.get("CRITICAL_BLOCK_TRIGGER", 0.0) >= 0.70
            )
        )
    )
    if should_block:
        labels = sorted({s.label for s in merged}) or ["CONTEXTUAL_SECRET"]
        return LacunaDecision(
            action="block",
            sanitized_text="",
            spans=merged,
            rubric_probs=rubric_probs,
            audit_findings=audit_findings,
            vault=vault,
            blocked_reason=f"Blocked sensitive content: {', '.join(labels)}",
        )

    # Register placeholders left-to-right so numbering matches reading order (<REDACTED_LABEL_1>, _2, ...),
    # then assemble redacted string in a single O(N) pass.
    pieces: list[str] = []
    cursor = 0
    for sp in merged:
        placeholder = vault.register(sp.label, original_text[sp.start:sp.end])
        pieces.append(original_text[cursor : sp.start])
        pieces.append(placeholder)
        cursor = sp.end
    pieces.append(original_text[cursor:])
    redacted = "".join(pieces)

    return LacunaDecision(
        action="redact",
        sanitized_text=redacted,
        spans=merged,
        rubric_probs=rubric_probs,
        audit_findings=audit_findings,
        vault=vault,
    )
