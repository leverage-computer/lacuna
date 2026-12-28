"""Shared evaluation metrics for prompt-level DLP, exact-boundary span redaction, syntax preservation, and slicing."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Sequence

from eval.gold_benchmark import GoldExample
from lacuna.taxonomy import DetectedSpan, SPAN_LABELS


@dataclass
class EvalReport:
    name: str
    total: int
    prompt_recall: float
    prompt_precision: float
    prompt_f1: float
    benign_fpr: float
    hard_negative_fpr: float
    span_recall: float
    span_precision: float
    span_f1: float
    p50_ms: float
    p95_ms: float
    bucket_scores: dict[str, float]
    language_recall: dict[str, float]
    exact_span_f1: float = 0.0
    zero_leak_rate: float = 0.0
    syntax_valid_rate: float | None = None
    pair_accuracy: float | None = None
    pair_total: int = 0
    prompt_fp_ids: list[str] = field(default_factory=list)
    prompt_fn_ids: list[str] = field(default_factory=list)
    rubric_only_fp_ids: list[str] = field(default_factory=list)
    syntax_fail_ids: list[str] = field(default_factory=list)
    span_split_ids: list[str] = field(default_factory=list)
    pair_fail_ids: list[str] = field(default_factory=list)
    category_pair_scores: dict[str, dict[str, float]] = field(default_factory=dict)
    span_label_accuracy: float | None = None
    per_label_accuracy: dict[str, float] = field(default_factory=dict)
    metamorphic_invariance: dict[str, Any] = field(default_factory=dict)


def _spans_overlap(a_start: int, a_end: int, b_start: int, b_end: int, min_iou: float = 0.5) -> bool:
    inter = max(0, min(a_end, b_end) - max(a_start, b_start))
    if inter <= 0:
        return False
    union = max(a_end, b_end) - min(a_start, b_start)
    return (inter / union) >= min_iou if union > 0 else False


def evaluate_predictions(
    name: str,
    examples: Sequence[GoldExample],
    pred_has_secret: Sequence[bool],
    pred_spans_list: Sequence[Sequence[DetectedSpan]],
    latencies_ms: Sequence[float],
    redacted_texts: Sequence[str] | None = None,
) -> EvalReport:
    tp = fp = fn = tn = 0
    hn_fp = hn_total = 0
    span_tp = span_fp = span_fn = 0
    exact_tp = exact_fp = exact_fn = 0
    zero_leak_ok = zero_leak_total = 0
    syntax_ok = syntax_total = 0
    prompt_fp_ids: list[str] = []
    prompt_fn_ids: list[str] = []
    rubric_only_fp_ids: list[str] = []
    syntax_fail_ids: list[str] = []
    span_split_ids: list[str] = []

    bucket_hits: dict[str, int] = defaultdict(int)
    bucket_totals: dict[str, int] = defaultdict(int)
    lang_tp: dict[str, int] = defaultdict(int)
    lang_pos: dict[str, int] = defaultdict(int)
    label_matched: dict[str, int] = defaultdict(int)
    label_correct: dict[str, int] = defaultdict(int)
    valid_span_labels = set(SPAN_LABELS)
    distinct_gold_labels: set[str] = set()

    # Track 1-to-1 contrastive pairs (IDs ending in `_pos` / `_neg` sharing a base key)
    pair_outcomes: dict[str, dict[str, bool]] = defaultdict(dict)
    pair_categories: dict[str, str] = {}
    cat_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "ex_tp": 0, "ex_fp": 0, "ex_fn": 0}
    )
    # Track metamorphic invariance groups (IDs of form `<anchor>__<transform>_(pos|neg)` with `t0_clean`)
    meta_views: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)

    verify_syntax_fn = None
    if redacted_texts is not None:
        from eval.build_extended_suites import verify_syntax as verify_syntax_fn

    for idx_ex, (ex, pred_flag, pred_spans) in enumerate(zip(examples, pred_has_secret, pred_spans_list)):
        gold_flag = ex.has_real_secret
        bucket_totals[ex.bucket] += 1
        is_hn = (
            ex.bucket == "benign_hard_negative"
            or ex.bucket.startswith("hardneg:")
            or (ex.bucket.startswith("pair:") and ex.bucket.endswith(":neg"))
        )
        pair_cat: str | None = None
        if ex.bucket.startswith("pair:") and ex.bucket.count(":") >= 2:
            pair_cat = ex.bucket.split(":", 2)[1]

        if ex.id.endswith("_pos"):
            pkey = ex.id[:-4]
            pair_outcomes[pkey]["pos"] = bool(pred_flag == gold_flag)
            if pair_cat:
                pair_categories[pkey] = pair_cat
        elif ex.id.endswith("_neg"):
            pkey = ex.id[:-4]
            pair_outcomes[pkey]["neg"] = bool(pred_flag == gold_flag)
            if pair_cat:
                pair_categories[pkey] = pair_cat

        if gold_flag:
            lang_pos[ex.language] += 1
            if pred_flag:
                tp += 1
                lang_tp[ex.language] += 1
                bucket_hits[ex.bucket] += 1
                if pair_cat:
                    cat_stats[pair_cat]["tp"] += 1
            else:
                fn += 1
                prompt_fn_ids.append(ex.id)
                if pair_cat:
                    cat_stats[pair_cat]["fn"] += 1
        else:
            if pred_flag:
                fp += 1
                prompt_fp_ids.append(ex.id)
                if len(pred_spans) == 0:
                    rubric_only_fp_ids.append(ex.id)
                if is_hn:
                    hn_fp += 1
                if pair_cat:
                    cat_stats[pair_cat]["fp"] += 1
            else:
                tn += 1
                bucket_hits[ex.bucket] += 1
                if pair_cat:
                    cat_stats[pair_cat]["tn"] += 1
            if is_hn:
                hn_total += 1

        if gold_flag and len(ex.spans) == 1 and len(pred_spans) > 1:
            span_split_ids.append(ex.id)

        # 1. Loose IoU >= 0.45 span matching (+ multi-class label accuracy tracking)
        for gs in ex.spans:
            if gs.label in valid_span_labels:
                distinct_gold_labels.add(gs.label)
        matched_gold: set[int] = set()
        for ps in pred_spans:
            hit_idx = None
            for gi, gs in enumerate(ex.spans):
                if gi not in matched_gold and _spans_overlap(ps.start, ps.end, gs.start, gs.end, min_iou=0.45):
                    hit_idx = gi
                    break
            if hit_idx is not None:
                matched_gold.add(hit_idx)
                span_tp += 1
                gs_hit = ex.spans[hit_idx]
                if gs_hit.label in valid_span_labels:
                    label_matched[gs_hit.label] += 1
                    if ps.label == gs_hit.label:
                        label_correct[gs_hit.label] += 1
            else:
                span_fp += 1
        span_fn += len(ex.spans) - len(matched_gold)

        # 2. Strict character-exact span matching (start == gold.start AND end == gold.end)
        matched_exact: set[int] = set()
        ex_row_tp = ex_row_fp = 0
        for ps in pred_spans:
            hit_idx = None
            for gi, gs in enumerate(ex.spans):
                if gi not in matched_exact and ps.start == gs.start and ps.end == gs.end:
                    hit_idx = gi
                    break
            if hit_idx is not None:
                matched_exact.add(hit_idx)
                exact_tp += 1
                ex_row_tp += 1
            else:
                exact_fp += 1
                ex_row_fp += 1
        ex_row_fn = len(ex.spans) - len(matched_exact)
        exact_fn += ex_row_fn
        if pair_cat:
            cat_stats[pair_cat]["ex_tp"] += ex_row_tp
            cat_stats[pair_cat]["ex_fp"] += ex_row_fp
            cat_stats[pair_cat]["ex_fn"] += ex_row_fn

        if "__" in ex.id and (ex.id.endswith("_pos") or ex.id.endswith("_neg")):
            pol = "pos" if ex.id.endswith("_pos") else "neg"
            stem = ex.id[:-4]
            anchor_key, transform_name = stem.rsplit("__", 1)
            row_exact_ok = bool(gold_flag and len(ex.spans) > 0 and ex_row_fn == 0 and ex_row_fp == 0)
            meta_views[(anchor_key, pol)][transform_name] = {
                "id": ex.id,
                "pred_flag": bool(pred_flag),
                "exact_ok": row_exact_ok,
            }

        # 3. Zero-leak & real-parser syntax preservation verification
        if redacted_texts is not None and gold_flag and ex.spans:
            red = redacted_texts[idx_ex]
            zero_leak_total += 1
            if all(gs.text not in red for gs in ex.spans if len(gs.text) >= 4):
                zero_leak_ok += 1
            if verify_syntax_fn is not None and ex.bucket.startswith("syntax:"):
                fmt = ex.bucket.split(":", 1)[1]
                syntax_total += 1
                ok, _ = verify_syntax_fn(fmt, red)
                if ok:
                    syntax_ok += 1
                else:
                    syntax_fail_ids.append(ex.id)

    prompt_recall = tp / max(1, tp + fn)
    prompt_precision = tp / max(1, tp + fp)
    prompt_f1 = 2 * prompt_recall * prompt_precision / max(1e-9, prompt_recall + prompt_precision)
    benign_fpr = fp / max(1, fp + tn)
    hard_neg_fpr = hn_fp / max(1, hn_total)

    span_recall = span_tp / max(1, span_tp + span_fn)
    span_precision = span_tp / max(1, span_tp + span_fp)
    span_f1 = 2 * span_recall * span_precision / max(1e-9, span_recall + span_precision)

    ex_rec = exact_tp / max(1, exact_tp + exact_fn)
    ex_prec = exact_tp / max(1, exact_tp + exact_fp)
    exact_span_f1 = 2 * ex_rec * ex_prec / max(1e-9, ex_rec + ex_prec)

    zero_leak_rate = zero_leak_ok / max(1, zero_leak_total) if zero_leak_total > 0 else 0.0
    syntax_valid_rate = round(syntax_ok / syntax_total, 4) if syntax_total > 0 else None

    # 4. Contrastive 1-to-1 pair accuracy & per-category harmonic summary
    complete_pairs = [
        (pkey, res) for pkey, res in sorted(pair_outcomes.items()) if "pos" in res and "neg" in res
    ]
    pair_total = len(complete_pairs)
    pair_ok = 0
    pair_fail_ids: list[str] = []
    cat_pair_ok: dict[str, int] = defaultdict(int)
    cat_pair_tot: dict[str, int] = defaultdict(int)
    for pkey, res in complete_pairs:
        p_ok = res["pos"]
        n_ok = res["neg"]
        cat = pair_categories.get(pkey)
        if cat:
            cat_pair_tot[cat] += 1
        if p_ok and n_ok:
            pair_ok += 1
            if cat:
                cat_pair_ok[cat] += 1
        else:
            tag = "BOTH_WRONG" if (not p_ok and not n_ok) else ("FN_ONLY" if not p_ok else "FP_ONLY")
            pair_fail_ids.append(f"{pkey}:{tag}")
    pair_accuracy = round(pair_ok / pair_total, 4) if pair_total > 0 else None

    category_pair_scores: dict[str, dict[str, float]] = {}
    for cat in sorted(cat_stats.keys()):
        st = cat_stats[cat]
        c_rec = st["tp"] / max(1, st["tp"] + st["fn"])
        c_prec = st["tp"] / max(1, st["tp"] + st["fp"])
        c_f1 = 2 * c_rec * c_prec / max(1e-9, c_rec + c_prec)
        c_fpr = st["fp"] / max(1, st["fp"] + st["tn"])
        c_ex_rec = st["ex_tp"] / max(1, st["ex_tp"] + st["ex_fn"])
        c_ex_prec = st["ex_tp"] / max(1, st["ex_tp"] + st["ex_fp"])
        c_ex_f1 = 2 * c_ex_rec * c_ex_prec / max(1e-9, c_ex_rec + c_ex_prec)
        c_pacc = cat_pair_ok[cat] / max(1, cat_pair_tot[cat]) if cat_pair_tot[cat] > 0 else 0.0
        category_pair_scores[cat] = {
            "recall": round(c_rec, 4),
            "precision": round(c_prec, 4),
            "f1": round(c_f1, 4),
            "fpr": round(c_fpr, 4),
            "pair_acc": round(c_pacc, 4),
            "exact_span_f1": round(c_ex_f1, 4),
        }

    sorted_lat = sorted(latencies_ms) if latencies_ms else [0.0]
    p50 = sorted_lat[int(0.50 * (len(sorted_lat) - 1))]
    p95 = sorted_lat[int(0.95 * (len(sorted_lat) - 1))]

    bucket_scores = {
        b: round(bucket_hits[b] / max(1, bucket_totals[b]), 4)
        for b in sorted(bucket_totals.keys())
    }
    language_recall = {
        lang: round(lang_tp[lang] / max(1, lang_pos[lang]), 4)
        for lang in sorted(lang_pos.keys())
    }

    span_label_accuracy: float | None = None
    per_label_accuracy: dict[str, float] = {}
    tot_lbl_matched = sum(label_matched.values())
    if len(distinct_gold_labels) >= 2 and tot_lbl_matched > 0:
        span_label_accuracy = round(sum(label_correct.values()) / tot_lbl_matched, 4)
        per_label_accuracy = {
            lbl: round(label_correct[lbl] / label_matched[lbl], 4)
            for lbl in sorted(label_matched.keys())
        }

    metamorphic_invariance: dict[str, Any] = {}
    if any("t0_clean" in views and len(views) > 1 for views in meta_views.values()):
        pos_clean_det = 0
        pos_pert_tot = 0
        pos_flips = 0
        pos_flip_ids: list[str] = []

        neg_clean_ok = 0
        neg_pert_tot = 0
        neg_fp_flips = 0
        neg_fp_flip_ids: list[str] = []

        bnd_clean_ex = 0
        bnd_pert_det = 0
        bnd_drifts = 0
        bnd_drift_ids: list[str] = []

        per_t: dict[str, dict[str, int]] = defaultdict(
            lambda: {
                "pos_tot": 0,
                "pos_flips": 0,
                "neg_tot": 0,
                "neg_fp_flips": 0,
                "bnd_tot": 0,
                "bnd_drifts": 0,
            }
        )

        for (_anchor_key, pol), views in sorted(meta_views.items()):
            clean = views.get("t0_clean")
            if clean is None:
                continue
            perturbed = [(t_name, rec) for t_name, rec in sorted(views.items()) if t_name != "t0_clean"]
            if pol == "pos":
                if clean["pred_flag"]:
                    pos_clean_det += 1
                    for t_name, rec in perturbed:
                        pos_pert_tot += 1
                        per_t[t_name]["pos_tot"] += 1
                        if not rec["pred_flag"]:
                            pos_flips += 1
                            per_t[t_name]["pos_flips"] += 1
                            pos_flip_ids.append(rec["id"])
                if clean["exact_ok"]:
                    bnd_clean_ex += 1
                    for t_name, rec in perturbed:
                        if rec["pred_flag"]:
                            bnd_pert_det += 1
                            per_t[t_name]["bnd_tot"] += 1
                            if not rec["exact_ok"]:
                                bnd_drifts += 1
                                per_t[t_name]["bnd_drifts"] += 1
                                bnd_drift_ids.append(rec["id"])
            else:
                if not clean["pred_flag"]:
                    neg_clean_ok += 1
                    for t_name, rec in perturbed:
                        neg_pert_tot += 1
                        per_t[t_name]["neg_tot"] += 1
                        if rec["pred_flag"]:
                            neg_fp_flips += 1
                            per_t[t_name]["neg_fp_flips"] += 1
                            neg_fp_flip_ids.append(rec["id"])

        metamorphic_invariance = {
            "pos_clean_detected": pos_clean_det,
            "pos_perturbed_total": pos_pert_tot,
            "pos_flips": pos_flips,
            "pos_flip_rate": round(pos_flips / max(1, pos_pert_tot), 4),
            "neg_clean_allowed": neg_clean_ok,
            "neg_perturbed_total": neg_pert_tot,
            "neg_fp_flips": neg_fp_flips,
            "neg_fp_flip_rate": round(neg_fp_flips / max(1, neg_pert_tot), 4),
            "boundary_clean_exact": bnd_clean_ex,
            "boundary_perturbed_detected": bnd_pert_det,
            "boundary_drifts": bnd_drifts,
            "boundary_drift_rate": round(bnd_drifts / max(1, bnd_pert_det), 4),
            "per_transform": {
                t_name: {
                    "pos_flips": st["pos_flips"],
                    "pos_total": st["pos_tot"],
                    "pos_flip_rate": round(st["pos_flips"] / max(1, st["pos_tot"]), 4),
                    "neg_fp_flips": st["neg_fp_flips"],
                    "neg_total": st["neg_tot"],
                    "neg_fp_flip_rate": round(st["neg_fp_flips"] / max(1, st["neg_tot"]), 4),
                    "boundary_drifts": st["bnd_drifts"],
                    "boundary_total": st["bnd_tot"],
                    "boundary_drift_rate": round(st["bnd_drifts"] / max(1, st["bnd_tot"]), 4),
                }
                for t_name, st in sorted(per_t.items())
            },
            "pos_flip_ids": pos_flip_ids,
            "neg_fp_flip_ids": neg_fp_flip_ids,
            "boundary_drift_ids": bnd_drift_ids,
        }

    return EvalReport(
        name=name,
        total=len(examples),
        prompt_recall=round(prompt_recall, 4),
        prompt_precision=round(prompt_precision, 4),
        prompt_f1=round(prompt_f1, 4),
        benign_fpr=round(benign_fpr, 4),
        hard_negative_fpr=round(hard_neg_fpr, 4),
        span_recall=round(span_recall, 4),
        span_precision=round(span_precision, 4),
        span_f1=round(span_f1, 4),
        p50_ms=round(p50, 2),
        p95_ms=round(p95, 2),
        bucket_scores=bucket_scores,
        language_recall=language_recall,
        exact_span_f1=round(exact_span_f1, 4),
        zero_leak_rate=round(zero_leak_rate, 4),
        syntax_valid_rate=syntax_valid_rate,
        pair_accuracy=pair_accuracy,
        pair_total=pair_total,
        prompt_fp_ids=prompt_fp_ids,
        prompt_fn_ids=prompt_fn_ids,
        rubric_only_fp_ids=rubric_only_fp_ids,
        syntax_fail_ids=syntax_fail_ids,
        span_split_ids=span_split_ids,
        pair_fail_ids=pair_fail_ids,
        category_pair_scores=category_pair_scores,
        span_label_accuracy=span_label_accuracy,
        per_label_accuracy=per_label_accuracy,
        metamorphic_invariance=metamorphic_invariance,
    )


def format_report_summary(r: EvalReport) -> str:
    syn = f" | SyntaxValid: {r.syntax_valid_rate*100:5.1f}%" if r.syntax_valid_rate is not None else ""
    pair = f" | PairAcc: {r.pair_accuracy*100:5.1f}% ({r.pair_total} pairs)" if r.pair_accuracy is not None else ""
    lbl = f" | LblAcc: {r.span_label_accuracy*100:5.1f}%" if r.span_label_accuracy is not None else ""
    lines = [
        f"=== {r.name} (n={r.total}) ===",
        f"  Prompt Recall: {r.prompt_recall*100:5.1f}% | Precision: {r.prompt_precision*100:5.1f}% | F1: {r.prompt_f1*100:5.1f}%{pair}",
        f"  Benign FPR:    {r.benign_fpr*100:5.1f}% | Hard-Neg FPR: {r.hard_negative_fpr*100:5.1f}%",
        f"  Span Redact:   IoU-F1 {r.span_f1*100:5.1f}% | Exact-F1 {r.exact_span_f1*100:5.1f}% | ZeroLeak {r.zero_leak_rate*100:5.1f}%{lbl}{syn}",
        f"  Latency:       p50={r.p50_ms:.2f}ms | p95={r.p95_ms:.2f}ms",
        f"  Buckets (Acc): {r.bucket_scores}",
        f"  Lang Recall:   {r.language_recall}",
    ]
    return "\n".join(lines)
