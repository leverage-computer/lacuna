# Benchmarks & Reproducibility Guide

Lacuna is evaluated head-to-head against **TruffleHog `3.100.2`** (`--no-verification`), **Betterleaks v2**, and **Gitleaks `8.30.1`** across **26 locked, zero-leakage benchmarks** (`0` SHA-256 overlap with training data across all 25 eval JSONL files, verified by [eval/suite_manifest.json](eval/suite_manifest.json)) and gated by [eval/regression_gate.py](eval/regression_gate.py) (including multi-class span label accuracy across 9 multi-class suites, FPs/100KB clean-world density on real OSS & git diffs, metamorphic perturbation invariance flip/drift rates on `X18`, and cross-lingual / non-Latin prose canaries).

For model architecture, quantization, and training details, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 1. Verified `v1.10.0` Results (`Model v16`, Gen 24 Surface-Form, Typo & Boundary Invariance, 308.1 MB INT8 ONNX on CPU)

All Lacuna numbers below are measured with the default `308.1 MB` INT8 ONNX bundle (`checkpoints/v16_onnx/model_int8.onnx`, zero PyTorch, zero regex, pure-neural boundary-carry + same-label overlap union + collision-safe `.ort` cache keys) on **Apple M5 Pro CPU** (18-core, 64 GB RAM).

### Core, Syntax, Agent-Session, Long-Context, Wild-Clean, Real-OSS, Adversarial, Invariance & Edge Suites (18 Suites)

| Suite (`n`) | TruffleHog `3.100` | Gitleaks `8.30` | Betterleaks v2 (`all`) | **Lacuna `v1.10.0` (308.1 MB CPU)** | M5 Pro CPU (`p50`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`creddata`** (`500`, unseen real GitHub code) | 0.0% F1 | 57.9% F1 *(1.2% FPR)* | 67.9% F1 *(3.6% FPR)* | **98.6% F1** *(**97.2% Rec, 0.0% FPR, 97.1% Span, 94.7% Exact, 98.0% Lbl**)* | **`9.1 ms`** |
| **`edges`** (`76`, Betterleaks v2 edge tests) | 26.1% F1 | 23.8% F1 *(4.9% FPR)* | 88.0% F1 *(17.1% FPR)* | **97.1% F1** *(**94.3% Rec, 0.0% FPR, 96.0% Span, 93.3% Exact**)* | **`6.5 ms`** |
| **`agentic`** (`516`, 8-lang prompts, secrets-only) | 32.1% F1 | 50.0% F1 *(10.5% FPR)* | 58.3% F1 *(22.8% FPR)* | **100.0% F1** *(**100% Rec, 0.0% FPR**, 93.2% Span, **91.3% Exact**)* | **`15.4 ms`** |
| **`syntax`** (`240`, `X8` real-parser code/configs + hard negs) | — | — | 97.4% F1 *(70.3% Span)* | **100.0% F1** *(**0.0% FPR, 100.0% Span, 98.0% Exact, 100.0% SynOK, 98.4% Lbl**)* | **`16.7 ms`** |
| **`x9-chat-ids`** (`270`, `X9` entity IDs, UUID/SHA, IBAN, single-span) | — | 69.6% F1 *(0.0% FPR)* | 75.0% F1 *(0.0% FPR)* | **100.0% F1** *(**100% Rec, 0.0% FPR\*, 100.0% Exact, 0 splits, 95.8% Lbl**)* | **`10.8 ms`** |
| **`x10-pairs`** (`400`, `X10` 10-class 1-to-1 contrastive pairs) | — | 77.4% F1 *(63.0% Pair)* | 87.9% F1 *(78.0% Pair)* | **100.0% F1** *(**100% Rec, 0.0% FPR, 100.0% Pair Acc, 98.3% Exact, 91.8% Lbl**)* | **`12.1 ms`** |
| **`x11-agent-runtime`** (`440`, `X11` 8-surface AI agent runtime pairs) | — | 44.6% F1 *(25.4% Pair)* | 61.3% F1 *(39.1% Pair)* | **100.0% F1** *(**100% Rec, 0.0% FPR, 100.0% Pair Acc, 99.1% Exact**)* | **`13.5 ms`** |
| **`x12-agent-sessions`** (`520`, `X12` 8-surface coding-agent session breadth) | — | 59.0% F1 *(41.9% Pair)* | 80.8% F1 *(65.0% Pair)* | **100.0% F1** *(**100% Rec, 0.0% FPR, 100.0% Pair Acc, 98.2% Exact, 90.5% Lbl**)* | **`12.3 ms`** |
| **`x14-wild-clean`** (`1000`, `X14` zero-secret negative stress, 11 langs, up to 12 KB) | — | 13.80% FPR | 15.80% FPR | **0.00% FPR** *(**100.00% Clean**, `0.00/100KB`, **0** 0-span FPs)* | **`78.1 ms`** |
| **`x15-long-haystack`** (`200`, `X15` 2.8–8.8 KB haystack pairs, seams + 10 langs) | — | 71.8% F1 *(56.0% Pair)* | 79.1% F1 *(62.0% Pair)* | **100.0% F1** *(**100% Rec, 0.0% FPR, 100.0% Pair Acc, 100.0% Span, 98.0% Exact, 99.0% Lbl**)* | **`351.4 ms`** |
| **`x16-adversarial`** (`300`, `X16` multi-chunk PEM, Web3, obfusc, infra, PII, 12–24 KB, non-Latin) | — | 68.4% F1 *(52.0% Pair)* | 72.8% F1 *(56.7% Pair)* | **99.3% F1** *(**99.3% Rec, 0.7% FPR, 98.7% Pair Acc, 97.2% Span, 95.4% Exact, 98.1% Lbl**)* | **`13.9 ms`** |
| **`x17-real-oss-clean`** (`1000`, `X17` real unedited OSS files & git diffs, 16 repos, 3.2 MB) | — | 0.10% FPR *(0.03/100KB)* | 0.50% FPR *(0.16/100KB)* | **0.50% FPR** *(**99.50% Clean**, `0.16/100KB`, **0.0%** FPR on real git diffs)* | **`133.8 ms`** |
| **`x18-invariance`** (`720`, `X18` metamorphic surface-form & perturbation invariance: 60 anchors × 6 views) | — | 39.7% F1 *(23.9% Pair)* | 49.4% F1 *(31.7% Pair)* | **99.5% F1** *(**99.7% Rec, 0.8% FPR, 98.9% Pair Acc, 99.0% Exact, 98.3% Lbl**; Pos Flip **0.33%**, Neg FP Flip **1.00%**, Bnd Drift **0.33%**)* | **`6.9 ms`** |
| **`public`** (`400`, CredData + Slack/Jira + 6-lang PII) | — | 36.5% F1 *(5.8% FPR)* | 48.8% F1 *(9.2% FPR)* | **85.7% F1** *(77.1% Rec, **6.7% FPR†**, 84.3% Span, **82.8% Exact**)* | **`15.2 ms`** |
| **`gold`** (`320`, 8-lang gold benchmark) | — | 60.3% F1 *(3.3% FPR)* | 64.3% F1 *(23.3% FPR)* | **100.0% F1** *(**100% Rec, 0.0% FPR**, 89.1% Span, **88.2% Exact, 91.7% Lbl**)* | **`13.9 ms`** |
| **`stress`** (`240`, 8-lang wild stress) | — | 19.1% F1 *(18.5% FPR)* | 34.0% F1 *(22.2% FPR)* | **100.0% F1** *(**100% Rec, 0.0% FPR**, 91.1% Span, **85.2% Exact**)* | **`16.5 ms`** |
| **`betterleaks-rules`** (`944`, 448 rules zero-shot) | — | 84.6% F1 *(28.9% FPR)* | 94.1% F1 *(28.2% FPR)* | **86.1% F1** *(88.7% Rec, 79.5% Span, 72.0% Exact)* | **`10.5 ms`** |
| **`gitleaks-rules`** (`754`, 215 rules zero-shot) | — | 97.5% F1 *(6.6% FPR)* | 95.8% F1 *(7.5% FPR)* | **89.5% F1** *(92.9% Rec, 18.3% FPR, 85.5% Span, 80.4% Exact)* | **`10.2 ms`** |

### 100% Blind Third-Party External Audit (8 Untouched Suites)

Zero rows from these eight external splits were ever seen during training (`0` SHA-256 overlap verified by `make check-leakage`):

| Blind External Benchmark (`0` Train Overlap) | TruffleHog `3.100` | Gitleaks `8.30` | Betterleaks v2 (`all`) | **Lacuna `v1.10.0` (308.1 MB CPU)** |
| :--- | :---: | :---: | :---: | :---: |
| **`X1: MongoDB Kingfisher` Official Rules** (`n=616`) | 17.2% F1 | 60.9% F1 | 63.2% F1 | **66.0% F1** *(**81.4% Rec**, `10.0 ms`)* |
| **`X2: Arthur-AI` Enterprise Prompts** (`n=588`, password spans) | 0.0% F1 | 12.1% F1 | 12.6% F1 | **94.7% F1** *(**94.6% Rec, 5.1% FPR**, **92.9% Exact**, `13.0 ms`)* |
| **`X3: Yelp detect-secrets` 27-Plugin Tests** (`n=140`) | 29.6% F1 | 40.8% F1 | 45.3% F1 | **50.0% F1** *(46.3% Rec, 35.6% FPR, **41.9% Exact**, `6.5 ms`)* |
| **`X4: UM-DLP` Public PCI-DSS & Financial PII** (`n=448`) | 2.6% F1 | 3.5% F1 | 3.5% F1 | **69.9% F1** *(**99.2% Prec, 0.4% FPR**, `13.7 ms`)* |
| **`X5: CredDetX` Official Test Split** (`n=600`, multi-KB docs) | — | — | — | **96.7% F1** *(**97.3% Rec, 4.0% FPR, 88.3% Span, 83.8% Exact, 86.9% Lbl**, `89.0 ms`)* |
| **`X6: egemma Context Secrets` Test Split** (`n=219`) | — | — | 39.6% F1 *(4.0% FPR)* | **98.9% F1** *(**97.9% Rec, 0.0% FPR, 92.5% Span, 91.2% Exact**, `10.3 ms`)* |
| **`X7: egemma Hard Lookalikes` Holdout** (`n=464`) | — | — | 85.7% F1 *(5.2% FPR)* | **100.0% F1** *(**100.0% Rec, 0.0% FPR, 98.1% Span, 93.6% Exact, 98.7% Lbl**, `16.5 ms`)* |
| **`X13: Tamarillo Phi-4 OOD` Agent Secrets** (`n=312`, Apache-2.0) | — | 79.7% F1 *(0.0% FPR)* | 72.0% F1 *(30.1% FPR)* | **100.0% F1** *(**100.0% Rec, 0.0% FPR, 98.9% Span, 96.9% Exact**, `43.1 ms`)* |

### Notes on Methodology & Outliers

* **\*`X9–X18` hardening suites:** `Model v16` (Gen 24 Surface-Form, Typo & Boundary Invariance `0.85/0.15` LwF-QAT soup anchored on `v15`, `T = 1.550`) lifts the locked **`X18` Metamorphic Surface-Form & Perturbation Invariance** suite (`720` rows / `360` pairs: `60` clean anchors × `6` views spanning trailing `\n`, operational `#prod`/`[prod]` tags, inline comments, 1-edit context typos, and chat/Markdown wrappers across 10 classes & 10 languages including held-out zero-shot `nl`/`pl`) from `v15`'s `96.7%` F1 (`93.9%` Pair Acc, `90.9%` Exact, `3.05%` Pos Flip, `1.69%` Neg FP Flip, `5.69%` Boundary Drift) to **`99.5%` F1 / `0.8%` FPR / `98.9%` Pair Acc / `99.0%` Exact Span F1 / `98.3%` Label Acc** — slashing **Positive Flip Rate 9.2×** (`3.05% → 0.33%`, `1/300`) and **Boundary Drift 17.2×** (`5.69% → 0.33%`, `1/299`, with **`0.00%` flip & `0.00%` drift** on trailing `\n` and `#prod`/`[prod]` inline tags). It simultaneously retains `v15`'s real-world cleanliness (`X14` **`0.00%` FPR**, `X17` **`0.50%` FPR / `0.16/100KB` / `0.0%` on real git diffs**), restores **`X10`** to **`100.0%` F1 / `100.0%` Pair Acc**, lifts **`X11`** Exact to **`99.1%`**, lifts **`X16`** Adversarial Hardening to **`99.3%` F1 / `98.7%` Pair Acc / `98.1%` Label Acc** (`+0.7%` F1, `+1.3%` Pair), lifts **`X5`** CredDetX Exact to **`83.8%`** (`+1.3%`) and **`X6`** to **`98.9%` F1**, cuts `X2` Arthur-AI FPR to **`5.1%`** (`-0.3%`), raises **9-suite Multi-Class Span Label Accuracy** to **`92.89%`** (`+0.63%`), and trims total 0-span rubric-only FPs across all 26 suites from `9 → 7`.
* **†`public` (`6.7%` raw FPR):** `eval/public_real_eval.jsonl` is kept strictly locked and unaltered. Seven of the flagged "negative" rows (`pub_neg_0235`, `pub_neg_0237`, `pub_neg_0242`, `pub_neg_0243`, `pub_neg_0248`, `pub_neg_0251`, `pub_neg_0272`) come from mislabeled upstream `Podric/prowl-secrets-corpus` records that contain literal hardcoded credentials (`api_key`, `password`, `secret` — `pub_neg_0242` is a literal 88-char hardcoded base64 `api_key := "..."` caught by `v16`). Once Round 17 purged `1,404` poisoned `prowl` rows from training, `mmBERT-base` began flagging those real credentials.
* **Why Betterleaks `--confidence medium` wasn't enough:** Raising Betterleaks v2 to `--confidence medium` reduces its `edges` FPR (`17.1% → 2.4%`), but disables generic credential rules and collapses its recall on real GitHub code (`creddata`) from `53.2%` to **3.6%**.

---

## 2. Retain/Drop Ablation History (`Round 9 → v1.10.0`)

Every generation was A/B tested on the locked suites against the previous baseline, promoting only empirical winners (see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for what changed in each round):

| Model Variant | Size (ONNX) | Core-4 Macro F1 (Avg FPR) | Blind-7 / Blind-4 F1 | **All-16 / All-12 F1** | All-16 Exact Span | `X8` Syntax OK | M5 Pro `p50` | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Round 9` INT8 (Baseline: `Qwen3-0.6B` KD) | 136.4 MB | 95.18% (0.82%) | — / 59.45% | — / 82.73% | — | — | 7.22 ms | Baseline |
| `+ Round 10a` Multi-Teacher (`Gemma-4-E2B` + `mmBERT-base` KD) | 136.4 MB | 95.78% (2.06%) | — / 65.00% | — / 84.60% | — | — | 7.21 ms | Retained |
| `+ Round 10b` UTF-8 Byte `CharCNNFusion` (PTQ INT8) | 136.5 MB | 95.73% (1.22%) | — / 67.46% | — / 85.40% | — | — | 7.50 ms | Retained |
| `+ Round 10 QAT` Per-Channel Fake-INT8 QAT | 136.5 MB | 95.90% (1.22%) | — / 67.86% | — / 85.56% | — | — | 7.60 ms | Superseded |
| `+ Round 11 LwF-QAT` Ephemeral Contrastives | 136.5 MB | 95.98% (1.02%) | 71.45% / 68.41% | 84.65% / 86.00% | 60.45% | 67.1% | 7.52 ms | Superseded |
| `+ Round 12` UTF-8 Byte-Boundary Head + LwF-QAT | 136.5 MB | 96.64% (0.31%) | 77.66% / 66.50% | 87.69% / 85.44% | 67.25% | 100.0% | 7.35 ms | Superseded |
| `+ Round 13` Chunk-Mined + Implicit-Auth (`v1.0.0` / `v1`) | 136.5 MB | 96.80% (0.31%) | 79.51% / 67.36% | 88.58% / 85.85% | 70.06% | 100.0% | 7.08 ms | Superseded |
| `+ Cross-CPU INT8` (`reduce_range=True`, `v1.0.1` / `v2`) | 136.5 MB | 96.81% (0.31%) | 79.76% / 67.75% | 88.64% / 85.92% | 70.31% | 100.0% | 8.68 ms | Superseded |
| `+ Round 14` Entity-ID32 + Full-IBAN (`v1.0.2` / `v3`) | 136.5 MB | 96.75% (0.41%) | 80.27% / 68.26% | 88.86% / 86.07% | 70.63% | 99.3% | 8.16 ms | Superseded |
| `+ Round 15` ID/UUID/SHA + 3-Way Soup (`v1.0.3` / `v4`) | 136.5 MB | 96.98% (0.31%) | 80.32% / 68.56% | 88.95% / 86.26% | 71.51% | 100.0% | 6.77 ms | Superseded |
| `+ Round 16` UUID Secrets + L2-SP Soup (`v1.0.4` / `v5`) | 136.5 MB | 96.92% (0.31%) | 80.26% / 68.19% | 88.93% / 86.15% | 71.50% | 100.0% | 7.16 ms | Superseded |
| `+ Round 17` `mmBERT-base` Clean Retrain (`v1.1.0` / `v6`) | 298.3 MB | 95.93% (1.56%†) | 81.07% / 68.73% | 88.90% / 85.82% | 72.62% | 100.0% | 11.28 ms | Superseded |
| `+ Outlier-Safe INT8` (FP32 `mlp/Wo` + `Gemm`, `v1.1.1` / `v7`) | 308.4 MB | 95.93% (1.56%†) | 81.09% / 68.64% | 88.91% / 85.81% | 72.56% | 100.0% | 11.46 ms | Superseded |
| `+ Cross-CPU LwF-QAT Micro-Polish Soup` (`v1.1.2–1.2.0` / `v8`) | 308.4 MB | 95.88% (1.56%†) | 81.56% / 69.40% | 89.17% / 86.12% | 73.27% | 100.0% | 11.37 ms | Superseded |
| `+ Round 18 Tool-Context LwF-QAT Soup` (`v1.3.0` / `v9`) | 308.3 MB | 95.93% (1.56%†) | 81.54% / 69.27% | 89.16% / 86.07% | 73.30% | 100.0% | 13.07 ms | Superseded |
| `+ Round 19 Agent-Hardened LwF-QAT + 0.75 Rubric Gate` (`v1.4.0` / `v10`) | 308.3 MB | 95.82% (1.56%†) | 81.74% / 69.27% | 89.22% / 86.04% | 73.50% | 100.0% | 11.37 ms | Superseded |
| `+ Round 20 Public + Agent-Session LwF-QAT Soup` (`v1.5.0` / `v11`) | 308.3 MB | 95.76% (1.46%†) | 82.09% / 69.62% | 89.41% / 86.21% | 74.14% | 100.0% | 11.37 ms | Superseded |
| `+ Tier-1 Bit-Exact Graph Cleanup + Wave Fail-Fast` (`v1.6.0` / `v12`) | 308.1 MB | 95.76% (1.46%†) | 82.09% / 69.62% | 89.41% / 86.21% | 74.14% | 100.0% | 11.05 ms | Superseded |
| `+ Round 21 Wild-Clean + Haystack + Multilingual LwF-QAT Soup` (`v1.7.0` / `v13`) | 308.1 MB | 95.71% (1.46%†) | 82.08% / 69.65% | 89.35% / 86.13% | 74.14% | 100.0% | 10.63 ms | Superseded |
| `+ Round 22 Organic + Adversarial Hardening + Boundary-Carry` (`v1.8.0` / `v14`) | 308.1 MB | 95.65% (1.46%†) | 82.28% / 70.04% | 89.60% / 86.48% | 74.70% | 100.0% | 11.66 ms | Superseded |
| `+ Round 23 Real-World OSS & Git-Diff FP Hardening` (`v1.9.0` / `v15`) | 308.1 MB | 95.55% (1.46%†) | 82.37% / 70.28% | 89.66% / 86.60% | 74.68% | 100.0% | 10.84 ms | Superseded |
| **`+ Round 24 Surface-Form, Typo & Boundary Invariance` (`v1.10.0` / `v16`)** | **308.1 MB** | **95.34% (1.67%†)** | **82.33%** / **70.18%** | **89.58%** / **86.48%** | **74.50%** | **100.0%** | **11.53 ms** | **PROMOTED** |

### Parity & Regression Guarantees

* **Zero false positives on Lacuna's own production source files:** `0/9` FPs across FP32, ARM64 NEON, and x86_64 AVX2 per-tensor runtimes, enforced automatically by `make test` and `make gate`.
* **Cross-CPU INT8 parity:** Keeping head `Gemm` nodes and extreme activation-outlier `mlp/Wo` layers (`layers.{12,18,20,21}`) in exact FP32 maintains tight per-tensor x86_64 AVX2 parity (`max_rubric_diff_vs_torch = 0.035`, `max_rubric_diff_pertensor_vs_torch = 0.046`), locked permanently by `test_int8_pertensor_cross_cpu_parity`.
* **Net gain in `v1.10.0` (`Model v16` / Gen 24 `0.85/0.15` Surface-Form, Typo & Boundary Invariance LwF-QAT soup, `T = 1.550`) over `v15`:** **`+36 fixed / -23 regressed`** (`net +13` across all 26 suites), lifting **`X18`** Metamorphic Surface-Form & Perturbation Invariance from `96.7%` F1 (`93.9%` Pair Acc, `90.9%` Exact) to **`99.5%` F1 / `0.8%` FPR / `98.9%` Pair Acc / `99.0%` Exact / `98.3%` Label Acc** while slashing **Positive Flip Rate 9.2×** (`3.05% → 0.33%`), **Neg FP Flip Rate** (`1.69% → 1.00%`), and **Boundary Drift 17.2×** (`5.69% → 0.33%`, `0.00%` drift on trailing `\n` and `#prod`/`[prod]` tags), lifting **`X16`** Adversarial Hardening to **`99.3%` F1 / `98.7%` Pair Acc / `98.1%` Label Acc**, restoring **`X10`** to **`100.0%` F1 / `100.0%` Pair Acc**, lifting **`X11`** Exact to **`99.1%`**, **`X5`** CredDetX Exact to **`83.8%`**, **`X6`** to **`98.9%` F1**, cutting `X2` Arthur-AI FPR to **`5.1%`**, raising **9-suite Multi-Class Span Label Accuracy** to **`92.89%`** (`+0.63%`), cutting total 0-span rubric-only FPs across all 26 suites (`9 → 7`), and holding `X14` at **`0.00%` FPR**, `X17` at **`0.50%` FPR / `0.0%` git-diff FPR**, `0/9` clean codebase FPs, and `0/18` benign FPs / `12/12` diagnostic recall on the cross-lingual + non-Latin canary.
* **Net gain in `v1.9.0` (`Model v15` / Gen 23 Real-World OSS & Git-Diff LwF-QAT, `T = 1.650`) over `v14`:** **`+70 fixed / -16 regressed`** (`net +54` across all 25 suites), slashing **`X17`** Real-World Clean OSS & Git-Diff FPR **8.8×** (`4.40% → 0.50%`, `44 → 5` FPs across `1,000` unedited files / `3.2 MB`, `1.37 → 0.16 FPs/100KB`, **`36.0% → 0.0%` FPR on real `git show` diffs**), driving **`X14`** wild-clean FPR to **`0.00%`** (`100.00%` Clean, `0/1000` FPs, `0` 0-span FPs), lifting **`X16`** Adversarial Hardening from `95.9%` (`92.0%` Pair, `91.5%` Exact) to **`98.7%` F1 / `0.7%` FPR / `97.3%` Pair Acc / `95.4%` Exact / `94.3%` Label Acc**, lifting **`gold`** to **`100.0%` F1** (`+1.0%`), **`X12`** Exact to **`98.4%`** (`+1.6%`), **`X2`** Arthur-AI to **`94.7%` F1 / `5.4%` FPR / `93.6%` Exact**, and setting new records on **`Blind-7` (`82.37%`, `Blind-4` `70.28%`)**, **`All-16` Macro F1 (`89.66%`)**, and **Multi-Class Span Label Accuracy (`91.76%`)** while passing `0/9` clean codebase FPs and `0/18` benign FPs / `12/12` diagnostic recall on the cross-lingual + non-Latin canary.
* **Net gain in `v1.8.0` (`Model v14` / Gen 22 `68/22/10` 3-way soup + pure-neural multi-chunk boundary carry) over `v13`:** **`+62 fixed / -15 regressed`** (`net +47` across all 24 suites), lifting **`X16`** Adversarial Hardening from `86.7%` (`10.7%` FPR, `74.0%` Pair, `73.2%` Exact) to **`95.9%` F1 / `1.3%` FPR / `92.0%` Pair Acc / `91.5%` Exact / `92.6%` Label Acc** (with **100.0% F1 / 0.0% FPR / 90.9% Exact** on multi-chunk 2048/4096-bit PEMs, GCP SA JSON & kubeconfigs), cutting **`X14`** wild-clean FPR to **`0.20%`** (`99.80%` Clean, `0` 0-span FPs), raising **Multi-Class Span Label Accuracy (8 suites)** from `89.07%` to **`91.56%`** (`+2.50%`), setting new records on **`Blind-7` (`82.28%`, `Blind-4` `70.04%` with `X4` UM-DLP `+1.9%` to `69.9%` and `X5` CredDetX Exact `+5.9%` to `83.0%`)**, **`All-16` Macro F1 (`89.60%`)**, and **`All-16` Exact Span F1 (`74.70%`, `+0.55%`)**, lifting **`X10`** to **`100.0%` F1 / `0.0%` FPR / `100.0%` Pair / `99.0%` Exact**, **`X11`** Exact to **`98.2%`**, **`X15`** Exact to **`98.0%`**, and passing **0/18 benign FPs & 12/12 diagnostic recall** on the expanded cross-lingual + unseen non-Latin (`nl`, `pl`, `ar`, `ru`, `hi`) prose canary.
* **Net gain in `v1.7.0` (`Model v13` / Gen 21 `70/30` soup) over `v12`:** **`+90 fixed / -21 regressed`** (`net +69`), slashing **`X14`** wild clean-world false alarms by **96.25%** (`8.00% → 0.30%` FPR, `80 → 3` FPs, `0` 0-span FPs), driving **`X15`** 2.8–8.8 KB haystacks to **100.0% F1 / 0.0% FPR / 100.0% Pair Acc / 97.0% Exact** (`+2.0%` Exact), cutting total 0-span rubric-only FPs across all 23 suites by **62%** (`13 → 5`), raising cross-lingual generic-prose canary recall to **`9/9`** (`0/15` benign FPs, including held-out zero-shot `nl` & `pl`), restoring corpus non-English balance to `26.8%` (clearing the `25%` floor), and lifting Exact Span F1 on `creddata` (`+0.78%`), `syntax` (`+0.60%`, `100.0%` Span), `x5-creddetx` (`+1.03%`), `x12-agent-sessions` (`+1.05%`), and `gitleaks-rules` (`+1.20%`).
* **Tier-1 speedups in `v1.6.0` (`Model v12`) with zero accuracy drift (`+0 fixed / -0 regressed` vs `v11`):** Replacing `CharCNNFusion`'s `(B*L)` `Conv1d` + transposes with direct `Conv2d` (`~6×` faster `CharCNN`) and fusing all **66** paired GeGLU + RoPE half-`Slice` ops into standard opset-17 `Split(axis=-1)` (pruning `1,012` dead ONNX nodes, `[0.0, 0.0, 0.0]` INT8 diff on ARM64 & x86_64 AVX2) cuts `Core-4` p50 (`11.37 → 11.05 ms`) and `X13` p50 (`44.4 → 40.4 ms`), while progressive-wave fail-fast `BLOCK` scheduling (`[0..2) → [2..8) → [8..n)` + wave-boundary seam scan) cuts 50 KB early-secret `BLOCK` latency **4.36×** in Python (`371.4 → 85.2 ms`) and **5.11×** in Rust `--serve` (`398.6 → 78.0 ms`).
* **Net gain in `v1.5.0` (`Model v11`) over `v10`:** **`+102 fixed / -25 regressed`** (`net +77`), lifting **Agent-Core (13 suites)** Macro F1 to **98.98%** (`+1.00%`) while slashing Avg FPR by **72%** (`2.32% → 0.65%`), cutting 0-span rubric-only FPs across all 21 suites by **67%** (`12 → 4`), reaching **100.0% F1 / 0.0% FPR** across `X9`, `X10`, `X11`, `X12`, and blind `X13`, cutting `CredData` FPR to **0.0%** (`99.2%` F1), lifting blind `X2` Arthur-AI to **94.4% F1 / 5.8% FPR** (`17` FPs vs `25` in `v10`), and lifting blind `X5` CredDetX to **97.2% F1 / 2.7% FPR / 76.1% Exact** (`8` FPs vs `14` in `v10`).

---

## 3. How to Run & Reproduce

All 26 suites and the automated retain/drop gate are wired into [eval/run_benchmarks.py](eval/run_benchmarks.py) and [eval/regression_gate.py](eval/regression_gate.py):

```bash
# Fast core + syntax + X9/X10/X11/X12/X16/X18 shootout (~38s on CPU)
make benchmark-fast

# AI-agent suite or standalone X11/X12/X13/X14/X15/X16/X17/X18
make benchmark-agent
make benchmark-x11       # X11 8-surface AI agent runtime (440 rows / 220 pairs)
make benchmark-x12       # X12 8-surface coding-agent breadth (520 rows / 260 pairs)
make benchmark-x13       # X13 blind Tamarillo Phi-4 OOD (312 rows)
make benchmark-x14       # X14 wild clean negative stress (1,000 zero-secret turns, 11 langs)
make benchmark-x15       # X15 long-context haystack (100 matched 2.8-8.8 KB pairs, seams + 10 langs)
make benchmark-x16       # X16 adversarial hardening (150 matched pairs across 6 hardening surfaces)
make benchmark-x17       # X17 real-world clean OSS & git diffs (1,000 unedited files from 16 repos, 3.2 MB)
make benchmark-x18       # X18 metamorphic surface-form & perturbation invariance (720 rows / 360 pairs, ~4s)

# Individual targeted suites
make benchmark-x9        # X9 chat, entity IDs, UUID/SHA, IBAN & single-span (~3s)
make benchmark-x10       # X10 10-class 1-to-1 contrastive pairs (~4s)
make benchmark-syntax    # X8 real-parser syntax preservation + hard negatives
make benchmark-blind     # All 8 blind third-party external suites (X1-X7, X13)

# Full 26-suite benchmark + JSON output
make benchmark

# Automated Retain/Drop Regression Gate (vs eval/v16_baseline_audit.json)
make gate                # Diff existing eval/latest_benchmark.json
make gate-run            # Run all 26 suites fresh and gate

# Verify SHA-256 suite_manifest.json integrity, 0 train overlap & corpus balance
make check-leakage

# Run all 189 Python tests, 10 native Rust unit tests, and 43 Bun plugin tests (Claude Code + OpenCode)
make test
make test-rust
make test-plugins
```

If `gitleaks` (`brew install gitleaks`) or `betterleaks` (`brew install betterleaks`) are not installed, the runner skips them automatically.
