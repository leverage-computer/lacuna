# Benchmarks & Reproducibility

Lacuna `v1.10.0` (Model `v16`, 308 MB INT8 ONNX on CPU) is evaluated against **TruffleHog `3.100.2`** (`--no-verification`), **Gitleaks `8.30.1`**, and **Betterleaks v2** across **26 locked benchmarks** with **zero training-data overlap** (verified by SHA-256 checksums in [eval/suite_manifest.json](eval/suite_manifest.json)).

All Lacuna timings below are measured on an **Apple M5 Pro CPU** (18-core, 64 GB RAM) using the default quantized ONNX runtime with zero PyTorch and zero regex rules. For model internals and training design, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## How to Read These Numbers

* **F1:** Overall detection score balancing secrets caught (**Recall**) against false alarms (**Precision**). `100%` is perfect.
* **False Alarms (FPR):** Percentage of clean, secret-free inputs mistakenly flagged. `0%` is perfect.
* **Exact Match:** Percentage of detected secrets trimmed to the exact right start and end byte, without eating surrounding quotes, commas, or brackets.
* **Pair Accuracy:** On matched secret-vs.-lookalike suites, both the real secret and its nearly identical benign twin must be called correctly to score.
* **Median CPU (`p50`):** Typical time to scan one sample on CPU.

---

## 1. Verified `v1.10.0` Results Across All 26 Suites

### Code, Prompts & AI Agent Sessions (14 Suites)

| Benchmark (`suite`, samples) | Gitleaks `F1` | Betterleaks `F1` | **Lacuna `F1`** | **False Alarms** | **Exact Match** | Median CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Real GitHub code** (`creddata`, 500) | 57.9% | 67.9% | **98.6%** | **0.0%** | 94.7% | 9.1 ms |
| **Betterleaks' edge cases** (`edges`, 76) | 23.8% | 88.0% | **97.1%** | **0.0%** | 93.3% | 6.5 ms |
| **Multilingual AI prompts** (`agentic`, 8 langs, 516) | 50.0% | 58.3% | **100.0%** | **0.0%** | 91.3% | 15.4 ms |
| **Syntax-safe redaction** (`syntax` / `X8`, 240) | — | 97.4% | **100.0%** | **0.0%** | 98.0% | 16.7 ms |
| **Chat, IDs, UUIDs, SHAs & IBANs** (`x9-chat-ids`, 270) | 69.6% | 75.0% | **100.0%** | **0.0%** | 100.0% | 10.8 ms |
| **Matched secret vs. decoy pairs** (`x10-pairs`, 10 classes, 400) | 77.4% | 87.9% | **100.0%** | **0.0%** | 98.3% | 12.1 ms |
| **Coding-agent tool outputs** (`x11-agent-runtime`, 440) | 44.6% | 61.3% | **100.0%** | **0.0%** | 99.1% | 13.5 ms |
| **Coding-agent sessions** (`x12-agent-sessions`, 520) | 59.0% | 80.8% | **100.0%** | **0.0%** | 98.2% | 12.3 ms |
| **Secrets buried in long files** (`x15-long-haystack`, 3–9 KB, 200) | 71.8% | 79.1% | **100.0%** | **0.0%** | 98.0% | 351.4 ms |
| **Hard & obfuscated secrets** (`x16-adversarial`, PEM/Web3/encoded, 300) | 68.4% | 72.8% | **99.3%** | **0.7%** | 95.4% | 13.9 ms |
| **Typos, tags & Markdown wrappers** (`x18-invariance`, 720) | 39.7% | 49.4% | **99.5%** | **0.8%** | 99.0% | 6.9 ms |
| **Public mixed corpus** (`public`, GitHub + Slack/Jira + PII, 400) | 36.5% | 48.8% | **85.7%** | **6.7%†** | 82.8% | 15.2 ms |
| **Multilingual gold set** (`gold`, 8 langs, 320) | 60.3% | 64.3% | **100.0%** | **0.0%** | 88.2% | 13.9 ms |
| **Multilingual stress set** (`stress`, 8 langs, 240) | 19.1% | 34.0% | **100.0%** | **0.0%** | 85.2% | 16.5 ms |

* **Matched pair accuracy:** Lacuna scores **100.0%** on `x10-pairs`, `x11-agent-runtime`, `x12-agent-sessions`, and `x15-long-haystack`; **98.7%** on `x16-adversarial`; and **98.9%** on `x18-invariance` (only `0.33%` missed secrets and `0.33%` boundary shifts under typos, `#prod`/`[prod]` tags, inline comments, and Markdown wrappers).
* **Syntax & secret-type accuracy:** **100.0% valid syntax** (`140/140`) after redacting JSON, YAML, TOML, Python, XML, and SQL on `syntax`, and **92.9%** average accuracy classifying secret types across all 9 multi-class suites.
* **TruffleHog `3.100` (`--no-verification`):** Scored `0.0%` F1 on `creddata`, `26.1%` on `edges`, and `32.1%` on `agentic`.

### Clean-Code False-Alarm Stress Tests (2 Suites, Zero Secrets)

These two suites contain **zero real secrets**, so every detection is a false alarm:

| Suite (`id`, samples) | What it tests | Gitleaks False Alarms | Betterleaks False Alarms | **Lacuna False Alarms** | Median CPU |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Wild clean text** (`x14-wild-clean`, 1,000) | Secret-free prompts, logs & configs in 11 languages (up to 12 KB) | 13.8% | 15.8% | **0.0%** *(0 / 1,000)* | 78.1 ms |
| **Real GitHub repos & diffs** (`x17-real-oss-clean`, 1,000) | Unedited files & `git show` commits from 16 OSS repos (3.2 MB) | 0.1% | 0.5% | **0.5%** *(5 / 1,000; 0.0% on git diffs)* | 133.8 ms |

### Blind Third-Party Benchmarks (8 External Suites)

Eight public benchmarks created by external teams. Zero examples from these datasets were ever used in training:

| External Benchmark (`id`, samples) | TruffleHog `F1` | Gitleaks `F1` | Betterleaks `F1` | **Lacuna `F1`** | **Recall** | **False Alarms** | Median CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MongoDB Kingfisher rules** (`x1-kingfisher`, 616) | 17.2% | 60.9% | 63.2% | **66.0%** | 81.4% | 48.4% | 10.0 ms |
| **Arthur AI enterprise prompts** (`x2-arthur`, 588) | 0.0% | 12.1% | 12.6% | **94.7%** | 94.6% | **5.1%** | 13.0 ms |
| **Yelp detect-secrets plugins** (`x3-yelp`, 140) | 29.6% | 40.8% | 45.3% | **50.0%** | 46.3% | 35.6% | 6.5 ms |
| **UM-DLP financial & PCI PII** (`x4-umd-pci`, 448) | 2.6% | 3.5% | 3.5% | **69.9%** | 54.0% | **0.4%** | 13.7 ms |
| **CredDetX multi-KB docs** (`x5-creddetx`, 600) | — | — | — | **96.7%** | 97.3% | **4.0%** | 89.0 ms |
| **Context-dependent secrets** (`x6-egemma-sec`, 219) | — | — | 39.6% | **98.9%** | 97.9% | **0.0%** | 10.3 ms |
| **Hard lookalikes** (`x7-lookalikes`, 464) | — | — | 85.7% | **100.0%** | 100.0% | **0.0%** | 16.5 ms |
| **Tamarillo agent secrets** (`x13-tamarillo-ood`, 312) | — | 79.7% | 72.0% | **100.0%** | 100.0% | **0.0%** | 43.1 ms |

On the span-annotated external suites, Lacuna's exact-byte match rate is **92.9%** on `x2-arthur`, **83.8%** on multi-KB `x5-creddetx`, **91.2%** on `x6-egemma-sec`, **93.6%** on `x7-lookalikes`, and **96.9%** on `x13-tamarillo-ood`. On `x4-umd-pci`, Lacuna reaches **99.2% precision** with `0.4%` false alarms.

### Regex Rule-Set Unit Tests (2 Suites)

Synthetic unit tests generated from Betterleaks' 448 and Gitleaks' 215 regex patterns. Regex scanners have a home-field advantage on their own pattern tests, while Lacuna evaluates them zero-shot:

| Suite (`id`, samples) | Gitleaks `F1` *(FPR)* | Betterleaks `F1` *(FPR)* | **Lacuna `F1`** | **Recall** | **False Alarms** | **Exact Match** | Median CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Betterleaks' 448 rules** (`betterleaks-rules`, 944) | 84.6% *(28.9%)* | 94.1% *(28.2%)* | **86.1%** | 88.7% | 38.8% | 72.0% | 10.5 ms |
| **Gitleaks' 215 rules** (`gitleaks-rules`, 754) | 97.5% *(6.6%)* | 95.8% *(7.5%)* | **89.5%** | 92.9% | 18.3% | 80.4% | 10.2 ms |

### Methodology Notes

* **† Why `public` shows 6.7% false alarms:** We keep `eval/public_real_eval.jsonl` strictly locked and unaltered. Seven rows labeled "clean" in its upstream source (`Podric/prowl-secrets-corpus`) actually contain literal hardcoded API keys and passwords. Once `v1.1.0` purged mislabeled rows from training, Lacuna began flagging those real credentials.
* **Why Betterleaks is evaluated with default rules (`all`):** Setting Betterleaks v2 to `--confidence medium` lowers its false alarms on `edges` (`17.1% → 2.4%`), but turns off generic credential detection and drops its recall on real GitHub code (`creddata`) from `53.2%` to **3.6%**.
* **Automated safety checks on every release:** `make gate` verifies `0/9` false alarms on Lacuna's own production source files, `0/18` false alarms on benign prose across held-out languages (`nl`, `pl`, `ar`, `ru`, `hi`), and consistent INT8 outputs across Apple Silicon (ARM64) and x86_64 AVX2 CPUs.

---

## 2. Version-by-Version Improvements

Every model release had to beat the previous baseline in an automated A/B regression gate (`eval/regression_gate.py`) before promotion. Here is what each release focused on and what measurably improved:

| Release (Model) | What Changed | Measurable Impact |
| :--- | :--- | :--- |
| **Pre-v1.0** (`Rounds 0–12`) | Built the pure-neural model (`mmBERT-small` + byte `Char-CNN` + byte-boundary trimmer). | Valid syntax after redaction jumped **`67.1% → 100.0%`**; `All-16` F1 rose `84.7% → 87.7%`. |
| **`v1.0.0–v1.0.4`** (`Model v1–v5`) | Added long-file chunking, cross-CPU safe 7-bit INT8 export, and distinction between real secrets vs. UUIDs, commit SHAs, entity IDs, and IBANs. | `All-16` F1 rose to **`88.9%`**; Exact Match rose **`67.3% → 71.5%`**. |
| **`v1.1.0–v1.2.0`** (`Model v6–v8`) | Upgraded to `mmBERT-base` (`308 MB`), purged 1,512 mislabeled training rows, and preserved activation-outlier layers in FP32 for x86_64 parity. | Blind external average (`Blind-7`) rose **`80.3% → 81.6%`**; Exact Match rose to **`73.3%`**. |
| **`v1.3.0`** (`Model v9`) | Added optional shell command context (`--serve` Bash header) so bare output from commands like `uuidgen` or `git rev-parse` stops triggering alerts. | Bare shell false alarms dropped **3×** (`7/22 → 21/22` clean) with `14/14` secret recall; `x10-pairs` hit **`98.5%`** F1. |
| **`v1.4.0`** (`Model v10`) | Hardened against agent tool outputs (minified JS, lockfiles, public vendor IDs, `Read`/`Grep`/MCP wrappers) and raised the unlocalized fallback threshold (`0.75`). | Core agent false alarms (13 suites) fell **34%** (`2.67% → 1.76%`); `x11-agent-runtime` jumped **`87.5% → 98.9%`** F1 (`22.3% → 2.3%` false alarms); `x10-pairs` hit **`100.0%`**. |
| **`v1.5.0`** (`Model v11`) | Broadened training with public corpora and messy coding-agent sessions (crash logs, OAuth callbacks, cookies, inline comments) + confidence calibration. | Core agent false alarms dropped **72%** (`2.32% → 0.65%`); `CredData` hit **`0.0%`** false alarms; `x9`–`x13` all hit **`100.0%` F1 / `0.0%` false alarms**. |
| **`v1.6.0`** (`Model v12`) | Speed-only release: pruned 1,012 dead ONNX ops, sped up `Char-CNN` `~6×`, and added early-exit wave scanning for large files (zero accuracy change). | Blocking a secret early in a 50 KB file became **4.4×–5.1× faster** (`399 ms → 78 ms` in Rust). |
| **`v1.7.0`** (`Model v13`) | Targeted false alarms on noisy multilingual text and 3–9 KB haystacks, and restored non-English training balance (`26.8%` non-English). | Clean-text false alarms (`x14`) fell **96%** (`8.0% → 0.3%`); 3–9 KB haystacks (`x15`) hit **`100.0%` F1 / `0.0%` false alarms**. |
| **`v1.8.0`** (`Model v14`) | Added cross-chunk boundary carry for multi-KB keys (2048/4096-bit PEMs, GCP JSON, kubeconfigs), Web3/obfuscated secret hardening, and fail-closed redaction. | Adversarial suite (`x16`) jumped **`86.7% → 95.9%`** F1 (`10.7% → 1.3%` false alarms); secret-type accuracy rose `+2.5%` to **`91.6%`**; `CredDetX` Exact Match rose `+5.9%`. |
| **`v1.9.0`** (`Model v15`) | Hardened on real open-source repos and `git show` commits (mined from 18 repos, evaluated on 16 separate repos) + fixed runtime cache-key collisions. | Real GitHub repo false alarms (`x17`) dropped **8.8×** (`4.4% → 0.5%`), and real `git` diff false alarms fell **`36.0% → 0.0%`**; `x14` hit **`0.0%`**; `x16` rose to **`98.7%`**. |
| **`v1.10.0`** (`Model v16`) | Trained for stability under minor formatting changes: trailing newlines, `#prod`/`[prod]` tags, inline comments, Markdown wrappers, and 1-char typos. | Invariance suite (`x18`) rose **`96.7% → 99.5%`** F1; missed secrets under edits dropped **9.2×** (`3.05% → 0.33%`), boundary drift fell **17.2×** (`5.69% → 0.33%`), and label accuracy reached **`92.9%`**. |

<details>
<summary>Full longitudinal aggregate table (Rounds 9 to v1.10.0)</summary>

`Core-4` is the average across the original 4 core suites (`creddata`, `edges`, `agentic`, `public`). `Blind-7` is the average across the original 7 blind external suites (`X1`–`X7`). `All-16` is the average across all 16 original suites (`Core-4`, `syntax`, `gold`, `stress`, `betterleaks-rules`, `gitleaks-rules`, and `Blind-7`). Notice that `Core-4` dipped slightly in `v1.1.0` solely because de-poisoning caused Lacuna to catch the 7 mislabeled credentials in `public` (`†` above).

| Variant / Release | Size | Core-4 F1 (FPR) | Blind-7 F1 | All-16 F1 | All-16 Exact | Syntax OK | M5 Pro `p50` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Round 9` (`mmBERT-small` baseline) | 136.4 MB | 95.18% (0.82%) | — | — | — | — | 7.22 ms |
| `Round 11` (LwF-QAT + `Char-CNN`) | 136.5 MB | 95.98% (1.02%) | 71.45% | 84.65% | 60.45% | 67.1% | 7.52 ms |
| `Round 12` (+ Byte-Boundary Head) | 136.5 MB | 96.64% (0.31%) | 77.66% | 87.69% | 67.25% | 100.0% | 7.35 ms |
| `v1.0.0` (`Model v1`, Round 13) | 136.5 MB | 96.80% (0.31%) | 79.51% | 88.58% | 70.06% | 100.0% | 7.08 ms |
| `v1.0.1` (`Model v2`, 7-bit cross-CPU) | 136.5 MB | 96.81% (0.31%) | 79.76% | 88.64% | 70.31% | 100.0% | 8.68 ms |
| `v1.0.2` (`Model v3`, Round 14) | 136.5 MB | 96.75% (0.41%) | 80.27% | 88.86% | 70.63% | 99.3% | 8.16 ms |
| `v1.0.3` (`Model v4`, Round 15) | 136.5 MB | 96.98% (0.31%) | 80.32% | 88.95% | 71.51% | 100.0% | 6.77 ms |
| `v1.0.4` (`Model v5`, Round 16) | 136.5 MB | 96.92% (0.31%) | 80.26% | 88.93% | 71.50% | 100.0% | 7.16 ms |
| `v1.1.0` (`Model v6`, `mmBERT-base`) | 298.3 MB | 95.93% (1.56%†) | 81.07% | 88.90% | 72.62% | 100.0% | 11.28 ms |
| `v1.1.1` (`Model v7`, FP32 outliers) | 308.4 MB | 95.93% (1.56%†) | 81.09% | 88.91% | 72.56% | 100.0% | 11.46 ms |
| `v1.1.2–1.2.0` (`Model v8`, micro-polish) | 308.4 MB | 95.88% (1.56%†) | 81.56% | 89.17% | 73.27% | 100.0% | 11.37 ms |
| `v1.3.0` (`Model v9`, Round 18) | 308.3 MB | 95.93% (1.56%†) | 81.54% | 89.16% | 73.30% | 100.0% | 13.07 ms |
| `v1.4.0` (`Model v10`, Round 19) | 308.3 MB | 95.82% (1.56%†) | 81.74% | 89.22% | 73.50% | 100.0% | 11.37 ms |
| `v1.5.0` (`Model v11`, Round 20) | 308.3 MB | 95.76% (1.46%†) | 82.09% | 89.41% | 74.14% | 100.0% | 11.37 ms |
| `v1.6.0` (`Model v12`, Tier-1 speedups) | 308.1 MB | 95.76% (1.46%†) | 82.09% | 89.41% | 74.14% | 100.0% | 11.05 ms |
| `v1.7.0` (`Model v13`, Round 21) | 308.1 MB | 95.71% (1.46%†) | 82.08% | 89.35% | 74.14% | 100.0% | 10.63 ms |
| `v1.8.0` (`Model v14`, Round 22) | 308.1 MB | 95.65% (1.46%†) | 82.28% | 89.60% | 74.70% | 100.0% | 11.66 ms |
| `v1.9.0` (`Model v15`, Round 23) | 308.1 MB | 95.55% (1.46%†) | 82.37% | 89.66% | 74.68% | 100.0% | 10.84 ms |
| **`v1.10.0` (`Model v16`, Round 24)** | **308.1 MB** | **95.34% (1.67%†)** | **82.33%** | **89.58%** | **74.50%** | **100.0%** | **11.53 ms** |

</details>

---

## 3. How to Run & Reproduce

All 26 suites and the automated regression gate live in [eval/run_benchmarks.py](eval/run_benchmarks.py) and [eval/regression_gate.py](eval/regression_gate.py):

```bash
# Quick core + agent shootout (~38s on CPU)
make benchmark-fast

# Coding-agent & hardening suites
make benchmark-agent
make benchmark-x11       # Agent tool outputs (440 rows / 220 pairs)
make benchmark-x12       # Coding-agent sessions (520 rows / 260 pairs)
make benchmark-x13       # Blind Tamarillo agent secrets (312 rows)
make benchmark-x14       # Wild clean text, zero secrets (1,000 rows, 11 langs)
make benchmark-x15       # Secrets buried in 3-9 KB files (200 rows / 100 pairs)
make benchmark-x16       # Hard & obfuscated secrets (300 rows / 150 pairs)
make benchmark-x17       # Real GitHub repos & git diffs, zero secrets (1,000 files, 3.2 MB)
make benchmark-x18       # Typos, tags & Markdown wrappers (720 rows / 360 pairs, ~4s)

# Targeted suites
make benchmark-x9        # Chat, IDs, UUIDs, SHAs & IBANs (~3s)
make benchmark-x10       # Matched 10-class secret vs. decoy pairs (~4s)
make benchmark-syntax    # Syntax-safe redaction across JSON/YAML/TOML/Python/XML/SQL
make benchmark-blind     # All 8 blind third-party benchmarks (X1-X7, X13)

# Full 26-suite run + automated regression gate (vs. eval/v16_baseline_audit.json)
make benchmark
make gate                # Diff existing eval/latest_benchmark.json against baseline
make gate-run            # Run all 26 suites fresh and gate

# Verify zero train/eval overlap and suite checksums
make check-leakage

# Run all 189 Python tests, 10 Rust unit tests, and 43 Bun plugin tests
make test
make test-rust
make test-plugins
```

If `gitleaks` (`brew install gitleaks`) or `betterleaks` (`brew install betterleaks`) are not installed, the runner skips them automatically.
