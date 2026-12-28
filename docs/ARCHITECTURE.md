# Architecture & Training

Lacuna detects secrets with a single local neural model (`308 MB` quantized ONNX on CPU) rather than regex patterns, entropy rules, or allowlists. It classifies **10 secret and sensitive-PII categories** across languages and runs identically in the standalone Rust binary and zero-PyTorch Python runtime.

For full 26-suite benchmark numbers and measurable version-by-version gains, see [BENCHMARKS.md](../BENCHMARKS.md).

---

## 1. How a Scan Works (`v1.10.0` / Model `v16`)

```text
Input text (split into overlapping 650-char chunks if > 512 tokens)
   │
   ├──► 1. Context Encoder (mmBERT-base) ──────► reads surrounding code & prose
   ├──► 2. Byte-Level Char-CNN (FP32) ─────────► reads raw UTF-8 character shapes
   │
   ▼  (fused per-token representation)
   ├──► 3. Span Head + Learned CRF ────────────► locates secrets & assigns 1 of 10 classes
   ├──► 4. Byte-Boundary Head ─────────────────► trims edges to the exact UTF-8 byte
   └──► 5. Sequence Rubric Head ───────────────► suppresses placeholders, hashes & decoys
```

1. **Multilingual Context Encoder (`jhu-clsp/mmBERT-base`):**
   A 22-layer, 112M-active-parameter bidirectional transformer covering 1,800+ languages. Because it reads left and right context together, identical values (such as `blue-falcon` as a branch name vs. a password) are distinguished automatically. Inputs longer than 512 tokens switch to newline-aligned overlapping chunks (`650` chars with `150`-char overlap), merging overlapping spans and carrying the opening line of any cut-off secret into the next chunk so multi-KB keys (2048/4096-bit PEMs, GCP service-account JSON, kubeconfigs) are detected end-to-end without regexes.
2. **UTF-8 Byte `Char-CNN` (exact FP32, `+0.2 MB`):**
   Subword tokenizers split unusual strings unpredictably. A lightweight `Conv2d` side-branch inspects the raw UTF-8 bytes of each token (`first 8 + last 8` bytes) and fuses them back into the encoder state, giving the model direct visibility into character randomness, prefixes, casing, digits, and punctuation (`:`, `@`, `$`, `!`, `&`).
3. **Three Learned Output Heads (exact FP32):**
   * **Span Head + Learned Linear-Chain CRF:** Scores valid `Begin / Inside / Outside` tag sequences across 10 secret/PII classes using exact Viterbi decoding in pure NumPy or Rust (`<0.2 ms`).
   * **Sub-Token Byte-Boundary Head (`~54K` params):** Subword tokens often glue a secret's edge onto adjacent syntax (`!",`, `";`, `</`). This head predicts the exact start and end UTF-8 byte inside each edge token, keeping redacted JSON, YAML, TOML, Python, XML, and SQL `100%` syntax-valid with zero hardcoded trimming rules.
   * **Sequence Rubric Head:** Scores the full input on four learned signals (real secret, placeholder/decoy, obfuscated secret, critical block) to suppress `${ENV_VAR}` templates, lockfile checksums, `bcrypt`/`argon2` hashes, test cards, Git SHAs, and resource UUIDs. If the rubric is highly confident (`>= 0.75`) that a secret is present even when no span was localized, Lacuna **fails closed** (blocks instead of passing raw text through, even in `--redact` mode).
4. **Cross-CPU Safe INT8 Quantization (`308.1 MB`):**
   Encoder linear layers are quantized to **7-bit INT8** (`reduce_range=True`, per-channel) so non-VNNI x86_64 AVX2 CPUs never suffer 16-bit integer overflow (`VPMADDUBSW`). Meanwhile, the `Char-CNN`, all three output heads, and a small set of encoder layers with extreme activation spikes (`layers.{12,18,20,21}/mlp/Wo`) stay in exact FP32 so Apple Silicon (ARM64) and x86_64 CPUs match closely. Export-time graph cleanup removes ~1,000 redundant ONNX nodes with zero accuracy drift.
5. **Fast Local Runtime (Python == Rust Parity):**
   * **Cold start & derived cache:** First load writes a pre-optimized `.ort` graph (keyed by a collision-safe file + config fingerprint) and a compact binary BPE table (`LTOK`) into `~/.cache/lacuna/runtime_cache/`. The 21 MB standalone Rust CLI cold-starts in `~350 ms` on Apple M5 Pro.
   * **Warm worker (`lacuna --serve`) & Bash context:** Native Claude Code, Codex, and OpenCode plugins keep one warm worker running (`~6–15 ms` per scan). For shell commands, plugins pass a one-line command header (e.g. `$ git rev-parse HEAD`) so bare terminal output (`uuidgen`, `shasum`, `printenv`) is disambiguated cleanly, falling back to a bare scan if the header itself triggers a hit.
   * **Fast early exit on large files:** In `BLOCK` mode, long documents scan in progressive chunk waves (`2 → 6 → rest`), cutting early-secret blocking latency on 50 KB files by `4.4×–5.1×`.

---

## 2. How Lacuna Is Trained & Improved

All 24 training rounds ran locally on a single Apple M5 Pro (64 GB). Rather than patching mistakes with regexes, improvements follow five rules:

* **Strict zero-leakage:** Every training set is SHA-256 hash-filtered against all 26 locked evaluation suites (`eval/suite_manifest.json`) so zero eval examples ever enter training.
* **Matched contrastive pairs:** Newly discovered failures (such as bare shell UUIDs, `git diff` commit hashes, or Markdown-wrapped secrets) are trained as 1:1 matched pairs sharing the same surrounding format so the model learns context instead of formatting shortcuts.
* **Learning without Forgetting (LwF) + Quantization-Aware Training (QAT):** Each polish round distills predictions from the previous promoted INT8 model on replay data while learning new cases from ground truth, using fake 7-bit quantization during training and weight averaging ("model soups") to prevent regressions.
* **Clean-to-perturbed invariance:** On perturbed replay examples (typos, `#prod` tags, comments, Markdown wrappers), the teacher scores the *clean* text while the student trains on the *perturbed* version so the model becomes stable without copying old fragilities.
* **Automated regression gate:** Every candidate must pass `make gate` across all 26 locked suites, cross-CPU parity checks, held-out multilingual canaries (`nl`, `pl`, `ar`, `ru`, `hi`), and a zero-false-alarm sweep of Lacuna's own source files.

### Evolution Timeline

Exact training recipes live in `src/training/`; exact before/after metrics live in [BENCHMARKS.md](../BENCHMARKS.md#2-version-by-version-improvements).

| Phase / Release | Focus | What Changed |
| :--- | :--- | :--- |
| **Rounds 0–4** | Seed & red-teaming | Synthetic seed data, hard-negative mining, and offline local LLM red-teaming (`Qwen3-Coder-30B-A3B` + `Gemma-4-26B-A4B`). |
| **Rounds 6–10** | Pure-neural foundation | Replaced heuristics with a distilled `mmBERT-small` encoder (`136 MB`), multi-teacher distillation (`Gemma-4-E2B` + `mmBERT-base`), the UTF-8 byte `Char-CNN`, and fake-INT8 QAT. |
| **Rounds 11–12** | Syntax-safe redaction | Introduced LwF-QAT and added the sub-token byte-boundary head, lifting valid syntax after redaction from `67%` to `100%`. |
| **`v1.0.0–v1.0.4`** (`Rounds 13–16`) | Long docs & lookalikes | Added sliding-window chunk mining, 7-bit cross-CPU safe INT8 export, and contrastive training for UUIDs, commit SHAs, entity IDs, and full-span IBANs. |
| **`v1.1.0–v1.2.0`** (`Round 17`) | Larger backbone & clean data | Upgraded to `mmBERT-base` (`308 MB`), purged 1,512 mislabeled upstream rows, added online invariance augmentation, and preserved outlier encoder layers in FP32 for x86_64 parity. |
| **`v1.3.0`** (`Round 18`) | Shell command context | Added Bash command headers to `--serve` and trained with 50% context dropout so bare terminal output (`uuidgen`, `git rev-parse`, `shasum`) stops firing false alarms. |
| **`v1.4.0`** (`Round 19`) | Agent tool outputs | Hardened on coding-agent tool surfaces (minified JS, lockfiles, public vendor IDs, `Read`/`Grep`/MCP wrappers) and added the `0.75` fail-closed fallback threshold. |
| **`v1.5.0`** (`Round 20`) | Coding-agent breadth | Broadened training across public secret/PII corpora and messy real sessions (crash logs, OAuth callbacks, cookies, inline comments) plus confidence temperature calibration. |
| **`v1.6.0`** (`Model v12`) | Runtime speed | Speed-only release: converted `Char-CNN` to `Conv2d` (`~6×` faster), pruned 1,012 dead ONNX ops with zero accuracy change, and added progressive-wave fail-fast blocking. |
| **`v1.7.0`** (`Round 21`) | Clean text & haystacks | Hardened against false alarms on noisy multilingual text and 3–9 KB haystacks, and restored non-English training balance (`26.8%` across 8 non-English languages; `nl`/`pl` held out zero-shot). |
| **`v1.8.0`** (`Round 22`) | Multi-KB keys & adversarial | Added pure-neural cross-chunk boundary carry for 2048/4096-bit PEMs and GCP JSON, fail-closed `REDACT`, Web3/obfuscated secret hardening, and multi-class label gating. |
| **`v1.9.0`** (`Round 23`) | Real GitHub repos & diffs | Split 34 open-source repos strictly into 18 mining repos vs. 16 held-out eval repos; paired real false-alarm files and `git show` diffs 1:1 with secret twins and hardened `.ort` cache keys. |
| **`v1.10.0`** (`Round 24`) | Formatting & typo stability | Added clean-teacher → perturbed-student invariance distillation and symmetric span-edge boundary loss so newlines, `#prod` tags, comments, Markdown wrappers, and 1-char typos rarely flip predictions or shift boundaries. |

---

## 3. Repository Structure

```text
.
├── src/
│   ├── lacuna/                   # Zero-PyTorch runtime, NumPy CRF, byte trimmer, CLI & ONNX exporter
│   │   ├── cli.py                # Unix-pipeable Python CLI + `--serve` warm NDJSON worker
│   │   ├── fast_bpe.py           # Zero-regex mmap `LTOK` binary BPE tokenizer cache
│   │   ├── onnx_crf_engine.py    # ONNX + NumPy CRF + byte-boundary + parallel sliding-window engine
│   │   ├── export_crf_onnx.py    # PyTorch -> cross-CPU safe INT8 ONNX exporter
│   │   ├── crf_model.py          # mmBERT-base + Char-CNN + ByteBoundaryHead + 7-bit QAT + CRF
│   │   ├── gemma4_teacher.py     # Offline Gemma-4-E2B LoRA teacher
│   │   ├── redactor.py           # Reversible redactor, RedactionVault & SHA-256 auditor
│   │   ├── taxonomy.py           # 10 secret/PII classes (21 BIO tags), 4 rubric flags & PolicyConfig
│   │   └── pure_neural_engine.py # Optional PyTorch GPU/MPS backend
│   └── training/                 # Shared LwF-QAT library, invariance augmentations & training recipes (Rounds 20–24)
├── rust-cli/                     # Standalone 21 MB native Rust CLI (`lacuna`, `--serve`, Python parity)
├── plugins/                      # Native pre-inference plugins (all using warm `lacuna --serve`)
│   ├── claude-code/              # Claude Code plugin (CLI, Claude Desktop Code tab, VS Code) + 24 Bun tests
│   ├── codex/                    # OpenAI Codex plugin + zero-dep Python stdio MCP server
│   └── opencode/                 # OpenCode v2 Server + CLI TUI + Desktop GUI plugin + 19 Bun tests
├── .claude-plugin/               # Claude Code plugin marketplace catalog
├── .agents/plugins/              # OpenAI Codex plugin marketplace catalog
├── eval/                         # 26 locked zero-leakage benchmarks, suite_manifest.json & regression_gate.py
├── tests/                        # 189 Python tests (unit, syntax, agent runtime, parity, invariance, canaries)
├── website/                      # Static landing page (https://getlacuna.dev/)
├── docs/                         # Usage & architecture guides
├── checkpoints/v16_onnx/         # Exported v16 ONNX bundle (308.1 MB, gitignored)
├── Formula/lacuna.rb             # Homebrew Tap formula
├── Dockerfile                    # Slim zero-PyTorch CPU container
├── Makefile                      # Install, build, export, test, benchmark & gate targets
├── AGENTS.md                     # Architectural invariants, training discipline & release rules
└── BENCHMARKS.md                 # All 26 benchmarks, version improvements & reproduction commands
```
