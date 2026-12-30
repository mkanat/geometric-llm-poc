# Repository Instructions

## Bazel

The repository uses Bazel 9 (via `bazelisk`) with Bzlmod (`MODULE.bazel`; no `WORKSPACE`).

- **Build & test:**
  - Build all targets (also runs Ruff linting via aspect):
    `bazelisk build --noshow_progress --ui_event_filters=-info //...`
  - Test all targets (runs pytest suites, Ruff linting, and per-package `pyright_test` type-checking):
    `bazelisk test --noshow_progress --ui_event_filters=-info //...`
  - Run coverage once when a change is ready for review (`bazel-out/_coverage/_coverage_report.dat`):
    `bazelisk coverage --noshow_progress --ui_event_filters=-info --combined_report=lcov //...`
- **Linting & type-checking:** Ruff runs on every `bazelisk build`/`test`; fix all reported lint and `pyright_test` errors and verify fixes against Bazel `pyright_test` targets (not only local `basedpyright`).
- **Hand-maintained `BUILD.bazel` conventions:** Maintain `BUILD.bazel` files by hand (no Gazelle) and end every `BUILD.bazel` with `check_build_file()` from `//tools/bzl:build_file_checks.bzl`.
  - **One rule per `.py` file** (`py_library`, `py_binary`, or `py_test` from `//tools/bzl:py_test.bzl`), sorted alphabetically, with `size = "small"` on tests and `imports = [".."]` / `["../.."]` for `src/aro` packages.
  - **Atomic direct deps & narrow visibility:** List only each target's own source file and direct dependencies (`# keep` only for dynamic runtime deps). Omit `visibility` for package-private targets; prefer `//src/aro:__subpackages__` or `//tests:__pkg__` over `//visibility:public`.
  - **Package type-checking:** Include every Python target in a package's `pyright_test` `deps`.
- **Python dependencies:** Managed via `rules_py`'s `uv` extension backed by root `pyproject.toml` and `uv.lock`; reference dependencies in `BUILD.bazel` as `@pypi//<package_name>`. After changing `pyproject.toml`, update the lock file with `bazelisk run --noshow_progress --ui_event_filters=-info //:update_lock`.

## ARO training and Modal hardware defaults

- **Modal GPU:** `H100!` (`DEFAULT_MODAL_GPU` in `src/aro/train/modal_train.py`) — Arm C equation-of-record production GPU (`6x128, K=128, 14L, d=768, f=2688, H=4, m=96, b=192`, `151M` params).
- **CUDA SFT:** Use the shared compiled Hopper training path in `src/aro/train/posttrain_execution.py` and `src/aro/train/posttrain_worker.py`. Keep selective BF16, FP32 masters, fused kernels, readout v2 and the 16,384-position local budget at lengths through 2,048. Disabling FP8 keeps this path active. Verify the actual microbatch and measured pilot throughput against the last successful comparable SFT before scaling. Keep strict reference probes and scoring separate.
- **Reference precision & runtime:** Strict IEEE `float32` (`allow_tf32=False`, zero `bf16`) with fixed-shape CUDA Graph replay (`use_cuda_graph=True`, bitwise identical to eager). Use `--precision fp64` on `H100` or `A100-40GB` when 15-digit verification is needed.
- **Phase 2 runtime optimizations:**
  - *Long pretraining runs (`>= 10` min):* Enable `torch.compile` with `TORCHINDUCTOR_NUMERICS=strict`, `TRITON_DEFAULT_FP_FUSION=0`, and a persistent `TORCHINDUCTOR_CACHE_DIR` on the `/runs` Modal volume to amortize compile cost across resumed segments—gated on automated eager-vs-compiled FP32 parity and `Sim(N)` invariance (`<= 1e-4`) before promoting.
  - *Stage 3 variable-length adaptation:* Pad synthetic batches into fixed length buckets (e.g., `{32, 64, 96, 128}`) to enable CUDA Graph replay or compiled kernels without dynamic-shape recompilation.
- **Inference & eval:** Run compact evals/inference locally on CPU (`aro.models.checkpoint.load_checkpoint` preserves exact saved `fp32`/`fp64` dtype).
- **Cost guardrails:** Ephemeral `modal run` only (never `modal deploy` or `--detach`), `retries=0`, `min_containers=0`, `scaledown_window=2`, `max_containers <= 50` (50-GPU account limit), reasonable `timeout`, and verify `modal container list --json` returns `[]` after runs.
- **Scaling methodology & mandatory observability:** Follow `src/aro/SCALING.md` for all scaling, adaptation, and evaluation runs (independent axes, WSD cooldowns, copied body weights for $N$-sweeps, fair GPT matching, 3-tier evals, fail-fast gates, and the §5 observability standard). Before launching a training, adaptation, or evaluation campaign, validate its telemetry, applicable observables, probe manifests, numerical qualification checks, and failure-recovery path (no shared telemetry-schema module exists); reconcile telemetry against checkpoint lineage and scored-target accounting before accepting results for promotion, and preserve failed attempts and diagnostic reproductions separately.
- **Institutional memory & Codex continuity:** Keep `src/aro/EXPERIMENT_LEDGER.md` updated after every completed experimental stage (active validated gains, deferred/confounded wins queued for re-test, confirmed dead ends, and running scaling-frontier scoreboard vs `GPT`). Read `src/aro/EXPERIMENT_LEDGER.md` after context compaction and pass it as context in every Codex strategy/design consultation so neither agents nor stateless Codex runs drop prior gains.

## Post-training reviews

Start SFT work with the [current decision and evidence guide](configs/posttrain/README.md). Check the selected parent and panel version before using historical walkthroughs or local transcripts.

For SFT, preference training or RLVR reviews, see the [ARO review walkthroughs](src/aro/POST_TRAINING.md#9-aro-review-walkthroughs) for the local code paths, stage-specific checks, test commands and global skill installation instructions.
