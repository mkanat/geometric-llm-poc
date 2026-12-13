# ARO Training & Modal Hardware Defaults

- **Modal GPU:** `L40S` (`DEFAULT_MODAL_GPU` in `train/modal_train.py`) — empirically lowest cost per full 1,500-step run (`~34.4k tok/s`, `3.1 min`, `~$0.12/run` on real TinyStories batches; 28–31% cheaper than `A100-40GB`, `A10`, and `H100!`, and far cheaper than `T4`/`L4`).
- **Precision & runtime:** Strict IEEE `float32` (`allow_tf32=False`, zero `bf16`) with fixed-shape CUDA Graph replay (`use_cuda_graph=True`, `use_compile=False` by default — bitwise identical to eager; if compiling, require `TORCHINDUCTOR_NUMERICS=strict` and `TRITON_DEFAULT_FP_FUSION=0`). Use `--precision fp64` on `H100` or `A100-40GB` when 15-digit verification is needed.
- **Inference & eval:** Run locally on CPU (`load_lm_checkpoint` preserves exact saved `fp32`/`fp64` dtype).
- **Cost guardrails:** Ephemeral `modal run` only (never `modal deploy` or `--detach`), `retries=0`, `min_containers=0`, `scaledown_window=2`, `max_containers <= 5`, reasonable `timeout`, and verify `modal container list --json` returns `[]` after runs.
- **Scaling methodology:** Follow `src/aro/SCALING.md` for scaling experiments (independent axes, WSD cooldowns, copied body weights for $N$-sweeps, fair GPT matching, 3-tier evals, and fail-fast gates).
