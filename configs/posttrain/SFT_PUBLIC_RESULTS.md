# V5 and V10 public comparison

**Keep V5 as the preference parent.** It performed better on instruction
following and Python generation. Math was effectively tied. Neither checkpoint
met the public release criteria. This comparison made no promotion or
configuration change and did not use the locked panel.

## Generation

Both checkpoints used greedy decoding with a 512-token limit. The interval
is the 95% paired bootstrap interval in percentage points for V10 minus V5.
The last columns count prompts solved by only one model.

| Suite | V5 | V10 | Change and interval | V5 only | V10 only |
|---|---:|---:|---:|---:|---:|
| IFEval strict | 208/541 (38.45%) | 176/541 (32.53%) | −5.91 [−9.43, −2.59] | 63 | 31 |
| GSM8K | 61/1,319 (4.62%) | 60/1,319 (4.55%) | −0.08 [−1.52, +1.36] | 45 | 44 |
| HumanEval | 9/164 (5.49%) | 7/164 (4.27%) | −1.22 [−3.05, 0.00] | 2 | 0 |
| MBPP | 31/500 (6.20%) | 20/500 (4.00%) | −2.20 [−4.20, −0.20] | 19 | 8 |

On IFEval, V10 reached the generation limit on 180 prompts versus 131 for
V5. Requiring both a strict pass and a normal stop leaves 130 V10 passes
versus 163 for V5. Even loose scoring favored V5, 41.22% to 36.04%.
These comparisons do not isolate why stopping changed.

Both missed 39% strict IFEval, 80% valid IFEval stops and 12 HumanEval
passes. V10 also missed 6% on MBPP and the required improvement on
cleanly stopped boxed GSM8K answers. V5 was the baseline and had no
separate comparator for that relative requirement.

## MT-Bench

Each of 32 context-free Sol medium reviewers graded ten anonymous two-turn
conversations. The 640 integer ratings cover all 80 questions per model.
The second turn used each model's own first reply. These are local grades
on the public prompts using the [project protocol](SFT_PUBLIC_EVAL.md).

| Model | First | Follow-up | Mean out of 10 |
|---|---:|---:|---:|
| ARO V5 | 2.9250 | 1.8000 | 2.3625 |
| ARO V10 | 2.6125 | 1.6375 | 2.1250 |
| SmolLM2-360M-Instruct | 3.9250 | 2.6000 | 3.2625 |
| Qwen2.5-0.5B-Instruct | 4.7875 | 2.5875 | 3.6875 |

V5 received the higher two-turn average on 38 questions, V10 on 21,
with 21 ties. The mean difference for V10 minus V5 was −0.2375 with a
95% paired interval from −0.475 to 0.000. Each conversation had one
reviewer. Intervals here and above use 10,000 resamples of questions.
They omit training and reviewer variation and are unadjusted across suites.
The controls differ in pretraining and architecture. They do not establish
a ceiling for ARO.

| Category (10 questions each) | V5 | V10 | SmolLM2 | Qwen |
|---|---:|---:|---:|---:|
| Coding | 1.30 | 1.50 | 2.95 | 2.85 |
| Extraction | 1.60 | 1.70 | 2.65 | 3.25 |
| Humanities | 3.00 | 2.80 | 3.90 | 4.30 |
| Math | 2.15 | 1.85 | 3.15 | 5.00 |
| Reasoning | 2.25 | 1.25 | 2.80 | 3.50 |
| Roleplay | 2.55 | 2.35 | 3.60 | 3.05 |
| STEM | 2.75 | 2.25 | 3.55 | 3.50 |
| Writing | 3.30 | 3.30 | 3.50 | 4.05 |

## Retention

The equally weighted average uses byte-normalized choice accuracy and
LAMBADA exact accuracy. WikiText-103 is separate and lower is better.

| Suite | V5 | V10 |
|---|---:|---:|
| ARC-Challenge | 29.10% | 28.50% |
| ARC-Easy | 52.90% | 52.48% |
| BoolQ | 60.58% | 60.18% |
| HellaSwag | 42.19% | 41.73% |
| LAMBADA | 42.64% | 43.47% |
| PIQA | 67.19% | 67.25% |
| SciQ | 85.40% | 86.40% |
| WinoGrande | 53.91% | 53.51% |
| Mean | 54.24% | 54.19% |
| WikiText-103 bits/byte at 1,024 tokens | 0.8833 | 0.8878 |

58 of 64 WikiText documents met the common length requirement. This
comparison includes the earlier development samples.

## Run record

The [original Modal app](https://modal.com/apps/avatraxiom/main/ap-F2tEAui37EW5VmsJTE4Q74)
used revision `0c58383`. Both ARO archives were saved before the local
entrypoint exited with a network error while fetching the controls.
The [L4 retry](https://modal.com/apps/avatraxiom/main/ap-W0fptbgX66x3Zait0Yg3rc)
reverified all inputs and changed only network availability for result
upload. Models still loaded from the offline cache. The new launcher
hash differs, so use a fresh run ID for the first run with the fix.
The H100 workers took 680.0 and 696.3 seconds. Including the retry and
the shared verifier's hourly charges, Modal reported about $2.10.
All 2,524 sandboxes finished. No containers remained active.

Local evidence lives under `results/public_evals/v5-v10-01/`. All generation
and retention archive digests and item counts were checked. The plan and
control recovery records are in `inputs.json` and `recovery.json`.

| Evidence | SHA-256 |
|---|---|
| Original plan | `6a6f78bacd4b55adb70324b3fd6e78a1c820e3152c12c5dbf91ab7c2f40ec115` |
| V5 generation archive | `a8df5de9d8a5e9b2fafc716153ff1ee41fc95f7779618dd457812a5b80ddcf6c` |
| V10 generation archive | `6746f6aac3ed20b1f87120822915c9eaf9e9eb068680b52af3c61d958fca0fd3` |
| Blind ratings | `1900f89690d71cd5381eb92b38b0d236c0a26dac1b45ed977561abbf736aecfe` |
