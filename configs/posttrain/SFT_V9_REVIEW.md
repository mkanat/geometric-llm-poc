# CD2 v9 SFT review procedure

This is the coordinator's procedure from revision 4. Keep it separate from the
[blind reader instructions](SFT_V9_REVIEWER.md) and their
[evidence supplement](SFT_V9_REVIEWER_CHECKS.md). Preserve the original designs,
decisions and [preview history](SFT_V9_CORPUS_AUDIT.md#blind-audit-of-preview-3).
**Preview 3 remains on hold.** Both [qualification attempts](SFT_V9_DIAGNOSIS.md)
stopped under the [frozen decision](SFT_V9_RESIDUAL.md). Do not authorize
the remainder, a new probability audit or any SFT on this candidate.
Resolve the import deficit and document an intervention and a new decision
record before qualifying a revised procedure.

## Qualify the reviewers

1. Freeze the skill revision, reader guide, view, roles, controls, stopping rules
   and assignment size. Use the [reviewer reliability guide](https://github.com/mkanat/post-training-skills/blob/21840646180ebab1773a70da06b45cda3570b088/skills/sft-review/references/reviewer-reliability.md).
   Keep a private development set and a separate qualification set. Include
   earlier false accepts, untouched families, hard valid neighbors and ambiguous
   tasks. Have an independent blind reader check proposed controls before
   freezing the key. Test the exact claim, including rendered interfaces,
   against a witness. Preserve alternate readings and retire an unreliable
   control. Keep controls and related prompts out of training, evaluation
   and prevalence counts.
2. Use fresh, context-free Sol medium (`gpt-6.2-sol`) readers. Assign `match`
   and `challenge` the same material in different orders. For third opinions
   use Astra medium (`gpt-6.3-astra`). Pin both model and effort explicitly.
   Start each worker with a no-data handshake. Verify actual model and effort
   before giving it a queue, and check them again at completion. Stop on fallback
   or unavailable verification. Never inherit the coordinator's default.
3. Use the skill's `scripts/calibrate_review.py` to prepare private forms and
   score both readers. Inspect the evidence behind every difference and sample
   agreements independently. Reject a procedure that passes a defective or
   ambiguous control unanimously, where both readers fail a valid control,
   or where the pair withholds more than two distinct valid controls
   in total. Require at least 48 untouched actual
   missed defects, 24 positives and four ambiguous controls. Import the
   earlier failures as unmodified `{"messages": [...]}` records. Use
   `--exclude-key` for earlier private panels where available. Match exact
   visible-row fingerprints to the archived history even after a case rename.
   Explain every lost clean case. A repeated error, misleading viewer or common
   misreading requires a fix and a new test on untouched families.
4. Qualify at the intended reading load. Start with at most 32 cases per reader
   and fewer for long conversations or code. Confirm complete delivery of every
   channel, assignment coverage, independent authorship and individual reasons.
   A complete log proves delivery only. Reopen clipped items with a fresh reader.
   Repeat hidden checks through each batch. Quarantine affected decisions when
   a control fails. Keep original ballots and any correction separate.

## Test supply before scaling

Trace errors through the [recovery ledgers](sft_v9/README.md). The first command
uses only those ledgers. With `--previous-order` it also checks the digest of
the preceding private `ordered.jsonl` and compares exact token and mask hashes
with multiplicity. All commands run from the repository root and launch no
workers. Use new private output directories.

```sh
umask 077
export PYTHONPATH="$PWD/src:$PWD"
python3 -B -m tools.review_sft
python3 -B -m tools.review_sft --second-look --out tmp/v9-history
python3 -B -m tools.review_sft --previous-order tmp/sft9/preview/r02/ordered.jsonl
preview=tmp/sft9/preview/r03/train.jsonl
python3 -B -m tools.review_sft --preview "$preview" --phase pilot --out tmp/v9-pilot
```

The completed pilot took 100 surviving rows from each of five natural dialogue
and two edit sources, ranked by SHA-256 with seed 451237. The disjoint
`remainder` phase is blocked for this preview. The 300 supplemental records
are included in `--second-look`. The old pilot forms cover 700 records and
exclude direct audit holds only. Check expanded family exclusions separately.
Replacements and reserve supply outside this preview require independent
screening before use. Never draw from future preference or RL reservations.

Give a worker only its assigned lines from one form and the blind instructions.
Preserve the audit ID and reference. Collect one private JSONL file per role.
Do not expose the prior review or the identity mapping to readers. After both
ballots and the worker receipts are complete, reconcile with

```sh
python3 -B -m tools.review_sft --preview "$preview" --phase pilot \
  --votes "$match_votes" "$challenge_votes" \
  --wire-order tmp/sft9/preview/r03/ordered.jsonl --out tmp/v9-pilot-result
```

Only `pp` survives the first screen provisionally. The output `screen.jsonl` binds the prior screen digest,
preview digest, source, input slot, position, messages digest and both votes.
The optional order file attaches the verified wire and scored count to each
decision. Without it, wire identity must be independently recovered and
reconciled before selection. Never infer it from the row ID or visible text.
Retain old exclusions, holds from either reader, affected variants and any
later adverse vote. Reconcile source, prompt and family membership again after
packing. An opinion on a discarded dispute cannot qualify a retained row.

Estimate remaining scored supply by source, including uncertainty and packing
losses. If direct losses exceed available headroom, stop. If the pilot suggests
a deficit, verify replacement supply first. Hold recurrent mechanisms, rework
the source or replace it. Start the remainder only when the procedure and
supply are credible. Confirm actual screened counts before publishing any mix.
Keep 10% natural dialogue, the multi-turn allocation and the [plan's](SFT_PLAN.md)
quality ceilings. Report any shortfall explicitly.

## Repair mechanisms and run the two audits

- Trace each generated defect to the problem specification, independent oracle,
  generator and renderer. Check the whole affected family, including valid
  neighbors, intermediate steps, explicit verification requests, interface and
  boundary cases. For example, reconstruct repeated digits by place and
  distinguish inclusive interval endpoints from adjacency. Retire an ambiguous
  template or make its semantics explicit. Keep executable checks isolated.
- After a material intervention, freeze the exact preview, full selection
  history, exclusions, controls and review plan. Use a new seeded probability
  draw and a separate targeted queue. Repeat independently on the actual
  scheduled records after packing, ordered replay and mask verification.
  Use seeds `421275 + 10000 × (revision − 1)` for preview and `421381 +
  10000 × (revision − 1)` for the full schedule. Keep 20 per source cell,
  100 for each import allocated at least one point and for `local_if`, and
  at least 300 pooled local, capped by available rows. One source currently
  has one sampling cell. Revisit weighting if this changes.
- Get two complete blind readings of every random and targeted record. Obtain
  a third blind opinion and an evidence-based ruling on every disagreement
  and every adverse agreement on generated data. Recompute pivotal facts
  directly. Check clean agreements across sources and mechanisms independently.
  If a single decision changes eligibility, use the plan's one precommitted
  diagnostic expansion and report both estimates. Never expand or reroll
  the fixed confirmation.
- Keep every adverse or uncertain example out, including decisions later
  resolved favorably. Preserve original estimates and unresolved-label bounds.
  Report sampling uncertainty separately. Never include targeted cases in
  prevalence. For isolated changes reconcile all old and new occurrences with
  multiplicity, inspect every new exposure twice and replay prior negatives.
  Charge all added rows and scored tokens as potentially defective and take
  no credit for removals. Both original and conservative revised estimates
  must pass. A source, generator or substantive selection change needs a new
  audit. Repeated defects after intervention require a new remedy.

## Confirm a repaired candidate

Run the [fixed confirmation](SFT_V9_RESIDUAL.md#evidence-needed-to-pass)
only after the supply and qualification stops are resolved. Freeze each
complete original order independently, including any tail that reaches
the scheduled updates. Each JSONL entry starts with source, row ID, number
of scored positions and the SHA-256 of the body IDs and unpacked masks.
Audit the associated rendered records in that exact order.

```sh
umask 077
export PYTHONPATH="$PWD/src:$PWD"
python3 -B -m tools.review_sft --freeze-confirmation preview \
  --wire-order "$preview_order" --out "$new_preview_directory"
python3 -B -m tools.review_sft --freeze-confirmation scheduled \
  --wire-order "$scheduled_order" --out "$new_schedule_directory"
```

Run each command at its own decision point. The sampler rejects any record
matching an archived held wire before drawing. Check related exclusions and
qualification separately. Save `confirmation.json`
and `draws.json` before releasing private forms. The first binds phase,
raw order digest, original frame and draw digest. The second has ten
ordered lists of one-based indices. The [sampler](../../src/aro/train/posttrain_confirmation.py)
derives each stream from `cd2-confirmation-v1`, phase, frame digest,
group and measure. It hashes successive counters and rejects the uneven
end of the integer range before reduction. This is a reproducible
pseudorandom design. Freeze the upstream order before computing any draws.
Never choose between shuffles after observing their samples.

Make new blind forms for the union of selected rows, with one pair of
independent readings per distinct wire. A case can occur in multiple
draws. Keep all occurrences in the calculations. If a selected record
also appears in the stratified audit, obtain new readings. Take all
adverse examples out, including those later resolved favorably. Every
disagreement and every adverse generated agreement requires a third blind
vote and an evidence ruling. Preserve the incomplete ledger on an early
failure. No early success, substitution of draws or repeated look is allowed.

The decision is intentionally conservative. For example, if exactly 0.5%
of rows are defective and labels are correct, the probability of at most
two in 800 independent draws is 23.74%. At 0.25% it is 67.67%. The procedure
can reject a candidate below the 1% ceiling. Account for that cost in the
decision to commission a review. Any change to operating characteristics
requires a prospective design decision before drawing or inspecting the
new sample. The stated risk bound covers two phases of a fixed candidate.
It does not cover a series of retries.

### Check the rendered templates

Use Python 3.15 in the project environment. With both files in matching
reader order, run the [inert census](../../tests/sft_template_census.py)
on each final population.

```sh
.venv/bin/python -B -m tests.sft_template_census "$train" "$order" "$tokenizer" > "$census"
```

Use the B01 `tokenizer.json`. The command renders every reader record again,
including imports, and compares its body IDs and loss mask to the ordered
wire digest. It checks exposures, whole generated conversations, static Python
interfaces and the ability to derive independent probes. It aborts on an
unexpected local source, failure, duplicate generated wire or truncated
stream. It counts imports skipped by the semantic template checks separately.
Use the exact CD2 seed 42 and local
offset zero for the current broad Python family mapping. Never run this
test with optimized Python. Pass actual programs and the independent tests
through the separately approved static inspection and isolated execution
path. Reconcile the UI rendering, generated probes, CPU outcomes, controls
and raw hashes to the supervised examples. Neither program parsing nor
the census alone establishes executable correctness.

## Evidence for release

Export the archived votes for each phase, supplying the corresponding skill
`summary.json` and the private reviewed order. For example, replay preview 3 with

```sh
python3 -B -m tools.review_sft --export-audit tmp/sft9/reviews/r03/pre/summary.json \
  tmp/sft9/preview/r03/ordered.jsonl --out tmp/v9-original-votes
```

The output `audit.json` is a partial record. It faithfully retains old single
votes, which cannot clear the revised checks. For a new candidate, freeze a
matching `--bundle` with both audits. Use the following evidence alongside
the [dispatch requirements](SFT_V9_QUALIFICATION.md#evidence-and-dispatch).

| File or field | Required content |
|---|---|
| `reader_validation.json` | The two-role calibration score including `case_votes`, seed, form receipts, matrices and differences. Add `rubric_sha256`, `delivery_sha256` and `disposition_sha256` for the frozen instructions, verified worker receipts and investigation of errors and clean losses. Keep messages, notes and the original private key offline. |
| `controls.json` | Include the `review_history` object from `tmp/v9-history/review_history.json`. Its digest is pinned in the worker. Keep the other reviewer and evaluation controls. |
| `preview_review.json` and `scheduled_review.json` | Start with the corresponding export, including `phase`, `audit_id`, original `summary` and all `ballots`. Use different audits. Add the fields below to each. |
| `population_sha256` | SHA-256 of final `preview.json` bytes for preview. For scheduled use `stable_json_sha256(release)` on the complete release identity including IDs, masks and ordered metadata. |
| `order_sha256`, `review_sha256` | Original ordered-file digest from the export and a pair of fresh blind ballot file digests. The skill summary separately binds the sample and targeted files after reconciliation. |
| `paired_screen` | Per-source final record counts with two clean independent screens for every dialogue, rewrite and summary source. |
| `held_wires` | Include the export's full set and all 2,304 distinct `review_history.known_wires`, then add subsequent holds. Preserve prompt, family, body and turn exclusions in the separate recovery ledgers. |
| `screen_sha256`, `generator_review_sha256`, `open_families` | Digests of the reconciled screening evidence and generator review. Every family issue must be resolved. Retain dispositions even when the open list is empty. |
| `template_census` | Include the entire unchanged census result on this phase's final rendered records and order. Keep the independent generator review digest and isolated execution receipts separately. |
| `ballots` | One `[wire, queue, source, scored_tokens, marks]` per original draw, including discarded rows. Queues are `sample` and `targeted`. Marks are first, second, third, ruling with `p/f/u/-` as in the recovery ledger. |
| `confirmation` | Use the original `confirmation.json` with its phase, order digest, full frame, frame digest and draw digest. Add `review_sha256` for two fresh blind ballot files and `ballots` with one `[wire, marks]` per distinct selected wire. Admission replays the original draws with multiplicity. |
| `changes` | Complete difference from that reviewed population. Use `[wire, "removed", source, scored_tokens, "-"]` or `[wire, "added", source, scored_tokens, "pp"]`. Use an empty list only for identical populations. |
| `insertions`, `final_order_sha256` | For each added wire give `[one_based_final_position, wire]` in ascending order. Preserve survivor order. If anything changed, hash the new order file as well as retaining the original digest. |
| `final_frame_sha256` | Hash the final ordered list of `[wire, source, scored_tokens]` triples using SHA-256 of compact UTF-8 JSON with sorted keys, no trailing newline or ASCII escaping. Include the same preview value as `frame_sha256` in `preview.json`. |

Keep the original per-reader ballot files distinct across reader qualification,
stratified review, confirmation and both phases. The skill's reconciled
sample and targeted files serve a different purpose. Independently check
the calibration key, held-out families, delivery, actual readings and evidence
behind decisions against the private files before accepting any digest.

In `eligibility.json`, include `paired_wires`, a mapping from wire digest to
`[source, scored_tokens, "pp"]`. Build it from the reconciled positive ballots
for precisely the scheduled dialogue and edit records, including replacements.
The [worker](../../src/aro/train/posttrain_admission.py) recomputes each digest
from the little-endian body IDs and unpacked mask in the scheduled prefix. It
rejects duplicate or withheld demonstrations, missing scheduled draws or
replacements and missing or stale paired approvals.

The [admission checks](../../src/aro/train/posttrain_review.py)
reconcile source counts, queue totals, verdict exposures, holds, substitutions
and conservative limits. A digest alone cannot prove independence, semantic
quality or the completeness of an exclusion search. A fresh context-free
`$sft-review` agent must independently trace those claims to the private
evidence and review the entire data and training path. Repair important issues
and repeat with a fresh reviewer before any SFT, including optimizer trials.
Keep admission evidence bound to the specific code and candidate reviewed.
