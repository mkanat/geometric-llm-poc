# Historical V9 confirmation test

[Confirmation code](../../src/aro/train/posttrain_confirmation.py) implements
a proposed screen. Both [reviewer qualifications](SFT_V9_DIAGNOSIS.md)
failed. The [completed private trial](SFT_V9_TRIAL.md) used a separate rule.

The design counted a material error or unresolved uncertainty against the
entire demonstration and all its scored positions. Each frozen population
had two independent draws with replacement, uniform by record and by scored
position. Repeated draws kept their multiplicity. The global and generated
groups used 800 draws per measure at a 1% limit. Dialogue, edits and imported
Python each used 400 per measure at 2%.

A third adverse draw failed either one-sided binomial test at a 0.025 tail.
Passing every test bounded false acceptance for a fixed candidate at 0.025
per phase, or 0.05 across two phases by the union bound. This assumes random
draws and correct fixed classifications. Shared reviewer errors invalidate
that interpretation. For isolated replacements the test charged all added
exposure and credited no removals.
