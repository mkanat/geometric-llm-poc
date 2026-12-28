# ARO CD2 v10 SFT checkpoint

`checkpoint_step_004260.pt` is the final private 717,923,913-parameter inference
checkpoint, with FP32 master weights and the B01 tokenizer. A CPU reload
verified the SHA-256 digest, parent, corpus, training cursor and step count.

- SHA-256 `cf949f0c3df795fd064477b299f016fc566b177463223434150b9b5626a854c0`
- Modal volume `aro-runs`
- Directory `posttrain/aro717-cd2-v10-hopper2/attempts/v10-fasttrain01/`
- Optimizer file on the volume `resume_step_004260.pt`

See the [training and development record](../../configs/posttrain/SFT_V10.md)
and [local verification receipt](../sft10/finish/verified-checkpoint.json).
