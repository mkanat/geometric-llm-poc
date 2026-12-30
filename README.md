# Geometric LLM Proof of Concept

A language model built from Euclidean geometry. The Axiomatic Relational Observer (ARO)
represents tokens as point clouds and computes with distances between them, so its output
distribution is invariant under rotation, reflection, translation and uniform scaling.

This is a finished proof of concept, and it isn't under active development. It was mostly vibe
coded, so expect rough edges. It showed that a purely geometric, symmetric model can reach the
same order of magnitude of capability as a Transformer.

Read [The Mathematics of the Axiomatic Relational Observer](https://mkanat.github.io/axioms/ai/aro/aro_math.html) for an explanation of the
model. The [architecture overview](src/aro/README.md) maps those ideas to the code.

| Topic | Location |
| --- | --- |
| Model, training and inference code | [`src/aro`](src/aro) |
| Lean 4 proofs | [`src/aro/lean`](src/aro/lean) |
| Experiment results | [Experiment ledger](src/aro/EXPERIMENT_LEDGER.md) |
| Post-training | [Guide](src/aro/POST_TRAINING.md) and [current decision](configs/posttrain/README.md) |
| Corpus builders, Modal launchers and evaluation tools | [`tools`](tools) |

## Test

Install [Bazelisk](https://github.com/bazelbuild/bazelisk), then run:

```sh
bazelisk test //...
```

Model weights and training data are not included. Many training and evaluation commands
use private Modal volumes named in the experiment records.

## License

[Apache License 2.0](LICENSE)
