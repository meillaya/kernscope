# The verdict model

Three outcomes per (kernel, check class):

| status | meaning | fails a build |
|---|---|---|
| `PASS` | the check proved the property for every access it covers | no |
| `FAIL` | the check proved a violation, with a reported location and evidence | yes |
| `UNKNOWN` | the check could not decide; `reason` says why | only with `--strict` |

A kernel's status is the worst of its classes; a file's status is the worst of
its kernels. `coverage.decided / (decided + unknown)` is printed per kernel so
the reader can see how much of it was actually checked.

## Why not two states

The first model was binary: `error_class = verdict != "SAFE"`. That is
defensible only if every check can always decide. They cannot — a kernel
launched with runtime dimensions has no provable index range, and a pointer
whose allocation size is a kernel argument has no provable bound. Under the
binary model those became failures, and on `llama.cpp` 67 of 72 files failed.

`UNKNOWN` exists so that coverage can be reported honestly instead of being
laundered into a pass or a defect.

## Reasons

| reason | meaning |
|---|---|
| `symbolic_dims` | launch configuration is runtime data (tier `Symbolic`) |
| `unproven` | a range exists but does not settle the question (e.g. `MAY_OOB`) |
| `advisory` | the class is heuristic in 1.0 (barrier, race, uninitialized read) |
| `budget` | the per-function state budget was exhausted |
| `scev` | `-O2` ingestion destroyed the range information |
| `engine` | other engine-level degradation |

## Promotion rule

A class may become FAIL-capable only when both hold:

1. it catches its canonical planted mutant, and
2. it produces zero `FAIL` across the anchor corpus.

This is what keeps a noisy heuristic from ever blocking a user's build. In 1.0
the FAIL-capable set is classes 1, 2, 5 and 8.
