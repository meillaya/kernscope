# Corpus: measuring whether the verdicts mean anything

Anchor: `llama.cpp` @ `66f43d5`, `ggml/src/ggml-cuda/*.cu` — 77 files, 174
`__global__` kernels in source. Arch `sm_80`. No GPU.

Reproduce:

```sh
kin selftest                                   # the shipped regression corpus
python3 corpus/tools/scan.py --git-root ~/llama.cpp --out /tmp/scan.jsonl
```

## The number that mattered

| Model | Files with a failure | Kernel FAILs |
|---|---|---|
| v0 — `error_class = verdict != "SAFE"` | **67 / 72** (93 %) | 1,617 OOB findings + 431 kernels |
| v1 — interim (proof-gated OOB, old pointer rule) | 23 / 68 (34 %) | 431 |
| v1.0 — proof-gated, tier-aware | **0 / 69 (0 %)** | **0** |

`llama.cpp`'s kernels run on millions of machines. A tool that fails 93 % of
them is not a strict tool, it is a broken one. Getting that to zero required
one rule: **only a proof may fail a build**, where a proof needs an exact
launch configuration and a range that provably leaves its allocation.

## What is left: coverage, not precision

Final scan: 69 files with kernels, 1,761 kernels analysed.

| File verdict | count |
|---|---|
| PASS | 1 |
| FAIL | 0 |
| UNKNOWN | 68 |

That is the honest state of 1.0: it no longer lies, and it cannot yet decide
much. The reason is structural — `llama.cpp` launches through a runtime
`launch_params` struct, so the tier is `Symbolic` for ~99 % of kernels and
every bound becomes unprovable. `kin checks` and the `reason` field say so per
kernel instead of hiding it.

The lever is supplying the shapes the kernel is actually launched with
(`--launch-dims`, 1.1). With an exact configuration the same checks that
return `UNKNOWN` here return `PASS`/`FAIL` — that is already demonstrated by
the 34-entry corpus, where every case is Exact-tier and 34/34 match.

## Known gaps in the scan

- 6 files ingest but contain no kernels (template-only or dispatch-only):
  `fattn-tile.cu`, `fattn.cu`, `fusion.cu`, `ggml-cuda.cu`, `mmf.cu`,
  `mmq.cu`. They exit 2 rather than claiming `SAFE`.
- `mmvf.cu` hits the scan's 300 s process cap. The 60 s in-process budget
  covers analysis but not ingestion.
- No crashes. The `StructLayout::getElementOffset` abort seen at M1
  (`lightning-indexer.cu`) is fixed.
