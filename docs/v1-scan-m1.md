# M1: corpus harness built, first measurement says calibrate before scaling

Run 2026-12-04. Anchor: `llama.cpp` @ `66f43d5`, `ggml/src/ggml-cuda/*.cu`,
**77 files, 174 `__global__` kernels in source**. Arch `sm_80`. No GPU.

Harness location: `corpus/tools/scan.py`, raw results
`corpus/baseline-2026-12-04.json`.

## What works

The verifier ingests real project files, not just self-contained fixtures. That
needed a feature that did not exist: **include-path and define passthrough**
(`-I`, `-D`, `--extra-arg`, threaded into `IngestionOptions::extra_args`). It
also needed the `cudaConfigureCall` shim that the repo's own fixtures use but
that `llama.cpp` lacks (supplied by `-include`, declaration only), plus
cuBLAS and CCCL headers from the CUDA split outputs.

Ingestion: **72 of 77 files**, **1,703 kernels** analysed. Per file: ~2–20 s.

## What it measured

| Metric | Result |
|---|---|
| Files ingested | 72 / 77 |
| Kernels analysed | 1,703 |
| Tier `Exact` | **1** (0.06 %) |
| Tier `UpperBound` | 549 (32.2 %) |
| Tier `Symbolic` | **1,153** (67.7 %) |
| Files with ≥ 1 error-class verdict | **67 / 72** |
| Files genuinely clean | **1** (`sleep.cu`) |
| Files reporting `SAFE` with 0 kernels | 4 |
| Verifier crash (SIGABRT) | 1 (`lightning-indexer.cu`) |
| Ingestion failures | 5 (3 × exit 2, 1 × SIGABRT, 1 × 300 s timeout `mmvf.cu`) |

Error-class verdict counts across the corpus: global OOB **1,617**,
symbolic dims 1,153, uninitialized reads 601, shared-memory bounds 551,
pointer arithmetic 431, race-prone writes 394, barriers 211, divergent
barriers 94, budget-exceeded 15.

## Why this is a stop sign, not a success

`llama.cpp`'s kernels run on millions of machines. They are not 93 % broken.
The verifier is flagging them because most checks fall back to a "may" verdict
when the proof does not close, and the report treats "I could not prove it" as
an error:

- 68 % of kernels are `Symbolic` — launch dims are runtime values
  (`launch_params`), so the launch-config tier degrades and every downstream
  bound becomes `MAY_*`.
- `SYMBOLIC_DIMS` (class 100) is registered as **error-class**, so a coverage
  gap is reported as a defect and suppresses approved IR.
- `mmq-few.cu`: 53 kernels, all `UpperBound`, 45 carrying OOB + smem + race +
  uninit errors. That is a well-tested production file.
- `mmq.cu` returns `SAFE` having analysed **zero** kernels — a vacuous pass
  that would inflate any headline "clean file" number.
- `lightning-indexer.cu` aborts inside
  `llvm::StructLayout::getElementOffset` (assertion, invalid element index).
  The nix LLVM has assertions on; a release LLVM would silently miscompute.

The 34/34 manifest result from step 0 is now explained: that corpus was
authored alongside the implementation. On code it did not author, the tool
reports errors almost everywhere. This is the exact self-referential validation
the project has to break, and it is better to have found it at kernel 1,703
than after publishing 200 kernels with a 93 % false-positive rate.

## Calibration gate (M1.5) — must pass before M2 mutations

1. Separate **tier/coverage** from **verdict**. `SYMBOLIC_DIMS` becomes a
   coverage statistic, never an error, never a reason to withhold IR.
2. **Evidence-gated diagnostics.** A check may only emit an error-class verdict
   when it can name a proven range that violates a known bound. "Unknown"
   produces no finding, and the kernel is counted as uncovered instead.
3. **No vacuous pass.** Zero kernels analysed is an ingestion failure, not
   `SAFE`.
4. Fix the `StructLayout` crash and the `mmvf.cu` timeout.
5. Exit criterion: **≥ 50 % of `llama.cpp` files with kernels come back clean**,
   and zero error-class verdicts on the twenty most-used kernels, with no
   hand-waving about "may" analysis.

Only after that does a mutation score mean anything: today it would report
~100 % detection because everything is flagged, against a 93 % false-positive
rate — two numbers that cancel into noise.

## Reproduce

```sh
./build.sh cmake -B build-v1 -G Ninja -DLLVM_DIR="$LLVM_DIR"
./build.sh cmake --build build-v1 -j16
./build.sh python3 corpus/tools/scan.py     # needs llama.cpp at /home/mei/Documents/llama.cpp
```
