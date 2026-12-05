# kin

**A GPU kernel verifier that runs without a GPU.**

Point `kin` at a CUDA or HIP source file. It tells you, per kernel, whether a
memory, pointer, or address-space defect is **proven** — or that it could not
decide, and why. It never fails a build on a guess.

```sh
docker run --rm ghcr.io/meillaya/kin selftest        # does this install work? (34/34)
docker run --rm -v "$PWD:/w" ghcr.io/meillaya/kin verify /w/kernel.cu
```

No GPU, no CUDA driver, no display. With nix: `nix run github:meillaya/kin -- selftest`.

## What it proves, and what it does not

This table is the product. Anything not in the "proven" column is reported as
`UNKNOWN` with a reason, never as a failure.

| Class | Verdict | Fails a build? |
|---|---|---|
| 1 global out-of-bounds | access span provably outside a statically sized allocation, under an exact launch config | **yes** |
| 2 shared-memory bounds | same, against a known (or launch-site) smem size | **yes** |
| 5 illegal pointer arithmetic | pointer provably escapes its allocation, or unrelated pointers are subtracted | **yes** |
| 8 invalid address-space cast | cast between address spaces with no hardware instruction | **yes** |
| 3 barrier correctness | heuristic | no — advisory |
| 6 divergent barriers | heuristic | no — advisory |
| 4 race-prone shared writes | heuristic | no — advisory |
| 7 uninitialized reads | may-analysis | no — advisory |
| 100–102 symbolic dims, SCEV failure, state budget | coverage gap | no — never a defect |

`kin checks` prints this table from the binary.

## Exit codes

| code | meaning |
|---|---|
| 0 | no proven defect (kernels may still be `UNKNOWN`) |
| 1 | a proven defect |
| 2 | ingestion or toolchain failure, or a file with no kernels |
| 3 | usage |
| 4 | `kin selftest` mismatch |

`--strict` promotes `UNKNOWN` to exit 1: "prove it or fail", for CI.
`--json` emits `kin/verify/v1` (schema in `docs/schema/verify.v1.json`).

## Commands

```
kin verify <file> [--arch sm_80|gfx1101] [--json] [--out BASE] [--strict]
                  [--opt O1|O2] [--time-budget MS] [--device-only]
                  [-I DIR]... [-D DEF]...
kin selftest [--json]
kin checks
kin version
```

`--out` writes approved IR **only when every kernel passes**. "Approved" means
proven; an `UNKNOWN` kernel is not approved.

## Why you can trust the verdicts

The first version of this tool treated *could not prove it* as *broken*. On
`llama.cpp`'s 77 CUDA files it flagged 67 of 72 as failing — a 93 %
false-positive rate on code that runs on millions of machines. The corpus in
`corpus/` is the record of that, and the verdict model was rebuilt around one
rule: **only a proof may fail a build.**

Evidence is reproducible: `kin selftest` runs the 19-file / 34-entry regression
corpus compiled into the binary, through the real CLI path.

## Build

```sh
nix build .#kin          # package (wraps clang + CUDA headers + ROCm)
nix build .#container    # OCI image
nix develop              # dev shell: cmake, ninja, LLVM 21.1, clang 21
```

Inside the dev shell:

```sh
cmake -B build -G Ninja -DLLVM_DIR="$LLVM_DIR"
cmake --build build -j
ctest --test-dir build --output-on-failure
lit build/tests/verify
```

Requires LLVM 21.1 (pinned). `tools/verify` links LLVM only; it shells out to
clang, so no CUDA/ROCm devshell is needed to build or test.

## Limits

- The packaged image is large (~6.7 GB) because it bundles clang, CUDA headers
  and ROCm so that "docker run" works on a machine with nothing installed. A
  slim image (IR-only ingestion, user-supplied compiler) is the 1.1 target.
- Proof requires an **exact** launch configuration. Kernels launched with
  runtime dims report `UNKNOWN`/`symbolic_dims`; supplying dims is 1.1 work.
- Race, barrier and uninitialized-read analysis is advisory in 1.0. It is
  promoted to FAIL-capable only after it catches its mutant and produces zero
  false failures on the anchor corpus.

Apache-2.0.
