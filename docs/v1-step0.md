# Step 0 result: the verifier works

Run 2026-12-04 on Linux x86_64, **no GPU**, no CUDA/ROCm *build* dependency.
Toolchain: LLVM 21.1.8, clang 21.1.8, cmake 4.5.0, Ninja, lit 18.1.8.
Built with a verifier-only CMake root (`tools/verify` only) — the full tree
needs the CUDA/ROCm devshell, whose closure exceeded 192 GB of store before
building `libcublas` from source. The verifier needs none of it.

## Evidence

| Check | Result |
|---|---|
| `ctest` (verifier targets) | **15/15 passed**, 68 s, all labelled `no-gpu` |
| `lit` corpus suite | **2/2 passed** |
| `verify_manifest.test` | all **34** corpus kernels match their expected verdict, including the 16 expecting a non-SAFE class |
| `e2e_approved_ir.test` | approved IR compiles for `nvptx64` (llc) and `amdgcn` (HIP ingestion) |
| Planted OOB, exit code | **1**, `approved_ir: null`, **no output file written** |
| Clean control, exit code | **0**, `.verified.ll` written (6,600 bytes) |

The planted bug (`g_small[1024]`, index range `[0, 8224)`) was caught twice,
independently:

- class 1: `MAY_OOB`, allocation 4096 bytes, range `[0,8192)`, span `[0,32765)`
- class 5: `PTR_OOB`, max offset 32768 > size 4096

The control is the same kernel with a 16384-element buffer. Only the allocation
size changed, and the verdict flipped `MAY_OOB` → `SAFE`. That is the property
the project never had: a decision that can be wrong in a way you would notice.

## Defects found on the way (all fixed on this branch)

1. **HIP ingestion could not work on any split-output ROCm install.** The
   ingester passes `--hip-path` but never `--rocm-device-lib-path`, so clang
   fails with "cannot find ROCm device library" wherever `amdgcn/bitcode` is a
   separate package (nixpkgs, several distros). Fixed: honour
   `ROCM_DEVICE_LIB_PATH` when set.
2. **`lit.cfg.py` dropped that variable** through its environment whitelist, so
   the suite could not see the fix. Added.
3. **`toolchain_ok_` requires a HIP root even for CUDA input.** The verifier
   refuses to run at all on a CUDA-only machine. **Not fixed** — see below.
4. **A stale test asserted an unshipped research filename**
   (`gpu-memory-pass-research.md`), contradicting its own comment, which names
   the shipped `kernscope-technical-report.pdf`. The behaviour was correct; the
   assertion was wrong. Fixed.
5. `scripts/configure.sh:49` still hardcodes `/home/mei/projects/polykernel`.
   Not fixed on this branch (the minimal build bypasses it).

None of the four were caught upstream because the repository has no CI.

## What this does and does not prove

It proves the verdict engine runs, gates, and discriminates. It does **not**
prove the verdicts are correct — the 34-entry manifest was authored alongside
the implementation, so it is a regression suite, not an independent oracle.
That gap is what the corpus plan has to close, with `compute-sanitizer` on the
NVIDIA card as the second oracle.

Remaining work before the verifier can ship alone is unchanged: drop
capture/tune/profile/dashboard, make `toolchain_ok_` language-aware, relax the
exact LLVM pin, and add CI.
