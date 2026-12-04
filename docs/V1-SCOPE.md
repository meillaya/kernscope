# v1 scope: the verifier, shipped alone

Status: **draft, pending surgery.** The README still describes the six-tool
system. This page records what v1 keeps, what it drops, and how the result gets
proven. Nothing here is implemented yet.

## The problem this fixes

The six-tool loop is real code but it is not a closed loop: no stage consumes
the previous stage's output, the tuner verifies a rewritten proxy rather than
the code it compiles, and the only report committed to the tree is gone. A
stranger cannot build it (LLVM 21.1.8 + CUDA 12.6 + ROCm 7.2.3, nix only, and
`scripts/configure.sh` points at `/home/mei/projects/polykernel`).

v1 ships the one component that stands on its own and that nobody else has:
**static verification and cost analysis of a HIP or CUDA kernel, with no GPU
required.**

## Keep

| Path | Why |
|---|---|
| `tools/verify/` | clang CUDA/HIP ingestion, SCEV byte-range bounds checks, race, barrier and pointer checks. Genuinely gating: IR is written only when `error_class_count == 0`. |
| `libs/amdparse/` | LLVM MC AMDGPU parser giving typed operands and a real CFG. |
| `libs/ptxparse/` | Dependency-free PTX lexer and recursive-descent parser, 62 classified opcodes. |
| `libs/occupancy/`, `libs/arch/` | Occupancy math with a 342-case oracle grid. |
| `libs/report/`, `libs/db/` | JSON value model, JSONL record schema, text/JSON/HTML renderers. |
| `tests/verify/manifest.json` | 34 corpus entries, 16 expecting a non-SAFE verdict. This is the seed of the public corpus. |
| `THIRD-PARTY.md` | Accurate provenance. Keep it accurate. |

## Drop

`libs/capture-core`, `libs/capture-hip`, `libs/cupti-sub`, `libs/gpuruntime`,
`libs/bench`, `tools/profile`, `tools/capture`, `tools/tune`,
`tools/dashboard`, the `.omo/` planning tree, and every claim about a closed
loop, a rental-validated NVIDIA path, or committed demo reports.

## Fold in

- From `kernel.h`: `include/kernelh/compiler/device_limits.hpp` and
  `lib/compiler/occupancy.cpp` — one device table feeding verifier, launch and
  occupancy, instead of the two divergent tables we have now.
- From `kernel.h`: `test/unit/gpu_gate.hpp` — the degraded-mode GPU-gated test
  pattern.
- Later, from `polykernel`: `lib/Analysis/{PtxasParser,Occupancy,Roofline,AmdIsaAnalyzer}.cpp`
  and the bf16 golden harness. Not in v1.

## The three proofs v1 must produce

1. **It can fail.** Plant three defects in a real kernel — a one-past-end load,
   a missing barrier between smem write and read, an out-of-range pointer — and
   the verifier must reject each with the right class. The existing manifest
   already has 16 such cases; extend it.
2. **It is right about defects it finds.** Compile the same kernel source for
   `sm_89`, run `compute-sanitizer` on the Ada card, and require the static
   report to agree with the dynamic one. This is the falsification the project
   has never had: a second, independent oracle.
3. **A stranger can run it.** One command, no GPU, no nix, exact LLVM pin
   relaxed to 21.x. Ship a container if that is what it takes.

## Corpus

Target: the hot kernels of real projects, analyzed and published.

- `llama.cpp` `ggml-cuda/` (the HIP path compiles the same sources)
- PyTorch `aten/src/ATen/native/hip/`
- vLLM and SGLang attention/PagedAttention kernels

Per kernel: source hash, arch, launch config, static occupancy, roofline class,
bound-safety verdict, and any finding with the check that produced it. The
corpus is the artifact people can use without trusting our compiler, which is
why it ships with v1 rather than after it.

## Deliberately not in v1

Capture, replay, tuning, the LLVM pass plugin, the dashboard, any performance
claim. Those come back only after the verifier has found something real in
someone else's code.

## Definition of done

- `kverify verify <kernel> --arch gfx1101` produces a report on a machine with
  no AMD GPU.
- Precision on 50 hand-audited clean kernels: no false positives.
- One defect reported upstream and acknowledged, or the corpus published with
  every finding reproducible.
- `LICENSE` present, CI green on Linux x86_64 without a device.
