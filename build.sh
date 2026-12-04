#!/usr/bin/env bash
# Minimal verifier-only dev shell.
#
# The full devenv (CUDA 12.6 + ROCm 7.2.3 + MLIR) is not needed to build or test
# tools/verify: it links LLVM only and shells out to clang. This shell carries
# LLVM 21.1.8 + clang + lit + gtest + the cuda_cudart headers + ROCm clr, which
# keeps the closure at a few GB instead of >192 GB.
#
# Usage: ./build.sh cmake -B build-v1 -G Ninja
#        ./build.sh cmake --build build-v1 -j16
#        ./build.sh ctest --test-dir build-v1
set -euo pipefail
cd "$(dirname -- "$0")"
exec nix --extra-experimental-features 'nix-command flakes' shell --impure --expr '
let f = builtins.getFlake "github:NixOS/nixpkgs/nixpkgs-unstable";
    p = import f.outPath { config.allowUnfree = true; system = "x86_64-linux"; };
in [ p.llvmPackages_21.llvm.dev p.llvmPackages_21.clang p.cmake p.ninja
     p.gtest p.python3 p.python3Packages.lit p.cudaPackages_12_6.cuda_cudart
     p.cudaPackages_12_6.cuda_nvcc p.cudaPackages_12_6.libcublas p.cudaPackages_12_6.cuda_cccl p.rocmPackages.clr ]
' --command bash -c '
  export CUDA_HOME="$(ls -d /nix/store/*-cuda_cudart-12.6.77 2>/dev/null | head -1)"
  export CUDA_PATH="$CUDA_HOME"
  export LLVM_DIR="$(llvm-config --cmakedir)"
  export LLVM_EXTERNAL_LIT="$(command -v lit)"
  export ROCM_DEVICE_LIB_PATH="$(ls -d /nix/store/*-rocm-device-libs-*/amdgcn/bitcode 2>/dev/null | head -1)"
  exec "$@"
' _ "$@"
