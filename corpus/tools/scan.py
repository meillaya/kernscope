#!/usr/bin/env python3
"""kin corpus scan: run `kin --json` over a project tree and summarise.

Usage:
  scan.py --git-root <llama.cpp> --out <results.jsonl> [--gate]

The gate (used by CI) asserts, over files that contain at least one kernel:
  * >= --min-pass-pct of files have verdict PASS (no proven defect, nothing
    undecided), and
  * zero of the files containing an anchor kernel have a FAIL.
"""

import argparse
import glob
import json
import os
import subprocess
import sys

BIN = os.environ.get(
    "KIN_BIN",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                 "build-v1", "bin", "kin"),
)
SHIM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cuda_compat.h")


def toolchain_includes():
    """cuBLAS + CCCL headers from the nix store (split CUDA outputs)."""
    out = []
    for pat, sub in (("*-libcublas-12.6.4.1-include", "include"),
                     ("*-cuda12.6-cuda_cccl-12.6.77", "include")):
        hits = glob.glob(os.path.join("/nix/store", pat))
        if hits:
            out += ["-I", os.path.join(hits[0], sub)]
    return out


def run_one(src, root, arch, extra):
    args = [BIN, src, "-I", os.path.join(root, "ggml/include"),
            "-I", os.path.join(root, "ggml/src"),
            "-I", os.path.join(root, "ggml/src/ggml-cuda"),
            *toolchain_includes(),
            "--extra-arg", "-include", "--extra-arg", SHIM,
            "--arch", arch, "--json", *extra]
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return {"rc": "timeout", "ingested": False}
    rec = {"rc": p.returncode}
    try:
        doc = json.loads(p.stdout)
    except json.JSONDecodeError:
        rec["ingested"] = False
        rec["stderr_tail"] = (p.stderr or "")[-400:]
        return rec
    s = doc.get("summary", {})
    rec.update(
        ingested=True,
        verdict=s.get("verdict"),
        kernels=s.get("kernels", 0),
        pass_=s.get("pass", 0),
        fail=s.get("fail", 0),
        unknown=s.get("unknown", 0),
        checks=s.get("checks", {}),
        tiers={},
        failing=[k["kernel"] for k in doc.get("kernels", [])
                 if k.get("status") == "FAIL"],
    )
    for k in doc.get("kernels", []):
        rec["tiers"][k.get("tier")] = rec["tiers"].get(k.get("tier"), 0) + 1
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--git-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="sm_80")
    ap.add_argument("--glob", default="ggml/src/ggml-cuda/*.cu")
    ap.add_argument("--extra", default="", help="extra kin flags, space separated")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--min-pass-pct", type=float, default=50.0)
    ap.add_argument("--anchors", default="")
    args = ap.parse_args()

    extra = args.extra.split()
    files = sorted(glob.glob(os.path.join(args.git_root, args.glob)))
    rows = []
    for f in files:
        rec = {"file": os.path.basename(f)}
        rec.update(run_one(f, args.git_root, args.arch, extra))
        rows.append(rec)
        print(json.dumps(rec), flush=True)

    with open(args.out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    live = [r for r in rows if r.get("ingested") and r.get("kernels", 0) > 0]
    npass = sum(1 for r in live if r.get("verdict") == "PASS")
    nfail = sum(1 for r in live if r.get("verdict") == "FAIL")
    nunk = sum(1 for r in live if r.get("verdict") == "UNKNOWN")
    kern = sum(r.get("kernels", 0) for r in live)
    print(f"\nfiles {len(rows)}  ingested {sum(1 for r in rows if r.get('ingested'))}"
          f"  with-kernels {len(live)}", file=sys.stderr)
    print(f"kernels {kern}", file=sys.stderr)
    if live:
        print(f"FILE verdicts: PASS {npass} ({100*npass/len(live):.0f}%)  "
              f"FAIL {nfail} ({100*nfail/len(live):.0f}%)  UNKNOWN {nunk}",
              file=sys.stderr)
        print(f"KERNEL verdicts: PASS {sum(r.get('pass_',0) for r in live)}  "
              f"FAIL {sum(r.get('fail',0) for r in live)}  "
              f"UNKNOWN {sum(r.get('unknown',0) for r in live)}", file=sys.stderr)
        fails = [(r["file"], r["failing"]) for r in live if r.get("fail")]
        for f, ks in fails[:12]:
            print(f"  FAIL {f}: {ks[:3]}", file=sys.stderr)

    if args.gate:
        ok = True
        pct = 100.0 * npass / len(live) if live else 0.0
        if pct < args.min_pass_pct:
            print(f"GATE FAIL: pass {pct:.0f}% < {args.min_pass_pct:.0f}%",
                  file=sys.stderr)
            ok = False
        if args.anchors and os.path.exists(args.anchors):
            anchors = {l.strip() for l in open(args.anchors) if l.strip()}
            hits = [(r["file"], k) for r in live for k in r.get("failing", [])
                    if k in anchors]
            if hits:
                print(f"GATE FAIL: anchor kernels failing: {hits[:5]}",
                      file=sys.stderr)
                ok = False
        print("GATE PASS" if ok else "GATE FAIL", file=sys.stderr)
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
