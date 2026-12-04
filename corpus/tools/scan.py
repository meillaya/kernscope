import glob, json, os, subprocess, sys, collections

LLAMA = "/home/mei/Documents/llama.cpp"
BIN = "/home/mei/Documents/kernscope/build-v1/bin/kernscope-verify"
CB = (glob.glob("/nix/store/*-libcublas-12.6.4.1-include") or [""])[0] + "/include"
CC = (glob.glob("/nix/store/*-cuda12.6-cuda_cccl-12.6.77") or [""])[0] + "/include"
SHIM = "/home/mei/Documents/kernscope/corpus/tools/cuda_compat.h"
OUT = "/home/mei/Documents/kernscope/corpus/baseline-2026-12-04.jsonl"

files = sorted(glob.glob(os.path.join(LLAMA, "ggml/src/ggml-cuda/*.cu")))
rows = []
for f in files:
    stem = os.path.basename(f)[:-3]
    args = [BIN, f, "-I", os.path.join(LLAMA, "ggml/include"),
            "-I", os.path.join(LLAMA, "ggml/src"),
            "-I", os.path.join(LLAMA, "src/ggml-cuda"),
            "-I", CB, "-I", CC,
            "--extra-arg", "-include", "--extra-arg", SHIM,
            "--arch", "sm_80", "--json", "--out", f"/tmp/kv/{stem}"]
    rec = {"file": os.path.basename(f)}
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=300)
        rec["rc"] = p.returncode
        try:
            d = json.loads(p.stdout)
            rec["ingested"] = True
            rec["exit_code"] = d.get("exit_code")
            rec["summary"] = d.get("summary")
            ks = d.get("kernels", [])
            rec["n_kernels"] = len(ks)
            rec["tiers"] = dict(collections.Counter(k.get("tier") for k in ks))
            bad = []
            for k in ks:
                for v in k.get("verdicts", []):
                    if v.get("error_class"):
                        bad.append(v.get("class"))
            rec["error_classes"] = dict(collections.Counter(bad))
        except json.JSONDecodeError:
            rec["ingested"] = False
            rec["stderr_tail"] = (p.stderr or "")[-400:]
    except subprocess.TimeoutExpired:
        rec["rc"] = "timeout"
        rec["ingested"] = False
    rows.append(rec)
    print(json.dumps(rec), flush=True)

with open(OUT, "w") as fh:
    for r in rows:
        fh.write(json.dumps(r) + "\n")
print("WROTE", OUT, len(rows), file=sys.stderr)
