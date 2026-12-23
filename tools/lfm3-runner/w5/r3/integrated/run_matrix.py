#!/usr/bin/env python3
"""Concurrency level matrix for slotmix pool shapes using slotmix_bench.py."""
import json
import subprocess
import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REQ = os.path.join(HERE, "req_long.txt")
LEVELS = [1, 2, 4, 8, 16, 24, 32]
SHAPES = [
    ("base16x64k", "./lfm3-mix-kv4-attn4-base", 16, 65552, ""),
    ("new16x64k", "./lfm3-mix-kv4-slotmix", 16, 65552, ""),
    ("new16x16k", "./lfm3-mix-kv4-slotmix", 16, 16400, ""),
    ("new24x16k", "./lfm3-mix-kv4-slotmix", 24, 16400, ""),
    ("new32x16k", "./lfm3-mix-kv4-slotmix", 32, 16400, ""),
    ("mix2d30s", "./lfm3-mix-kv4-slotmix", 32, 16400, "2:65552,30:16400"),
]

def main():
    os.chdir(HERE)
    out = {}
    for tag, runner, slots, ctx, tiers in SHAPES:
        out[tag] = {}
        for C in LEVELS:
            jf = os.path.join(HERE, "logs", "mat_%s_C%d.json" % (tag, C))
            cmd = ["python3", "slotmix_bench.py", "--runner", runner, "--req-file", REQ,
                   "--slots", str(slots), "--count", str(C), "--prompt-len", "128",
                   "--maxgen", "128", "--slot-ctx", str(ctx), "--out", jf]
            if tiers:
                cmd += ["--tiers", tiers]
            r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"},
                               timeout=300)
            try:
                d = json.load(open(jf))
                out[tag][C] = {k: d[k] for k in ("aggregate_tok_s", "wall_s", "ok", "ttft_p50_ms", "decode_med_tok_s")}
            except Exception as e:
                out[tag][C] = {"error": str(e), "rc": r.returncode, "stdout": r.stdout[-500:], "stderr": r.stderr[-500:]}
            print(tag, C, out[tag][C], flush=True)
            with open(os.path.join(HERE, "logs", "matrix_results.json"), "w") as f:
                json.dump(out, f, indent=2)
    # weighted score: use equal weights over measured levels, plus a capacity-weighted
    # sum of per-level aggregate tok/s (L1..L32 weights 1/32 each, i.e. mean).
    print("\nSUMMARY aggregate tok/s by level")
    print("shape       " + " ".join("L%-7d" % c for c in LEVELS))
    for tag, _, _, _, _ in SHAPES:
        row = []
        for C in LEVELS:
            v = out[tag][C].get("aggregate_tok_s")
            row.append("%-8s" % (("%.1f" % v) if v else "-"))
        print("%-12s%s" % (tag, " ".join(row)))
    print("\nMEAN over L1..L32 (all) / over L1..L16:")
    for tag, _, _, _, _ in SHAPES:
        vals = [out[tag][C].get("aggregate_tok_s") or 0 for C in LEVELS]
        print("%-12s %.1f  %.1f" % (tag, sum(vals)/len(vals), sum(vals[:5])/5))

if __name__ == "__main__":
    main()
