#!/usr/bin/env python3
"""Small pipe-protocol bench/parity driver for the slotmix LFM3 runner.

Spawns the runner (LDSERVE=1 LDSLOTS=N ...), waits for READY, submits C requests
(staggered concurrently; all A lines written at once like the bridge), collects
F/T/E lines, and reports token streams + aggregate throughput + TTFT/decode stats.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time

CKPT = "/mnt/nvme/lfm3-lab/lfm3-1.7b-sub-m14"
LIB = "/home/neil/qengine-src/libqengine.so"
LDDIR = "/mnt/nvme/lfm3-lab/lottolabs-dflash"
BOS = 124894
EOS = 124900


def load_req_ids(path, plen):
    toks = open(path).read().split()
    ids = [int(x) for x in toks[4:]]
    if plen and plen < len(ids):
        ids = ids[:plen]
    return ids


def make_prompt_sets(base, count, plen, stride=101):
    out = []
    room = max(1, len(base) - plen + 1)
    for i in range(count):
        off = (i * stride) % room if room > 1 else 0
        ids = base[off:off + plen]
        if len(ids) < plen:
            ids = (ids + base)[:plen]
        out.append(ids)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runner", required=True)
    ap.add_argument("--req-file", required=True)
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--count", type=int, default=2)
    ap.add_argument("--prompt-len", type=int, default=32)
    ap.add_argument("--maxgen", type=int, default=4)
    ap.add_argument("--long-count", type=int, default=0)
    ap.add_argument("--long-prompt-len", type=int, default=0)
    ap.add_argument("--long-maxgen", type=int, default=0)
    ap.add_argument("--last-maxgen", type=int, default=0)
    ap.add_argument("--stride", type=int, default=101)
    ap.add_argument("--slot-ctx", type=int, default=2048)
    ap.add_argument("--tiers", default="")
    ap.add_argument("--no-direct", action="store_true")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--extra-env", action="append", default=[])
    args = ap.parse_args()

    base = load_req_ids(args.req_file, 100000)
    if args.long_count > 0 and args.long_prompt_len > 0:
        lint = make_prompt_sets(base, args.long_count, args.long_prompt_len, 17)
        sint = make_prompt_sets(base, max(0, args.count - args.long_count), args.prompt_len, args.stride)
        prompts = lint + sint
        maxgens = [args.long_maxgen or args.maxgen] * args.long_count + [args.maxgen] * len(sint)
    else:
        prompts = make_prompt_sets(base, args.count, args.prompt_len, args.stride)
        maxgens = [args.maxgen] * args.count
    if args.last_maxgen and maxgens:
        maxgens[-1] = args.last_maxgen

    env = dict(os.environ)
    env.update(
        KVQ4="1", KVQ4_DIRECT="0" if args.no_direct else "1", LD_GEMV16="1", LD_INT4="1",
        QE_GEMM_H16="0", QE_PREFILL_INT8="0", QE_GEMM_TUNE="0",
        LDSERVE="1", LDSLOTS=str(args.slots), LDSLOTCTX=str(args.slot_ctx),
        LDDIR=LDDIR, CUDA_VISIBLE_DEVICES="1",
    )
    if args.tiers:
        env["LDSLOTTIERS"] = args.tiers
    else:
        env.pop("LDSLOTTIERS", None)
    for e in args.extra_env:
        if "=" in e:
            k, v = e.split("=", 1)
            env[k] = v

    t_start = time.perf_counter()
    proc = subprocess.Popen(
        [args.runner, CKPT, LIB, "1", str(BOS)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1, env=env,
    )
    events = {i + 1: {"tokens": [], "f_ms": None, "e_ms": None, "reason": None, "ntok": 0}
              for i in range(args.count)}
    ready = None
    lock = threading.Lock()
    stdout_lines = []
    stderr_lines = []

    def reader_out():
        nonlocal ready
        for line in proc.stdout:
            line = line.rstrip("\n")
            stdout_lines.append(line)
            p = line.split()
            if not p:
                continue
            if p[0] == "READY":
                ready = line
            elif p[0] == "F" and len(p) >= 4:
                rid = int(p[1])
                with lock:
                    if rid in events:
                        events[rid]["f_ms"] = float(p[3])
                        events[rid]["tokens"].append(int(p[2]))
            elif p[0] == "T" and len(p) >= 4:
                rid = int(p[1])
                with lock:
                    if rid in events:
                        events[rid]["tokens"].append(int(p[2]))
            elif p[0] == "E" and len(p) >= 4:
                rid = int(p[1])
                with lock:
                    if rid in events:
                        events[rid]["e_ms"] = float(p[4]) if len(p) >= 5 else float(p[3])
                        events[rid]["reason"] = p[2]
                        events[rid]["ntok"] = int(p[3])

    def reader_err():
        for line in proc.stderr:
            stderr_lines.append(line.rstrip("\n"))

    t_out = threading.Thread(target=reader_out, daemon=True)
    t_err = threading.Thread(target=reader_err, daemon=True)
    t_out.start(); t_err.start()

    t0 = time.perf_counter()
    while ready is None:
        if proc.poll() is not None:
            break
        if time.perf_counter() - t0 > 30:
            print("TIMEOUT waiting READY", file=sys.stderr)
            proc.kill()
            return 1
        time.sleep(0.001)
    ready_ms = (time.perf_counter() - t_start) * 1000.0
    t_submit = time.perf_counter()
    for i, ids in enumerate(prompts):
        rid = i + 1
        proc.stdin.write("A %d %d %d %s\n" % (rid, maxgens[i], len(ids), " ".join(map(str, ids))))
    proc.stdin.flush()
    proc.stdin.close()

    deadline = time.perf_counter() + args.timeout
    while time.perf_counter() < deadline:
        with lock:
            done = all(events[r]["reason"] is not None for r in events)
        if done:
            break
        if proc.poll() is not None:
            break
        time.sleep(0.002)
    wall = time.perf_counter() - t_submit
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
    t_out.join(timeout=1); t_err.join(timeout=1)

    with lock:
        # token counts: ntok from E is slot_ntok incl first token; tokens list includes F+T
        total_gen = sum(len(events[r]["tokens"]) for r in events)
        ok = sum(1 for r in events if events[r]["reason"] == "length")
        ttfts = [events[r]["f_ms"] for r in events if events[r]["f_ms"] is not None]
        decode_tps = []
        for r in events:
            ev = events[r]
            if ev["f_ms"] is not None and ev["e_ms"] is not None and len(ev["tokens"]) > 1:
                dms = ev["e_ms"] - ev["f_ms"]
                if dms > 0:
                    decode_tps.append((len(ev["tokens"]) - 1) / (dms / 1000.0))
    res = {
        "runner": args.runner, "slots": args.slots, "tiers": args.tiers,
        "slot_ctx": args.slot_ctx, "count": args.count, "prompt_len": args.prompt_len,
        "maxgen": args.maxgen, "ready": ready, "ready_ms": round(ready_ms, 1),
        "wall_s": round(wall, 4),
        "total_gen_tokens": total_gen,
        "aggregate_tok_s": round(total_gen / wall, 2) if wall > 0 else None,
        "ok": ok,
        "ttft_p50_ms": round(statistics.median(ttfts), 2) if ttfts else None,
        "ttft_max_ms": round(max(ttfts), 2) if ttfts else None,
        "decode_med_tok_s": round(statistics.median(decode_tps), 2) if decode_tps else None,
        "events": events,
        "stderr": stderr_lines,
        "stdout_prof": [l for l in stdout_lines if l.startswith("LDSNTIME") or l.startswith("BS_EXIT")],
    }
    print(json.dumps({k: v for k, v in res.items() if k not in ("events", "stderr")}, indent=2))
    print("STDERR:")
    for l in stderr_lines:
        print("  " + l)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
    return 0 if ok == args.count else 2


if __name__ == "__main__":
    sys.exit(main())
