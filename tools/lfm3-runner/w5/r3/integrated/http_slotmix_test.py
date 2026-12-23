#!/usr/bin/env python3
"""HTTP bridge smoke/throughput test for slotmix (starts bridge on a unique port)."""
import argparse, json, os, signal, statistics, subprocess, sys, threading, time, urllib.request, http.client

HERE = os.path.dirname(os.path.abspath(__file__))
PY = "/home/neil/lfm3-serve-venv/bin/python"


def chat(HOST, PORT, messages, max_tokens, timeout=300):
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    body = json.dumps({"model": "lfm3-1.7b-sub-m14", "messages": messages,
                       "max_tokens": max_tokens, "stream": False})
    conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    try:
        o = json.loads(raw)
    except Exception:
        o = {"raw": raw[:200].decode("utf-8", "replace")}
    o["_status"] = resp.status
    o["_total_ms"] = (time.perf_counter() - t0) * 1000.0
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8113)
    ap.add_argument("--slots", type=int, default=32)
    ap.add_argument("--max-ctx", type=int, default=16384)
    ap.add_argument("--tiers", default="")
    ap.add_argument("--runner", default=os.path.join(HERE, "lfm3-mix-kv4-slotmix"))
    ap.add_argument("--count", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--out", default=os.path.join(HERE, "logs", "http_slotmix.json"))
    args = ap.parse_args()
    HOST = "127.0.0.1"
    env = dict(os.environ)
    env.setdefault("KVQ4", "1")
    env.setdefault("KVQ4_DIRECT", "1")
    env.update(PORT=str(args.port), HOST=HOST, SLOTS=str(args.slots), MAX_CTX=str(args.max_ctx),
               RUNNER=args.runner, REQLOG=os.path.join(HERE, "logs", "http_reqs.jsonl"),
               RUNNER_LOG=os.path.join(HERE, "logs", "http_runner.log"))
    if args.tiers:
        env["SLOT_TIERS"] = args.tiers
    else:
        env.pop("SLOT_TIERS", None)
    env.pop("LDSLOTTIERS", None)
    for p in (env["REQLOG"],):
        try: os.remove(p)
        except FileNotFoundError: pass
    blog = open(os.path.join(HERE, "logs", "http_bridge.log"), "wb")
    br = subprocess.Popen([PY, os.path.join(HERE, "batch_serve_lfm3.py")], env=env,
                          stdout=blog, stderr=subprocess.STDOUT)
    res = {"bridge_pid": br.pid}
    try:
        base = "http://%s:%d" % (HOST, args.port)
        for _ in range(150):
            try:
                urllib.request.urlopen(base + "/health", timeout=2).read()
                break
            except Exception:
                time.sleep(0.2)
        # warmup (also waits for runner model load if not already ready)
        w = chat(HOST, args.port, [{"role": "user", "content": "List the numbers one through ten."}], 8)
        res["warmup_status"] = w.get("_status")
        stats = json.loads(urllib.request.urlopen(base + "/stats").read())
        res["stats_initial"] = stats
        time.sleep(0.3)
        prompts = [
            "Explain in one short paragraph why the sky is blue.",
            "Write a Python function that reverses a string.",
            "Compute 17 * 23 and show the arithmetic.",
            "Name five planets and one fact about each.",
        ]
        out = [None] * args.count
        bar = threading.Barrier(args.count + 1)
        def worker(i):
            bar.wait()
            try:
                out[i] = chat(HOST, args.port, [{"role": "user", "content": prompts[i % len(prompts)]}], args.max_tokens)
            except Exception as e:
                out[i] = {"error": str(e)}
        ths = [threading.Thread(target=worker, args=(i,)) for i in range(args.count)]
        t0 = time.perf_counter()
        for t in ths: t.start()
        bar.wait()
        for t in ths: t.join()
        wall = time.perf_counter() - t0
        toks = 0; oks = 0
        for o in out:
            if o and o.get("_status") == 200 and o.get("usage"):
                oks += 1; toks += o["usage"]["completion_tokens"]
        res["burst"] = {"count": args.count, "ok": oks, "tokens": toks, "wall_s": round(wall, 3),
                        "aggregate_tok_s": round(toks / wall, 1) if wall > 0 else None,
                        "statuses": sorted(set(o.get("_status") if o else None for o in out)),
                        "sample": (out[0].get("choices", [{}])[0].get("message", {}).get("content", "")[:80] if out and out[0] else "")}
        # long request > shallow cap if mixed tiers (approx 18000 tokens)
        long_msg = " ".join(["word"] * 18000)
        lresp = chat(HOST, args.port, [{"role": "user", "content": long_msg}], 8, timeout=300)
        res["long_request"] = {"status": lresp.get("_status"),
                               "usage": lresp.get("usage"),
                               "total_ms": round(lresp.get("_total_ms", 0), 1),
                               "error": lresp.get("error")}
        stats2 = json.loads(urllib.request.urlopen(base + "/stats").read())
        res["stats_final"] = stats2
    finally:
        try:
            br.send_signal(signal.SIGTERM)
            br.wait(timeout=5)
        except Exception:
            try: br.kill()
            except Exception: pass
        time.sleep(0.5)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k not in ("stats_initial", "stats_final")}, indent=2))
    print("stats_initial:", json.dumps(res.get("stats_initial"))[:600])
    print("stats_final:", json.dumps(res.get("stats_final"))[:600])


if __name__ == "__main__":
    main()
