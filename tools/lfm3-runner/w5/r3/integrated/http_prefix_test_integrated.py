#!/usr/bin/env python3
"""Small HTTP LDPFX smoke test for the integrated bridge/runner.
Starts the bridge on 127.0.0.1:8131, sends the same long prompt twice (plus a keyed variant),
checks content is exact and that the runner log records a prefix hit, then cleans up.
Run on VIII under: CUDA_VISIBLE_DEVICES=1 flock /tmp/lfm3-gpu1.lock /home/neil/lfm3-serve-venv/bin/python ...
"""
import http.client, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = 8131
CKPT = "/mnt/nvme/lfm3-lab/lfm3-1.7b-sub-m14"
RUNNER = os.path.join(HERE, "lfm3-mix-kv4-integrated")
ART = os.path.join(HERE, "artifacts")
os.makedirs(ART, exist_ok=True)
RUNLOG = os.path.join(ART, "prefix_runner.log")
REQLOG = os.path.join(ART, "prefix_reqs.jsonl")

def post(obj, headers=None, timeout=240):
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    data = json.dumps(obj).encode()
    h = {"Content-Type": "application/json"}
    if headers:
        h.update(headers)
    conn.request("POST", "/v1/chat/completions", data, h)
    r = conn.getresponse()
    raw = r.read().decode()
    conn.close()
    return r.status, raw

def get(path, timeout=10):
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    conn.request("GET", path)
    r = conn.getresponse(); raw = r.read().decode(); conn.close()
    return r.status, raw

def main():
    env = os.environ.copy()
    env.update(CKPT=CKPT, RUNNER=RUNNER, LIB="/home/neil/qengine-src/libqengine.so",
               LDDIR="/mnt/nvme/lfm3-lab/lottolabs-dflash", HOST="127.0.0.1", PORT=str(PORT),
               SLOTS="2", MAX_CTX="8192", KVQ4="1", KVQ4_DIRECT="1",
               LDPFX="1", LDPFX_ENTRIES="8", LDPFX_FAM_ENTRIES="4", LDPFX_CUTS="256,512,1024",
               REQLOG=REQLOG, RUNNER_LOG=RUNLOG, CUDA_VISIBLE_DEVICES="1")
    for p in (RUNLOG, REQLOG):
        try: os.remove(p)
        except FileNotFoundError: pass
    blog = open(os.path.join(ART, "prefix_bridge.log"), "wb")
    proc = subprocess.Popen([sys.executable, os.path.join(HERE, "batch_serve_lfm3.py")],
                            cwd=HERE, env=env, stdin=subprocess.DEVNULL,
                            stdout=blog, stderr=subprocess.STDOUT)
    try:
        deadline = time.time() + 180
        ready = None
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError("bridge exited early rc=%s" % proc.poll())
            try:
                st, raw = get("/stats", timeout=2)
                if st == 200 and json.loads(raw).get("ready", "").startswith("READY"):
                    ready = json.loads(raw); break
            except Exception:
                pass
            time.sleep(0.5)
        if not ready:
            raise RuntimeError("timeout waiting READY")
        # ~700-token system prefix (repeated filler words) shared by all requests
        filler = "The quick brown fox jumps over the lazy dog while the curious engineer studies cache behavior and latency trends in serving systems. " * 22
        sys_msg = {"role": "system", "content": filler}
        q = {"role": "user", "content": "Reply with exactly one word: ok"}
        req = {"messages": [sys_msg, q], "max_tokens": 8, "temperature": 0}
        st1, r1 = post(req)
        st2, r2 = post(req, headers={"X-Session-ID": "sess-A"})
        st3, r3 = post(req, headers={"X-Session-ID": "sess-A"})
        ok = (st1 == 200 and st2 == 200 and st3 == 200)
        c1 = json.loads(r1)["choices"][0]["message"]["content"]
        c2 = json.loads(r2)["choices"][0]["message"]["content"]
        c3 = json.loads(r3)["choices"][0]["message"]["content"]
        log = open(RUNLOG, errors="replace").read() if os.path.exists(RUNLOG) else ""
        hits = [l for l in log.splitlines() if l.startswith("[pfx] hit")]
        caps = [l for l in log.splitlines() if l.startswith("[pfx] capture")]
        summ = [l for l in log.splitlines() if l.startswith("[pfx] summary")]
        out = {"ready": ready.get("ready"), "statuses": [st1, st2, st3],
               "contents": [c1, c2, c3], "content_exact": (c1 == c2 == c3),
               "captures": caps[-3:], "hits": hits[-5:], "summary": summ[-1:]}
        print(json.dumps(out, indent=2))
        open(os.path.join(ART, "prefix_test_result.json"), "w").write(json.dumps(out, indent=2))
        if not (ok and c1 == c2 == c3 and len(hits) >= 1 and len(caps) >= 1):
            return 1
        return 0
    finally:
        try: proc.terminate(); proc.wait(timeout=10)
        except Exception:
            try: proc.kill()
            except Exception: pass
        # kill only our runner child if still alive (cmdline contains integrated binary)
        try:
            out = subprocess.check_output(["pgrep", "-f", RUNNER]).decode().split()
            for pid in out:
                int(pid)
                try: os.kill(int(pid), 9)
                except Exception: pass
        except Exception: pass
        blog.close()

if __name__ == "__main__":
    sys.exit(main())
