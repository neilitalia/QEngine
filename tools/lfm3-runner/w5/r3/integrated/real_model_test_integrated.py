#!/usr/bin/env python3
"""Real-model validation for tool calling, run on VIII GPU1 under flock.

Starts the isolated bridge copy on 127.0.0.1:8111 (2 slots, MAX_CTX=8192),
runs plain + tool-call + streaming + multi-turn HTTP requests, saves raw
responses, and always terminates its own bridge/runner before exiting.
"""
import http.client
import json
import os
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
PORT = 8131
CKPT = "/mnt/nvme/lfm3-lab/lfm3-1.7b-sub-m14"
RUNNER = os.path.join(ROOT, "lfm3-mix-kv4-integrated")
LIB = "/home/neil/qengine-src/libqengine.so"
LDDIR = "/mnt/nvme/lfm3-lab/lottolabs-dflash"
ART = os.path.join(ROOT, "artifacts")
os.makedirs(ART, exist_ok=True)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather forecast for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "days": {"type": "integer", "description": "Number of days"},
                    "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look up a stored value by key",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "count": {"type": "integer"},
                },
                "required": ["key"],
            },
        },
    },
]


def post(obj, timeout=300):
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    data = json.dumps(obj).encode()
    conn.request("POST", "/v1/chat/completions", data, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    raw = resp.read().decode()
    status = resp.status
    conn.close()
    return status, raw


def get(path, timeout=10):
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    conn.request("GET", path)
    resp = conn.getresponse()
    raw = resp.read().decode()
    status = resp.status
    conn.close()
    return status, raw


def sse_summary(raw):
    chunks = []
    done = False
    for line in raw.splitlines():
        if line.startswith("data: "):
            payload = line[6:].strip()
            if payload == "[DONE]":
                done = True
                continue
            chunks.append(json.loads(payload))
    content = ""
    tool_parts = {}
    finish = None
    usage = None
    for c in chunks:
        if "choices" not in c:
            continue
        ch = c["choices"][0]
        d = ch.get("delta") or {}
        if d.get("content"):
            content += d["content"]
        for tc in d.get("tool_calls") or []:
            idx = tc.get("index", 0)
            slot = tool_parts.setdefault(idx, {"id": "", "type": "", "name": "", "arguments": ""})
            if tc.get("id"):
                slot["id"] = tc["id"]
            if tc.get("type"):
                slot["type"] = tc["type"]
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["name"] = fn["name"]
            if fn.get("arguments"):
                slot["arguments"] += fn["arguments"]
        if ch.get("finish_reason"):
            finish = ch["finish_reason"]
        if "usage" in c:
            usage = c["usage"]
    return {
        "n_chunks": len(chunks),
        "done": done,
        "content": content,
        "tool_calls": [tool_parts[k] for k in sorted(tool_parts)],
        "finish_reason": finish,
        "usage": usage,
    }


def main():
    env = os.environ.copy()
    env.update(
        CKPT=CKPT,
        RUNNER=RUNNER,
        LIB=LIB,
        LDDIR=LDDIR,
        HOST="127.0.0.1",
        PORT=str(PORT),
        MODEL_NAME="lfm3-1.7b-sub-m14",
        SLOTS="2",
        MAX_CTX="8192",
        REQLOG=os.path.join(ART, "real_reqs.jsonl"),
        RUNNER_LOG=os.path.join(ART, "runner.log"),
        KVQ4="1", KVQ4_DIRECT="1",
        LDPFX="1", LDPFX_ENTRIES="8", LDPFX_FAM_ENTRIES="4", LDPFX_CUTS="256,512,1024",
        SLOT_TIERS="",
    )
    env["CUDA_VISIBLE_DEVICES"] = "1"
    for p in (env["REQLOG"], env["RUNNER_LOG"]):
        try:
            os.remove(p)
        except FileNotFoundError:
            pass
    bridge_log = open(os.path.join(ART, "bridge.log"), "wb")
    proc = subprocess.Popen(
        [PY, os.path.join(ROOT, "source", "batch_serve_lfm3.py")],
        cwd=ROOT,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=bridge_log,
        stderr=subprocess.STDOUT,
    )
    results = {"port": PORT, "bridge_pid": proc.pid, "runner_pid": None, "tests": {}}
    try:
        # Wait for runner READY via /stats (also proves /health works).
        deadline = time.time() + 240
        ready = None
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError("bridge exited early rc=%s" % proc.poll())
            try:
                st, raw = get("/stats", timeout=2)
                if st == 200:
                    stats = json.loads(raw)
                    if stats.get("ready", "").startswith("READY"):
                        ready = stats
                        break
            except Exception:
                pass
            time.sleep(1.0)
        if ready is None:
            raise RuntimeError("timeout waiting for runner READY")
        results["ready"] = ready
        # capture runner pid via pgrep-equivalent (own process only)
        try:
            out = subprocess.check_output(
                ["ps", "-eo", "pid,args"], text=True
            )
            for line in out.splitlines():
                if RUNNER in line and "lfm3-mix-kv4" in line:
                    results["runner_pid"] = int(line.split()[0])
        except Exception:
            pass
        st, raw = get("/health")
        results["tests"]["health"] = {"status": st, "body": json.loads(raw)}

        # 1. Plain chat (no tools) must behave exactly as before.
        status, raw = post(
            {
                "messages": [{"role": "user", "content": "Reply with exactly one word: pong"}],
                "max_tokens": 16,
            }
        )
        open(os.path.join(ART, "real_plain.json"), "w").write(raw)
        results["tests"]["plain"] = {
            "status": status,
            "body": json.loads(raw) if status == 200 else raw,
        }

        # 2. Non-stream tool call.
        msgs_tool = [
            {
                "role": "system",
                "content": "You are a helpful assistant. Use the provided tools when a task needs them.",
            },
            {
                "role": "user",
                "content": "What's the weather in Paris for the next 2 days? Use the get_weather tool.",
            },
        ]
        status, raw = post(
            {"messages": msgs_tool, "tools": TOOLS, "max_tokens": 256}
        )
        open(os.path.join(ART, "real_tool_nonstream.json"), "w").write(raw)
        results["tests"]["tool_nonstream"] = {
            "status": status,
            "body": json.loads(raw) if status == 200 else raw,
        }

        # 3. Streaming tool call (same prompt).
        status, raw = post(
            {"messages": msgs_tool, "tools": TOOLS, "stream": True, "max_tokens": 256}
        )
        open(os.path.join(ART, "real_tool_stream.sse"), "w").write(raw)
        results["tests"]["tool_stream"] = {
            "status": status,
            "summary": sse_summary(raw) if status == 200 else raw,
        }

        # 4. Multi-turn: feed the parsed assistant tool_call and tool result back.
        body = results["tests"]["tool_nonstream"].get("body")
        tc = None
        if isinstance(body, dict):
            ch = (body.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            if msg.get("tool_calls"):
                tc = msg["tool_calls"][0]
        if tc is not None:
            hist = list(msgs_tool) + [
                {
                    "role": "assistant",
                    "content": body["choices"][0]["message"].get("content"),
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["function"]["name"],
                                "arguments": tc["function"]["arguments"],
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": json.dumps(
                        {"city": "Paris", "days": 2, "temp_c": 21, "condition": "sunny"}
                    ),
                },
            ]
            status, raw = post(
                {"messages": hist, "tools": TOOLS, "max_tokens": 128}
            )
            open(os.path.join(ART, "real_multiturn.json"), "w").write(raw)
            results["tests"]["multiturn"] = {
                "status": status,
                "body": json.loads(raw) if status == 200 else raw,
            }
        else:
            results["tests"]["multiturn"] = {"skipped": "no tool_call from first response"}

        # 5. Two tools: named tool_choice should steer to lookup.
        status, raw = post(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Look up the value stored under the key alpha. Use the lookup tool.",
                    }
                ],
                "tools": TOOLS,
                "tool_choice": {"type": "function", "function": {"name": "lookup"}},
                "max_tokens": 128,
            }
        )
        open(os.path.join(ART, "real_named_choice.json"), "w").write(raw)
        results["tests"]["named_tool_choice"] = {
            "status": status,
            "body": json.loads(raw) if status == 200 else raw,
        }

        # 6. tool_choice=none must omit tools and return plain content.
        status, raw = post(
            {
                "messages": [{"role": "user", "content": "What is 2+2? Reply with the number only."}],
                "tools": TOOLS,
                "tool_choice": "none",
                "max_tokens": 16,
            }
        )
        open(os.path.join(ART, "real_tool_choice_none.json"), "w").write(raw)
        results["tests"]["tool_choice_none"] = {
            "status": status,
            "body": json.loads(raw) if status == 200 else raw,
        }
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        bridge_log.close()
        # Kill only our own recorded runner pid if the bridge didn't reap it.
        rpid = results.get("runner_pid")
        if rpid:
            try:
                os.kill(rpid, 0)
                os.kill(rpid, signal.SIGTERM)
                time.sleep(1)
                try:
                    os.kill(rpid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            except ProcessLookupError:
                pass
        results["bridge_exit"] = proc.poll()
        open(os.path.join(ART, "real_results.json"), "w").write(
            json.dumps(results, indent=2)
        )
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
