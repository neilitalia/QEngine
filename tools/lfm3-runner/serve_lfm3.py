import json, os, re, subprocess, threading, time, sys

from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from tokenizers import Tokenizer
import jinja2

CKPT = "/mnt/nvme/lfm3-lab/lfm3-1.7b-qe-int4"
RUNNER = "/home/neil/qengine-src/lfm3-runner2"
LIB = "/home/neil/qengine-src/libqengine.so"
PORT = int(os.environ.get("PORT", "8090"))
MODEL_NAME = os.environ.get("MODEL_NAME", "lfm3-1.7b-qe-int4")
BOS = 124894
EOS = 124900

tok = Tokenizer.from_file(os.path.join(CKPT, "tokenizer.json"))
_tpl_src = open(os.path.join(CKPT, "chat_template.jinja")).read()
_tpl_src = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", _tpl_src)
tpl = jinja2.Environment().from_string(_tpl_src)


def _raise(msg):
    raise ValueError(msg)


def render(messages):
    return tpl.render(
        bos_token="<|startoftext|>",
        eos_token="<|im_end|>",
        messages=messages,
        add_generation_prompt=True,
        enable_thinking=False,
        preserve_thinking=False,
        raise_exception=_raise,
    )


env = dict(os.environ)
env["SERVE"] = "1"
env["CUDA_VISIBLE_DEVICES"] = "1"
proc = subprocess.Popen(
    [RUNNER, CKPT, LIB, "1", "124894"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    text=True,
    bufsize=1,
    env=env,
)
lock = threading.Lock()


def run_runner(ids, maxgen, emit):
    """Send one request to the persistent runner; call emit(token_id) per generated token."""
    with lock:
        line = "R %d %d %s\n" % (maxgen, len(ids), " ".join(map(str, ids)))
        proc.stdin.write(line)
        proc.stdin.flush()
        gen = 0
        for ln in proc.stdout:
            parts = ln.split()
            if not parts:
                continue
            if parts[0] in ("F", "T"):
                emit(int(parts[1]))
                gen += 1
            elif parts[0] == "E":
                break
        return gen


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt, *a):
        pass

    def _send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/v1/models"):
            self._send_json({"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "qengine"}]})
        else:
            self._send_json({"status": "ok"})

    def do_POST(self):
        ln = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(ln) or b"{}")
        if not self.path.startswith("/v1/chat/completions"):
            self._send_json({"error": "not found"}, 404)
            return
        messages = body.get("messages") or []
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 256)
        stream = bool(body.get("stream"))
        text = render(messages)
        ids = tok.encode(text, add_special_tokens=False).ids
        if ids and ids[0] != BOS:
            ids = [BOS] + ids
        if not ids:
            ids = [BOS]
        cid = "chatcmpl-" + str(int(time.time() * 1000))
        created = int(time.time())

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            state = {"text": "", "fr": "length", "n": 0, "eos": False}

            def write_chunk(delta, finish, usage=None):
                o = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_NAME,
                     "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                if usage is not None:
                    o["usage"] = usage
                self.wfile.write(("data: " + json.dumps(o) + "\n\n").encode())
                self.wfile.flush()

            write_chunk({"role": "assistant", "content": ""}, None)
            out_ids = []

            def emit(tid):
                if state["eos"]:
                    return
                state["n"] += 1
                if tid == EOS:
                    state["eos"] = True
                    state["fr"] = "stop"
                    return
                out_ids.append(tid)
                full = tok.decode(out_ids)
                delta = full[len(state["text"]):]
                state["text"] = full
                if delta:
                    write_chunk({"content": delta}, None)

            gen = run_runner(ids, max_tokens, emit)
            usage = {"prompt_tokens": len(ids), "completion_tokens": state["n"], "total_tokens": len(ids) + state["n"]}
            write_chunk({}, state["fr"], usage)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        else:
            out_ids = []

            def emit(tid):
                if tid != EOS:
                    out_ids.append(tid)

            run_runner(ids, max_tokens, emit)
            content = tok.decode(out_ids)
            self._send_json({
                "id": cid, "object": "chat.completion", "created": created, "model": MODEL_NAME,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                             "finish_reason": "stop" if len(out_ids) < max_tokens else "length"}],
                "usage": {"prompt_tokens": len(ids), "completion_tokens": len(out_ids),
                          "total_tokens": len(ids) + len(out_ids)},
            })


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    srv.daemon_threads = True
    print("serving on", PORT, flush=True)
    srv.serve_forever()
