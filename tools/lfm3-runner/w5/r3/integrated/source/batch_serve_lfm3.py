#!/usr/bin/env python3
"""OpenAI-compatible concurrent bridge for the batched N-slot LFM3 runner.

Wraps `lfm3-mix-batchserve` (w5/batchn/lfm3_mix_sN.cu + serveN.inc, LDSERVE=1 +
LDSLOTS=N) which serves up to N concurrent requests in one batched verify round.

Endpoints:
  GET  /v1/models
  GET  /health
  GET  /stats
  POST /v1/chat/completions   (non-stream + per-request SSE stream)

Env:
  CKPT        model dir (default /mnt/nvme/lfm3-lab/lfm3-1.7b-sub-m14)
  RUNNER      runner binary (default ./lfm3-mix-batchserve beside this file)
  LIB         libqengine.so (default /home/neil/qengine-src/libqengine.so)
  LDDIR       Lottolabs drafter dir (default /mnt/nvme/lfm3-lab/lottolabs-dflash)
  PORT        default 8097; HOST default 127.0.0.1
  MODEL_NAME  default lfm3-1.7b-sub-m14
  SLOTS       N slots in the runner (2..16, default 16)
  MAX_CTX     per-request P+gen budget, default 4096 (clamped to 262128; runner load_maxseq follows LDSLOTCTX)
  REQLOG      optional jsonl path for per-request timing
  RUNNER_LOG  optional stderr log path for the runner process (default /tmp/lfm3-batchserve-runner.log)

Runner env pinned here: LDSERVE=1 LDSLOTS=SLOTS LDSLOTCTX=MAX_CTX+16 LD_GEMV16=1
LD_INT4=1 QE_GEMM_H16=0 QE_PREFILL_INT8=0 QE_GEMM_TUNE=0 CUDA_VISIBLE_DEVICES=1, LDDIR.
LDK / LDBATCHDRAFT are inherited if set (LDK=2 or 4; batch draft default on for N>2).
"""
import copy
import json
import os
import re
import signal
import subprocess
import threading
import time
import uuid

from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from tokenizers import Tokenizer
import jinja2

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.environ.get("CKPT", "/mnt/nvme/lfm3-lab/lfm3-1.7b-sub-m14")
RUNNER = os.environ.get("RUNNER", os.path.join(HERE, "lfm3-mix-batchserve"))
LIB = os.environ.get("LIB", "/home/neil/qengine-src/libqengine.so")
LDDIR = os.environ.get("LDDIR", "/mnt/nvme/lfm3-lab/lottolabs-dflash")
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8097"))
MODEL_NAME = os.environ.get("MODEL_NAME", "lfm3-1.7b-sub-m14")
SLOTS = int(os.environ.get("SLOTS", "16"))
SLOTS = max(2, min(64, SLOTS))
MAX_CTX = int(os.environ.get("MAX_CTX", "4096"))
MAX_CTX = min(MAX_CTX, 262128)  # kv4 build supports up to the model max_pos (262144)
# w5/r2/slotmix: per-slot context tiers. SLOT_TIERS="2:65536,30:16384" gives the
# first 2 slots a 64k P+gen budget and the remaining 30 a 16k budget (the runner
# gets +16 slack per cap like MAX_CTX). Without SLOT_TIERS every slot gets MAX_CTX.
SLOT_TIERS = os.environ.get("SLOT_TIERS", "").strip()
LDSLOTTIERS_ENV = os.environ.get("LDSLOTTIERS", "").strip()


def _tier_spec():
    """Return (runner LDSLOTTIERS string, default LDSLOTCTX) for the runner env."""
    if SLOT_TIERS:
        parts = []
        min_cap = None
        for tok in SLOT_TIERS.split(","):
            tok = tok.strip()
            if not tok:
                continue
            sep = min([i for i in (tok.find(":"), tok.find("x"), tok.find("X"), tok.find("*")) if i >= 0] or [-1])
            if sep < 0:
                continue
            cnt = int(tok[:sep])
            ctx = int(tok[sep + 1:]) + 16
            parts.append("%d:%d" % (cnt, ctx))
            min_cap = ctx if min_cap is None else min(min_cap, ctx)
        if parts:
            return ",".join(parts), str(min_cap if min_cap is not None else MAX_CTX + 16)
    if LDSLOTTIERS_ENV:
        caps = []
        for tok in LDSLOTTIERS_ENV.split(","):
            tok = tok.strip()
            if not tok:
                continue
            sep = min([i for i in (tok.find(":"), tok.find("x"), tok.find("X"), tok.find("*")) if i >= 0] or [-1])
            if sep >= 0:
                try:
                    caps.append(int(tok[sep + 1:]))
                except ValueError:
                    pass
        default = str(min(caps)) if caps else str(MAX_CTX + 16)
        return LDSLOTTIERS_ENV, default
    return "", str(MAX_CTX + 16)


RUNNER_TIERS, RUNNER_SLOT_CTX = _tier_spec()
REQLOG = os.environ.get("REQLOG", "")
RUNNER_LOG = os.environ.get("RUNNER_LOG", "/tmp/lfm3-batchserve-runner.log")
BOS = 124894
EOS = 124900

tok = Tokenizer.from_file(os.path.join(CKPT, "tokenizer.json"))
_tpl_src = open(os.path.join(CKPT, "chat_template.jinja")).read()
_tpl_src = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", _tpl_src)
tpl = jinja2.Environment().from_string(_tpl_src)


def _raise(msg):
    raise ValueError(msg)


def render(messages, enable_thinking=False, tools=None):
    kw = dict(
        bos_token="<|startoftext|>",
        eos_token="<|im_end|>",
        messages=messages,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
        preserve_thinking=False,
        raise_exception=_raise,
    )
    if tools is not None:
        kw["tools"] = tools
    return tpl.render(**kw)


TOOL_CALL_START = "<tool_call>"
TOOL_CALL_END = "</tool_call>"
_FUNCTION_RE = re.compile(r"<function=([^>\r\n]+)>\r?\n?(.*?)</function>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>\r\n]+)>\r?\n?(.*?)\r?\n?</parameter>", re.DOTALL)


def new_tool_call_id():
    return "call_" + uuid.uuid4().hex[:24]


def _tool_name(tool):
    if not isinstance(tool, dict):
        return None
    fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    name = fn.get("name")
    return name if isinstance(name, str) else None


def _tool_schemas(tools):
    schemas = {}
    if isinstance(tools, list):
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
            name = fn.get("name")
            if isinstance(name, str):
                params = fn.get("parameters")
                schemas[name] = params if isinstance(params, dict) else None
    return schemas


def resolve_tools(tools, tool_choice=None):
    """Map OpenAI tools/tool_choice to (tools_for_template, parse_model_tool_calls)."""
    if not tools:
        return None, False
    if not isinstance(tools, list):
        tools = [tools]
    tc = tool_choice
    if isinstance(tc, str):
        if tc == "none":
            return None, False
        if tc in ("", "auto", "required"):
            return tools, True
        match = [t for t in tools if _tool_name(t) == tc]
        return (match if match else tools), True
    if isinstance(tc, dict):
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        name = fn.get("name") or tc.get("name")
        if isinstance(name, str) and name:
            match = [t for t in tools if _tool_name(t) == name]
            if match:
                return match, True
        return tools, True
    return tools, True


def _coerce_param_value(raw, schema=None):
    stype = None
    if isinstance(schema, dict):
        st = schema.get("type")
        if isinstance(st, list):
            types = [x for x in st if x != "null"]
            stype = types[0] if types else "null"
        elif isinstance(st, str):
            stype = st
        if stype is None and isinstance(schema.get("properties"), dict):
            stype = "object"
    if stype == "string":
        return raw
    if stype == "integer":
        try:
            return int(raw.strip())
        except Exception:
            return raw
    if stype == "number":
        s = raw.strip()
        try:
            if re.fullmatch(r"[+-]?\d+", s):
                return int(s)
            return float(s)
        except Exception:
            return raw
    if stype == "boolean":
        s = raw.strip().lower()
        if s in ("true", "1"):
            return True
        if s in ("false", "0"):
            return False
        return raw
    if stype == "null":
        return None if raw.strip().lower() in ("null", "none", "") else raw
    if stype in ("object", "array"):
        try:
            val = json.loads(raw.strip())
            if (stype == "object" and isinstance(val, dict)) or (
                stype == "array" and isinstance(val, list)
            ):
                return val
        except Exception:
            pass
        return raw
    # No usable schema: preserve strings unless the value is unambiguous JSON/scalar.
    s = raw.strip()
    if s == "":
        return raw
    if s == "true":
        return True
    if s == "false":
        return False
    if s == "null":
        return None
    if s[0] in "{[":
        try:
            return json.loads(s)
        except Exception:
            pass
    if re.fullmatch(r"[+-]?\d+", s):
        try:
            return int(s)
        except Exception:
            pass
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+|\d+\.\d*[eE][+-]?\d+)", s):
        try:
            return float(s)
        except Exception:
            pass
    return raw


def _parse_tool_block(body, schemas=None):
    m = _FUNCTION_RE.search(body)
    if m is None:
        return None
    name = m.group(1).strip()
    if not name:
        return None
    inner = m.group(2)
    params = {}
    props = {}
    schema = (schemas or {}).get(name)
    if isinstance(schema, dict) and isinstance(schema.get("properties"), dict):
        props = schema["properties"]
    found = False
    for pm in _PARAM_RE.finditer(inner):
        found = True
        key = pm.group(1).strip()
        raw = pm.group(2)
        param_schema = props.get(key) if isinstance(props, dict) else None
        params[key] = _coerce_param_value(raw, param_schema if isinstance(param_schema, dict) else None)
    if not found:
        stripped = inner.strip()
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    params = parsed
            except Exception:
                pass
    return name, json.dumps(params, ensure_ascii=False, separators=(",", ":"))


def parse_tool_calls(text, tools=None):
    """Split model text into (content, OpenAI tool_calls). Plain text is untouched."""
    if not isinstance(text, str):
        return text, []
    schemas = _tool_schemas(tools)
    calls = []
    parts = []
    pos = 0
    while True:
        start = text.find(TOOL_CALL_START, pos)
        if start == -1:
            parts.append(text[pos:])
            break
        end = text.find(TOOL_CALL_END, start + len(TOOL_CALL_START))
        if end == -1:
            parts.append(text[pos:])
            break
        body = text[start + len(TOOL_CALL_START):end]
        parsed = _parse_tool_block(body, schemas)
        if parsed is None:
            parts.append(text[pos:end + len(TOOL_CALL_END)])
            pos = end + len(TOOL_CALL_END)
            continue
        parts.append(text[pos:start])
        name, args_json = parsed
        calls.append(
            {
                "id": new_tool_call_id(),
                "type": "function",
                "function": {"name": name, "arguments": args_json},
            }
        )
        pos = end + len(TOOL_CALL_END)
    if not calls:
        return text, []
    return "".join(parts).strip(), calls


class ToolCallStreamParser:
    """Accumulate streamed decoded text across chunks and emit OpenAI deltas.

    feed(full_text, final=False) accepts cumulative text and returns events:
      ("content", str) or ("tool_call", {"index", "id", "type", "function": {...}})
    A <tool_call> block is buffered until </tool_call> completes, so arguments
    spanning many model tokens are only parsed once complete.
    """

    def __init__(self, tools=None, id_factory=None):
        self.schemas = _tool_schemas(tools)
        self.id_factory = id_factory or new_tool_call_id
        self.pos = 0
        self.in_tool = False
        self.block_start = 0
        self.pending_content = ""
        self.next_tool_index = 0
        self.tool_calls_emitted = 0

    def _emit_content(self, text):
        if not text:
            return []
        self.pending_content += text
        stripped = self.pending_content.rstrip()
        if not stripped:
            return []
        emit = stripped
        self.pending_content = self.pending_content[len(stripped):]
        return [("content", emit)]

    def feed(self, full_text, final=False):
        events = []
        if not isinstance(full_text, str):
            return events
        if len(full_text) < self.pos:
            return events
        while True:
            if not self.in_tool:
                idx = full_text.find(TOOL_CALL_START, self.pos)
                if idx == -1:
                    hold = 0
                    max_k = min(len(TOOL_CALL_START) - 1, len(full_text) - self.pos)
                    for k in range(max_k, 0, -1):
                        if full_text.endswith(TOOL_CALL_START[:k]):
                            hold = k
                            break
                    safe_end = len(full_text) - hold
                    if safe_end > self.pos:
                        events.extend(self._emit_content(full_text[self.pos:safe_end]))
                        self.pos = safe_end
                    break
                if idx > self.pos:
                    events.extend(self._emit_content(full_text[self.pos:idx]))
                self.pending_content = ""
                self.pos = idx + len(TOOL_CALL_START)
                self.in_tool = True
                self.block_start = idx
                continue
            end = full_text.find(TOOL_CALL_END, self.pos)
            if end == -1:
                break
            raw_block = full_text[self.block_start:end + len(TOOL_CALL_END)]
            body = full_text[self.pos:end]
            parsed = _parse_tool_block(body, self.schemas)
            if parsed is None:
                events.append(("content", raw_block))
            else:
                name, args_json = parsed
                tc = {
                    "index": self.next_tool_index,
                    "id": self.id_factory(),
                    "type": "function",
                    "function": {"name": name, "arguments": args_json},
                }
                self.next_tool_index += 1
                self.tool_calls_emitted += 1
                events.append(("tool_call", tc))
            self.pos = end + len(TOOL_CALL_END)
            self.in_tool = False
            self.block_start = self.pos
        if final:
            if self.in_tool:
                raw = full_text[self.block_start:]
                if raw:
                    events.append(("content", raw))
                self.pos = len(full_text)
                self.in_tool = False
                self.block_start = self.pos
            if self.pending_content:
                if self.pending_content.strip() or not self.tool_calls_emitted:
                    events.append(("content", self.pending_content))
                self.pending_content = ""
            elif self.pos < len(full_text):
                events.append(("content", full_text[self.pos:]))
                self.pos = len(full_text)
        return events


def _normalize_messages(messages):
    """Copy messages, converting OpenAI assistant tool_call argument JSON strings
    to mappings as required by the LFM3 chat template."""
    out = copy.deepcopy(messages or [])
    for msg in out:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        tcs = msg.get("tool_calls")
        if not isinstance(tcs, list):
            continue
        for tc in tcs:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function")
            if not isinstance(fn, dict):
                continue
            args = fn.get("arguments", {})
            if isinstance(args, str):
                s = args.strip()
                if s in ("", "{}", "null"):
                    fn["arguments"] = {}
                else:
                    try:
                        parsed = json.loads(s)
                    except Exception as e:
                        raise ValueError("assistant tool_call arguments are not valid JSON: %s" % e)
                    if not isinstance(parsed, dict):
                        raise ValueError(
                            "assistant tool_call arguments must decode to a JSON object, got %s"
                            % type(parsed).__name__
                        )
                    fn["arguments"] = parsed
            elif args is None:
                fn["arguments"] = {}
            elif not isinstance(args, dict):
                raise ValueError("assistant tool_call arguments must be an object or JSON string")
    return out


def encode_messages(messages, enable_thinking=False, tools=None, tool_choice=None):
    eff_tools, _parse = resolve_tools(tools, tool_choice)
    text = render(_normalize_messages(messages), enable_thinking=enable_thinking, tools=eff_tools)
    ids = tok.encode(text, add_special_tokens=False).ids
    if not ids or ids[0] != BOS:
        ids = [BOS] + ids
    return ids


class ReqState:
    __slots__ = ("rid", "events", "done", "reason", "ntok", "err", "proc", "first_ms", "last_ms", "t_submit")

    def __init__(self, rid, proc, t_submit):
        self.rid = rid
        self.events = []
        self.done = False
        self.reason = None
        self.ntok = 0
        self.err = None
        self.proc = proc
        self.first_ms = None
        self.last_ms = None
        self.t_submit = t_submit


class Runner:
    """Persistent pipe client for lfm3-mix-batchserve (LDSERVE=1 + LDSLOTS=N)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.wlock = threading.Lock()
        self.proc = None
        self.logf = None
        self.reqs = {}
        self.next_rid = 1
        self.ready = ""
        self.peak = 0
        self.process_dead = False

    def _env(self):
        env = dict(os.environ)
        env.update(
            LDSERVE="1",
            LDSLOTS=str(SLOTS),
            LDSLOTCTX=RUNNER_SLOT_CTX,
            LD_GEMV16="1",
            LD_INT4="1",
            QE_GEMM_H16="0",
            QE_PREFILL_INT8="0",
            QE_GEMM_TUNE="0",
            CUDA_VISIBLE_DEVICES="1",
            LDDIR=LDDIR,
        )
        if RUNNER_TIERS:
            env["LDSLOTTIERS"] = RUNNER_TIERS
        else:
            env.pop("LDSLOTTIERS", None)
        env.pop("LDSPEC2", None)
        env.pop("LDP0", None)
        return env

    def _spawn_locked(self):
        if self.logf is None:
            try:
                self.logf = open(RUNNER_LOG, "ab", buffering=0)
            except Exception:
                self.logf = subprocess.DEVNULL
        proc = subprocess.Popen(
            [RUNNER, CKPT, LIB, "1", str(BOS)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.logf,
            text=True,
            bufsize=1,
            env=self._env(),
        )
        self.proc = proc
        self.ready = ""
        t = threading.Thread(target=self._reader, args=(proc,), daemon=True)
        t.start()
        return proc

    def ensure(self):
        with self.lock:
            p = self.proc
            if p is not None and p.poll() is None:
                return p
            if p is not None:
                try:
                    p.kill()
                except Exception:
                    pass
            return self._spawn_locked()

    def _reader(self, proc):
        try:
            for ln in proc.stdout:
                self._handle(ln)
        except Exception:
            pass
        with self.cond:
            if self.proc is proc:
                self.process_dead = True
            for rq in self.reqs.values():
                if rq.proc is proc and not rq.done:
                    rq.done = True
                    rq.reason = "error"
                    rq.err = "runner exited rc=%s" % proc.poll()
            self.cond.notify_all()

    def _handle(self, ln):
        p = ln.split()
        if not p:
            return
        tag = p[0]
        if tag == "READY":
            with self.cond:
                self.ready = ln.strip()
            return
        try:
            if tag in ("F", "T") and len(p) >= 4:
                rid = int(p[1])
                tid = int(p[2])
                ms = float(p[3])
                with self.cond:
                    rq = self.reqs.get(rid)
                    if rq is not None:
                        rq.events.append((tag == "F", tid, ms))
                        rq.first_ms = ms
                        rq.last_ms = ms
                        self.cond.notify_all()
            elif tag == "E" and len(p) >= 3:
                rid = int(p[1])
                reason = p[2]
                ntok = int(p[3]) if len(p) > 3 else 0
                with self.cond:
                    rq = self.reqs.get(rid)
                    if rq is not None:
                        rq.done = True
                        rq.reason = reason
                        rq.ntok = ntok
                        self.cond.notify_all()
        except Exception:
            pass

    def submit(self, ids, maxgen, pkey=""):
        proc = self.ensure()
        with self.cond:
            rid = self.next_rid
            self.next_rid += 1
            line = "A %d %d %d %s" % (rid, maxgen, len(ids), " ".join(map(str, ids)))
            if pkey:
                line += " @" + pkey
            line += "\n"
            rq = ReqState(rid, proc, time.time())
            self.reqs[rid] = rq
            if len(self.reqs) > self.peak:
                self.peak = len(self.reqs)
        with self.wlock:
            for attempt in (0, 1):
                try:
                    if proc.poll() is not None:
                        raise BrokenPipeError("runner dead")
                    proc.stdin.write(line)
                    proc.stdin.flush()
                    break
                except Exception:
                    if attempt == 0:
                        proc = self.ensure()
                        with self.lock:
                            rq.proc = proc
                        continue
                    with self.cond:
                        rq.done = True
                        rq.reason = "error"
                        rq.err = "runner pipe write failed"
                        self.cond.notify_all()
        return rq

    def cancel(self, rid):
        with self.wlock:
            p = self.proc
            if p is not None and p.poll() is None:
                try:
                    p.stdin.write("C %d\n" % rid)
                    p.stdin.flush()
                except Exception:
                    pass

    def peak_concurrent(self):
        with self.lock:
            return self.peak


runner = Runner()
STATS = {"requests": 0, "tokens": 0, "errors": 0, "started": time.time()}
STATLOCK = threading.Lock()


def bump(**kw):
    with STATLOCK:
        for k, v in kw.items():
            STATS[k] = STATS.get(k, 0) + v


def snapshot():
    with STATLOCK:
        d = dict(STATS)
    with runner.lock:
        p = runner.proc
        d.update(
            runner_alive=(p is not None and p.poll() is None),
            ready=runner.ready,
            slots=SLOTS,
            max_ctx=MAX_CTX,
            slot_tiers=SLOT_TIERS or LDSLOTTIERS_ENV,
            inflight=len(runner.reqs),
            peak_concurrent=runner.peak,
        )
    return d


REQLOCK = threading.Lock()


def record_req(entry):
    with REQLOCK:
        if REQLOG:
            try:
                with open(REQLOG, "a") as f:
                    f.write(json.dumps(entry) + "\n")
            except Exception:
                pass


class Server(ThreadingHTTPServer):
    # 16/48-way concurrent bursts overflow the default backlog (5) and clients see
    # SYN drops / connection resets ~1 s later; give the accept queue room.
    request_queue_size = 256
    daemon_threads = True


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
            self._send_json(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": MODEL_NAME,
                            "object": "model",
                            "owned_by": "qengine",
                            "max_model_len": MAX_CTX,
                            "context_length": MAX_CTX,
                        }
                    ],
                }
            )
        elif self.path.startswith("/health"):
            st = snapshot()
            self._send_json({"status": "ok" if st["runner_alive"] else "starting", "runner_alive": st["runner_alive"]})
        elif self.path.startswith("/stats"):
            self._send_json(snapshot())
        else:
            self._send_json({"status": "ok"})

    def do_POST(self):
        t_recv = time.perf_counter()
        ln = int(self.headers.get("Content-Length", "0"))
        try:
            body = json.loads(self.rfile.read(ln) or b"{}")
        except Exception as e:
            self._send_json({"error": {"message": "bad json: %s" % e}}, 400)
            return
        if not self.path.startswith("/v1/chat/completions"):
            self._send_json({"error": {"message": "not found"}}, 404)
            return

        messages = body.get("messages") or []
        max_tokens = body.get("max_tokens") or body.get("max_completion_tokens") or 256
        try:
            max_tokens = int(max_tokens)
        except Exception:
            max_tokens = 256
        stream = bool(body.get("stream"))
        tkw = body.get("chat_template_kwargs") or {}
        enable_thinking = bool(tkw.get("enable_thinking", body.get("enable_thinking", False)))
        tools = body.get("tools")
        pkey = (
            self.headers.get("X-Prefix-Key")
            or self.headers.get("X-Session-ID")
            or body.get("prefix_key")
            or ""
        )
        pkey = re.sub(r"\s+", "", str(pkey))[:128]
        tool_choice = body.get("tool_choice")
        eff_tools, parse_tools = resolve_tools(tools, tool_choice)
        stop = body.get("stop")
        if isinstance(stop, str):
            stop = [stop]
        elif not isinstance(stop, list):
            stop = []

        try:
            ids = encode_messages(messages, enable_thinking=enable_thinking, tools=eff_tools)
        except Exception as e:
            self._send_json({"error": {"message": "template error: %s" % e}}, 400)
            return
        if len(ids) >= MAX_CTX:
            self._send_json(
                {
                    "error": {
                        "message": "prompt is %d tokens, exceeds max context %d" % (len(ids), MAX_CTX),
                        "type": "context_length_exceeded",
                    }
                },
                400,
            )
            return
        maxgen = min(max_tokens, MAX_CTX - len(ids))
        if maxgen < 1:
            self._send_json({"error": {"message": "no room for generation"}}, 400)
            return

        cid = "chatcmpl-" + str(int(time.time() * 1000))
        created = int(time.time())
        prompt_tokens = len(ids)
        out_ids = []
        state = {
            "text": "",
            "finish": "length",
            "eos": False,
            "stop_hit": False,
            "client_gone": False,
            "gen_n": 0,
            "n_chunks": 0,
            "first_wall_ms": None,
            "tool_calls_n": 0,
        }
        stream_parser = ToolCallStreamParser(eff_tools) if (parse_tools and stream) else None

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

        def write_chunk(delta, finish, usage=None):
            o = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": MODEL_NAME,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            if usage is not None:
                o["usage"] = usage
            try:
                self.wfile.write(("data: " + json.dumps(o) + "\n\n").encode())
                self.wfile.flush()
            except Exception:
                state["client_gone"] = True

        if stream:
            write_chunk({"role": "assistant", "content": ""}, None)

        def handle_token(is_first, tid, ms):
            state["gen_n"] += 1
            if is_first and state["first_wall_ms"] is None:
                state["first_wall_ms"] = round((time.perf_counter() - t_recv) * 1000.0, 2)
            if state["eos"] or state["stop_hit"] or state["client_gone"]:
                return
            if tid == EOS:
                state["eos"] = True
                state["finish"] = "stop"
                return
            out_ids.append(tid)
            if stream:
                full = tok.decode(out_ids)
                cut = len(full)
                for s in stop:
                    if s and s in full:
                        cut = min(cut, full.index(s))
                if cut < len(full):
                    state["stop_hit"] = True
                    state["finish"] = "stop"
                full = full[:cut]
                if full.startswith(state["text"]):
                    delta = full[len(state["text"]):]
                    state["text"] = full
                    if stream_parser is not None:
                        for kind, payload in stream_parser.feed(full):
                            if kind == "content":
                                write_chunk({"content": payload}, None)
                            else:
                                write_chunk({"tool_calls": [payload]}, None)
                            state["n_chunks"] += 1
                    elif delta:
                        write_chunk({"content": delta}, None)
                        state["n_chunks"] += 1
                    elif state["stop_hit"]:
                        pass

        rq = runner.submit(ids, maxgen, pkey=pkey)
        idx = 0
        done_reason = None
        try:
            while True:
                with runner.cond:
                    while idx >= len(rq.events) and not rq.done:
                        runner.cond.wait(0.5)
                    new = rq.events[idx:]
                    idx = len(rq.events)
                    done = rq.done
                    reason = rq.reason
                    err = rq.err
                for ev in new:
                    handle_token(*ev)
                    if state["stop_hit"] or state["eos"] or state["client_gone"]:
                        break
                if err is not None:
                    raise RuntimeError(err)
                if done:
                    done_reason = reason
                    break
                if state["stop_hit"] or state["eos"] or state["client_gone"]:
                    runner.cancel(rq.rid)
                    break
        except Exception as e:
            bump(errors=1)
            with runner.cond:
                runner.reqs.pop(rq.rid, None)
            if stream:
                try:
                    self.wfile.write(("data: " + json.dumps({"error": {"message": str(e)}}) + "\n\n").encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except Exception:
                    pass
            else:
                self._send_json({"error": {"message": str(e)}}, 500)
            record_req({"ts": time.time(), "rid": rq.rid, "error": str(e), "prompt_tokens": prompt_tokens, "stream": stream})
            return

        with runner.cond:
            runner.reqs.pop(rq.rid, None)

        if done_reason == "length":
            if not state["stop_hit"] and not state["eos"]:
                state["finish"] = "length"
        elif done_reason in ("stop", "cancel", "eof"):
            state["finish"] = "stop"
        if state["eos"] or state["stop_hit"]:
            state["finish"] = "stop"

        if stream and stream_parser is not None:
            for kind, payload in stream_parser.feed(state["text"], final=True):
                if kind == "content":
                    write_chunk({"content": payload}, None)
                else:
                    write_chunk({"tool_calls": [payload]}, None)
                state["n_chunks"] += 1
            state["tool_calls_n"] = stream_parser.tool_calls_emitted
            if state["tool_calls_n"]:
                state["finish"] = "tool_calls"

        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": len(out_ids),
            "total_tokens": prompt_tokens + len(out_ids),
        }
        if stream:
            write_chunk({}, state["finish"], usage)
            try:
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except Exception:
                pass
        else:
            content = tok.decode(out_ids)
            if stop:
                cut = len(content)
                for s in stop:
                    if s and s in content:
                        cut = min(cut, content.index(s))
                if cut < len(content):
                    content = content[:cut]
                    state["finish"] = "stop"
            tool_calls = []
            if parse_tools:
                content, tool_calls = parse_tool_calls(content, eff_tools)
                if tool_calls:
                    state["finish"] = "tool_calls"
                    state["tool_calls_n"] = len(tool_calls)
            message = {
                "role": "assistant",
                "content": content if (content or not tool_calls) else None,
            }
            if tool_calls:
                message["tool_calls"] = tool_calls
            self._send_json(
                {
                    "id": cid,
                    "object": "chat.completion",
                    "created": created,
                    "model": MODEL_NAME,
                    "choices": [
                        {
                            "index": 0,
                            "message": message,
                            "finish_reason": state["finish"],
                        }
                    ],
                    "usage": usage,
                }
            )

        bump(requests=1, tokens=len(out_ids))
        total_ms = (time.perf_counter() - t_recv) * 1000.0
        first_ms = rq.first_ms
        last_ms = rq.last_ms
        decode_ms = (last_ms - first_ms) if (first_ms is not None and last_ms is not None) else None
        n = len(out_ids)
        any_tps = (n - 1) / (decode_ms / 1000.0) if (decode_ms and decode_ms > 0 and n > 1) else None
        record_req(
            {
                "ts": time.time(),
                "rid": rq.rid,
                "prompt_tokens": prompt_tokens,
                "max_tokens": maxgen,
                "gen_tokens": n,
                "ttft_ms": first_ms,
                "ttft_wall_ms": state["first_wall_ms"],
                "decode_ms": decode_ms,
                "total_ms": round(total_ms, 2),
                "server_tok_s": any_tps,
                "finish_reason": state["finish"],
                "runner_reason": done_reason,
                "stream": stream,
                "model": MODEL_NAME,
                "slots": SLOTS,
                "prefix_key": pkey or None,
                "tool_calls": state["tool_calls_n"],
            }
        )


def _shutdown(*_a):
    try:
        if runner.proc is not None and runner.proc.poll() is None:
            runner.proc.kill()
    except Exception:
        pass
    os._exit(0)


def main():
    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    print(
        "serving %s on %s:%d runner=%s ckpt=%s ctx=%d slots=%d tiers=%s"
        % (MODEL_NAME, HOST, PORT, RUNNER, CKPT, MAX_CTX, SLOTS, SLOT_TIERS or LDSLOTTIERS_ENV or "uniform"),
        flush=True,
    )
    try:
        runner.ensure()  # boot runner + load model at server start (health is truthful)
    except Exception as e:
        print("runner start failed: %s" % e, flush=True)
    srv = Server((HOST, PORT), Handler)
    srv.serve_forever()


if __name__ == "__main__":
    main()
