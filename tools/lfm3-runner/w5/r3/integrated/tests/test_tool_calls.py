#!/usr/bin/env python3
"""Unit + mock-integration tests for tool calling in batch_serve_lfm3.py.

No live model/server needed: tokenizer/chat template load from CKPT (modelmeta
by default), and the runner is replaced with a deterministic fake that replays
pre-tokenized model completions.
"""
import http.client
import importlib.util
import json
import os
import re
import threading
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CKPT", os.path.join(ROOT, "modelmeta"))
os.environ.setdefault("REQLOG", "")

BRIDGE_PATH = os.path.join(ROOT, "source", "batch_serve_lfm3.py")
spec = importlib.util.spec_from_file_location("bridge_toolcall", BRIDGE_PATH)
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)


def tok_decode_full(ids):
    return bridge.tok.decode(ids, skip_special_tokens=False)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "metric": {"type": "boolean"},
                    "opts": {"type": "object"},
                    "tags": {"type": "array"},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Lookup a key",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string"}, "count": {"type": "integer"}},
            },
        },
    },
]

CALL_TEXT = (
    "<tool_call>\n<function=get_weather>\n"
    "<parameter=city>\nParis\n</parameter>\n"
    "<parameter=days>\n3\n</parameter>\n"
    "<parameter=metric>\ntrue\n</parameter>\n"
    "</function>\n</tool_call>"
)


class FakeProc:
    def poll(self):
        return None


class FakeRunner:
    def __init__(self):
        self.lock = threading.RLock()
        self.cond = threading.Condition(self.lock)
        self.proc = FakeProc()
        self.ready = "READY N=2 K=2 VT=1 slot_ctx=4112 batch_draft=0"
        self.peak = 0
        self.reqs = {}
        self.next_rid = 1
        self.submitted = []
        self.queue = []  # list of (token_ids, reason)

    def submit(self, ids, maxgen, pkey=""):
        self.submitted.append((ids, maxgen))
        if self.queue:
            tokens, reason = self.queue.pop(0)
        else:
            tokens, reason = [], "stop"
        with self.cond:
            rid = self.next_rid
            self.next_rid += 1
            rq = types.SimpleNamespace(
                rid=rid,
                proc=self.proc,
                events=[(i == 0, tid, 10.0 + i) for i, tid in enumerate(tokens)],
                done=True,
                reason=reason,
                ntok=len(tokens),
                err=None,
                first_ms=10.0 if tokens else None,
                last_ms=10.0 + max(0, len(tokens) - 1) if tokens else None,
                t_submit=0.0,
            )
            self.reqs[rid] = rq
        return rq

    def cancel(self, rid):
        return None

    def peak_concurrent(self):
        return self.peak


class TemplateTests(unittest.TestCase):
    def test_plain_chat_unchanged(self):
        msgs = [{"role": "user", "content": "hi"}]
        ids = bridge.encode_messages(msgs)
        text = tok_decode_full(ids)
        self.assertEqual(
            text,
            "<|startoftext|><|im_start|>user\nhi<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>",
        )
        # encode_messages is already BOS-prefixed; no duplicate BOS
        self.assertEqual(ids[0], bridge.BOS)
        self.assertEqual(ids.count(bridge.BOS), 1)

    def test_tools_injected_into_system(self):
        ids = bridge.encode_messages(
            [{"role": "user", "content": "weather in Paris?"}], tools=TOOLS
        )
        text = tok_decode_full(ids)
        self.assertIn("<|im_start|>system\n<tools>\n", text)
        self.assertIn('"name": "get_weather"', text)
        self.assertIn('"name": "lookup"', text)
        self.assertIn("\n</tools><|im_end|>\n<|im_start|>user\nweather in Paris?", text)

    def test_assistant_tool_call_json_string_args_are_parsed(self):
        msgs = [
            {"role": "user", "content": "weather in Paris?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city":"Paris","days":3,"metric":true}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": '{"temp":21}'},
        ]
        ids = bridge.encode_messages(msgs, tools=TOOLS)
        text = tok_decode_full(ids)
        self.assertIn(
            "<|im_start|>assistant\n<think></think><tool_call>\n<function=get_weather>\n"
            "<parameter=city>\nParis\n</parameter>\n"
            "<parameter=days>\n3\n</parameter>\n"
            "<parameter=metric>\ntrue\n</parameter>\n"
            "</function>\n</tool_call><|im_end|>",
            text,
        )
        self.assertIn(
            "<|im_start|>tool\n<tool_response>\n{\"temp\":21}\n</tool_response><|im_end|>",
            text,
        )

    def test_assistant_tool_call_dict_args_work(self):
        msgs = [
            {"role": "user", "content": "x"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": {"city": "Paris"}},
                    }
                ],
            },
        ]
        text = tok_decode_full(bridge.encode_messages(msgs, tools=TOOLS))
        self.assertIn("<parameter=city>\nParis\n</parameter>", text)

    def test_invalid_assistant_arguments_json_raises(self):
        msgs = [
            {"role": "user", "content": "x"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{bad"},
                    }
                ],
            },
        ]
        with self.assertRaises(ValueError):
            bridge.encode_messages(msgs, tools=TOOLS)

    def test_tool_choice_none_omits_tools_block(self):
        text = tok_decode_full(
            bridge.encode_messages(
                [{"role": "user", "content": "hi"}], tools=TOOLS, tool_choice="none"
            )
        )
        self.assertNotIn("<tools>", text)
        self.assertIn("<|im_start|>user\nhi<|im_end|>", text)

    def test_named_tool_choice_restricts_tools(self):
        choice = {"type": "function", "function": {"name": "lookup"}}
        text = tok_decode_full(
            bridge.encode_messages(
                [{"role": "user", "content": "hi"}], tools=TOOLS, tool_choice=choice
            )
        )
        self.assertNotIn('"name": "get_weather"', text)
        self.assertIn('"name": "lookup"', text)

    def test_messages_not_mutated(self):
        orig = [
            {"role": "user", "content": "x"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"key":"k"}'},
                    }
                ],
            },
        ]
        snapshot = json.dumps(orig, sort_keys=True)
        bridge.encode_messages(orig, tools=TOOLS)
        self.assertEqual(json.dumps(orig, sort_keys=True), snapshot)


class ParserTests(unittest.TestCase):
    def test_parse_single_call_schema_coercion(self):
        text = (
            "Checking now. "
            + CALL_TEXT
            + " done."
        )
        content, calls = bridge.parse_tool_calls(text, TOOLS)
        self.assertEqual(content, "Checking now.  done.")
        self.assertEqual(len(calls), 1)
        tc = calls[0]
        self.assertRegex(tc["id"], r"^call_[0-9a-f]{24}$")
        self.assertEqual(tc["type"], "function")
        self.assertEqual(tc["function"]["name"], "get_weather")
        # arguments is a JSON string (OpenAI wire format), with native types from schema
        self.assertIsInstance(tc["function"]["arguments"], str)
        self.assertEqual(
            json.loads(tc["function"]["arguments"]),
            {"city": "Paris", "days": 3, "metric": True},
        )

    def test_schema_string_preserves_numeric_looking_text(self):
        text = (
            "<tool_call>\n<function=lookup>\n"
            "<parameter=key>\n42\n</parameter>\n"
            "<parameter=count>\n7\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        _, calls = bridge.parse_tool_calls(text, TOOLS)
        self.assertEqual(
            json.loads(calls[0]["function"]["arguments"]), {"key": "42", "count": 7}
        )

    def test_object_array_and_multiline_values(self):
        text = (
            "<tool_call>\n<function=get_weather>\n"
            "<parameter=city>\nNew\nYork\n</parameter>\n"
            "<parameter=opts>\n{\"units\": \"c\"}\n</parameter>\n"
            "<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        _, calls = bridge.parse_tool_calls(text, TOOLS)
        self.assertEqual(
            json.loads(calls[0]["function"]["arguments"]),
            {"city": "New\nYork", "opts": {"units": "c"}, "tags": ["a", "b"]},
        )

    def test_no_schema_heuristics(self):
        text = (
            "<tool_call>\n<function=unknown>\n"
            "<parameter=a>\ntrue\n</parameter>\n"
            "<parameter=b>\nnull\n</parameter>\n"
            "<parameter=c>\n12\n</parameter>\n"
            "<parameter=d>\n{\"x\": 1}\n</parameter>\n"
            "<parameter=e>\nplain text\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        _, calls = bridge.parse_tool_calls(text, None)
        self.assertEqual(
            json.loads(calls[0]["function"]["arguments"]),
            {"a": True, "b": None, "c": 12, "d": {"x": 1}, "e": "plain text"},
        )

    def test_multiple_calls(self):
        text = (
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=lookup>\n<parameter=key>\nk\n</parameter>\n</function>\n</tool_call>"
        )
        content, calls = bridge.parse_tool_calls(text, TOOLS)
        self.assertEqual(content, "")
        self.assertEqual([c["function"]["name"] for c in calls], ["get_weather", "lookup"])
        self.assertNotEqual(calls[0]["id"], calls[1]["id"])
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Paris"})
        self.assertEqual(json.loads(calls[1]["function"]["arguments"]), {"key": "k"})

    def test_no_params_call(self):
        text = "<tool_call>\n<function=lookup>\n</function>\n</tool_call>"
        _, calls = bridge.parse_tool_calls(text, TOOLS)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {})

    def test_plain_text_identity(self):
        text = "just some <b>html</b> and no calls\n"
        content, calls = bridge.parse_tool_calls(text, TOOLS)
        self.assertIs(content, text)
        self.assertEqual(calls, [])

    def test_incomplete_block_left_as_content(self):
        text = "prefix <tool_call>\n<function=lookup>\n<parameter=key>\nk"
        content, calls = bridge.parse_tool_calls(text, TOOLS)
        self.assertEqual(content, text)
        self.assertEqual(calls, [])

    def test_malformed_block_preserved_and_good_call_parsed(self):
        text = (
            "<tool_call>garbage</tool_call>"
            "<tool_call>\n<function=lookup>\n<parameter=key>\nk\n</parameter>\n</function>\n</tool_call>"
        )
        content, calls = bridge.parse_tool_calls(text, TOOLS)
        self.assertEqual(content, "<tool_call>garbage</tool_call>")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "lookup")

    def test_json_body_fallback(self):
        text = '<tool_call>\n<function=lookup>\n{"key": "k", "count": 2}\n</function>\n</tool_call>'
        _, calls = bridge.parse_tool_calls(text, TOOLS)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"key": "k", "count": 2})


class StreamParserTests(unittest.TestCase):
    def _feed_chunks(self, parser, text, chunk_size=1):
        events = []
        for i in range(chunk_size, len(text) + chunk_size, chunk_size):
            events.extend(parser.feed(text[: min(i, len(text))]))
        events.extend(parser.feed(text, final=True))
        return events

    def test_char_chunks_accumulate_tool_call(self):
        ids = iter(["call_a", "call_b"])
        parser = bridge.ToolCallStreamParser(TOOLS, id_factory=lambda: next(ids))
        text = "pre:" + CALL_TEXT + " after"
        events = self._feed_chunks(parser, text, 1)
        content = "".join(p for k, p in events if k == "content")
        calls = [p for k, p in events if k == "tool_call"]
        self.assertEqual(content, "pre: after")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["index"], 0)
        self.assertEqual(calls[0]["id"], "call_a")
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertEqual(
            json.loads(calls[0]["function"]["arguments"]),
            {"city": "Paris", "days": 3, "metric": True},
        )

    def test_marker_split_across_chunks(self):
        parser = bridge.ToolCallStreamParser(TOOLS, id_factory=lambda: "call_x")
        chunks = [
            "hello <tool",
            "_call>\n<function=lookup>\n<parameter=key>\n",
            "k\n</parameter>\n</function>\n</tool",
            "_call>",
        ]
        events = []
        acc = ""
        for c in chunks:
            acc += c
            events.extend(parser.feed(acc))
        events.extend(parser.feed(acc, final=True))
        content = "".join(p for k, p in events if k == "content")
        calls = [p for k, p in events if k == "tool_call"]
        self.assertEqual(content, "hello")
        self.assertEqual(len(calls), 1)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"key": "k"})

    def test_whitespace_only_preamble_suppressed(self):
        parser = bridge.ToolCallStreamParser(TOOLS, id_factory=lambda: "call_x")
        text = "\n\n" + CALL_TEXT + "\n"
        events = []
        events.extend(parser.feed(text[:5]))
        events.extend(parser.feed(text, final=True))
        self.assertEqual([e for e in events if e[0] == "content"], [])
        self.assertEqual(len([e for e in events if e[0] == "tool_call"]), 1)

    def test_multiple_calls_indices(self):
        ids = iter(["call_1", "call_2"])
        parser = bridge.ToolCallStreamParser(TOOLS, id_factory=lambda: next(ids))
        text = (
            "<tool_call>\n<function=lookup>\n<parameter=key>\na\n</parameter>\n</function>\n</tool_call>"
            "<tool_call>\n<function=lookup>\n<parameter=key>\nb\n</parameter>\n</function>\n</tool_call>"
        )
        events = self._feed_chunks(parser, text, 3)
        calls = [p for k, p in events if k == "tool_call"]
        self.assertEqual([c["index"] for c in calls], [0, 1])
        self.assertEqual([c["id"] for c in calls], ["call_1", "call_2"])
        self.assertEqual(
            [json.loads(c["function"]["arguments"])["key"] for c in calls], ["a", "b"]
        )

    def test_incomplete_block_flushed_as_content(self):
        parser = bridge.ToolCallStreamParser(TOOLS, id_factory=lambda: "call_x")
        text = "prefix <tool_call>\n<function=lookup>\n<parameter=key>\nk"
        events = self._feed_chunks(parser, text, 4)
        self.assertEqual([e for e in events if e[0] == "tool_call"], [])
        content = "".join(p for k, p in events if k == "content")
        self.assertIn("<tool_call>", content)
        self.assertIn("<function=lookup>", content)


class HttpMockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._orig_runner = bridge.runner
        cls.fake = FakeRunner()
        bridge.runner = cls.fake
        cls.srv = bridge.Server(("127.0.0.1", 0), bridge.Handler)
        cls.port = cls.srv.server_address[1]
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        bridge.runner = cls._orig_runner

    def setUp(self):
        self.fake.submitted.clear()
        self.fake.queue.clear()

    def _req(self, body, method="POST", path="/v1/chat/completions"):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        headers = {"Content-Type": "application/json"}
        if method == "POST":
            data = json.dumps(body).encode()
            conn.request("POST", path, data, headers)
        else:
            conn.request("GET", path)
        resp = conn.getresponse()
        raw = resp.read().decode()
        status = resp.status
        conn.close()
        return status, raw

    def _tokens(self, text):
        ids = bridge.tok.encode(text, add_special_tokens=False).ids
        self.assertEqual(tok_decode_full(ids), text)
        return ids

    def _sse(self, raw):
        chunks = []
        done = False
        for line in raw.splitlines():
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload.strip() == "[DONE]":
                done = True
                continue
            chunks.append(json.loads(payload))
        return chunks, done

    def test_health_preserved(self):
        status, raw = self._req(None, method="GET", path="/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw), {"status": "ok", "runner_alive": True})

    def test_nonstream_plain_preserved(self):
        self.fake.queue.append((self._tokens("hello world"), "stop"))
        status, raw = self._req(
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16}
        )
        self.assertEqual(status, 200)
        obj = json.loads(raw)
        ch = obj["choices"][0]
        self.assertEqual(ch["message"], {"role": "assistant", "content": "hello world"})
        self.assertNotIn("tool_calls", ch["message"])
        self.assertEqual(ch["finish_reason"], "stop")
        self.assertNotIn("<tools>", tok_decode_full(self.fake.submitted[0][0]))

    def test_nonstream_tool_call(self):
        self.fake.queue.append((self._tokens(CALL_TEXT), "stop"))
        status, raw = self._req(
            {
                "messages": [{"role": "user", "content": "weather in Paris?"}],
                "tools": TOOLS,
                "max_tokens": 128,
            }
        )
        self.assertEqual(status, 200)
        obj = json.loads(raw)
        ch = obj["choices"][0]
        self.assertEqual(ch["finish_reason"], "tool_calls")
        self.assertIsNone(ch["message"]["content"])
        tc = ch["message"]["tool_calls"][0]
        self.assertRegex(tc["id"], r"^call_[0-9a-f]{24}$")
        self.assertEqual(tc["type"], "function")
        self.assertEqual(tc["function"]["name"], "get_weather")
        self.assertEqual(
            json.loads(tc["function"]["arguments"]),
            {"city": "Paris", "days": 3, "metric": True},
        )
        prompt_text = tok_decode_full(self.fake.submitted[0][0])
        self.assertIn("<tools>\n", prompt_text)

    def test_nonstream_tools_with_no_call_returns_content(self):
        self.fake.queue.append((self._tokens("hello world"), "stop"))
        status, raw = self._req(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "tools": TOOLS,
                "max_tokens": 16,
            }
        )
        self.assertEqual(status, 200)
        ch = json.loads(raw)["choices"][0]
        self.assertEqual(ch["message"], {"role": "assistant", "content": "hello world"})
        self.assertEqual(ch["finish_reason"], "stop")

    def test_stream_tool_call_deltas(self):
        self.fake.queue.append((self._tokens(CALL_TEXT), "stop"))
        status, raw = self._req(
            {
                "messages": [{"role": "user", "content": "weather in Paris?"}],
                "tools": TOOLS,
                "stream": True,
                "max_tokens": 128,
            }
        )
        self.assertEqual(status, 200)
        chunks, done = self._sse(raw)
        self.assertTrue(done)
        content = ""
        tc_parts = {}
        finish = None
        usage = None
        for c in chunks:
            ch = c["choices"][0]
            d = ch["delta"]
            if "content" in d and d["content"]:
                content += d["content"]
            for dtc in d.get("tool_calls", []):
                idx = dtc["index"]
                slot = tc_parts.setdefault(
                    idx, {"id": "", "type": "", "name": "", "arguments": ""}
                )
                if dtc.get("id"):
                    slot["id"] = dtc["id"]
                if dtc.get("type"):
                    slot["type"] = dtc["type"]
                fn = dtc.get("function") or {}
                if fn.get("name"):
                    slot["name"] = fn["name"]
                if fn.get("arguments"):
                    slot["arguments"] += fn["arguments"]
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            if "usage" in c:
                usage = c["usage"]
        self.assertEqual(content, "")
        self.assertNotIn("<tool_call>", raw)
        self.assertEqual(finish, "tool_calls")
        self.assertIsNotNone(usage)
        self.assertEqual(len(tc_parts), 1)
        slot = tc_parts[0]
        self.assertRegex(slot["id"], r"^call_[0-9a-f]{24}$")
        self.assertEqual(slot["type"], "function")
        self.assertEqual(slot["name"], "get_weather")
        self.assertEqual(
            json.loads(slot["arguments"]),
            {"city": "Paris", "days": 3, "metric": True},
        )
        # final chunk must carry finish_reason tool_calls
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")

    def test_stream_plain_preserved(self):
        self.fake.queue.append((self._tokens("hello world"), "stop"))
        status, raw = self._req(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "max_tokens": 16,
            }
        )
        self.assertEqual(status, 200)
        chunks, done = self._sse(raw)
        self.assertTrue(done)
        content = "".join(
            c["choices"][0]["delta"].get("content", "")
            for c in chunks
        )
        self.assertEqual(content, "hello world")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
        self.assertFalse(any(c["choices"][0]["delta"].get("tool_calls") for c in chunks))

    def test_tool_history_roundtrip_through_http(self):
        self.fake.queue.append((self._tokens("It is sunny."), "stop"))
        msgs = [
            {"role": "user", "content": "weather in Paris?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_abc", "content": '{"temp":21}'},
        ]
        status, raw = self._req(
            {"messages": msgs, "tools": TOOLS, "max_tokens": 32}
        )
        self.assertEqual(status, 200)
        ch = json.loads(raw)["choices"][0]
        self.assertEqual(ch["message"]["content"], "It is sunny.")
        prompt = tok_decode_full(self.fake.submitted[0][0])
        self.assertIn("<parameter=city>\nParis\n</parameter>", prompt)
        self.assertIn(
            "<|im_start|>tool\n<tool_response>\n{\"temp\":21}\n</tool_response><|im_end|>",
            prompt,
        )

    def test_invalid_tool_history_arguments_returns_400(self):
        msgs = [
            {"role": "user", "content": "x"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{bad"},
                    }
                ],
            },
        ]
        status, raw = self._req({"messages": msgs, "tools": TOOLS})
        self.assertEqual(status, 400)
        self.assertIn("template error", raw)
        self.assertEqual(self.fake.submitted, [])

    def test_tool_choice_none_disables_tool_parsing(self):
        self.fake.queue.append((self._tokens(CALL_TEXT), "stop"))
        status, raw = self._req(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "tools": TOOLS,
                "tool_choice": "none",
                "max_tokens": 64,
            }
        )
        self.assertEqual(status, 200)
        ch = json.loads(raw)["choices"][0]
        self.assertEqual(ch["finish_reason"], "stop")
        self.assertNotIn("tool_calls", ch["message"])
        self.assertIn("<tool_call>", ch["message"]["content"])
        prompt = tok_decode_full(self.fake.submitted[0][0])
        self.assertNotIn("<tools>", prompt)

    def test_named_tool_choice_sent_to_template(self):
        self.fake.queue.append((self._tokens("ok"), "stop"))
        choice = {"type": "function", "function": {"name": "lookup"}}
        status, raw = self._req(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "tools": TOOLS,
                "tool_choice": choice,
                "max_tokens": 8,
            }
        )
        self.assertEqual(status, 200)
        prompt = tok_decode_full(self.fake.submitted[0][0])
        self.assertIn('"name": "lookup"', prompt)
        self.assertNotIn('"name": "get_weather"', prompt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
