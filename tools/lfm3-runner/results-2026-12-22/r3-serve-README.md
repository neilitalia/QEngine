# w3-serve — LFM3 sub-m14 adaptive-spec OpenAI bridge + BetterBench + IFEval/GSM8K

Owner: subagent `w3-serve`. Dirs (this round only):
- VII (this machine): `/home/neil/share/lfm3-runner/w3/serve/`
- VIII: `/home/neil/qengine-src-w3/serve/`

Target/model: `/mnt/nvme/lfm3-lab/lfm3-1.7b-sub-m14` (groups=14, PPL 18.066), libqengine `/home/neil/qengine-src/libqengine.so`, canonical runner source commit `0cf4b5b`
(`/home/neil/share/lfm3-runner/lfm3_mix.cu`, binary VIII `/home/neil/qengine-src/lfm3-mix`).

## What was built and why

Canonical `lfm3-mix` (commit `0cf4b5b`) has two execution paths:
- `SERVE=1`: persistent pipe server, but it runs the **plain** `step_f` decode path (no LDSPEC / adaptive K / drafter).
- `LDSPEC=1` (adaptive K 4..6, LD_GEMV16, LD_INT4): one-shot CLI only. It prints all tokens at the end
  (`LDSPEC gen=...` / `LDSPEC_GEN:...`), so a wrapper around it cannot stream tokens or measure real TTFT/ITL, and pays ~1.26 s model load per request (canonical one-shot: 1.33 s wall for gen=64 where generation is 72 ms).

`lfm3-mix-serve` is built from the **same canonical source** with an additive serve loop in the LDSPEC path
(`make_serve_patch.py` — 5 anchored edits, all-or-nothing; generated `lfm3_mix_serve.cu`). When `SERVE=1` and
`LDSPEC=1`:
- reads `R <maxgen> <np> <space-separated ids>` lines from stdin, reuses one loaded model/drafter and the
  pre-captured adaptive verify graphs (KMIN..KMAX, graphs captured once after first request),
- emits `F <tok> <ms>` (first token, ms since request start incl. reset+prefill+head+argmax+ld_encode),
  `T <tok> <ms>` per token as rounds complete, `E` at request end,
- resets KV/conv state (`reset_state()`) per request; adaptive K/streaks reset per request,
- stops generation early when EOS `124900` is emitted (serve mode only; content prefix identical to canonical;
  avoids burning the full max_tokens after EOS — e.g. "Say hello." 9 tok took 12 ms instead of 250 ms).
Non-serve behavior is unchanged (one-shot CLI still works).

Verification: `test_serve.sh` runs 2 back-to-back requests (prose 11 tok, math 22 tok, gen 40 each) through
`lfm3-mix-serve` and compares against canonical `/home/neil/qengine-src/lfm3-mix` one-shot on the same ids with
adaptive default: **PARITY PASS** (40/40 tokens equal for both; files in `parity/serve_out.txt`, `one_p1.txt`,
`one_p2.txt`). Second request is 9-12 ms faster TTFT after warmup; first >16-token prompt pays ~110-125 ms one-time
kernel/JIT warmup (bridge driver warmup handles this before benchmarking).

## Bridge: `serve_lfm3.py`

Stdlib `ThreadingHTTPServer` + persistent `lfm3-mix-serve` subprocess (spawned lazily; serialized under one lock).
`/home/neil/lfm3-serve-venv/bin/python` on VIII has `tokenizers 0.23.3` + `jinja2 3.1.6`.
- `GET /v1/models`, `/health`, `/stats`
- `POST /v1/chat/completions` (non-stream + SSE stream; one SSE content chunk per generated token; final chunk has
  `finish_reason` + `usage`; `data: [DONE]`)
- chat template: `chat_template.jinja` with `{% generation %}` tags stripped; renders `bos_token=<|startoftext|>`,
  `eos_token=<|im_end|>`, `add_generation_prompt=True`, `enable_thinking=False` default (override via
  `chat_template_kwargs.enable_thinking` or `enable_thinking`); `tools` passed through if present.
- tokenizer: `tokenizer.json`; `add_special_tokens=False`, BOS `124894` prepended if missing; EOS `124900` stops
  content; optional `stop` strings supported; `max_tokens` clamped to `MAX_CTX(2048) - prompt_tokens`; 400 on
  prompt >= 2048. `usage.prompt_tokens/completion_tokens/total_tokens` reported.
- per-request timing: runner `F`/`T` ms plus wall total; optional JSONL log via `REQLOG`.

Env knobs (all optional):
`RUNNER` (default `./lfm3-mix-serve`), `LIB` (`/home/neil/qengine-src/libqengine.so`),
`CKPT` (`/mnt/nvme/lfm3-lab/lfm3-1.7b-sub-m14`), `LDDIR` (`/mnt/nvme/lfm3-lab/lottolabs-dflash`),
`PORT` (8096), `HOST` (127.0.0.1), `MODEL_NAME` (`lfm3-1.7b-sub-m14`), `MAX_CTX` (2048),
`REQLOG`, `RUNNER_LOG` (`/tmp/lfm3-mix-serve.log`).
Runner env pinned by bridge: `SERVE=1 LDSPEC=1 LD_GEMV16=1 LD_INT4=1 QE_GEMM_H16=0 QE_PREFILL_INT8=0 QE_GEMM_TUNE=0 CUDA_VISIBLE_DEVICES=1 LDDIR=...`.
Unset `LDK/LDKMIN/LDKMAX` => adaptive K 4..6 default; `LDK=n`/`LDADAPT`/`LDKMIN`/`LDKMAX` inherited if exported to the bridge.
SIGTERM/SIGINT handler kills the runner subprocess (verified: no runner left after each run).

### Build (on VIII)
```bash
cd /home/neil/qengine-src-w3/serve
nvcc -O2 -std=c++17 -arch=sm_86 -I /home/neil/qengine-src/src \
  lfm3_mix_serve.cu /home/neil/qengine-src/src/common/load_safetensors.cpp \
  -o lfm3-mix-serve -ldl
```
Regenerate source on VII: `python3 make_serve_patch.py` (reads `/home/neil/share/lfm3-runner/lfm3_mix.cu`).

### Run (always inside the shared GPU lock)
```bash
flock /tmp/lfm3-gpu1.lock bash -lc 'cd /home/neil/qengine-src-w3/serve && \
  PORT=8096 MODEL_NAME=lfm3-1.7b-sub-m14 REQLOG=results/reqs.jsonl \
  /home/neil/lfm3-serve-venv/bin/python serve_lfm3.py'
```
Stop with SIGTERM/kill of the bridge PID; it kills the runner child.

## BetterBench (VIII, localhost:8096, inside flock; server stopped before lock release)

Drivers: `run_decode.sh`, `run_concurrency.sh` (start bridge -> warmup request -> BetterBench -> stop; both
verified to leave no `lfm3-mix-serve` behind; `pgrep` output in logs lists only other agents' 8090-8093 plain servers).

```bash
# decode
BETTERBENCH_NO_UPDATE_CHECK=1 /home/neil/BetterBench/.venv/bin/betterbench run \
  --endpoint http://127.0.0.1:8096/v1 --model lfm3-1.7b-sub-m14 \
  --greedy --quick --decode --max-model-len 2048 \
  --out /home/neil/qengine-src-w3/serve/results/lfm3-sub-m14-adaptive-decode.json \
  --note engine=qengine-lfm3-mix-serve-adaptive --note quant=sub-m14 --note sampling=greedy-forced \
  --note runner=lfm3-mix-serve-canonical-plus-serve-loop --note spec=LDSPEC+LD_GEMV16+LD_INT4+adaptiveK4-6
# concurrency (48 req per level, levels 1/2/4/8)
... --greedy --quick --concurrency --max-model-len 2048 --out .../lfm3-sub-m14-adaptive-concurrency.json ...
```
Files: `results/lfm3-sub-m14-adaptive-{decode,concurrency}.{json,html}`, per-request logs
`results/reqs-{decode,concurrency}.jsonl`.

### Decode results (quick: 5 passes/cat after 1 warmup, greedy; weighted median decode = **993.0 tok/s**)
| category | n | TTFT p50 ms | decode med tok/s |
|---|--:|--:|--:|
| chat | 5 | 9.2 | 723.4 |
| code | 5 | 7.7 | 993.8 |
| file_edit | 5 | 8.8 | 1120.2 |
| json | 5 | 7.8 | 1532.4 |
| math | 5 | 7.6 | 1231.6 |
| prose | 5 | 6.4 | 685.7 |
| reasoning | 5 | 7.8 | 823.9 |
| summarization | 5 | 9.3 | 852.8 |
Weighted combined (code .30, reasoning .20, prose .15, json .15, file_edit .10, summarization .10):
**993.0 tok/s**; weighted ITL 1%-low 368.5 tok/s; TTFT p50 ≈ 8 ms; 15/40 runs stopped at max_tokens (38%).
Spec decode emits bursts per round, so per-token chunk gap histogram is bimodal (1%-low ≈370 t/s vs 99% high
>100k t/s in report); decode t/s is wall-clock per run and consistent with the runner's own numbers.
Reference: earlier plain-runner baseline on the old qe-int4 target was 632.8 / mma-prefill 632.2 tok/s
(different target + no spec), so this is ~+57% vs 632.2 at the HTTP level (not an isolated kernel A/B).

### Concurrency results (48 requests/level, all ok)
| level | aggregate tok/s | TTFT p50 ms | TTFT p99 ms | per-req decode med tok/s |
|--:|--:|--:|--:|--:|
| 1 | 853.8 | 7.9 | 12.8 | 1030.6 |
| 2 | 854.9 | 292.0 | 1413.7 | 971.2 |
| 4 | 872.8 | 953.2 | 2743.7 | 1052.0 |
| 8 | 859.7 | 2175.5 | 4725.7 | 1040.7 |
Aggregate stays flat ~854-873 tok/s because the stdlib bridge serializes the single persistent runner under one
lock; per-request decode holds ~970-1050 tok/s; TTFT p50 grows with queue depth (7.9 → 2175 ms at L8). This is a
**bridge/server-design** limit (same behavior as the earlier stdlib bridge), not an engine limit.

## Functional eval (lm-eval 0.4.13, VIII `/mnt/nvme/lfm3-lab/eval-venv`, via bridge, thinking OFF, greedy)

Driver: `run_eval.sh <name> <limit|0> [tasks]` (starts bridge on 8096 inside flock, warmup, runs lm-eval,
stops bridge). `OPENAI_API_KEY='***'`; `--model local-chat-completions` with full endpoint
`base_url=http://127.0.0.1:8096/v1/chat/completions,model=lfm3-1.7b-sub-m14,num_concurrent=1,timeout=180,max_retries=3`;
`--apply_chat_template --batch_size 1 --gen_kwargs max_gen_toks=2048 --log_samples`.

### Results
| eval | n | metric | value | stderr |
|---|--:|---|---:|--:|
| IFEval | 541 (full) | prompt_level_strict_acc | **63.40** | ±2.07 |
| IFEval | 541 | prompt_level_loose_acc | **68.58** | ±2.00 |
| IFEval | 541 | inst_level_strict_acc | 71.70 | N/A |
| IFEval | 541 | inst_level_loose_acc | 76.38 | N/A |
| GSM8K | 500 (--limit 500, first 500 of test) | flexible-extract exact_match | **84.2** | ±1.63 |
| GSM8K | 500 | strict-match exact_match | **84.0** | ±1.64 |
Wall: IFEval full 8m02s (541 req, avg 890 ms/req, avg gen 663 tok), GSM8K-500 2m00s (avg 241 ms/req, avg gen 161 tok).
Files: `results/eval-ifeval-full/`, `results/eval-gsm8k-500/` (results + per-sample JSONL), `logs/eval-*.log`,
per-request timings `results/reqs-eval-*.jsonl`. Pilot (limit 10) in `results/eval-pilot/`.

G2 context (recorded earlier, different harness/engines — context only): TensorFold MLX-4bit IFEval 62.5 strict /
65.8 loose, GSM8K 81.4 flexible / 79.9 strict; llama.cpp QAD-Q4_0 control IFEval 69.3 / 73.4; BF16 HF PPL 17.04
reference (PPL not compared across harnesses). Sub-m14 adaptive-spec sits **above** MLX-4bit on both IFEval
(+0.9/+2.8) and GSM8K (+2.8/+4.1 flexible/strict), and **below** QAD's IFEval control (-5.9/-4.8) — matches the
quant ordering seen before (m14 W8+w2/attn/conv, W4 head + old W4 w1/w3).

### Eval caveats (honest)
- Served context is **2048** tokens. `max_gen_toks=2048` therefore gets clamped to `2048 - prompt_tokens`.
  IFEval: 82/541 requests finished `length` (81 clamped by ctx; max generated 2015 tok). GSM8K has 5-shot prompts
  (avg 956 tok) so max completion ~1092 tok; 19/500 finished `length`. The earlier MLX/llama.cpp control runs may
  have had a larger context, so these numbers are a lower bound for the 2048-ctx serving stack.
- GSM8K is a **subset** n=500 (first 500 of test) because of GPU-lock contention / timeboxing; IFEval is full 541.
- Sampling is greedy for both (runner has no sampler); lm-eval reports `do_sample=False`. Thinking disabled via
  template default `enable_thinking=False`.
- lm-eval warning "Cannot determine EOS string... pass eos_string" did not affect scoring (EOS handled bridge-side);
  stop sequences for gsm8k (`Question:`, `</s>`, `<|im_end|>`) are applied by lm-eval post-hoc / our bridge cuts text
  at EOS token 124900.

## Serving notes / gotchas
- Always `CUDA_VISIBLE_DEVICES=1`; never touch GPU0/qengine lane. Every GPU command in this round ran under
  `flock /tmp/lfm3-gpu1.lock`; servers started and killed inside the same locked script.
- Runner CLI context: `lfm3-mix <model_dir> <libqengine.so> <genlen> <ids_comma>`; env
  `LDSPEC=1 LD_GEMV16=1 LD_INT4=1 QE_GEMM_H16=0 QE_PREFILL_INT8=0 QE_GEMM_TUNE=0`, `LDDIR` drafter dir. Prints
  `LDSPEC gen=... tok/s ...` and `LDSPEC_GEN:id,id,...`; `LDTIME=1` adds per-round breakdown.
- Canonical one-shot CLI takes ~1.3 s wall for a short prompt (model load ~1.26 s) — avoid per-request spawn
  for evals/benchmarks.
- First request with prompt >16 tokens pays ~110-125 ms one-time warmup in the persistent runner (kernel module
  load); send one >16-token warmup request after server start before measuring.
- Concurrency scaling requires a batched server loop; this bridge is single-runner serialized. The runner's own
  m=4 gemv batch is ~1.02x of m=1, so a batched server loop is where ~3.9x aggregate would come from.
- Leftover plain bridges from other agents on 8090-8093 were present during this round; do not kill them (not ours).
- BetterBench `--prefill` targets depths >=2000 which overrun the 2048 ctx and are silently skipped — prefill phase
  not run; decode + concurrency only.
- No server left running at end: verified `pgrep -af lfm3-mix-serve` empty and port 8096 free after each driver.

## File map
- `serve_lfm3.py` — OpenAI-compatible bridge (non-stream + SSE, stop/EOS/usage/timing).
- `make_serve_patch.py` — anchored generator for `lfm3_mix_serve.cu` from canonical `lfm3_mix.cu`.
- `lfm3_mix_serve.cu` — generated source (compiled on VIII to `lfm3-mix-serve`).
- `test_serve.sh`, `compare_w3.py` + `parity/` — token parity vs canonical one-shot (PASS).
- `test_bridge.sh` — HTTP smoke (models, non-stream, SSE, EOS, timing log).
- `run_decode.sh`, `run_concurrency.sh` — BetterBench drivers (flock-scoped start/warmup/bench/stop).
- `run_eval.sh`, `go_eval.sh` — lm-eval drivers.
- `results/` — BetterBench JSON+HTML, eval result dirs, per-request JSONL logs.
- `logs/` — bridge/eval logs.
