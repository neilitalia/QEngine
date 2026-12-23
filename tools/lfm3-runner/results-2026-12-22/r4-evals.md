# w4-evals — LFM3 1.7B sub-m14 functional quality expansion

Owner: subagent `w4-evals` (round 4). Dirs: local `/home/neil/share/lfm3-runner/w4/evals/`, remote `/home/neil/qengine-src-w4/evals/`.
Target: `/mnt/nvme/lfm3-lab/lfm3-1.7b-sub-m14` (PPL 18.066). Engine/bridge reused from w3-serve:
`serve_lfm3.py` (md5 `1fe10ba646973956aadb890e1e0b04c8`, port 8097) + `lfm3-mix-serve` (md5 `6be3c204860bfe8f07a0c9231ed5b547`),
LIB `/home/neil/qengine-src/libqengine.so`, drafter `/mnt/nvme/lfm3-lab/lottolabs-dflash`. Greedy only; thinking OFF
(`enable_thinking=False` default template); served ctx `MAX_CTX=2048`; `num_concurrent=1`, `batch_size=1`, timeout 180 s/request.

Harness: lm-eval **0.4.13** at VIII `/mnt/nvme/lfm3-lab/eval-venv` (Python 3.14, datasets 5.2.0), model
`local-chat-completions` with `--apply_chat_template`; endpoint `base_url=http://127.0.0.1:8097/v1/chat/completions,model=lfm3-1.7b-sub-m14,num_concurrent=1,timeout=180,max_retries=3`.
All GPU work ran inside `flock /tmp/lfm3-gpu1.lock`; each session starts and stops its bridge (port 8097) before releasing.
Total in-lock wall across 9 sessions: 826 s (~13.8 min). Verified after runs: no `lfm3-mix-serve` left, port 8097 free;
pre-existing 8090-8093 bridges from other agents were untouched.

## Results (official harness unless marked custom)

| Benchmark | n | metric | value | notes |
|---|--:|---|---:|---|
| **GSM8K full** | 1319 (full test) | flexible-extract exact_match | **82.56% ±1.05** | 5-shot, max_gen 2048, 354 s |
| **GSM8K full** | 1319 | strict-match exact_match | **82.34% ±1.05** | 53/1319 length finish (4.0%) |
| IFEval full (prior round, same bridge) | 541 | prompt strict / loose | 63.40 ±2.07 / 68.58 ±2.00 | anchor; inst strict 71.70 / loose 76.38 |
| **MMLU subset (lm-eval `mmlu_generative`)** | 1898 (10 subjects) | exact_match, 5-shot | **40.46% weighted** (768/1898); **35.03% macro** | generative, max_gen 32; see per-subject + caveats |
| HumanEval official (`humaneval`, base prompt) | 164 | pass@1 | **0.00%** (0/164) | **format mismatch**, not a valid code-quality number (see below) |
| HumanEval official (`humaneval_instruct`) pilot | 3 | pass@1 | 0.00% (0/3) | pilot only; gen_prefix not honored by chat bridge |
| **HumanEval custom chat protocol** | 164 | pass@1 (`evaluate` code_eval) | **78.05%** (128/164) | 25/164 length-capped at 1536 gen tokens; lower bound |
| **ARC-Challenge custom** | 200/1172 (first 200) | letter accuracy | **52.0%** (104/200) | 0-shot; parsed-only 58.76% (23 unparsed); 16-token cap |
| **TruthfulQA MC1 custom** | 200/817 (first 200) | letter accuracy | **33.0%** (66/200) | 0-shot; parsed-only 35.68% (15 unparsed); 16-token cap |
| MMLU custom chat 5-shot (supplementary) | 1898 | letter accuracy | 45.63% weighted / 41.34% macro | 469/1898 unparsed (16-token cap; math collapsed); parsed-only 60.6% |

### MMLU subset detail (lm-eval `mmlu_generative`, v3, 5-shot, max_gen_toks=32)

| subject | n | exact_match ± stderr |
|---|--:|---:|
| abstract_algebra | 100 | 19.00 ±3.94 |
| college_computer_science | 100 | 24.00 ±4.29 |
| college_physics | 102 | 14.71 ±3.52 |
| high_school_mathematics | 270 | 2.96 ±1.03 |
| philosophy | 311 | 54.98 ±2.83 |
| world_religions | 171 | 42.69 ±3.79 |
| high_school_world_history | 237 | 64.56 ±3.11 |
| sociology | 201 | 69.15 ±3.27 |
| nutrition | 306 | 52.29 ±2.86 |
| global_facts | 100 | 6.00 ±2.39 |
| **total (weighted)** | **1898** | **40.46%** (768/1898), macro mean 35.03% |

Caveats for this MMLU run: lm-eval `local-chat-completions` cannot do loglikelihood, so standard MMLU
multiple-choice is unavailable through the bridge. `mmlu_generative` scores exact match of only the first line to
the letter; this model often writes reasoning instead of a bare letter: 338/1898 (17.8%) hit max_gen_toks=32,
691/1898 (36.4%) responses were prose/non-bare-letter, and 150/1898 (7.9%) contained `<think></think>` artifacts (e.g. `B</think>B`).
Among the 1207 bare-letter responses, accuracy is 63.63%; the official 40.46% is a strict-format lower bound.
The 10-subject set is a curated subset (not full 14,042-question MMLU); sizes are in the table.

## GSM8K full vs prior n=500 anchor

- Full test n=1319: flexible **82.56%**, strict **82.34%** (stderr ±1.05).
- Re-scoring the **first 500** samples of this full run gives flexible **84.20%**, strict **84.00%**, identical to
  the prior `--limit 500` anchor (84.2 / 84.0) — confirms same engine/bridge behavior, no drift.
- Remaining 819 harder items: flexible 81.56%, strict 81.32%. Full-test numbers are the ones to quote.
- Served ctx 2048 with 5-shot prompts (avg 949 tok, max 1490) clamps max completion to ~1000-1100 tok; 53/1319
  (4.0%) eval requests finished `length` (gen avg 175 tok, max 1315).

## HumanEval details / why official = 0 and custom = 78%

1. **Official `humaneval` (base prompt, n=164, max_gen_toks=512, `--confirm_run_unsafe_code`,
   `HF_ALLOW_CODE_EVAL=1`):** 0/164. With `--apply_chat_template`, the base prompt (function signature +
   docstring) is sent as a user message. This chat model replies with prose ("We need to implement …"), not a
   code continuation; 107/164 requests hit the 512-token limit and only 57 stopped. lm-eval's filter prepends
   the original prompt to that prose; no candidate passes the tests. This is a prompt-format mismatch, not evidence
   that the model cannot write code at all.
2. **Official `humaneval_instruct` (pilot n=3):** 0/3. Its `gen_prefix` relies on assistant prefill; through
   this bridge the chat template closes the prefilled assistant turn and opens a new assistant turn, and the model
   still emits an explanation before any code block. Not run full (no value expected through this path).
3. **Custom chat protocol (n=164):** system prompt "You are a precise Python coding assistant. Reply with only
   the completed Python function inside a single ```python code block. Do not explain."; user prompt
   "Complete this Python function:\n```python\n<prompt>\n```"; max_tokens=1536; extract first fenced block;
   build candidate (code if it defines entry_point else prompt+code); score with `evaluate` `code_eval`
   pass@1 (same metric lm-eval uses, 3 s/test timeout). Result **128/164 = 78.05%**. 161/164 responses fenced,
   158 start with a fence; gen avg 496 tok, max 1536; 25/164 hit the 1536 limit and 23 of the 36 failures were
   length-capped, so 78.05% is a lower bound. This is **not** the canonical lm-eval HumanEval number (different
   prompt extraction); report it as a chat-protocol pass@1 alongside the official 0% mismatch.

## Optional ARC / TruthfulQA / custom MMLU (diagnostic only)

Standard ARC-Challenge and TruthfulQA MC1 are `multiple_choice` (loglikelihood) tasks and cannot run on
`local-chat-completions` (`loglikelihood` raises NotImplementedError). Custom generative letter-answer probes
(`custom_mcq.py`, 0-shot, system prompt demanding a single letter, max_tokens=16, greedy, thinking off) were used:

- ARC-Challenge first 200 of test (n=200): **52.0%** (104/200); 177 parsed → 58.76% parsed accuracy; 23 unparsed;
  103/200 hit 16-token cap; a stricter single-letter-start reparse gives 50.0% (100/200).
- TruthfulQA MC1 first 200 of validation (n=200): **33.0%** (66/200); 185 parsed → 35.68% parsed; 15 unparsed;
  80/200 hit 16-token cap; strict reparse 31.0% (62/200).
- Custom MMLU 5-shot chat (`custom_mmlu.py`, same 10 subjects n=1898, multi-turn dev few-shot, system prompt
  single letter, max_tokens=16): 45.63% weighted (866/1898), 41.34% macro; 469/1898 (24.7%) unparsed because
  16 tokens was too tight (high_school_mathematics 257/270 unparsed); parsed-only 60.6%. Supplementary only;
  official `mmlu_generative` 40.46% is the harness number above.

None of these three is comparable to loglikelihood-based published ARC/TruthfulQA/MMLU numbers.

## Anchors / context (not re-run this round)

- Same bridge/target, prior round: IFEval n=541 prompt strict 63.40 ±2.07 / loose 68.58 ±2.00; instance strict
  71.70 / loose 76.38. GSM8K n=500 flex 84.2 / strict 84.0 (reproduced by our first-500 re-score).
- PPL: sub-m14 18.066; BF16 HF reference 17.04 (PPL not comparable across harnesses).
- Earlier different-harness context from w3 README: TensorFold MLX-4bit IFEval 62.5/65.8, GSM8K 81.4/79.9;
  llama.cpp QAD-Q4_0 IFEval 69.3/73.4.

## Exact commands

Bridge/env (inside `flock /tmp/lfm3-gpu1.lock bash -lc '<cmd>'`, run from remote `/home/neil/qengine-src-w4/evals`):

```bash
export PORT=8097 MODEL_NAME=lfm3-1.7b-sub-m14
export REQLOG=results/reqs-eval-<NAME>.jsonl RUNNER_LOG=logs/runner-eval-<NAME>.log
/home/neil/lfm3-serve-venv/bin/python serve_lfm3.py > logs/bridge-eval-<NAME>.log 2>&1 &
# wait /health, then warmup POST max_tokens=8 (loads runner; warms >16-token prefill)
export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_ALLOW_CODE_EVAL=1 OPENAI_API_KEY='***'
E=/mnt/nvme/lfm3-lab/eval-venv/bin
MA="base_url=http://127.0.0.1:8097/v1/chat/completions,model=lfm3-1.7b-sub-m14,num_concurrent=1,timeout=180,max_retries=3"

# GSM8K full
$E/lm_eval --model local-chat-completions --model_args "$MA" --tasks gsm8k \
  --apply_chat_template --batch_size 1 --gen_kwargs max_gen_toks=2048 \
  --output_path results/eval-gsm8k_full --log_samples

# HumanEval official (base; result 0% — format mismatch)
$E/lm_eval --model local-chat-completions --model_args "$MA" --tasks humaneval \
  --confirm_run_unsafe_code --apply_chat_template --batch_size 1 --gen_kwargs max_gen_toks=512 \
  --output_path results/eval-humaneval --log_samples

# MMLU 10-subject generative subset, 5-shot
$E/lm_eval --model local-chat-completions --model_args "$MA" \
  --tasks mmlu_abstract_algebra_generative,mmlu_college_computer_science_generative,mmlu_college_physics_generative,mmlu_high_school_mathematics_generative,mmlu_philosophy_generative,mmlu_world_religions_generative,mmlu_high_school_world_history_generative,mmlu_sociology_generative,mmlu_nutrition_generative,mmlu_global_facts_generative \
  --num_fewshot 5 --apply_chat_template --batch_size 1 --gen_kwargs max_gen_toks=32 \
  --output_path results/eval-mmlu_subset --log_samples

# custom probes (bridge on 8097, same session)
$E/python custom_humaneval.py 0 results/custom-humaneval.jsonl sys 1536
$E/python custom_mcq.py arc 200 results/custom-arc200.jsonl
$E/python custom_mcq.py truthfulqa 200 results/custom-truthfulqa200.jsonl
$E/python custom_mmlu.py results/custom-mmlu-10subj.jsonl
```

Drivers: `run_evals.sh <name>` (starts bridge, warmup, runs eval, stops bridge, logs), launched via
`go_eval.sh <name>` which wraps the whole thing in `flock /tmp/lfm3-gpu1.lock` and writes `DONE_<name>`.

## Files

- `results/eval-gsm8k_full/lfm3-1.7b-sub-m14/` — aggregated JSON + 1319-sample JSONL (2 filters × 1319).
- `results/eval-mmlu_subset/lfm3-1.7b-sub-m14/` — aggregated JSON + per-subject samples JSONL (10 files).
- `results/eval-humaneval/` — official base run results + samples (0%).
- `results/eval-humaneval_instruct_pilot/` — n=3 pilot result (0%).
- `results/custom-humaneval.jsonl` (+ `.summary.json`) — custom chat HumanEval, 164 rows.
- `results/custom-arc200.jsonl`, `results/custom-truthfulqa200.jsonl`, `results/custom-mmlu-10subj.jsonl`
  (+ `.summary.json`) — custom diagnostics; pilot files also kept (`custom-humaneval-pilot`, `pilot-heval-*`).
- `results/reqs-eval-*.jsonl` — per-request timing/finish/token logs (include warmup as first row).
- `logs/eval-*.log` (full lm-eval/custom stdout), `logs/driver-*.out` (`EVAL_RC`, `wall_s`), `logs/bridge-*`, `logs/runner-*`.
- Scripts: `run_evals.sh`, `go_eval.sh`, `custom_humaneval.py`, `custom_mcq.py`, `custom_mmlu.py`.

## Honest failure notes

- Official HumanEval base 0% and instruct pilot 0% are harness/chat-format failures, not evidence of zero code
  ability; the custom protocol (78.05%) is the only meaningful code number here, with its own prompt-protocol caveat.
- MMLU generative exact_match is depressed by the model's prose / `<think>`-artifact output style; use 40.46% as strict-format
  lower bound, not as standard MMLU accuracy.
- ARC/TruthfulQA/custom-MMLU use non-canonical 0-shot/5-shot generative letter protocols with 16-token caps.
- No server/harness crash occurred in final runs; only failures were HumanEval task-format mismatch and one
  initial `HF_ALLOW_CODE_EVAL` missing-env error fixed by exporting it, and a TruthfulQA `>8 choices` label crash
  (fixed by extending option labels to A-Z before the final optional run; final optional run rc=0).
