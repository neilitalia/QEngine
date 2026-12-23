# Stage-0 quality calibration results

Date: 2026-12-23. Runner: `/home/neil/share/lfm3-bench/stage0_runner.py`
Raw: `/home/neil/share/lfm3-bench/stage0_results.json`

Server under test: integrated LFM3 build at 8097, 16×128k COMBO14 with graphs/prefix/toolcall.
Strong model: deepseek-v4.1-flash via opencode-go with reasoning disabled (`thinking: disabled`)
for an answer-only comparison. All arms get the same 30 tasks, max_tokens, greedy/temperature 0,
and deterministic verifiers. One attempt per task; 5 tasks per category.

## Headline

| Arm | Verified pass | Wall (all 30) | Failed categories |
|---|---:|---:|---|
| lfm3_16 | **23/30 (77%)** | **2.09 s** (16 concurrent) | extraction 3/5, classification 4/5, code 4/5, long-context 2/5 |
| lfm3_1 | **23/30 (77%)** | 3.98 s | same failure pattern |
| strong_1 | **30/30 (100%)** | 53.64 s | none |
| strong_2 | **29/30 (97%)** | 24.58 s | code 4/5 (`code2`) |

Per-category LFM3-16: tool_calls 5/5, summary_rubric 5/5, classification 4/5, code_edit 4/5,
extraction_json 3/5, long_context_qa 2/5.

## Interpretation

- LFM3-16 == LFM3-1 on the same task set. No evidence that concurrency, KV4 direct, graphs,
  prefix cache, or batching caused a quality drop on this pilot.
- Strong vs LFM3 gap is **model capability**, concentrated in:
  - strict JSON validity: two extraction tasks returned unquoted keys (invalid JSON);
  - long-context factual retrieval: retrieval errors / garbled output on 3 of 5 contexts;
  - one code task (`merge_intervals`) and one priority classification miss.
- LFM3 handles tool calling (5/5), structured summaries (5/5), and simple code edits (4/5)
  well enough for a first-pass worker.
- Wall-time tradeoff on this pilot: LFM3-16 **2.09 s** for 30 tasks vs strong-1 53.6 s
  (25.7× faster) and strong-2 24.6 s (11.8× faster), while 23 points behind strong-1 on
  hard pass (largely 2 JSON format misses + 3 long-context misses).

## Caveats (do not over-read this pilot)

- Only 30 tasks, 1 attempt each; sampling noise and task selection can move categories.
- Strong had reasoning disabled; actual Hermes strong subagents may use reasoning and a
  different token budget.
- Public/full Stage 1 must add oracle-decomposed vs autonomous Hermes runs, more tasks
  (120+ across categories), 3 repeats, and setup A/B (strict knobs vs optimized defaults).
- LFM3 near-tie token changes in batch mode were not scored separately here; this is a
  first-pass quality/behavior screen.

## Next

1. Expand task set to 120+ with hidden tests and 3 repeats.
2. Add oracle-decomposed vs autonomous `delegate_task` arms to isolate planner/swarm effects.
3. Add setup A/B (integrated vs strict-knob / older path) only when no more edits are desired;
   current pilot already shows default deployment is not causing an obvious model-quality loss.
