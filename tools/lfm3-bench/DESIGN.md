# LFM3-16 swarm vs strong 1-2 subagents benchmark (design)

Goal: decide, per task class, whether Hermes should fan out to 16 cheap
LFM3-1.7B workers or use 1-2 stronger (DeepSeek/main-model) subagents, based
on verified outcomes and total wall-clock/review cost, not raw decode speed.

## Arms (run same tasks, same verifier, fresh sessions)

A. lfm3-16: orchestrator plans + 16 LFM3 workers concurrently, same worker
   prompt/tool budget; orchestrator verifies and accepts/retries once.
B. lfm3-2: control arm with 2 LFM3 workers (separates LFM3 quality from
   16-slot parallelism).
C. strong-1: orchestrator + 1 strong subagent (DeepSeek or configured
   frontier route).
D. strong-2: orchestrator + 2 strong subagents.
E. orchestrator-only: strong model does the work directly, no subagent.
F. hybrid: 16 LFM3 first pass, one strong subagent only for failures/
   low-confidence items (cap: 1 strong call per task).

Use the same orchestrator model and prompt for all arms. Every arm gets the
same total task count, tool access, max_tokens, retry budget, and verifier.
Subagents never need to be given the benchmark's expected answer.

## Workload

Stage 1 — verifier-backed microbenchmark (must have deterministic oracles):
- 6 categories x 25-35 tasks, fresh/synthetic plus held-out variants of
  real Hermes work (no public benchmark answers or memorized tasks):
  1. JSON/schema extraction from messy tool/log text (schema + exact-value)
  2. Classification/tagging (macro-F1, per-label errors)
  3. Long-context needle/fact retrieval at 8k/32k/64k/128k (exact keys)
  4. Small code edit/bug fix in a temp repo (hidden unit tests)
  5. Tool-call sequence with mock tools (valid OpenAI tool calls, arguments,
     final answer; tests actual bridge tool-call compatibility)
  6. Short summarization/rewrite against hidden rubric (facts retained,
     contradictions/hallucination flags; rubric judge + human spot-check)
- Also a fan-out bundle: 32 independent microtasks dispatched at once;
  measure wall time for all 32 correct vs 2 strong subagents.
- Phase 0 pilot: 20 tasks, tune harness/verifiers, then freeze task set.

Stage 2 — Hermes end-to-end (only after stage 1):
- 20-40 real delegate_task prompts in a throwaway repo/workspace that need
  file reads, a patch, tests, and a final summary; hidden tests grade it.
- Arms A/C/D/F only; measure actual Hermes overhead, tool-call parsing,
  compaction, and orchestrator review/edit cost.

## Metrics (per task, per arm)

- Primary: verified_success (0/1 strict verifier; per-category pass rate).
- Quality: partial/F1/field matches; hallucination/critical-error rate;
  invalid tool-call/format rate; truncation and context-overflow rate.
- Time: end-to-end wall time dispatch -> accepted result, p50/p90; tasks/min
  per category; TTFT separately; queue + prefix-cache cold/hot runs reported
  separately.
- Cost: worker input/output tokens; orchestrator input/output tokens; strong
  API tokens in USD if available; GPU-seconds/task; cost per verified success.
- Repair burden: orchestrator time/tokens spent checking/fixing worker
  output; fraction accepted without edit; fraction requiring retry/reject.
- Reliability: runner crash/500/timeout rate; token/round / acceptance stats
  where visible; report errors separately from quality.

Do not hide a quality gap behind aggregate tokens/s. Report the Pareto front:
success rate vs p50 wall time vs cost per success for each arm/category.

## Controls / fairness

- Pre-register task prompts, verifiers, max_tokens, temperature, tool list,
  retry cap (1 retry), and stopping rule; freeze before running.
- Greedy/deterministic where possible; 3 repeats/seeds for sampled models;
  report paired per-task deltas and bootstrap CIs.
- Randomized arm order; run arms sequentially (no GPU/model contention
  across arms); same prefix-cache state; record warm vs cold.
- Equal work per arm. For strong-2, split tasks between the 2 subagents; for
  lfm3-16, one task per worker (or queue if >16). If testing throughput,
  send all tasks at once; if testing latency, one task; if testing budget,
  cap total worker+orchestrator tokens to the same value.
- Exclude harness-time model-cache priming; include all model calls, queue,
  prefill, and orchestrator review. Pin model versions/build/config
  (context, FEAT_Q8, KVQ4_DIRECT, max_tokens).
- Disable human help mid-run; log every tool call/verifier result; keep raw
  outputs for audit. Do not use the benchmark's own judge answer as prompt.

## Decision rule (pre-registered)

Per category, LFM3 swarm is preferred only if:
- verified success is within 5 percentage points of the best strong arm
  (non-inferiority), AND
- p50 wall time is at least 2x faster or cost per verified success is at
  least 3x cheaper, with the other not >20% worse.
If success gap >10 points, route to strong. Between 5-10 points, use hybrid
or keep strong until a follow-up. A single overall winner is less useful
than this per-category routing table.

## Harness layout

  /home/neil/share/lfm3-bench/
    DESIGN.md
    tasks.jsonl        # id, category, prompt/context, tools, max_tokens, verifier, budget
    runner.py          # arms, concurrency, fresh Hermes sessions/delegate_task or HTTP worker loop
    verifiers/         # code tests, schemas, exact-match, tool-call validators
    report.py          # paired bootstrap, category table, Pareto/decision output
    results/           # raw JSONL + config snapshots (no secrets)

Run with the merged/build under test, not the stale 8097 bridge; include the
toolcall-enabled bridge for tool-calling tasks. Do not use BetterBench for
this: BetterBench measures decode/token throughput; this measures completed
verified work.
