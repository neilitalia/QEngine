# LFM3 subagent quality attribution — rigorous test plan

Question: when an end-to-end task fails or succeeds, is it the model (LFM3 vs
strong), the serving/setup stack (KV4/direct/graphs/tool bridge/prefix/queue),
the swarm topology (1 vs 2 vs 16 workers), or the planner/decomposition?

Do not decide from MMLU/GSM8K/IFEval or token speed. Those measure a model
under a single chat turn. Decide from end-to-end tasks run through the same
Hermes harness with hidden verification and trajectory logs.

## 1. Factorial design

Model axis (same harness, tools, tasks, budgets):
- `L` = LFM3-1.7B (final merged server + tool-call bridge)
- `S` = strong model (DeepSeek / same frontier route as orchestrator)

Topology axis:
- `1` = single worker
- `2` = two workers
- `16` = sixteen workers (same role as Hermes subagents)
Core arms: `L1`, `L16`, `S1`, `S2`. Optional `L2`, `H` (hybrid: L16 first pass,
one strong escalation on failure), and `S16` only if budget permits.

Setup axis:
- `opt` = final merged server (direct attention, graphs, prefix cache,
  FEAT_Q8, tiers, tool calls)
- `base` = known-good pre-optimization stack / unoptimized bridge
Run `L1` and `L16` on both setups. If the model/task result changes, setup is
the culprit; token/PPL checks alone are not enough.

Concurrency axis: same LFM3 model at nact 1/4/8/16 on the same task set. A
task that passes at 1 but fails at 16 points to batching, slot state, queue,
prefix cache, or context limits.

Decomposition axis:
- **Oracle-decomposed**: parent is given a correct subtask split for each
  task (workers still do all the work; orchestrator still aggregates).
- **Autonomous Hermes**: orchestrator must plan/decompose/verify itself.

This separates planner errors from worker-model errors.

## 2. Task suite (broad, behavior-first)

Use public suites as task/grader donors where practical, plus Hermes-specific
tasks. Freeze all prompts, tools, limits, and hidden tests before running.

Six core categories, 20-30 tasks each, stratified easy/medium/hard so strong
models are not at ceiling and LFM3 is not all at floor:
1. Structured extraction/transformation (JSON schema, field exactness, messy
   logs/tool output)
2. Tool/API workflow with mock tools (valid tool calls, side effects, policy
   compliance; borrow BFCL/tau-bench patterns)
3. Small code/repo change with hidden unit tests (borrow easy Terminal-Bench/
   SWE-bench Verified subset; include one-file and small multi-file)
4. Terminal/file operations in a throwaway sandbox (state-checked, not prose)
5. Long-context retrieval/research over provided docs (key facts, citations,
   contradiction detection; 8k/32k/64k)
6. Open-ended synthesis/summarization (hidden fact rubric + human spot-check;
   score claim-level correctness and unsupported claims)

Include a fan-out bundle of 32 independent microtasks for topology testing,
and a small set of real Hermes-derived task prompts cloned into a synthetic
sandbox (never the private answer in the prompt).

## 3. Grader / outcome hierarchy

For every run record:
- `hard_pass`: all hidden tests/schema/state checks pass.
- `partial`: fraction of checks/F1/field accuracy; no "looks good" scoring.
- `hallucination/critical_error`: unsupported claim, unsafe side effect,
  policy violation, invented file/API.
- `usable`: orchestrator did not have to materially rewrite the answer after
  verification; also count repair edits/tokens/time.
- `tool_valid`: tool call parsed and schema-valid; track separately from
  answer correctness.
- `predicted vs accepted`: raw worker output score AND final post-review score.

Open-ended items use a fixed hidden rubric with two blind judges (different
model families if possible) and human adjudication for disagreements; 10% spot
check. No bare MMLU/GSM8K score as the headline.

## 4. Metrics

Per task/arm/category:
- success rate, partial score, hallucination/critical-error rate
- `pass@1` and `pass^k` (k=3-5 repeats) for reliability; for multi-sample
  arms also `pass@16` and whether the orchestrator picked a passing sample
- wall-clock dispatch-to-accepted p50/p90, TTFT p50, overhead by stage
- worker and orchestrator input/output tokens, strong API $, GPU-seconds
- repair burden: orchestrator tokens/time, edits, retries per task
- failures by cause: model error, setup/harness error, planner/swarm error,
  grader ambiguity, timeout/resource error
- throughput at fixed concurrency and at fixed budget (tasks per verified
  minute; cost per verified success)

## 5. Execution sequence

Phase 0 — calibration (30 tasks): 1 strong run and 1 LFM3 run per category;
verify graders, tool bridge, no crashes/timeouts dominating; make sure strong
success lies roughly 40-80% per category. Freeze tasks.

Phase 1 — oracle-decomposed factorial (L1/L16 × opt/base, S1/S2, concurrency
1/4/8/16; 3 repeats): answers model vs setup vs topology with planner held
constant. This is the core experiment.

Phase 2 — autonomous Hermes end-to-end (L16, S1/S2, hybrid; 3 repeats):
compare against oracle-decomposed; if autonomous L16 drops while oracle L16
holds, fix planner/decomposition, not the model.

Phase 3 — shadow/replay: log real Hermes work prompts after deployment and
replay server-side; report drift and category routing.

## 6. Decision/attribution rules

- L1 low and L16 low vs S1/S2 high: **model limitation**.
- L1 good, L16 good with oracle split, autonomous L16 low: **planner/swarm
  decomposition problem**; use stronger orchestrator or smaller/clearer fanout.
- L1 good but L16 lower on same oracle tasks: **serving/concurrency setup**
  problem (queue/slot state/context/cache/tool bridge); debug before launch.
- `opt` lower than `base` for same arm: **setup regression**; quarantine the
  optimization until task parity is restored.
- L16 only matches S1/S2 as best-of-16 with selection: count verifier/oracle
  cost; do not call it equal quality.
- Per-category routing is the result: e.g. L16 for extraction/fanout, S1/S2
  or hybrid for code/planning/long reasoning.

Decision threshold (pre-register): treat L16 as acceptable for a category
only if hard_pass is within 5 points of S1/S2 AND either p50 wall time is at
least 2x lower or cost/verified success is at least 3x lower, with neither
other axis >20% worse. A >10-point deficit is a loss; hybrid or strong wins.

## 7. Release gates

Before using the merged LFM3 stack for these tests:
1. Tool-call bridge unit + real model test passes; no missing tool calls.
2. Same-task parity: opt vs base on a 50-task smoke is not worse than 2
   points, with no setup-error increase.
3. No crashes/500s/timeouts >2% at nact=1 and nact=16.
4. Token/PPL invariant: 18.154 on the fixed file, for the default path.
5. All raw prompts, outputs, tool logs, verifier logs, and model/build
   versions are archived (no secrets); arms randomized and graded blind.
