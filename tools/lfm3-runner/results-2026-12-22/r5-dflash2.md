# w5-dflash2: Official Liquid LFM3-1.7B-DFlash2 drafter (block16 + selector lattice) on m14

Date: 2026-12-22. Scope: revive the official `LiquidAI/LFM3-1.7B-DFlash2` drafter lane on the
current mixed target `lfm3-1.7b-sub-m14`, measure real acceptance / tok/s vs the current Lottolabs
LD drafter, inspect the selector lattice for top-k/tree potential, and decide whether DFlash2 can
unlock single-stream 2,000 tok/s.

## TL;DR / verdict

* The legacy DFlash2 branch **still compiles and runs inside canonical `lfm3_mix.cu`** via `SPEC=1`;
  it shares the m14 mixed loader (`groups.txt`=14) and needed no model-format conversion. It ran
  end-to-end on m14 with both the int4 drafter (175 MB) and the BF16 drafter (647 MB); DFlash2
  output matches plain decode exactly on planets128 (and DFlash2==LDSPEC on 6/9 prompts; see
  token-correctness caveats below).
* Moving the target from the old GPTQ-int4 (PPL 19.59) to m14 (PPL 18.066) improved the official
  DFlash2 drafter a lot: prose128 acc/round went **0.59-0.82 -> 1.29** (int4) and **1.89** (BF16).
* But **official DFlash2 does NOT beat the current Lottolabs LD drafter on m14**:
  * Tree-agent gen-256 9-prompt suite (replicated; our Lottolabs mean 2.489 vs their 2.488):
    equal-prompt mean tok/round DFlash2 int4 **2.159** / BF16 **2.348** / Lottolabs **2.489**;
    weighted-scaled to the 2.29 baseline: **1.99 / 2.16 / 2.29**. DFlash2 is 13% (int4) / 6% (BF16)
    below Lottolabs on the headline metric.
  * Mixed-gen 9-prompt raw suite, token-weighted: DFlash2 int4 **2.331**, BF16 **2.514**,
    Lottolabs 2.469 (equal-prompt 2.482 / 2.698 / 2.723) — BF16 reaches parity on this mix, never
    a win, at 2.95x drafter bytes and 2.94x round time.
* Speed in the legacy branch is far behind: **5.00 ms/round (int4) / 6.62 ms/round (BF16)** vs
  **2.25 ms/round** for LD int4. Mean tok/s 494 / 407 vs 1,210. Even with a perfect kernel rewrite
  the byte floor is 1.78 ms (int4) / 2.33 ms (BF16), vs 1.61 ms for LD int4.
* Selector lattice exists and works: `k_topk16_rows` gives top-16 unary candidates per slot, the
  gate GEMM + BF16 codebook walk re-ranks them. Lattice re-ranking lifts depth-1 top-1 coverage from
  40.8% (unary) to 54.3% (int4; BF16 41.9% -> 55.7%). Top-16 candidate coverage at depth 1 is 81.6%
  (int4) / 83.3% (BF16), and stays ~75-86% at depths 2-8. It **can emit alternatives** trivially.
* Tree potential is modest: a 15-node tree (best symmetric shape = two top-2 spines depth 7, 14
  nodes + anchor = 15 verify rows) projects **2.60 tok/round (int4) / 2.75 (BF16)** vs linear
  2.34 / 2.53 -> only **+9-11%**. This is the same order as the Lottolabs 8-row tree spike (+6.5%).
* **2,000 single-stream is NOT reachable with DFlash2 on m14.**
  * m14 target + DFlash2 int4 + draft head = **1.553 GB/round** -> 1.785 ms at 870 GB/s; 2,000 needs
    **3.57 tok/round**. Linear 2.33, best tree ~2.60. Ceiling ~1,455 tok/s at a perfect round.
  * BF16 drafter: **2.025 GB/round** -> 2.33 ms floor; needs **4.66 tok/round**, ceiling ~1,180.
  * At the measured legacy round (5.00 / 6.62 ms) it is 466 / 380 tok/s.
* **Recommendation: keep Lottolabs LD as the primary drafter; do NOT revive DFlash2 as primary and
  do NOT build a tree verifier for it.** The only unique asset is the selector top-16 candidate
  set/lattice; on m14 its candidate quality is not better than Lottolabs' top-k logits (depth-1
  top-1 54-56% vs Lottolabs 68% unconditional on its tree scan), and its residual 2.5 tok/round is
  too low for the tree math to reach 3.0-3.5, let alone 3.57-4.66. If a DFlash2 use case ever
  appears, it is a code-domain acceptance win (code128 2.56 int4 / 3.12 BF16 vs LD 2.37), but the
  current round cost makes it a net loss in tok/s.

## 1. How to run (reproduced)

Source/binary live in VII `/home/neil/share/lfm3-runner/w5/dflash2/` and VIII
`/home/neil/qengine-src-w5/dflash2/`. Canonical files were NOT edited.

* Legacy branch location: `lfm3_mix.cu` (generated from `lfm3_ld.cu`/`lfm3_spec.cu`) contains both
  `if (getenv("SPEC"))` (DFlash2, block 16) and `if (getenv("LDSPEC"))` (Lottolabs, block 8).
  `SPEC=1` on the canonical `lfm3-mix` binary should already work; our copy adds statistics only.
* Build (VIII, 21 s):
  ```
  cd /home/neil/qengine-src-w5/dflash2
  nvcc -O2 -std=c++17 -arch=sm_86 -I /home/neil/qengine-src/src \
       lfm3_mix.cu /home/neil/qengine-src/src/common/load_safetensors.cpp \
       -o lfm3-mix-dfl -ldl
  ```
* DFlash2 int4 drafter (default `DFL_DIR=/mnt/nvme/lfm3-lab/lfm3-1.7b-dflash2-qe-int4`):
  ```
  flock /tmp/lfm3-gpu1.lock bash -lc 'CUDA_VISIBLE_DEVICES=1 SPEC=1 SPECGEMV=1 SPECTIME=1 \
    QE_GEMM_H16=0 QE_PREFILL_INT8=0 QE_GEMM_TUNE=0 \
    ./lfm3-mix-dfl /mnt/nvme/lfm3-lab/lfm3-1.7b-sub-m14 \
    /home/neil/qengine-src/libqengine.so 128 <ids>'
  ```
* DFlash2 BF16 drafter: add `DFL_BF16=1` (weights from
  `/mnt/nvme/lfm3-lab/models/dflash2-bf16/model.safetensors`; codebooks always come from this BF16
  file; the draft/verify logits still use m14's W4 lm_head).
* Lottolabs baseline (current canonical binary):
  ```
  flock /tmp/lfm3-gpu1.lock bash -lc 'CUDA_VISIBLE_DEVICES=1 LDSPEC=1 LD_INT4=1 LD_GEMV16=1 \
    LDTIME=1 QE_GEMM_H16=0 QE_PREFILL_INT8=0 QE_GEMM_TUNE=0 \
    /home/neil/qengine-src/lfm3-mix /mnt/nvme/lfm3-lab/lfm3-1.7b-sub-m14 \
    /home/neil/qengine-src/libqengine.so 128 <ids>'
  ```
  (`LD_INT4=1` is the 2.25 ms/round config; without it canonical uses the BF16 Lottolabs drafter
  and rounds at 4.1 ms.)
* Prompt files: raw prompt ids from `/home/neil/qengine-src-w5/accept/prompts/*.raw.ids`
  (`ids_prose`, `ids_code`, `ids_math`, `ids_json_users`, `json_planets`, `list_birds`,
  `prose_photosynth`); local copies of the main ones are in `w5/dflash2/ids_*.txt`.
* Reproduce the 9x3 suite: `bash run_suite.sh` on VIII (logs in `logs/`); extra gen256 prompt suite
  `bash run_suite2.sh` (logs in `logs2/`). Each job is individually wrapped in the shared GPU lock.
* Instrumentation added to the private `lfm3_mix.cu` (no effect on tokens/timing):
  `SPEC_HIST` (n_acc histogram) and `SPEC_COV` per-depth unary/lattice top-k coverage; also exposes
  `h_ids/h_vals/h_gate` for analysis. Build binary size 3,550,968 B; source diff is only the stats
  block in `dfl_select` + SPEC loop.

## 2. Acceptance and speed on m14 (same prompts, same target)

Target `/mnt/nvme/lfm3-lab/lfm3-1.7b-sub-m14` (PPL 18.066), GPU1 3080 Ti, greedy, gen as shown.
`tok/r` = generated tokens / rounds (`gen/rounds`, includes the +1 base token per round).
DFlash2 arms: `SPEC=1 SPECGEMV=1` (int4) and `+ DFL_BF16=1` (BF16). LD arm: adaptive K, `LD_INT4=1`.

| prompt | gen | DFlash2 int4 tok/s | tok/r | DFlash2 BF16 tok/s | tok/r | Lottolabs int4 tok/s | tok/r |
|---|---:|---:|---:|---:|---:|---:|---:|
| prose128 (heat loop) | 128 | 481.5 | 2.29 | 441.6 | 2.78 | 1130.3 | 2.51 |
| prose256 | 256 | 638.8 | 3.05 | 570.7 | 3.82 | 1346.7 | 3.08 |
| code128 | 128 | 475.3 | 2.56 | 468.5 | 3.12 | 1070.8 | 2.37 |
| math128 | 128 | 477.8 | 2.51 | 381.3 | 2.51 | 1204.8 | 2.72 |
| jsusers128 | 128 | 709.3 | 3.76 | 545.6 | 3.76 | 2042.6 | 4.57 |
| jsusers256 | 256 | 590.7 | 2.98 | 413.9 | 2.81 | 1712.9 | 3.94 |
| photo256 | 256 | 343.0 | 1.71 | 278.8 | 1.84 | 740.7 | 1.67 |
| planets128 | 128 | 386.2 | 1.88 | 297.9 | 1.97 | 861.3 | 1.91 |
| birds128 | 128 | 343.0 | 1.60 | 260.1 | 1.66 | 782.8 | 1.73 |
| **weighted (sum gen / sum rounds)** | 1536 | — | **2.331** | — | **2.514** | — | **2.469** |
| **equal-prompt mean tok/r** | — | — | 2.482 | — | 2.698 | — | 2.723 |
| **mean ms/round** | — | — | 5.00 | — | 6.62 | — | 2.25 |
| **mean tok/s (9 prompts)** | — | 494.0 | — | 406.5 | — | 1210.3 | — |
| **rounds / acc-per-round** | — | 659 / 1.338 | — | 611 / 1.538 | — | 622 / 1.479 | — |

* Acceptance histograms (n_acc = 0..15, summed over the 9 prompts):
  * DFlash2 int4: `[301, 164, 69, 49, 24, 19, 13, 12, 2, 0, 2, 4, 0, 0, 0, 0]` (max 11 accepted;
    46% of rounds accept 0).
  * DFlash2 BF16: `[271, 145, 69, 43, 19, 23, 10, 9, 12, 0, 3, 1, 1, 5, 0, 0]` (max 13 accepted).
  * Lottolabs int4 (K<=6 adaptive): `[251, 141, 88, 53, 29, 32, 28, 0]` (sum 622 rounds).
* Same-prompt LD numbers match the canonical lane records (within run noise): prose256 1347 vs
  1372, jsusers128 2043 vs 2009, code128 1071 vs 1068, math128 1205 vs 1226, photo256 741 vs 740.
* Precision gap: BF16 DFlash2 is **+8%** token-weighted vs int4 (2.514 vs 2.331), driven by prose
  (+21%) and code (+22%); on jsusers128/math128 they are identical. Quantizing the drafter costs
  the most on free prose, least on structured text. The drafter int4 quant is plain RTN g128 with
  clip search (`dfl_quant.py`), not GPTQ; a better int4 recipe could capture part of the BF16 gap
  at 175 MB, but not the round-time gap.
* Round timing (mean over 9 prompts, `SPECTIME`):
  * DFlash2 int4: draft(+topk+select) **2.29**, save 0.08, verify(T=16) **2.31**, encode 0.15,
    total **5.00** ms (misc ~0.17).
  * DFlash2 BF16: draft 3.59, save 0.08, verify 2.31, encode 0.48, total 6.62 ms.
  * Lottolabs int4: draft ~0.01 (overlapped/hidden in attribution), verify 2.23, total 2.25 ms.
* Old-target sanity: on the old GPTQ int4 target the old lane measured 0.59-0.82 acc/round; m14
  raises DFlash2 int4 to 1.34 and BF16 to 1.54 acc/round. The target-trajectory fix mattered, but
  Lottolabs also benefits and stays equal/better on the weighted domain mix.

### 2b. Tree-agent gen-256 9-prompt suite (headline weighted-scaled comparison)

To compare against the tree agent's "weighted 2.29 tok/round" baseline (`w5/tree/RESULTS.md`), we
ran the same 9-prompt gen-256 prompt set (ids_prose, prose_photosynth, p1, p2, json_planets,
list_birds, ids_math, ids_code, ids_json_users; p1/p2 from `w2/accept/{p1,p2}.ids`). Our measured
Lottolabs adaptive mean is 2.489 tok/round, matching their 2.488 — the suite is replicated.

| prompt (gen256) | DFlash2 int4 tok/r | DFlash2 BF16 tok/r | Lottolabs int4 tok/r | tok/s i4 / bf16 / LD |
|---|---:|---:|---:|---:|
| prose256 | 3.05 | 3.82 | 3.08 | 639 / 571 / 1347 |
| photo256 | 1.71 | 1.84 | 1.67 | 343 / 279 / 741 |
| code256 | 2.51 | 2.84 | 2.69 | 492 / 421 / 1199 |
| math256 | 2.25 | 2.27 | 2.42 | 444 / 338 / 1082 |
| jsusers256 | 2.98 | 2.81 | 3.94 | 591 / 414 / 1713 |
| planets256 | 1.97 | 2.17 | 2.35 | 394 / 324 / 1058 |
| birds256 | 1.54 | 1.64 | 1.92 | 317 / 247 / 867 |
| p1_256 | 1.64 | 1.86 | 2.44 | 348 / 282 / 1100 |
| p2_256 | 1.79 | 1.88 | 1.88 | 249 / 287 / 846 |
| **equal-prompt mean** | **2.159** | **2.348** | **2.489** | mean tok/s 424 / 351 / 1106 |
| **weighted-scaled to 2.29*** | **1.99** | **2.16** | **2.29** | mean ms/round 5.19 / 6.67 / 2.25 |
| token-weighted mean | 2.037 | 2.198 | 2.339 | rounds 1131 / 1048 / 985 |

\* weighted-scaled = (this suite's mean tok/r / 2.488) * 2.29, the tree agent's convention; using
our replicated LD mean 2.489 gives the same numbers.

Direct answer to the headline question: **No — DFlash2 int4 scores 1.99 and BF16 scores 2.16
against the Lottolabs weighted baseline of 2.29 on the same 9-prompt gen-256 suite.** DFlash2 BF16
wins on prose256 (3.82 vs 3.08) and both DFlash2 arms win photo256 (1.71/1.84 vs 1.67); int4 prose
is essentially tied (3.05 vs 3.08) and every other cell loses, most heavily on JSON users, p1/p2
and code. Gen256 DFlash2 vs LD token outputs matched on 5/9 (prose256, code256, math256,
jsusers256, p1_256) and diverged at near-tie flips on planets256 (t22), birds256 (t7), p2_256
(t13) and photo256 (t200); the mixed-gen suite had the same 6/9 match pattern.

## 3. Token correctness / trajectory caveats

* DFlash2 int4 and DFlash2 BF16 produce **identical token sequences on all 9 prompts** (combined
  output md5 2367a7a4e1535e76b9fe8a3ffd6c231d for both) — instrumentation and precision arm are
  token-clean.
* DFlash2 vs Lottolabs LD (`LDSPEC_INT4`) are token-identical on 6/9 prompts (prose128, prose256,
  code128, math128, jsusers128, jsusers256) and diverge on:
  * photo256 at token 200 (56 differing tokens),
  * planets128 at token 22,
  * birds128 at token 25.
  These are greedy near-tie flips from batched-verify FP rounding, not drafter bugs: plain
  `step_f` decode matches DFlash2 exactly on planets128 (0 diffs) and LDSPEC exactly on birds128
  (0 diffs); on prose128/256 DFlash2==LDSPEC and prior lane validation verified LDSPEC==plain, so
  that path is token-clean too. The gen256 replication suite shows the same pattern (DFlash2==LD on
  5/9; diverges on planets/birds/p2/photo at tokens 22/7/13/200). Each arm is valid greedy under
  its own verify batch shape
  (T=16 vs T<=7); on the early-flip prompts (birds256/p2_256) the two arms are on different greedy
  trajectories after the flip, so acceptance on those prompts is a per-arm measurement, not a
  same-trajectory comparison. (All 9 mixed-suite prompts are same-trajectory up to token >=22; the
  other 6 gen256 prompts match exactly.)
* m14's own W4 head is used for both draft logits and verify in both DFlash2 arms; the selector
  codebooks and hidden_projection come from the BF16 original for BF16 arm (int4 for int4 arm).

## 4. Selector lattice: what exists and what it can emit

`dfl_select` in our source (canonical code, unchanged):
1. `k_topk16_rows<<<16,1024>>>` over `D.logits[16][128000]` -> per slot top-16 token ids and unary
   values (`g_top_ids`, `g_top_vals`; copied to host `h_ids/h_vals`).
2. `hidden_projection` [256,2048] applied to `D.hout` -> gate [16][256] (`D.selgate`).
3. CPU walk over slots 1..15: `prev = anchor` for slot 1 else the previous slot's chosen id;
   `score_k = unary_k + succ[cand_k] . (pred[prev] * gate[slot])`; chosen draft = argmax. Pred/succ
   codebooks are BF16 [128000,256] read from the original BF16 safetensors (host memory; never
   quantized).
4. `dv[1..15]` goes to the T=16 verify batch; accept longest prefix, correction token, rollback
   via KV save/restore + conv gf-log replay.

It can emit alternative branch candidates with no kernel changes: `h_ids[i][0..15]`, `h_vals`, and
`h_gate` are already on host every round; our instrumentation reads them directly. A tree mode
only needs to return a node list `(token, parent, depth, score)` instead of one `dv[i]` per depth.

### Candidate coverage on m14 (measured, not simulated)

Pooled over the 9-prompt suite; depth d stats are conditional on the true path having reached depth
d (valid samples n). `unary` = rank in the top-16 logits list; `lattice` = rank after the selector
re-rank under the true previous token. `top16` is the same set for both (candidate membership).

DFlash2 int4 (n at depth 1 = 659):
| depth | n | lattice top1 | top2 | top4 | top8 | top16 | unary top1 | top2 | top4 | top16 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 659 | 54.3% | 66.8% | 74.2% | 80.3% | 81.6% | 40.8% | 52.0% | 62.2% | 81.6% |
| 2 | 358 | 54.2% | 65.9% | 75.7% | 82.1% | 83.5% | 35.2% | 46.1% | 59.5% | 83.5% |
| 3 | 194 | 64.4% | 75.3% | 80.9% | 82.5% | 82.5% | 40.2% | 51.6% | 65.4% | 82.5% |
| 4 | 125 | 60.8% | 68.0% | 75.2% | 76.8% | 77.6% | 36.8% | 48.0% | 56.0% | 77.6% |
| 5 | 76 | 68.4% | 76.3% | 84.2% | 85.5% | 85.5% | 26.3% | 46.0% | 60.5% | 85.5% |
| 6 | 52 | 63.5% | 71.2% | 73.1% | 75.0% | 75.0% | 36.5% | 51.9% | 65.4% | 75.0% |
| 7 | 33 | 60.6% | 66.7% | 72.7% | 72.7% | 72.7% | 18.2% | 33.3% | 57.6% | 72.7% |
| 8 | 20 | 40.0% | 60.0% | 65.0% | 65.0% | 65.0% | 20.0% | 35.0% | 55.0% | 65.0% |

DFlash2 BF16 (n at depth 1 = 611): lattice top1/top2/top4/top16:
d1 55.7/67.6/76.4/83.3; d2 57.3/70.3/80.0/85.6; d3 64.6/75.4/78.5/81.0;
d4 65.9/70.6/82.5/85.7; d5 77.1/81.9/90.4/91.6; d6 64.1/71.9/81.2/81.2;
d7 75.6/90.2/90.2/90.2; d8 71.0/90.3/93.6/93.6. Unary top1 at d1 41.9%.

Key points:
* The lattice re-rank is real and valuable: +13.5 pts top-1 at depth 1 (int4) and +14-25 pts at
  deeper depths; top-1 lattice == actual accepted-node rate conditional on reaching the depth
  (our `pick`/`sel` columns match exactly, validating the stats).
* The top-16 candidate set contains the target token 81.6% (d1) and 75-86% (d2-8) of the time;
  top-2 lattice covers 66.8% at d1, top-4 74.2%. On the same target, Lottolabs' scan (tree agent,
  9 prompts x 249 positions) had depth-1 top-1 68.4% / top-2 77.6% / top-16 91.8% — Lottolabs
  candidate quality is higher on depth 1, so DFlash2's lattice is not a tree-quality advantage here.

### Tree feasibility and projected gain

From the pooled conditional coverage, projected accepted tokens per round for 16-row verify
(anchor + 15 nodes):
* linear spine (current single path): int4 **2.339** / BF16 **2.530** tok/round — matches measured
  2.331 / 2.514, so the coverage model is calibrated.
* best symmetric 15-node tree = two spines (top-2 at depth 1, then top-1 spine to depth 7 each;
  14 nodes + anchor): int4 **2.600** / BF16 **2.749** tok/round (+11% / +9% over linear).
* spine + top-2 leaf at d1 (15 nodes): 2.463 / 2.650; spine14 + top-4 leaf: 2.538 / 2.728;
  4 spines depth3: 2.403 / 2.486. Exhaustive branching-factor search over 15 nodes picks the two-
  spine depth-7 shape; no 15-node shape exceeds ~2.60 / ~2.75.
* Even optimistic unlimited branching at early depths cannot reach 3.0-3.5 with these conditional
  probabilities (top-2 at d1 only buys +12.6 pts absolute; deeper branching is worth less because
  arrival probability drops). These projections are calibrated on the linear path (2.339/2.530
  vs measured 2.331/2.514) but are approximate for trees: p_d is measured conditional on the
  linear path reaching depth d, and the second spine assumes the same conditional coverage under
  an alternative parent; the real tree gain could be slightly lower. Re-anchored/conditional
  drafting would improve candidate quality but costs one drafter forward per anchor (DFlash2 draft
  forward currently 2.3 ms; even optimized Lottolabs forwards cost ~0.35 ms and lost).
* **Concrete patch needs for a tree mode in our verifier** (not implemented):
  1. Draft side: expose `h_ids/h_vals/h_gate` (done in our copy) and build a node list with
     `(token, parent, depth, lattice_score)`; node positions = `ctx_len + depth(node)`.
  2. Verify input/positions: replace the linear `vt[16]` + `p0d + t` assumption with a per-node
     position array in `k_attn_prep_batch` / `k_attn_mma` / rope; current kernels derive pos =
     p0 + row index.
  3. Attention mask: `k_attn_mma<false>` currently applies a causal mask over T rows; tree rows at
     the same depth are siblings and must not attend to each other, and each row may attend only to
     its ancestors (plus target context). Needs an ancestor-mask matrix (or parent array) baked into
     the attention kernel.
  4. Convs: 13 target conv layers run `k_conv_small` / `k_conv_par` as a linear recurrence over
     rows and write one state; a tree needs per-node conv input (parent state + row) and a
     path-aware state commit/rollback. This is the hardest part; `k_conv_small` assumes row t
     follows row t-1.
  5. KV cache: verify currently writes row t to KV slot `p0 + t` (mod ring). Siblings at the same
     depth collide. Need unique scratch KV slots per node during verify, then scatter/commit only
     the accepted path into positional slots; `spec_save_state/spec_restore_state` need path-aware
     keep/rollback (ring mask by absolute pos).
  6. Accept logic: walk the tree from the anchor, accept the longest target-matching prefix along
     the chosen path; correction token = argmax at first mismatch; bonus at full path match.
  7. Selector/CPU cost: lattice ranking for each node uses top-16 candidates; for 15 nodes it is
     ~15*16*256 host ops/round, negligible (<0.05 ms), but candidate top-k kernel currently 16
     blocks x 16 passes over 128k is slow (part of the 2.29 ms draft).
* Projected speed with a tree at perfect bandwidth (m14 target + int4 drafter+head 1.553 GB/round
  at 870 GB/s = 1.785 ms): 2.60 tok/r -> ~1,455 tok/s mean ceiling; BF16 2.75 at 2.33 ms floor ->
  ~1,180. Neither is 2,000, and both are below the current LD lane's physical ceiling
  (2.469 tok/r at 1.615 ms = 1,529 mean; LD projected 1,415 weighted-scaled at floor).

## 5. Why single-stream 2,000 is not live with DFlash2

* Single-stream target: 2,000 tok/s at 870 GB/s real ceiling needs **<= 0.435 GB/token**.
* DFlash2 int4 bytes/round = target verify 1.247 GB + drafter 0.175 GB + shared W4 lm_head read for
  draft logits 0.131 GB = **1.553 GB/round** -> 1.785 ms floor at 870 GB/s.
  * At floor: 2,000 needs 3.57 tok/round; linear 2.33, best tree 2.60 -> ceiling 1,455 tok/s.
  * At measured 5.00 ms round: 2,000 needs 10.0 tok/round; measured 2.33 -> 466 tok/s.
* DFlash2 BF16 bytes/round = 1.247 + 0.647 + 0.131 = **2.025 GB/round** -> 2.33 ms floor; needs
  4.66 tok/round; linear 2.51, tree 2.75 -> ceiling ~1,180 tok/s.
* Lottolabs LD int4 remains the better drafter: 1.405 GB/round, 1.615 ms floor, 2.469 token-
  weighted tok/round on our 9 prompts (2.488 mean on the tree agent's gen-256 9-prompt suite,
  weighted-scaled 2.29). DFlash2 would need either (a) a drafter with top-1 coverage ~68%+ at depth
  1 and much flatter depth decay (2.5-3.0 tok/round more), or (b) re-anchored conditional drafting
  in the same forward (which is a different drafter architecture, not our block-16 forward), plus
  a full kernel rewrite and tree verifier; even then the byte floor caps it below 2,000 at current
  acceptance.

## 6. Recommendation

* **Keep Lottolabs LD (int4, adaptive K) as the primary drafter.** On m14 it beats official
  DFlash2 on the replicated gen-256 weighted-scaled suite (2.29 vs 1.99 int4 / 2.16 BF16) and
  matches or beats it on the mixed-gen suite (equal-prompt 2.723 vs 2.482 / 2.698), while being
  **2.2x faster per round** (2.25 vs 5.00 ms) with 1.405 vs 1.553 GB/round.
* **Do not revive DFlash2 as the primary lane or invest in a tree verifier for it** on the current
  target. Its selector lattice is functional and its top-16 candidates are real, but the measured
  conditional coverage yields at most ~2.60 (int4) / ~2.75 (BF16) tok/round with a 15-node tree,
  below the 3.0-3.5 bar the single-stream 2,000 goal needs (3.57+ at the DFlash2 int4 byte floor),
  and the legacy branch's round is 2.2-2.9x too slow.
* If a future target/drafter changes the math, the cheap next steps would be: (1) GPTQ-quantize
  the DFlash2 drafter to recover the BF16 gap at 175 MB; (2) optimize its draft kernels (top-k +
  m=16 gemv; currently 2.29 ms for 0.306 GB) and verify; (3) only then consider the selector-based
  tree; but none of these close the acceptance gap vs Lottolabs on m14.
* The canonical tree/N=8 Lottolabs path remains the same NO-GO as the tree agent found; DFlash2's
  lattice does not change that conclusion and would require strictly more verifier work.

## 7. Artifacts

Local VII `/home/neil/share/lfm3-runner/w5/dflash2/`:
* `lfm3_mix.cu` — canonical source + stats instrumentation (private copy; canonical untouched)
* `run_suite.sh`, `run_suite2.sh` — benchmark drivers (per-job flock)
* `logs/` — raw logs for all 9x3 suite runs + plain-decode checks (`plain_*.log`)
* `logs2/` — gen256 tree-suite replication logs (27: DFlash2 int4/BF16 + Lottolabs x 9 prompts)
* `ids_*.txt`, `p1.ids`, `p2.ids` — prompt ids used
* `make_ld.py`, `make_mix.py`, `lfm3_spec.cu`, `lfm3_ld.cu`, `ld_block.txt` — copied canonical
  generator sources with local path strings rewritten (not regenerated; no canonical edits)

VIII `/home/neil/qengine-src-w5/dflash2/`:
* `lfm3-mix-dfl` — instrumented binary built from local `lfm3_mix.cu`
* `lfm3_mix.cu`, `run_suite*.sh`, `p1.ids`, `p2.ids`, `logs/`, `logs2/`, `t_*.log`, `plain_*.log`

Env summary: `SPEC=1` (DFlash2 int4), `SPECGEMV=1` (m=16 gemv verify, faster), `DFL_BF16=1`
(BF16 drafter weights), `SPECTIME=1` (per-stage ms), `SPEC_HIST`/`SPEC_COV` printed by our
instrumented build; `DFL_DIR` defaults to the int4 DFlash2 dir; `DFL_BF16_DIR` defaults to the
BF16 original; target model arg is the m14 dir.
