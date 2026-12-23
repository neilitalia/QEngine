# w4-longattn — long-context attention optimization on r3 (LFM3-1.7B SPEC lane)

Date: 2026-12-22. Base: canonical r3 `55a0c83` (local `/home/neil/share/lfm3-runner/`,
remote binary `/home/neil/qengine-src/lfm3-mix`, md5 baseline build from canonical sources
`lfm3-mix-base`). Work dirs: local `/home/neil/share/lfm3-runner/w4/longattn/`,
remote `/home/neil/qengine-src-w4/longattn/`. Final binary `lfm3-mix-w4`
(local `bin/lfm3-mix-w4`, remote same dir; md5 `2f35241a26c468de3b5e4f2d685d0408`).
Model `/mnt/nvme/lfm3-lab/lfm3-1.7b-sub-m14`, lib `/home/neil/qengine-src/libqengine.so`,
flags `LDSPEC=1 LD_GEMV16=1 LD_INT4=1 QE_GEMM_H16=0 QE_PREFILL_INT8=0 QE_GEMM_TUNE=0`,
GPU VIII GPU1 only (`CUDA_VISIBLE_DEVICES=1`), every GPU run under
`flock /tmp/lfm3-gpu1.lock`. All numbers below are real runs; raw logs in `logs/`
(remote same dir) and `batch_b.out`/`batch_c.out`.

## TL;DR

Both optimized kernels are **bitwise identical to canonical** at kernel level (standalone
A/B probe `ndiff=0` across T=2..8, full/sliding, ctx 128..2048 incl. all ring offsets/wraps),
and token/logit identical in the full runner (`SPEC_GEN` md5 identical on all prompts,
`LDDUMP` md5 identical, PPL identical).

At ctx 1800 (p1800_story, adaptive default, gen64):
- **verify attention: 0.664 -> 0.394 ms** (LDPPROF K4; K5 0.669 -> 0.397; **-41%**; target <=0.40 hit)
- **draft attention: 0.336 -> 0.216 ms** (3 layers 112.0 -> 71.9 us; **-36%**; target <=0.25 hit)
- **graphed round: 3.071 -> 2.679 ms/round** (15 rounds, 1389.5 -> 1592.4 tok/s, **-12.8%**);
  LDTIME verify component 3.055 -> 2.662 ms; K=4 fixed: 3.143 -> 2.656 ms (-15.5%).
- ctx 1024: 2.804 -> 2.497 ms/round (-11.0%); ctx 512: 2.498 -> 2.374 (-5.0%);
  ctx 64: 2.260 -> 2.199 (-2.7%); ctx 2048 gen32: 3.175 -> 2.738 (-13.8%).
- All generated tokens identical to baseline on p64/p512/p1024/p1800_story/p2048,
  boundaries p250,p255,p256,p257,p500,p511,p512,p513 (gen16), LDK=4 and LD_NOGRAPH;
  `LDDUMP` p64 gen8 md5 `6a2f82829b3690182c8f52ed62a88473` both;
  PPL chunk2048 both `mean_nll=2.70642 ppl=14.976`.

## 1. Profile at ctx 1800 (baseline r3)

### 1a. Stage split (`LDPPROF=1`, one ungraphed `pref_chunk`, p1800_story, 169 stages)
Baseline same-run (batch_b): K4 total 2.929 ms, attn 0.664 ms (11 layers, avg 60.4 us);
K5 total 2.957 ms, attn 0.669 ms (avg 60.8 us). GEMM stages are ctx-independent:
gemm_w2 0.561/0.564, gemm_w13 0.546/0.555, gemm_inproj 0.255/0.258, post 0.199/0.203,
gemm_qkvg 0.129/0.130, gemm_outproj 0.120/0.124, gemm_op 0.105/0.107, conv 0.064/0.061,
embed 0.022. (Same as w3.)

Layer kinds: 6 full-attn (kind 1, layers 2,6,10,14,18,22) and 5 sliding (kind 2, ring 512,
window 256, layers 4,8,12,16,20); 13 conv layers. Standalone kernel probe (below) confirms
only full layers grow with ctx: at ctx 1800 full = 78.3 us/layer (6x = 470 us), sliding =
21.0 us/layer constant (5x = 105 us), sum 575 us ~ LDPPROF 0.664 minus event/cold-cache
overhead (~90 us). At ctx 128 both are 9.7 us/layer (11x = 107 us ~ LDPPROF 0.135).
So the growing verify attention cost is ~all 6 full layers.

### 1b. Standalone kernel probes (real cache layout/dims, dense random cache)
Probe sources: `probe_verify.cu` (exact `k_attn_mma<true>` copy), `probe_draft.cu`
(exact `k_ld_attn2s<4,8>` copy); grid 16x256 (verify) / 32x256 (draft), T=5 verify, T=8 draft,
300 launches after 30 warmups. GB/s is logical bytes (all blocks) / unique KV bytes:

`k_attn_mma<true>` baseline, kind=1 full (S=8192), T=5:
| ctx | nkeys | us | logical GB/s | unique GB/s |
|---|---|---|---|---|
| 128 | 128 | 9.67 | 108.4 | 27.1 |
| 256 | 256 | 14.80 | 141.7 | 35.4 |
| 512 | 512 | 25.08 | 167.3 | 41.8 |
| 1024 | 1024 | 45.74 | 183.4 | 45.9 |
| 1800 | 1800 | 78.34 | 188.2 | 47.1 |
| 2048 | 2048 | 86.85 | 193.2 | 48.3 |

`k_attn_mma<true>` baseline, kind=2 sliding (S=512, nkeys saturates at 260 for ctx>=260):
9.66 us @128, 14.90 @256, 16.92 @260, 21.00 @512+, 101.4 logical GB/s (25.4 unique) @260.

`k_ld_attn2s<4,8>` baseline (T=8, nkeys=min(a,2048)+8):
| a | nkeys | us | logical GB/s | unique GB/s |
|---|---|---|---|---|
| 128 | 136 | 11.21 | 198.8 | 24.9 |
| 256 | 264 | 18.03 | 239.9 | 30.0 |
| 512 | 520 | 31.77 | 268.2 | 33.5 |
| 1024 | 1032 | 59.20 | 285.6 | 35.7 |
| 1800 | 1808 | 100.56 | 294.6 | 36.8 |
| 2048 | 2056 | 114.03 | 295.4 | 36.9 |
| 3000 | 2056 | 113.99 | 295.5 | 36.9 |

Within-run A/B probe later measured baseline draft 106.3 us @1800 (GPU-state variance ~5-10%).
Peak HBM is ~912 GB/s on the 3080 Ti; logical 190-295 GB/s is far from bandwidth saturation.

### 1c. Why GQA K/V sharing alone is not a win here (honest negative)
Grid scaling of the baseline verify kernel (`probe_verify_grid.cu`, ctx 1800 full T=5):
grid 16 = 78.31 us, grid 8 = 78.18, grid 4 = 77.66, grid 2 = 77.07 us. Wall time equals
the single-block critical path; SM count/bandwidth contention is negligible (16 blocks on
80 SMs). The 4x K/V redundancy is logical traffic across blocks, but the kernel is
per-block latency/instruction bound, not DRAM bound. Packing 4 Q heads into one block
keeps the per-block K/V bytes/tiles identical (still one KV head's tile per 64 keys) while
the m16 tile rows are already occupied (head rows share the wasted m16 rows only for the
second head, and softmax rows double); fewer blocks do not shorten the critical path.
Same for draft (`<4,8>` config sweep in w3 already showed `<4,8>` optimal; 8 blocks/kvh
redundant reads are served by L2 and per-block serial chunks dominate). Split-K with
cross-block combine would cut per-block chunks (parallelism) and traffic, but breaks
bitwise reduction order; not needed to hit the targets and not attempted.
What actually dominates per-block time (clock64 breakdown in block 0, thread 0):

Verify baseline kind1 @2048 (32 chunks): prologue 3555 cycles; per 64-key chunk:
K/V load 2149, score 1124, softmax 766, PV 895 (sum 4934; total 161,511 cycles).
Wait: K load is dim-major cache scatter + 32 scalar shared bf16 stores/thread, PV/score
use 2-4 shared loads per mma, softmax is warp-per-row expf+shuffles, and loads are not
overlapped with compute. Verify sliding @260: load 3402 (ring funnel-shift path),
score 1357, softmax 737, PV 918 (sum 6415/chunk).

Draft baseline @2056 (65 chunks): prologue 2398 cycles; per 32-key chunk: staging 1160
(8 warps load 16 KB, convert bf16->float, store 32 KB float to shared), score ~960,
softmax 500, value 650 (sum 3271; total 215,066 cycles). Shared float tiles double both
staging stores and score/value shared reads.

## 2. Implementation (all bitwise-identical arithmetic)

### 2a. Verify `k_attn_small<KIND>` (replaces `k_attn_mma<true>` call for T<=8; old kept; `LDOLDATTN=1` reverts)
- **K shared tile transposed** to `[dim][64 keys]` with 16B-chunk XOR swizzle
  `pchunk = (key>>3) ^ (dim&7)`: global K cache is dim-major (`[dim][slot]`), so the
  16B-per-dim/8-key load is now written with a single `uint4` shared store (was 32 scattered
  bf16 stores/thread). Swizzle keeps every `ldmatrix` 8-row group bank-conflict-free.
- **V shared tile** stays `[key][dim]` but 128-dim rows with chunk XOR swizzle
  `(dim>>3)^(key&7)` (16 KB instead of 17.4 KB padded, conflict-free).
- **`ldmatrix` operand loads**: Q A-fragments preloaded once into 32 registers with
  `ldmatrix.x4` (no qs shared reads in loop); score K B via `ldmatrix.x2.trans`; PV
  pmat A via `ldmatrix.x4`; PV V B via two `ldmatrix.x2.trans`. Same `mma.m16n8k16` calls,
  same k-step order and accumulation -> bitwise identical scores/PV.
- **Softmax** same warp-per-row tree/order; dropped dead `sc` e0/e1 stores (PV reads `pmat`);
  skip `fac=expf(m_old-nm)` when `nm==m_old` (bitwise equal to expf(0)=1.0f).
- **Register prefetch**: next 64-key tile's K/V global loads are issued into `ku[4]/vv[4]`
  before computing the current tile; fast 64-key write path after the PV barrier.
- **Fast/slow dispatch**:
  - kind 1: fast for full 64-key chunks not containing current verify tokens; cold general
    path `attn_slow_tile` (last partial/has-cur chunk) handles exact cache/KV overrides.
  - kind 2: fast for all chunks not crossing the ring-512 wrap, with specialized
    alignment loaders: off 0 = uint4; off 4 = 2x uint2; off 2/6 = 4x uint32; off
    1/3/5/7 = explicit 2x uint4 funnel shifts (no local arrays/stack). Fast path also
    handles partial and has-cur chunks via a small shared override loop from `kcur/vcur`
    plus V zero-fill for rows >= cnt; `attn_slow_tile` only for ring-wrap chunks.
- Prologue (q/k norm+rope, v copy, `kcur/vcur`, K/V cache writes from h%4==0) is copied
  verbatim from canonical `k_attn_mma<true>`.

### 2b. Draft `k_ld_attn2sb<4,8>` (replaces `k_ld_attn2s<4,8>` default; old kept; `LDOLDATTN=1` reverts)
- Shared K/V tiles `ktf/vtf` changed from **float[32][132] to bf16[32][132]** (stride 132
  bf16 = 8B aligned for uint2 loads/stores, bank-optimal for 8B accesses): staging no longer
  converts bf16->float or stores float; it writes two `uint2` per half (K/V shared traffic and
  stores halve: 32 KB -> 16 KB/chunk, smem 40.5 KB -> 23.6 KB, regs 130 -> 96).
- Score/value convert bf16->float inline (`__bfloat1622float2`) with the **same fmaf chain
  order and same 32-partial reduction tree** (`LD_B`); qf stays float, values identical.
- Same softmax tree/order; skip `fac=expf(...)` when `nm==m_old` (expf(0)==1.0f).
- Register prefetch of the next 32-key tile (`pk0/pk1/pv0/pv1`, 4 uint4) issued before
  compute, stored after the end barrier; prologue unchanged.
- Result: standalone A/B `ndiff=0` on the whole `out[8][2048]` buffer for a=128..3000;
  `LDDUMP` md5 identical.

## 3. Real-run measurements (same-run A/B, batch_b/batch_c)

### 3a. Verify `LD_PPROF=1` at ctx 1800 (p1800_story, 169 stages)
| run | attn (11 layers) | attn avg | total 169 stages |
|---|---|---|---|
| base K4 / K5 | 0.664 / 0.669 ms | 60.35 / 60.80 us | 2.929 / 2.957 ms |
| **w4 K4 / K5** | **0.394 / 0.397 ms** | 35.84 / 36.05 us | **2.672 / 2.676 ms** |

Non-attn stages unchanged within noise (gemm_w2 0.565/0.567, gemm_w13 0.550/0.552,
inproj 0.260/0.257, post 0.203/0.205, qkvg 0.133/0.131, outproj 0.127/0.122,
op 0.102/0.109, conv 0.059/0.059, embed 0.022). Stage sum drop 0.257-0.281 ms
matches the LDTIME round drop.

Standalone probe w4 (`probe_verify_new6.cu`) T=5: full kind1 ctx 128/256/512/1024/1800/2048 =
8.45 / 11.29 / 17.04 / 28.43 / 45.87 / 51.30 us (vs old 9.47 / 14.48 / 24.59 / 44.83 /
76.83 / 85.16; **1.65-1.67x** at >=1024, logical 320 GB/s @1800). Sliding kind2 nkeys 260:
12.9-15.9 us depending ring offset (off0 12.9, off4 13.3, odd/off2/6 14.3-15.9; old 16.6-22.1
depending offset) -> 1.3-1.65x, avg ~14.3 us. T=6 similar (full 46.22 @1800 vs 77.23;
sliding 13.1-15.0 vs 16.8-21.4). (Run-to-run GPU state moves absolute us by ~5-8%;
ratios and same-run LDPPROF are stable.)

### 3b. Draft `LDDPROF=1` at a=1800 (p64 + LDDPROF_CTX=1736, 30 reps, ungraphed)
| run | attn layer 1 | layer 2 | layer 3 | total stages |
|---|---|---|---|---|
| base | 112.02 us | 111.94 us | 112.13 us | 0.621 ms/round |
| **w4** | **71.86 us** | **71.70 us** | **72.00 us** | **0.501 ms/round** |

Draft attention drop 0.336 -> 0.216 ms/round (-36%); other draft stages unchanged
(total -0.120 ms/round). Standalone probe w4 (`probe_draft_new.cu`): 128/256/512/1024/
1800/2048/3000 = 9.54/14.51/24.30/43.92/73.47/83.21/80.30 us vs old 11.80/19.08/33.57/
62.57/106.33/120.59/120.54 (1.45-1.50x; logical 403 GB/s @1800), `ndiff=0` all points.

### 3c. Graphed round (LDTIME, adaptive default, gen64; tokens identical)
| prompt | base ms/round | w4 ms/round | delta | base tok/s | w4 tok/s | rounds/acc |
|---|---|---|---|---|---|---|
| p64 | 2.260 | 2.199 | -2.7% | 615.6 | 632.7 | 46 / 18 |
| p512 | 2.498 | 2.374 | -5.0% | 1220.2 | 1283.8 | 21 / 46 |
| p1024 | 2.804 | 2.497 | -11.0% | 760.9 | 854.2 | 30 / 33 |
| p1800_story | 3.071 | 2.679 | **-12.8%** | 1389.5 | 1592.4 | 15 / 52 |
| p2048 (gen32) | 3.175 | 2.738 | -13.8% | 438.3 | 508.1 | 23 / 8 |

K=4 fixed @p1800_story gen64: 3.143 -> 2.656 ms/round (1272.6 -> 1505.7 tok/s, -15.5%,
tokens md5 identical `ee1ec414...` which also equals adaptive p1800_story tokens).
Histograms identical in every pair (e.g. p1800s `1 1 3 1 4 4 1 0`, p512 `4 3 5 4 4 1 0 0`).
Note this session's baseline ran at 2.26/2.50/2.80/3.07 ms vs w3's 2.28/2.55/2.77/3.10
(GPU contention/temperature); same-run A/B deltas are authoritative.

## 4. Correctness evidence
- **Kernel-level bitwise A/B** (`probe_verify_new6.cu` vs exact canonical `k_attn_mma<true>`;
  `probe_draft_new.cu` vs exact canonical `k_ld_attn2s<4,8>`): `ndiff=0` (uint16 bitwise
  on full output buffers) for verify T=2,3,4,5,6,7,8 x kind 1/2 x ctx
  {128,256,260,500..507,512..518,1024,1800,2048} (covers every ring-512 offset residue and
  wrap crossings at 512/513-518); draft a={128,256,512,1024,1800,2048,3000}. FAIL=0.
- **Full runner tokens**: `SPEC_GEN` md5 base==w4 on p64, p512, p1024, p1800_story, p2048
  gen32; p250,p255,p256,p257,p500,p511,p512,p513 gen16 (ring/SWA boundaries); LDK=4
  p1800 gen64; LD_NOGRAPH=1 w4 == graphed base p1800 gen32. All IDENTICAL.
- **Draft dump**: `LDDUMP` p64 gen8 md5 `6a2f82829b3690182c8f52ed62a88473` base==w4
  (covers per-layer draft h/hout/logits/candidates).
- **PPL**: `PPLFILE=ids/ppl_wt_boschunk2048.txt PPLCHUNK=2048`: base and w4 both
  `tokens=4094 mean_nll=2.70642 ppl=14.976` (identical; unused by SPEC path anyway).
- Prologue KV-cache writes (h%4==0 blocks writing `kcur/vcur` to `kcT/vc`) are unchanged
  byte-for-byte; verify cache layout is untouched (only shared staging layout changed).

## 5. Deliverables (local `w4/longattn/`, remote `/home/neil/qengine-src-w4/longattn/`)
- `lfm3_spec.cu` — final source (new verify `k_attn_small<1/2>` + `attn_slow_tile`, call-site
  dispatch, `LDOLDATTN` gate); `lfm3_spec_w4.diff` vs canonical.
- `ld_block.txt` — final drafter source (new `k_ld_attn2sb<4,8>` + `ld_qk_p4b`,
  `ld_run_attn` dispatch + `LDOLDATTN` gate); `ld_block_w4.diff` vs canonical.
- `make_ld.py`, `make_mix.py` — functionally unchanged vs canonical (only local output paths;
  see `make_ld_paths.diff`, `make_mix_paths.diff`). `lfm3_ld.cu`, `lfm3_mix.cu` regenerated.
- `bin/lfm3-mix-w4` (md5 `2f35241a26c468de3b5e4f2d685d0408`), remote
  `/home/neil/qengine-src-w4/longattn/lfm3-mix-w4`; baseline build `lfm3-mix-base`.
- Probes: `probe_verify.cu`, `probe_verify_grid.cu`, `probe_verify_new6.cu` (final kernel,
  bitwise A/B), `probe_verify_clk.cu` (old breakdown), `probe_draft.cu`,
  `probe_draft_new.cu` (final draft kernel bitwise A/B), `probe_*_clk*.cu`.
- `logs/` (52 raw logs incl. base_/r_/v_), `batch_a.sh`, `batch_b.sh`, `batch_c.sh`,
  `batch_b.out`, `batch_c.out`, `run_prof.sh`.
- Build: `cd /home/neil/qengine-src-w4/longattn && nvcc -O2 -std=c++17 -arch=sm_86 -I
  /home/neil/qengine-src/src lfm3_mix.cu /home/neil/qengine-src/src/common/load_safetensors.cpp
  -o lfm3-mix-w4 -ldl` (CPU, outside lock; ~1-2 min).

## 6. Honest limits / next levers
- GQA-only K/V sharing gave no wall-time benefit (grid 16->2 identical; per-block critical
  path bound), so it was not adopted; no non-bitwise split-K was attempted. Both targets
  were met bitwise, so token-identical was achieved without acceptance risk.
- Remaining verify per-chunk cost is still dominated by fixed prologue (~2 us/layer),
  shared-memory traffic (~80 KB/chunk) and 4 barriers; further gains would need
  double-buffered cp.async/warp specialization (or non-bitwise split-K).
- Sliding-layer cost varies with ring offset (even offsets 12.9-13.3 us, odd/2/6
  14.3-15.9 us per layer at ctx 1800); all still 1.3-1.65x faster than baseline.
