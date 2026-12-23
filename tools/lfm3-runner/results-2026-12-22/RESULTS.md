# gemv subagent — split-K Q8 verify GEMV results (VIII GPU1, lfm3-1.7b-qe-mix 'mix2b')

## Files
- `lfm3_mix.cu` — working copy (canonical + split-K patch; default `SPLITK=0` = baseline behavior)
- `lfm3_mix_splitk.patch` — unified diff vs canonical `~/share/lfm3-runner/lfm3_mix.cu`
- `gemv_bench.cu` — standalone synthetic kernel microbench (tiles/S/nw/packx/w-only/nox sweeps)
- `ab_final.log` — raw LDTIME/LDSPEC logs for prose256/code256/math256 A/B (4 alternating pairs prose, 2 pairs code/math)
- Remote binary: `/home/neil/qengine-src-w/gemv/lfm3-mix-sk` (source `lfm3_mix_sk.cu`)

## What the patch does (opt-in via SPLITK=1; default off)
- `k_q8_gemv_split<NT,PACKX>`: split-K Q8 GEMV (same per-group math as engine `gemv_q8_kernel<1>`),
  grid (tiles, S), K groups partitioned slice-major over nwarps*S parts, each block writes a
  deterministic f32 partial to `y[slice][T][N]`, deterministic warp reduce (no atomics).
- Consumer-folded reduction: `k_post_batch` sums S slices for o_proj/op; `k_attn_prep_batch` sums
  S slices for qkvg; `k_attn_mma` gate rows 3072..3087 also sum S slices (this was a real bug found
  in bring-up: attn_mma reads the gate from the qkvg output; must read the S.pp partials).
- Packed fp16 activation fragment (`xpk[ks][lane]` uint2, word0=pair k 2t/2t+1, word1=pair k 8+2t/+1):
  one LDG.64 per k-step replaces two LDG.32 + two bf16->fp16 conversions. Written by producers at
  no extra launch: `k_post_batch` (S.px for next layer), `k_embed_norm_batch` (layer 0),
  `k_conv_par`/`k_conv_prefill` and `k_attn_mma` (S.pz). w2's producer is engine `g_glu_s`
  (can't patch) so w2 needs a separate `k_pack_pact` launch (3.5us, net negative -> mask off).
- Config: `SPLITK=1` auto: o_proj/op S=4 nw=4 packx; qkvg S=4 nw=4 packx. `SPLITK_MASK`
  bits 1=o/op, 2=qkvg, 4=w2. `SPLITK_S`, `SPLITK_NW`, `SPLITK_PACK=0`, `SPLITK_PACKACT=0` overrides.
- Guards: only bits==8 matrices, T<=8, g_cap_mode==0, OLDATTN off; fixed buffers/grids,
  graph-capturable (no host syncs, no atomics).

## Kernel-level measurements (SPLITTEST, real loaded weights, T=5, warm back-to-back 100 reps, us)
Shape       base      best split      gain
w2 2048x7680 21.9    21.6 (S3 pk nw4) -0.3 (1.4%)  [+3.5us separate pack launch => net loss]
out_proj     8.23    7.56 (S4 pk nw4) -0.67 (8.1%)
op           8.25    7.55 (S4 pk nw4) -0.70 (8.5%)
qkvg 3088x2048 10.77 10.09 (S4 pk nw4) -0.68 (6.3%)
in_proj      18.1    17.3 (S4 pk nw4) -0.8 (4.5%) [not enabled: conv consumer would need S-slice sum]
w13g W4 glu  21.9    (n/a)            nw 4/5/6/8 all 21.9-22.0; no split implemented
Diagnostics (same shape, synthetic): weight-only stream 788 GB/s (w2) vs full 650 (S1 nw4);
no-x-mma 20.8us vs full 24.6us -> the x fragment loads/conversions, not mma/q8 dequant, are the
gap above the weight-stream floor (packed fp16 x recovers ~1us); RT2 multi-tile did not help warm.

## Full-round graphed A/B (LDSPEC LDTIME, gen256, same binary, SPLITK=0 vs 1; 4 pairs prose, 2 pairs code/math)
Prompt  metric              SPLITK=0            SPLITK=1            delta
prose   round ms            3.25 (312.0ms)      3.26 (306.5ms)      +0.01 ms/round (+0.3%)
prose   verify ms           2.46                2.47                +0.01
prose   tok/s               820.5               835.3               +1.8%  (acceptance 1.69->1.74 tok/round)
prose   gen tokens          identical 256/256 (deterministic across 4 runs each)
code    round ms            3.29                3.30                +0.01
code    tok/s               753.5               738.7               -2.0%  (acceptance 1.51->1.44)
code    gen tokens          88/256 differ, first at index 141
math    round ms            3.32                3.33                +0.01
math    tok/s               886.6               874.5               -1.4%  (acceptance 1.94->1.91)
math    gen tokens          identical 256/256
gen128 prose: verify 2.35-2.41 vs 2.36; round 3.10-3.19 vs 3.10; tok/s 692-712 vs 736 (acceptance drift)
PPL (raw_ids_4k_boschunk CH1024): 17.936 (SPLITK=0) / 17.936 (SPLITK=1) — PPL uses decode step_f only.
PREFCHECK P=6 (prefill T=5 split active): argmax MATCH both; mean_abs_diff 0.0183 (base) -> 0.0266 (split);
PREFCHECK2 pref-vs-pref bit-identical (ndiff 0) for both -> deterministic.
LDPPROF steady per-call stage gains (ungraphed): out/op ~-1.0us, qkvg ~-1.1us; post ~+0.2..0.4us;
prep ~+0.4us; extra partial-buffer traffic drains to DRAM later (~6.6MB/round) -> net full-round regression.

## Verdict
Isolated GEMV kernels get 6-9% faster for the 2048-row W8 matrices (out/op/qkvg), matching the
S4 split-K + packed-x design. However, in the graphed verify path the extra f32 partial write/read
traffic (S=4: 164KB/247KB per call) and consumer latency cancel it: graphed round is +0.01ms/round
(+0.3%) on prose/code/math; tok/s shifts are dominated by acceptance-trajectory drift (+1.8% prose,
-2.0% code, -1.4% math), not kernel speed. Default left OFF; SPLITK=1 enables. Rejected variants:
w2 split (only -0.3..-0.55us kernel, needs +3.5us packact launch), w2 plain split (slower),
S=2 (no gain), S=8 (consumer doubles), nw=1/2/8 worse, RT2 multi-tile no warm gain, in_proj
(conv consumer slice-sum cost > 0.8us gain).
