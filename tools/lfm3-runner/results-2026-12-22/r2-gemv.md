# gemv subagent round 2 — packed-fp16-x Q8 GEMV + custom W4 w13g/head in merged canonical runner

Target model: `/mnt/nvme/lfm3-lab/lfm3-1.7b-sub-m14` (groups=14, W8 w2/attn/conv, W4 head+w1/w3).
GPU1 on VIII. All numbers below measured with `LDSPEC=1 LDTIME=1 LDK=4 LD_INT4=1` (unless noted).

## Files / artifacts
- Local work dir (only copy edited): `/home/neil/share/lfm3-runner/w2/gemv/`
  - `lfm3_spec.cu` (source of truth; producer pack + new kernels + pref_chunk/mm16 dispatch)
  - `make_ld.py`, `make_mix.py` (removed now-obsolete reps; regenerated `lfm3_ld.cu` / `lfm3_mix.cu`)
  - `lfm3_mix.cu`, `lfm3_ld.cu` (generated)
  - `lfm3_mix_gemv2.patch` — unified diff vs canonical `lfm3_mix.cu` (applies cleanly, verified byte-identical rebuild)
  - `lfm3_src_gemv2.patch` — unified diff vs canonical `lfm3_spec.cu` + `make_ld.py` + `make_mix.py`
    (verified: applying to canonical sources + `python3 make_ld.py && python3 make_mix.py` reproduces our
    `lfm3_ld.cu` and `lfm3_mix.cu` byte-for-byte)
  - `logs/log2_*.txt` — raw final A/B logs
- Remote final binary: `/home/neil/qengine-src-w2/gemv/lfm3-mix-gemv2`
  (also `lfm3-ld-gemv2`, built from regenerated `lfm3_ld.cu`; both compile clean with nvcc 12.4 sm_86)
- Remote baseline binary used for A/B: `/home/neil/qengine-src-w2/gemv/lfm3-mix-base`
  (canonical sources, same build command, same machine state)
- Runtime kill switch: `GV2=<bits>` env, default `15`:
  1 = packed-fp16-x Q8 GEMV + 2-tile-block kernel for qkvg/in_proj/out_proj/op (T<=8);
  2 = custom W4 GLU w13g kernel; 4 = custom W4 head kernel; 8 = packed-fp16-x Q8 GEMV for w2
  (producer = custom w13g kernel). `GV2=0` reproduces the baseline path exactly.

## What changed (all T <= 8 verify path; all graph-capturable: fixed grids, no allocs/syncs)
1. **Packed fp16 x fragments folded into existing producers** (`xpk[ks][lane]` uint2 layout matching the
   mma_f16 B fragment; word0=pair k 2t/2t+1, word1=pair k 8+2t/+1; lane = token*4+t; same
   bf16->float->fp16 rounding as lib `load_x2_f16`, so bitwise identical):
   - `k_embed_norm_batch` (S.px for layer 0), `k_post_batch` (S.px for next layer),
     `k_conv_par`/`k_conv_prefill` (S.pz), `k_attn_mma` (S.pz), and custom w13g GLU epilogue (S.pact for w2).
   - New `k_q8v_px2t<4>`: same per-group arithmetic/reduction order as lib `gemv_q8_kernel<1>` (nw=4),
     B fragment loaded as one LDG.64 from xpk; two 16-row tiles per 256-thread block (NW=4 warps/tile,
     shared reduce per tile, grid=ceil(tiles/2)); bitwise identical per tile, and the 2-tiles/block layout
     balances the 128-tile shapes (out/op/w2) over the 82 SMs better than 128x4-warp blocks.
   - w13g custom kernel packs S.pact and **skips the scattered bf16 act stores** when w2 will read xpk
     (pack costs +0.0 us in bench: 20.35 vs 20.39 us; verified bitwise identical).
2. **Custom W4 verify GEMV `k_w4v<NW=4,N=4,MINB,GLU>`**: embeds lib `gemv_w4_kernel<1>` per-row
   arithmetic and warp-reduction order (nw=4, QE_GEMV_NW_FORCE=4) with deeper weight prefetch
   (D=min(N,4) groups in flight) and launch bounds for occupancy:
   - w13g GLU: `MINB=12` (40 regs, no spills), interleaved gate/up GLU epilogue using
     `__fdividef(x, 1+__expf(-x))` to match lib's `--use_fast_math` silu bitwise (plain `/` gave rare
     1-ulp bf16 diffs and acceptance-hist drift; fixed and re-verified bitwise).
   - head (W4 in m14): `MINB=6` (76 regs); mm16 head dispatch only for n==VOCAB,k==HID,T<=8,bits==4.
     Standalone: lib `qe_gemm_w4_s` 181us -> lib gemv 168.6us -> custom 165.8us (814 GB/s); graphed
     verify gain is larger (~0.07-0.09 ms/round, likely graph-captured GEMM config choice).
3. Producer overhead: measured `k_post_batch` pack cost +0.24 us/call (48 calls = ~+11.5 us/round);
   net PACKX effect on verify is still positive because the 2t Q8 kernel saves ~0.4-0.7 us/call across
   5 shapes (esp. in_proj -1.9 us/call staged, out/op -0.8..-1.0, w2 -0.7).

## Kernel-level bench (T=5, real layer weights, back-to-back 100-200 reps, us; GPU clock varies run to run)
Shape   n x k            lib (GEMM/gemv)   new         note
w13g    15360x2048 W4g   22.2              20.3 (m12)  16.22MB -> ~800 GB/s; lib 731
head    128000x2048 W4   181.1 gemm        165.8 (m6)  131MB -> ~810 GB/s (lib gemv 168.6)
w2      2048x7680  W8    22.0              21.5 (2t)   15.98MB -> ~743 GB/s
in_proj 6144x2048  W8    18.1              17.5 (2t)   12.78MB -> ~730 GB/s
qkvg    3088x2048  W8    10.8              10.2 (2t)
out_proj 2048x2048 W8     7.7-8.5          7.6-7.9 (2t)
op      2048x2048  W8     7.7-8.5          7.6-7.9 (2t)
(2t kernel beats 1t nw4 on every shape: e.g. qkvg 10.43->10.17, w2 21.96->21.49; nw8/16 and
 2-group+ dynamic prefetch were worse/spilled; one-warp-two-tile RT2 x-reuse was slower everywhere
 (w13g 20.95 vs 20.23, head 167.0 vs 165.8, w2 23.4 vs 21.5) and was dropped.)

## Final graphed A/B (alternating runs, same binary pair; tokens & acceptance histograms IDENTICAL)
All LDSPEC_GEN hashes identical between base and new on every prompt/K tested. PPL (decode step_f path,
untouched by patch) = 18.066 exact.

Prompt/K            metric           baseline (r1/r2)     new (r1/r2)          delta
prose gen256 K=4    verify ms        2.23 / 2.17          2.00 / 2.00          -0.20 (-9.1%)
                    round ms         2.58 / 2.51          2.34 / 2.34          -0.20
                    tok/s            1129 / 1158          1243 / 1241          +9.5%
                    hist             21 17 16 14 20       21 17 16 14 20       same
                    gen hash         666b765a             666b765a             same
prose gen128 K=4    verify ms        2.21 / 2.20          1.98 / 1.99          -0.22 (-10.0%)
                    tok/s            1003 / 1007          1108 / 1100          +9.9%
code  gen128 K=4    verify ms        2.20 / 2.21          1.99 / 1.99          -0.21 (-9.6%)
                    tok/s            932 / 932            1018 / 1017          +9.2%
                    hist/tokens      19 13 9 8 5          19 13 9 8 5          same / 0df9584e same
math  gen128 K=4    verify ms        2.22 / 2.22          1.99 / 1.99          -0.23 (-10.4%)
                    tok/s            1060 / 1059          1167 / 1169          +10.1%
                    hist/tokens      12 10 11 7 7         12 10 11 7 7         same / e452ba0e same
prose gen256 K=5    verify ms        2.24 / 2.20          2.00 / 2.00          -0.22
                    tok/s            1195 / 1215          1315 / 1315          +9.5%
                    hist/tokens      20 18 11 15 3        20 18 11 15 3        same / 666b765a same
prose gen128 K=7    verify ms        2.31 / 2.31          1.99 / 1.99          -0.32 (T=8 path)
                    tok/s            946 / 948            1080 / 1079          +13.9%
                    hist/tokens      19 11 7 9 1         19 11 7 9 1          same / ce1dedfe same

Note on absolute baseline: our lfm3-mix-base measured verify 2.17-2.23 on this GPU1 at test time vs the
parent-quoted 2.08 (GPU state / clock / other idle tenant memory). Relative gain is a consistent
-0.20 ms/round (-9..-10%) on K=4; at the parent's 2.08 baseline that projects to ~1.88-1.90 ms verify.
PPL: `PPLFILE=/home/neil/raw_ids_4k_boschunk.txt PPLCHUNK=1024` -> tokens=4095 mean_nll=2.89403 ppl=18.066.
PREFCHECK P=6 (T=5 prefill vs sequential decode): HASH l1/l2 identical to baseline for GV2=0 and GV2=15;
argmax MATCH; PREFCHECK2 pref-vs-pref ndiff=0 (deterministic). m15 smoke (`lfm3-1.7b-qe-mix`, groups=15):
verify 2.21 -> 2.13, hist identical (head is W8 there, only W4 w13g + PACKX active).

## LD_PPROF stage profile (VT=5, m14; event sums include ~event overhead; relative deltas)
stage          GV2=0 sum/avg          GV2=15 sum/avg         delta sum
gemm_w13       0.590 ms / 24.58 us    0.578 / 24.06          -0.012 ms (24 calls)
gemm_w2        0.583 / 24.29          0.562 / 23.44          -0.021
gemm_inproj    0.329 / 25.28          0.295 / 22.67          -0.034
gemm_qkvg      0.139 / 12.67          0.134 / 12.19          -0.005
gemm_outproj   0.135 / 10.42          0.127 / 9.77           -0.008
gemm_op        0.115 / 10.43          0.102 / 9.31           -0.013
post (48)      0.205 / 4.27           0.212 / 4.42           +0.007 (xpk pack in k_post_batch)
conv/attn/prep/embed                    ~neutral
(head is outside pref_chunk: LDTIME v2_4 vs v2_0 = -0.09..-0.10 ms/round.)

## Honest negatives / rejected
- Plain PACKX S=1 with a single 16-row-tile block (no 2t) was net ~zero on prose (kernel savings
  cancelled by k_post_batch pack cost; measured 2.17-2.18 vs 2.18 base). The 2-tile-block layout and
  w13g pack-with-skip-act store turned it into a real gain.
- Deeper Q8 prefetch via dynamically indexed register array (k_q8v_pxd D=2/4) spilled to stack and was
  much slower; RT2 one-warp-two-tiles x-reuse was slower on all shapes; nw=8/16 and 2t+nw8 were slower
  than 2t+nw4; head/w13g MINB beyond m6/m12 regressed.
- We did not implement split-K (round-1 showed partials + consumer sums are neutral/negative end-to-end);
  the 2t kernel already recovers the small-shape balance gap without f32 partial traffic.
- Head custom changes head arithmetic vs the lib GEMM path used by LDSPEC verify (matches lib
  gemv_w4_kernel<1> instead). Tokens, histograms, PPL and PREFCHECK are identical on all tested prompts;
  PPL uses step_f (untouched) so 18.066 is unchanged.
