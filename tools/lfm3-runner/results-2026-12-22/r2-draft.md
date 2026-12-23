# LFM3 drafter round-2 optimization (subagent `v2-draft`)

Working dir (this box): `/home/neil/share/lfm3-runner/w2/draft/` (paths in `make_ld.py`/`make_mix.py` point here).
Final deliverable dir: `/home/neil/share/lfm3-runner/w2/draft/final/` (paths restored to canonical
`/home/neil/share/lfm3-runner/`; same as round-1 `w/draft/final/` convention). Remote VIII:
`/home/neil/qengine-src-w2/draft/` with binary `lfm3-mix-w2` (baseline canonical build `lfm3-mix-w2base`).

Files in `final/`
- `ld_block.txt` — optimized drafter kernels (split-row attention, interleaved GLU gemv, packed/prefetch
  gemv templates, inert test/bench hooks).
- `make_ld.py` — loader + LDSPEC hooks (w13gu4 interleaved gate/up load, pinned anc/a + dv/av copies,
  encode side-stream overlap in verify graph, LDATTEST/LDGBENCH2/LDTBENCH/LDHOST profilers, %.3f LDTIME).
- `make_mix.py` — unchanged vs canonical (identical byte-for-byte after path restore).
- `patch.diff` — `diff -u` canonical vs final for ld_block.txt/make_ld.py/make_mix.py.
- `lfm3-mix-w2` — final binary built on VIII from regenerated `lfm3_mix.cu`.
- `final_verify.log`, `ppl_final.log`, `LDATTEST_final.log`, `t11.log` (LDDPROF/LDGBENCH2), `ab_final.log`.

Regenerate + build
```
cd /home/neil/share/lfm3-runner   # after dropping final files into canonical paths
python3 make_ld.py && python3 make_mix.py
# on VIII (GPU1):
cd /home/neil/qengine-src-w2/draft
nvcc -O2 -std=c++17 -arch=sm_86 -I /home/neil/qengine-src/src lfm3_mix.cu \
     /home/neil/qengine-src/src/common/load_safetensors.cpp -o lfm3-mix-w2 -ldl
```
Run env (as baseline): `LDSPEC=1 LD_GEMV16=1 LD_INT4=1 LDK=4 LDTIME=1 QE_GEMM_H16=0
QE_PREFILL_INT8=0 QE_GEMM_TUNE=0 CUDA_VISIBLE_DEVICES=1`, model
`/mnt/nvme/lfm3-lab/lfm3-1.7b-sub-m14`, lib `/home/neil/qengine-src/libqengine.so`.
All GPU commands on VIII were run under `flock /tmp/lfm3-gpu1.lock`, GPU1 only.

## What changed (all bitwise-identical to canonical; see evidence below)
1. **Attention `k_ld_attn2s<4,8>`** (replaces `k_ld_attn2`):
   - grid 32 blocks (16 heads x 2 row-halves of 4 query rows), 256 threads (8 warps):
     warps 0-3 own the 4 query rows (score/softmax/value unchanged code/order per row);
     all 8 warps help prologue (q rows 0-3 + k/v rows 0-7 one row-op/warp, max 2 heavy row-ops vs 3)
     and staging; warps 4-7 idle during score/value.
   - coalesced staging: 8 warps x 4 keys/pass (1 pass for 32 keys), 8 lanes per key reading
     2 contiguous 128B lines (vs old mapping where each warp instruction touched 32 separate
     cache lines). Shared ktf/vtf layout unchanged.
   - exact score/softmax/value arithmetic and order per row preserved; **bitwise nd=0** vs round-1
     `k_ld_attn2` on real-weight random data for all ctx tested (0,1,7,31..33,63..65,127..129,191,
     255,256,512,1000,2047,2048) — see `LDATTEST_final.log`.
   - kernel microbench (LDATTEST, back-to-back, us/launch): ctx0 4.47->4.21, ctx128 15.28->11.27 (-26%),
     ctx256 26.10->18.08 (-31%), ctx512 ~50.8->~33.5 (-34%), ctx2048 177.4->113.4 (-36%).
2. **Interleaved gate/up GLU gemv `k_ld_gemv4i<4,4,12,1,1,1>`**:
   - loads `w13gu4` = load_w4_glu(gate,up) ([gate 8 | up 8] per 16-row tile, same layout lib's
     glu gemv expects). One launch per layer replaces gate gemv + up_glu gemv; epilogue computes
     `f2b(silu(acc_gate)*acc_up)` with the same IEEE division/multiply operand order as k_ld_glu
     and removes the C.f_g write + gsrc read.
   - launch_bounds minBlocks=12 with D=1 (2 uint4 loads in flight/warp) compiles to **40 regs, 0 spills**
     -> 12 blocks/SM (48 warps/SM) so 768 blocks fit in ONE wave (768 <= 960 capacity); this is why
     the single 12288-row kernel beats the 2-kernel chain in the graphed round (back-to-back micro:
     inter 20.3us vs chain 19.9us, but graphed draft saves 3 graph nodes + gsrc traffic -> ~-7us/round).
   - **bitwise ndiff=0** vs lib gate + lib up + k_ld_glu on real weights (`LDGBENCH2`); full-round
     LDDUMP/token hashes identical.
3. **wqkv `k_ld_gemv4<4,4,8,0,1>`** (minBlocks 8, 64 regs -> 8 blocks/SM) instead of minBlocks=1
   (118 regs): micro 6.22->6.06us; graphed ~-1.5us/round.
4. **Host/graph overhead**:
   - anc/a share one 8-byte device allocation; one 8B `cudaMemcpyAsync` H2D from pinned host buffer
     (was two 4B copies from stack); dv/av D2H use pinned buffers. Empty-graph draft overhead
     22us -> 19-20us (LDHOST: h2d 3us, graph launch 5us, d2h 3us, stream sync includes GPU work).
   - **verify graph encode overlap**: `ld_encode_dev` (measured incremental cost ~16us/round:
     verify 2.076 with encode vs 2.060 with LD_NOENCDEV) now runs on a non-blocking side stream
     forked after `pref_chunk` (event) and joined before graph end, overlapping the target head gemm
     + argmax. Verify 2.082 -> 2.069ms/round, tokens unchanged. Round-0 (ungraphed) still sequential.
5. Inert hooks/knobs kept for reproduction: `LDATTEST` (bitwise + timing of attention variants),
   `LDGBENCH2` (packed/GLU variants ndiff+timing), `LDTBENCH` (init/addrmsw/argmax/attn), `LDDPROF`,
   `LDHOST` line in LDTIME, `LD_ABLATE` bitmask, `LD_USEINT/LD_NOINT`, `LD_ILR`, `LD_ARPB/LD_ANW`,
   `LD_PT_*`, `LD_DOWN_D`, `LD_NOENCOV`, `LD_NOENCDEV`, `LD_SPIN`. Defaults hardcode the best config.
   LDTIME now prints %.3f and an extra LDHOST line; LDDPROF has 24 stages (fused gateup labelled "gate").

## Measured A/B (VIII GPU1, flock, alternating runs; canonical `lfm3-mix-w2base` vs final `lfm3-mix-w2`)
m14 (`lfm3-1.7b-sub-m14`), K=4, gen=256, two alternating reps each (see `final_verify.log`):

| prompt | metric | base (r1/r2) | new (r1/r2) | delta |
|---|---|---|---|---|
| prose | draft ms | 0.320 / 0.320 | 0.292 / 0.293 | **-8.6%** |
| prose | verify ms | 2.08 / 2.08 | 2.067 / 2.067 | -0.6% |
| prose | total ms | 2.41 / 2.41 | 2.372 / 2.373 | -1.5% |
| prose | tok/s | 1209.0 / 1207.9 | 1226.3 / 1225.9 | +1.5% |
| code | draft ms | 0.320 / 0.320 | 0.296 / 0.296 | **-7.5%** |
| code | verify ms | 2.09 / 2.09 | 2.074 / 2.074 | -0.8% |
| code | total ms | 2.42 / 2.42 | 2.381 / 2.383 | -1.6% |
| code | tok/s | 1078.9 / 1079.7 | 1097.0 / 1096.3 | +1.6% |
| math | draft ms | 0.330 / 0.330 | 0.301 / 0.301 | **-8.8%** |
| math | verify ms | 2.10 / 2.10 | 2.085 / 2.085 | -0.7% |
| math | total ms | 2.44 / 2.44 | 2.405 / 2.408 | -1.4% |
| math | tok/s | 979.1 / 979.1 | 994.8 / 993.7 | +1.5% |

All gen256 prompts: `LDSPEC_GEN` md5 identical base vs new (prose 666b765ae183576bc2d1f6e898dd218b,
code 631bd616d90eb779168bd515dc48e17c, math 7733ec9672b68413d230b2e49adaa7fa); acceptance histograms
identical (prose 21 17 16 14 20; code 30 21 20 12 15; math 37 25 20 14 11); rounds/acc identical.
Determinism: repeated new runs byte-identical (gen hash and LDDUMP).
LDDUMP byte-identical canonical vs final on prose/math/code (md5 prose 9dbeb661...,
math 3a14707d..., code 59cae154...); repeated new dump identical.
PPL (raw_ids_4k_boschunk, CH1024, m14): base 18.066 (nll 2.89403) == new 18.066 (nll 2.89403).

LDDPROF stage table (ungraphed+events, us/round; labels now gate=interleaved gate+up+glu):
| stage | base ctx0/128/256 | final ctx0/128/256 |
|---|---|---|
| total | 0.334 / 0.359 / 0.408 ms | 0.314 / 0.339 / 0.359 ms |
| attn (3 layers) | 21.9 / 55.4 / 96.0 | 18.3 / 41.7 / 64.5 |
| gate+up+glu | 75.3 / 74.2 / 75.5 | 61.6 / 61.5 / 61.4 (gate only) |
| down | 39.5 / 37.3 / 39.5 | 37.6 / 37.4 / 37.5 |
| wqkv | 25.4 / 24.4 / 25.7 | 23.2 / 23.4 / 23.4 |
| head | 89.1 / 88.4 / 88.4 | 88.2 / 87.5 / 87.5 (shared-GPU drift) |
| addrmsw x6 | 42.0 / 40.3 / 42.0 | 40.3 / 40.1 / 41.0 |
(see `t11.log` for full per-launch table.)

Incremental cost measurements:
- Empty draft graph (LD_ABLATE=511): draft bucket 0.019-0.020ms (host H2D+launch+D2H+sync).
- ld_encode_dev inside verify graph: 16us/round (verify 2.076 -> 2.060 with LD_NOENCDEV);
  overlapped on side stream recovers ~13us (verify 2.082 -> 2.069).

## Rejected / negatives (measured)
- **Target draft <= 0.25ms NOT reached**: final 0.292-0.301ms (-7.5..-8.8% vs 0.32/0.33). Remaining
  floor is mostly head 84-88us (~820 GB/s over 69MB int4, near practical peak on this shared GPU1),
  ~20us fixed host graph-launch/sync overhead, and gemv shapes at 640-820 GB/s; further cuts need
  changing summation order (split-K), host/draft-verify graph merge (redefines the draft bucket), or
  non-bitwise math.
- Split-K for small gemvs: not attempted for final because it changes fp32 summation order (round-1
  rejected drift); no bitwise-preserving split found.
- Tile packing PT=2/4 in k_ld_gemv4: bitwise OK but no graphed gain (qkv PT2 7.57 vs 6.06us; head PT4
  98.5 vs 86.6us; down PT2 micro 10.39 vs10.68 but draft neutral .305/.306 vs .306).
- Attention broadcast remap (8 rows/warp, lane=(row,s), q in regs): bitwise nd=0 but 3-5% slower;
  stride-33 sc killed LDS.128 vectorization (68 scalar LDS vs 3) and added barriers. rpb2 slower
  (ctx128 13.7 vs 11.3us); rpb4/nw4 slower than nw8 (12.2 vs 11.3); nw16 same in draft (.292/.293)
  despite faster ctx0 micro (3.86 vs 4.21) -> kept nw8. Shared/score split across 8 warps not pursued
  (shared traffic unchanged, extra barriers).
- Head low-reg D=1/minBlocks12 (40 regs) and D=2/minBlocks10 (48 regs): draft 0.309 vs 0.306 (worse);
  head minBlocks8 86.9 vs 86.4us neutral. L2::256B prefetch hint on ld.global.nc: neutral/worse on
  gate (ratios worse) -> reverted.
- down prefetch D=2/3/6: draft 0.294 vs 0.293 (neutral); round-1 D=8 already worse.
- addrmsw multi-row p2/p4 (4 blocks x512 / 2 x1024): 4.31/4.45us vs 4.29us back-to-back, no gain.
  init/argmax small (init 4.5us, argmax 7.8us back-to-back) not worth fusion risk.
- argmax fusion into head epilogue (per-block top2 + deterministic merge kernel): **bitwise identical**
  (LDDUMP/tokens) but neutral in draft (0.293 vs 0.292) because head epilogue cost offsets argmax
  saving -> code present but default off (`g_use_arg=0`).
- Verify encode overlap side-stream is the only verify-graph win found (13us); draft+verify single
  graph merge would remove another ~15-20us host sync/round-trip but changes the LDTIME draft metric
  definition (draft would no longer include its own sync) and was left out of this patch.
- GPU1 is shared with an unrelated long-running lfm3-runner2 process; absolute numbers drift +/-3-5%
  between sessions (seen in LDGBENCH head 86.1 vs 87.0us). All A/B above are alternating same-session.
