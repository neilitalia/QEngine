# LFM3 SPEC drafter optimization (subagent `draft`)

Final files (drop into `/home/neil/share/lfm3-runner/`; paths inside are the canonical ones):
- `ld_block.txt`   — new/optimized drafter kernels + `ld_draft`, `ld_encode`, `ld_encode_dev`, save/restore,
                     LDDPROF/LDABENCH/LDGBENCH env-gated helpers.
- `make_ld.py`     — loader additions (qkv concat, gate/up concat for encode kv worlds, etc.), LDSPEC branch
                     changes (fused save/restore, async copies, encode moved into verify graph, bench hooks).
- `make_mix.py`    — UNCHANGED vs canonical (only the two open() paths were touched while working in w/draft/).
- `patch.diff`     — `diff -u` canonical vs final for the three files.

## Regenerate + build
```
cd /home/neil/share/lfm3-runner
python3 make_ld.py && python3 make_mix.py
# on VIII (w/draft or any working dir):
nvcc -O2 -std=c++17 -arch=sm_86 -I /home/neil/qengine-src/src lfm3_mix.cu \
     /home/neil/qengine-src/src/common/load_safetensors.cpp -o lfm3-mix -ldl
```
Regeneration was validated: the final files reproduce `lfm3_mix.cu` byte-identical to the tested build.

## What changed (all bitwise-identical to baseline; graded tokens match exactly)
ld_draft (per round 30 kernels -> 25):
1. `k_ld_init_rmsw`: init + first n1 rmsw fused (was 2 kernels).
2. Attention rewrite `k_ld_attn2` (replaces `k_ld_qkvprep` + `k_ld_attn`):
   - qkv prep folded into the attn prologue (norm+rope, one warp per row, 2 passes instead of 8 with 16
     syncthreads); block k/v kept in shared for the 8 block keys.
   - Attention: one warp per query row (8 rows only instead of 16 computed), lane-per-key layout, k/v
     staged as padded float shared (stride 132) read with vectorized `float4`, exact baseline score
     reduction tree kept explicitly (same FMA chain + warp_sum tree order -> bitwise same scores).
   - kv gems for q|k|v concatenated into one 3072-row gemv (fewer launches + more blocks).
   - value loop specialized/unrolled for full 32-key chunks.
3. `k_ld_addrmsw`: addh + rmsw fused (6 pairs per draft; baseline 6 addh + 7 rmsw kernels -> 6 addrmsw + 1 less).
4. Grids right-sized for 8 valid rows (rmsw/addrmsw/glu/init 8 blocks instead of 16; removed zero-fill rows).
5. `k_ld_argmax`: single vectorized float4 pass with per-thread top-2 and deterministic merge (was two
   scalar passes over 65536 logits); same best/margin values.
6. Custom `k_ld_gemv4<NW=4,N,MINB,GLU>` int4 m<=8 gemv: exact copy of QEngine `gemv_w4_kernel<1>` math
   with nwarps=4 (QE_GEMV_NW_FORCE=4) and a deeper weight-load pipeline (D=4 groups prefetched).
   `MINB` launch-bounds per shape: 1 (high regs) for head/down/wqkv/kv/fc, 8 for gate/up/wo.
   `GLU=1` variant fuses silu(gate)*up into the up-gemv epilogue (IEEE division in our translation unit,
   matching the baseline k_ld_glu formula exactly) -> glu kernel removed.
7. `k_ld_glu` reshaped to dim3(24,8)x256 (1 element/thread) for the non-quant fallback path.

ld_encode (0.10 ms -> ~0.03 ms of kernels, moved into verify graph):
- T = n instead of padded 16 for all gemvs/shared kernels; 3 layers' k/v concatenated into one 3072-row
  gemv (`kv3_4` loaded at init); 3 `k_ld_kvprep` launches fused into one `k_ld_kvprep3` (dim3(4,T,3)).
- `ld_encode_dev` runs the encode for all VT verify rows inside the verify CUDA graph (positions from
  `*C.a_dev`), so the per-round host `cudaMemcpy + cudaDeviceSynchronize` after acceptance disappears.
  Extra slots >= newlen are simply overwritten by later rounds (never read: context ring is read only
  for positions < a).

save/restore (0.07 ms -> ~0.01 ms):
- `k_ld_save_all` / `k_ld_restore_all`: one launch over dim3(32, NLAYERS) replacing 13 conv_state D2D
  copies + 11 `k_save_kv` launches (and the mirrored restore kernels).

Host loop (LDSPEC):
- anc/a H2D copies, seqs/p0 copies, dv/av D2H copies are `cudaMemcpyAsync` on the verify stream and the
  redundant `cudaDeviceSynchronize` calls were dropped (legacy default-stream / blocking-stream ordering
  is used: save kernel on default stream is ordered before the verify graph on the blocking stream).
  Removes ~0.02 ms/round of host round-trips.

## Correctness evidence
- LDDUMP dir-dumps (per-layer h, hout, f_logits, argmax tok/margin at round 0) are byte-identical to the
  baseline binary on prose (11 tok) and math (21 tok) prompts: `cmp` == 0 (md5 equal).
- Greedy token strings identical to baseline on prose/code/math x gen128/gen256 (6/6, 0 token diff),
  acceptance histograms identical.
- PPL (PPLFILE=raw_ids_4k_boschunk.txt PPLCHUNK=1024): base 17.936 (nll 2.88680) == final 17.936.
- Determinism: repeated dumps/runs byte-identical.

## Timings (VIII GPU1, flock-serialized, alternating runs; GPU1 is shared with an unrelated long-running
## lfm3-runner2 process, so absolute numbers drift +/-5% between sessions)
LDTIME per round (ms), prose gen256:
  run        draft   save   verify  encode  total   tok/s
  base #1    0.53    0.07   2.46    0.10    3.25    821.6
  final #1   0.32    0.00   2.50    0.00    2.83    942.0
  base #2    0.53    0.07   2.46    0.09    3.25    821.1
  final #2   0.32    0.00   2.52    0.00    2.85    936.7
math gen256: base 0.55/3.32/886.8, 0.55/3.32/886.9 -> final 0.33/2.94/1001.0, 0.32/2.89/1019.4
code gen128: base 0.48/3.13/693.1, 0.48/3.13/692.4 -> final 0.31/2.74/792.3, 0.31/2.74/791.3
All six final runs: draft 0.31-0.33, total 2.74-2.90, tok/s 785-1014 (base 692-887).
=> draft -38..-41%, total round -12..-14%, tok/s +13..+18%. Target draft <= 0.30 NOT fully reached
   (0.32 at 256 tokens; 0.31 at 128); total round <= 3.0 achieved (2.74-2.90 vs 3.12-3.32).
Note: save/encode show 0.00 because their work is now fused/ordered asynchronously; the verify bucket
absorbed ~0.03-0.04 ms of encode kernels inside the verify graph.

## Rejected / tested-and-dropped ideas (with measured data)
- Fused GLU gemv via lib `qe_gemv_w4g_s` on an interleaved gate/up W4 (n=12288): saved ~29 us/round in the
  LDDPROF table (84.5 vs 113.6 us/round) but libqengine.so is built with `--use_fast_math`, so its
  silu division differs by ~1 ulp from the baseline k_ld_glu (IEEE div) -> b_act bf16 flipped on rare
  elements; LDDUMP layer-2 h differed (~1e-5) and with nw=8 runs token streams drifted after ~150 tokens.
  Rejected for correctness; the exact-order `GLU=1` epilogue in our own gemv keeps bitwise equality and
  also removes the glu launch.
- Concatenated gate|up matrix (12288 rows) via lib gemv at NW=4: 29.1 us/layer vs 25.8 for two separate
  launches (bitwise same but slower). Rejected.
- QE_GEMV_NW_FORCE sweep 0,1,2,3,4,5,6,7,8 for the draft gemvs (ungraphed ctx0 total): nw4 0.360,
  nw8 ~0.345, nw7 0.347, nw0 0.351, nw3 0.358, nw2 ~0.36+ (down/gate blow up at nw2: down 59.7 vs 40.9,
  gate+up slower; nw=2 helps 12288-row shapes only). nw != 4 changes the K-split reduction order ->
  not bitwise (token drift observed with nw=8 on one prompt). Kept nw=4.
- Custom gemv prefetch depth D=8 for K=6144 (down): 12.60 us vs 11.64 at D=4. Kept D=4.
- Attention bf16 ktf/vtf shared storage: slower (conversion instructions dominate); float shared wins.
- Removing all global ring loads in attention (benchmark): no change (15.7 vs 15.6 us) -> attention is
  instruction/latency bound in the 8-warp block, not memory bound; left as is.
- Splitting attention rows over 2 blocks (4 warps each): same total warps, worse per-SM latency hiding;
  not pursued.
- Non-quant (LD_INT4 unset) paths are kept for compatibility but not optimized/tested beyond compiling.

## Profiler hooks (inert unless env set)
- LDDPROF=1 [LDDPROF_CTX=n]: runs 4 warmup + 30 ungraphed ld_draft calls with cudaEvents around every
  kernel (inert inside graph capture because g_ldprof==0), prints per-stage table, returns 0.
- LDABENCH=1 [LDABENCH_CTX=n]: 200x k_ld_attn2 on zeroed dummy data, prints us/launch.
- LDGBENCH=1: lib vs custom gemv for qkv/gate/up/wo/down/head shapes incl. bitwise comparison.
