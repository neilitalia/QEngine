# w4-megakernel — persistent megakernel feasibility spike (LFM3-1.7B SPEC r3, commit 55a0c83)

**Verdict: NO-GO** for a persistent-grid verify megakernel on RTX 3080 Ti (GPU1, VIII).
Best measured persistent-stage construction projects **~1.87–1.96 ms** verify even with bare-minimum barrier cost (and **1.80 ms before any barriers**), versus the current **1.92 ms** target baseline and the parent kill threshold **1.75 ms**. The dominant premise of mega-fusion — that a persistent grid would unlock materially higher weight-streaming bandwidth than the current launched kernels — is false on this workload: r3 kernels already run at 686–815 GB/s individually, while exact-arithmetic persistent variants run equal or slower on the big stages (w13g 683–689 vs 735 GB/s; head 798–804 vs 815 GB/s). Barrier overhead (0.68–0.91 us bare, ~2.4 us/barrier effective when imbalance is included) is small in absolute terms but adds on top of a gemv budget that does not improve.

Remote dir: `/home/neil/qengine-src-w4/mega/` (probe sources, binaries, logs). Local mirror: `/home/neil/share/lfm3-runner/w4/mega/`. No canonical files edited; every GPU run wrapped in `flock /tmp/lfm3-gpu1.lock` with `CUDA_VISIBLE_DEVICES=1`.

Device: NVIDIA GeForce RTX 3080 Ti, 80 SMs, sm86, 1800 MHz, 9501 MHz × 384-bit, `cooperativeLaunch=1`, CUDA 12.4. Compile: `nvcc -O3 -arch=sm_86 --use_fast_math -std=c++17` (matches runner fast-math lib assumptions).

---

## 1. Device-wide barrier cost (`barrier_probe.cu`)

Persistent kernel: grid-resident blocks, atomic-counter + sense-reversing barrier (`__threadfence` + `atomicAdd` + generation spin), or `cooperative_groups::this_grid().sync()` via `cudaLaunchCooperativeKernel`. 1000 barriers per launch, 5 repetitions, times from `%globaltimer` (ns) and CUDA events (match within ~0.01 us/bar).

Occupancy (blocking-kind kernel): 128 thr → 12 blk/SM, 256 → 6, 512 → 3 (80 SMs ⇒ 480×256 / 240×512 max atomic grid). All tested grids (40–240 blocks) were resident; no deadlock. Cooperative occupancy: 256 thr → 6 blk/SM (max grid 480).

| barrier variant | grid×block | µs / barrier |
|---|---|---|
| atomic tight spin | 40×256 | 0.912 |
| atomic tight spin | 80×256 | **0.898** |
| atomic tight spin | 80×512 | 0.909 |
| atomic tight spin | 160×256 | 0.912 |
| atomic tight spin | 240×256 | 1.028 |
| atomic `__nanosleep(20)` | 80×256 | 1.026 |
| atomic `__nanosleep(20)` | 240×256 | 1.325 |
| cooperative `grid.sync()` | 40×256 | 0.701 |
| cooperative `grid.sync()` | 80×256 | **0.701** |
| cooperative `grid.sync()` | 160×256 | 0.710 |

Takeaways: cooperative grid.sync is the cheapest barrier (~0.70 µs at 80 blocks, flat to 160 blocks; atomic ~0.90 µs). At 100–146 barriers this is only **0.07–0.10 ms bare**. But in a real chain the *effective* penalty is higher: in the 24-layer chain (below), 2-bar vs 1-bar SL4 differed by 0.058 ms over 24 extra barriers = **~2.4 µs/barrier**, because every barrier also forces all blocks to wait for the slowest tile/block (load-imbalance tax), not just the 0.70 µs sync itself.

---

## 2. Persistent gemv microbench (`gemv_probe.cu`, exact canonical kernels copied from `lfm3_mix.cu`)

Exact `k_w4v<4,4,12,true>` (w13g, GLU+pack into fp16 B-fragments) and `k_q8v_px2t<4>` (Q8 packed-x, 2 tiles/block) are extracted verbatim into `extracted_kernels.cuh`. Persistent variants reproduce the **identical per-tile arithmetic and reduction order** (verified bit-exact below), with fixed grid blocks looping over tiles and shared `red[]` slots.

### 2a. Pure streaming ceiling (512 MB read, `ld.global.nc.L1::no_allocate.v4`, 3 passes)

| grid×block | GB/s |
|---|---|
| 80×256 | 785.7 |
| 80×512 | 857.1 |
| 80×768 | 863.3 |
| 80×1024 | 865.2 |
| 160×768 | **866.6** |
| 960×128-style (1280×128 / 2560×128) | 863.3 / 866.6 |

Key constraint: **80×256 (the proposed megakernel shape) reaches only ~786 GB/s** — 8 warps/SM is not enough to hide DRAM latency even with this kernel's ILP. Persistent gemv shapes therefore need ≥512–768 threads/block (or ≥160×256 blocks) just to match the trivial-stream ceiling. Also, the *real* kernels top out well below this streaming ceiling (below).

### 2b. Single-stage throughput at verify shape T=5 (3rd run; run-to-run noise ~1–7% on small matrices)

| stage (m14 shape) | bytes | current launch | current GB/s | persistent 80×512 SL4 | pers GB/s |
|---|---|---|---|---|---|
| **w13g** W4 GLU n=15360 k=2048 | 16.220 MB | **22.06 µs** (960×128) | **735.1** | 23.74 µs | 683.3 |
| **w2** Q8 n=2048 k=7680 | 15.974 MB | 23.30 µs (64×256) | 685.7 | **23.02 µs** | 694.0 |
| in_proj Q8 n=6144 k=2048 | 12.780 MB | **17.82 µs** (192×256) | 717.2 | 18.72 µs | 682.5 |
| out_proj Q8 n=2048 k=2048 | 4.260 MB | 7.01 µs (64×256) | 607.3 | **6.04 µs** | 705.1 |
| qkvg Q8 n=3088 k=2048 | 6.423 MB | 7.99 µs (97×256) | 804.2 | **7.35 µs** | 874.2* |
| op Q8 n=2048 k=2048 | 4.260 MB | 7.01 µs (64×256) | 607.3 | **6.04 µs** | 705.1 |
| head W4 n=128000 k=2048 | 135.168 MB | **165.89 µs** (8000×128) | **814.8** | 169.37 µs | 798.1 |

\*qkvg/out_proj/op are 4–6 MB and fit partly in L2 across repeated reps, so isolated GB/s is optimistic relative to a real 1.1 GB verify round; w13g/w2/head (16–135 MB) are DRAM-bound and representative.
Other persistent configs: w13g 80×256 SL2 = 665.5 GB/s; 80×768 SL6 = 689.1; 160×256 SL2 = 720.0 (still below current 735.1). w2 80×256 SL2 = 696.4; 80×768 SL6 = 693.3; 80×512 SL4 first run 21.48 µs / 743.5 GB/s, later 23.02 µs / 694.0 (noise). Head 80×768 = 803.9.

**Finding: persistent scheduling does not beat r3 on the bandwidth-dominant stages.** w13g (960 blocks = exactly 12 blk/SM × 80 SMs, fully balanced, 48 warps/SM) loses ~5–7% when folded into a fixed 80-block persistent grid (occupancy/reg pressure: persistent SL4 kernel shows 1 blk/SM occupancy at 512 threads because the fused/multi-stage kernel's register footprint cannot sustain 3 blk/SM without spilling; even standalone SL6 768-thread kernel is 1 blk/SM = 24 warps/SM). Only the small 128-tile Q8 shapes (out_proj/op, w2) gain a few percent from better 80-SM distribution.

### 2c. Synthetic 24-layer chain: w13g → w2 (772.66 MB weight stream, T=5)

CUDA graph of 48 canonical launches vs one cooperative persistent kernel looping 24 layers with grid.sync (2 barriers/layer = 48 barriers, shared xpka; or 1 barrier/layer = 24 barriers, double-buffered xpka lower bound).

| implementation | ms | effective GB/s |
|---|---|---|
| separate launches (CUDA graph, 48 nodes) | 0.982 | 786.5 |
| separate launches (ungraphed stream) | 1.010 | 764.7 |
| persistent 80×256 SL2 coop 2bar | 1.013 | 762.7 |
| persistent 80×512 SL4 coop **2bar** | 0.990 | 780.6 |
| persistent 80×768 SL6 coop 2bar | 1.020 | 757.7 |
| persistent 80×512 SL4 atomic 2bar | 0.998 | 774.0 |
| persistent 80×256 SL2 coop 1bar | 0.956 | 808.5 |
| persistent 80×512 SL4 coop **1bar** | **0.932** | **829.3** |
| persistent 80×768 SL6 coop 1bar | 0.953 | 810.5 |

So with the realistic 2-barrier layer schedule, the persistent chain is *slower* than the current CUDA-graph launches (0.990 vs 0.982 ms). Only the unrealistic 1-barrier/double-buffer lower bound is ~5% faster, and that still only reaches 829 GB/s (95.7% of pure-stream ceiling). Real layers cannot be scheduled at 1 barrier/layer (see §3).

**Bit-exactness check** (nonzero random weights/scales/x, T=5, persistent SL4 vs canonical):
- w13g xpka (122,880 bytes): **0 differing bytes — BIT-EXACT**
- w2 fc (40,960 bytes): **0 differing bytes — BIT-EXACT**

So a persistent fusion is numerically viable in principle; the problem is performance, not correctness.

---

## 3. Full verify budget model (m14 bytes = 1.2469 GB)

Per-round weight bytes (m14 groups=14: head W4, w2/attn/conv Q8, w13g W4):

| stage | count | bytes each | total MB |
|---|---|---|---|
| w13g W4 GLU 15360×2048 | 24 | 16.220 | 389.32 |
| w2 Q8 2048×7680 | 24 | 15.974 | 383.39 |
| in_proj Q8 6144×2048 (conv layers) | 13 | 12.780 | 166.14 |
| out_proj Q8 2048×2048 (conv layers) | 13 | 4.260 | 55.38 |
| qkvg Q8 3088×2048 (attn layers) | 11 | 6.423 | 70.65 |
| op Q8 2048×2048 (attn layers) | 11 | 4.260 | 46.86 |
| head W4 128000×2048 | 1 | 135.168 | 135.17 |
| **total** | | | **1246.9 MB** |

Stage time budget from measured isolated per-stage times (includes ~0.5 µs/launch inter-rep gap; 97 gemv launches ⇒ ~50 µs inflated vs graph):

| model | weighted gemv time |
|---|---|
| current kernels (sum of measured stages) | 1742 µs |
| current graph gemv time (parent breakdown, incl. head) | ~1690 µs |
| all-persistent SL4 (same stages) | 1761 µs (worse) |
| persistent-best (min of current/persistent per stage: current w13g/in_proj/head + persistent SL4 for w2/out/op/qkvg) | **1705 µs** isolated ≈ **1655 µs** graph-adjusted (−2% vs current) |

Weighted effective gemv BW: current 738 GB/s; persistent-best ~753 GB/s (graph-adjusted). The mean is dragged down by w13g (735 → 683 GB/s if persistent) and w13g+w2 dominate 62% of all bytes.

### Barrier count required for a real fused verify schedule

Per layer, the verify dependency chain is:
`qkvg/in_proj gemv → attn_fused/conv_step small → op/out_proj gemv → post small → w13g → w2 → post_ffn small`
Each arrow needs a grid-wide dependency (all 16-row tiles feeding the small kernel, or all x rows feeding the next gemv). That is **6 barriers/layer × 24 = 144**, plus 1 after the final `post_ffn` before `head`, plus 1 after `head` before argmax ⇒ **146 barriers**. Coarsening smalls into neighboring stages via last-block completion or fusing post into a gemv epilogue could remove maybe 2/layer; even an aggressive **100-barrier** schedule remains. Note low-parallelism smalls (k_attn_fused 16 blocks×1024, k_conv 8×256, k_post 1×512) must run while all 80 persistent blocks sit behind barriers — they cannot consume the other SM capacity, and they cannot overlap across the dependency chain, so the current ~150 µs smalls time is not reduced by fusion (and may grow if remapped into a fixed 80-block × 512-thread grid).

### Projections vs current 1.92 ms (kill threshold 1.75 ms)

| projection | gemv | smalls | barriers | total verify | vs 1.92 |
|---|---|---|---|---|---|
| **measured persistent-best, bare-min barriers (144×0.70 µs)** | 1.655 | 0.150 | 0.101 | **1.906 ms** | −0.7% |
| measured persistent-best, 100 barriers bare | 1.655 | 0.150 | 0.070 | **1.875 ms** | −2.3% |
| measured persistent-best, effective barrier 2.4 µs (144) | 1.655 | 0.150 | 0.346 | **2.151 ms** | +12% |
| raw isolated persistent-best + bare 144 barriers | 1.705 | 0.150 | 0.101 | 1.956 ms | +2% |
| all-stages-SL4 persistent + bare 144 | 1.711 | 0.150 | 0.101 | 1.962 ms | +2% |
| *unreachable floor: all 1.247 GB at pure-stream 866.6 GB/s + bare 100 bars* | 1.439 | 0.150 | 0.070 | 1.659 ms | hypothetical only |
| *unreachable floor: all bytes at 1-bar chain BW 829.3 GB/s + bare 100 bars* | 1.504 | 0.150 | 0.070 | 1.724 ms | hypothetical only |

**Even with zero barriers, measured persistent-best gemv (1.655 ms) + smalls (0.15 ms) = 1.805 ms > 1.75 ms.** Any barrier/imbalance cost pushes 1.87–2.15 ms. Only the hypothetical "every kernel streams like a trivial read kernel" case dips under 1.75 ms, and that is directly contradicted by the measured persistent kernel rates (683–815 GB/s, weighted 753 GB/s).

Canonical LDTIME sanity check on this box (K=4, 63 rounds, ids_prose / ids_json_users): `verify 2.21 ms, draft 0.011 ms, round 2.21 ms` — slower than the parent's 1.92 ms reference (different prompt/K/thermal state perhaps), so the projection is compared against the stricter parent 1.92 ms baseline; against the locally observed 2.21 ms it fails by even more. (Our baseline runs gave acc=0 and token 0 for ids_prose; timing only used as sanity check, projection rests on probe measurements.)

---

## 4. Why it fails (mechanism) and risks if revisited

1. **No bandwidth headroom on the dominant stages.** r3's launched kernels are already balanced and near their achievable kernel BW (w13g 735 GB/s at 960×128 = exactly 12 blocks/SM; head 815 GB/s). Persistent variants lose 5–7% on w13g and ~1–2% on head due to lower occupancy/register pressure (fused multi-stage kernel occupancy drops to 1 blk/SM at 512 threads), and only gain on small 128-tile Q8 shapes. Net gemv gain ≤2%.
2. **Tile granularity/wave balance.** w2 (128 tiles) cannot use all 80 SMs at 16-row granularity: 64 blocks already process 2 tiles each, and any 80-block mapping leaves 48 blocks with 2 tiles = same critical path; splitting K per tile adds reduction overhead. Persistent scheduling only helps if tiles are split finer (not attempted here; would risk bit-exactness/overhead).
3. **Barriers + load-imbalance tax.** Bare grid.sync is cheap (0.70 µs), but every barrier waits on the slowest block. Chain 2bar vs 1bar = ~2.4 µs/barrier effective. 100–146 serialized stage boundaries erase any small BW gain; low-parallelism smalls (1–16 blocks) leave 64–79 SMs idle inside a persistent grid.
4. **Resource conflicts.** A single megakernel must compile attention/conv/post plus three gemv families into one function: max register count determines occupancy for all stages (measured chain kernel: 1 blk/SM at 512 threads), attention's 1024-thread/5×smem shape doesn't co-reside cleanly, and `__launch_bounds__` forced register caps would spill the gemv hot loops.
5. **Bit-exactness is achievable.** Persistent SL4 gemv stages matched canonical kernels byte-for-byte on real nonzero data (0/122880 and 0/40960 differing bytes). Numerics is not the blocker; scheduling/throughput is.

**Recommendation: NO-GO for the persistent megakernel path at r3.** Kill criterion `projected verify > 1.75 ms` is met (best measured-construction projection 1.87–1.91 ms, 1.805 ms even before barriers). Remaining upside is ~0–2% at high implementation risk (attention/conv/post re-hosting, cross-block barriers inside every layer, register pressure). If further round-time work is wanted, target the existing stage bottlenecks instead: w2's 64-block wave (maybe finer tiles/split-K or fusing post_ffn epilogue into the same launch), w13g instruction overhead vs 866 GB/s stream ceiling, and graph node count/gaps (current gaps ~0.1 ms) — all lower-risk than a megakernel.

---

## Artifacts (local `/home/neil/share/lfm3-runner/w4/mega/`, remote `/home/neil/qengine-src-w4/mega/`)

- `barrier_probe.cu` / `barrier_probe` / `barrier_probe.log` — atomic + cooperative barrier benchmark.
- `gemv_probe.cu` / `gemv_probe` — persistent vs launched gemv microbench, 24-layer chain, bitwise check. (`extracted_kernels.cuh`, `gen_probe.py` build pieces.)
- `gemv_probe.log` (first run), `gemv_probe2.log` (stage sweep), `gemv_probe3.log` (final + bitwise check).
- Reproduce:
  - `flock /tmp/lfm3-gpu1.lock bash -lc 'CUDA_VISIBLE_DEVICES=1 /home/neil/qengine-src-w4/mega/barrier_probe'`
  - `flock /tmp/lfm3-gpu1.lock bash -lc 'CUDA_VISIBLE_DEVICES=1 /home/neil/qengine-src-w4/mega/gemv_probe'`
- Compile (on VIII, before lock): `nvcc -O3 -arch=sm_86 --use_fast_math -std=c++17 gemv_probe.cu -o gemv_probe` (same for barrier_probe).
