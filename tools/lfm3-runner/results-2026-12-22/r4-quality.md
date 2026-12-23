# w1/w3 quantization quality tuning + selective W8 w13 layers (w4/quality, Dec 22)

All GPU runs on VIII GPU1 under `flock /tmp/lfm3-gpu1.lock`, `CUDA_VISIBLE_DEVICES=1`,
`QE_GEMM_H16=0 QE_PREFILL_INT8=0 QE_GEMM_TUNE=0`. PPL harness:
`PPLFILE=/home/neil/raw_ids_4k_boschunk.txt PPLCHUNK=1024` (baseline sub-m14 = 18.066,
mean_nll 2.89403, 13.5 s/probe). Speed/acceptance: LDSPEC path
`LDSPEC=1 LD_GEMV16=1 LD_INT4=1 LDTIME=1`, fixed `LDK=4` (adaptive `A` measured separately),
prompts from `/home/neil/qengine-src-w3/mix2/ids/`. Determinism caveat: PPL is deterministic for a
fixed checkpoint (re-running the GPTQ recipe with a different BLAS thread count changes weights at
quantization boundaries enough to shift PPL by ~0.002); tok/s has ±2–4% run-to-run noise and token
trajectories/draft acceptance shift with any weight change (paired same-session comparisons only).

## TL;DR

- **w1/w3 W4 already had 0.19–0.31 PPL of purely-hyperparameter headroom at the same bytes.**
  The original recipe (512-tok calib, damp=0.01·dmean, clips `(1.0,.95,.9,.85)`) is badly
  under-damped/under-clipped. Wide per-group clip search `{1.0,.975,…,0.75}` + damp 0.07·dmean
  gives **PPL 17.873 (−0.193)** with clean generation and `avg5` speed 96.2% of m14.
- damp 0.03 gives the best PPL (**17.755, −0.311**) but introduces a clean-prose loop on
  `water128` (rep5 0.60 vs 0.15) and users128 draft acceptance drop (2.88→2.28): rejected as default.
- **Selective W8 on w1/w3 is an effective bytes upshift, better PPL/byte than head W8 (m15).**
  W8 on 4 layers `0,1,3,14` (+62.9 MB, +5.0% target bytes) on top of the tuned W4 gives
  **PPL 17.686 (−0.380)**, all clean-prose prompts loop-free, `avg5` speed 93.3% of m14
  (m15 head-W8 is 17.936 at +131 MB and ~9% slower).
- All-24-layers W8 (PPL 17.390) is not worth it: +377 MB, ~26% slower avg5, and a bottle128 loop.
- 2048-token calib is *also worse for INT8 GPTQ* (mean rel 0.00934 vs 0.00743 for 512-token),
  but unlike the 4-bit case the PPL penalty is negligible (17.399 vs 17.396) — and plain
  min-max RTN-INT8 is just as good (rel 0.00690, PPL 17.390).

## Delivered variants on VIII

| variant dir | W4 | W8 w13 layers | file MB | GB/round | PPL | ΔPPL vs m14 |
|---|---|---|---:|---:|---:|---:|
| `/mnt/nvme/lfm3-lab/lfm3-1.7b-sub-m14` (baseline) | base | – | 1772.0 | 1.405 | 18.066 | 0 |
| **`/mnt/nvme/lfm3-lab/lfm3-1.7b-q-w13t-d07`** | damp 0.07, clips B | – | 1772.0 | 1.405 | **17.873** | **−0.193** |
| **`/mnt/nvme/lfm3-lab/lfm3-1.7b-q-w13t-d07-w8t4`** | damp 0.07, clips B | 0,1,3,14 (RTN-int8) | 1834.9 | 1.468 | **17.686** | **−0.380** |

`clips B = (1.0, 0.975, 0.95, 0.925, 0.9, 0.875, 0.85, 0.825, 0.8, 0.775, 0.75)`, per-row/per-group
block-MSE search; `damp` is added to H diag as `damp*mean(diag(H))`; both W4 variants keep the exact
m14 int4 g128 byte layout (canonical `/home/neil/qengine-src/lfm3-mix` loads `q-w13t-d07` unchanged;
the w8t4 variant requires the patched binary `qengine-src-w4/quality/lfm3-mix-w13`, which reads the
`w13=<layers>` line in `groups.txt`; canonical ignores it and would misread W8 tensors).

### Main benchmark (K4, same-session paired, tok/s)

| variant | PPL | heat256 | users128 | code128 | math128 | photo256 | avg5 | % base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sub-m14 | 18.066 | 1297.9 | 1742.8 | 1073.0 | 1230.9 | 742.8 | 1217.5 | 100% |
| q-w13t-d07 | 17.873 | 1108.1 | 1741.8 | 997.3 | 1258.6 | 750.2 | 1171.2 | 96.2% |
| q-w13t-d07-w8t4 | 17.686 | 1152.0 | 1670.8 | 973.0 | 1205.1 | 678.3 | 1135.8 | 93.3% |

Adaptive default (`--kmode A`, no LDK): avg5 base 1288.9, d07 1251.0 (97.1%), w8t4 1207.7 (93.7%);
JSON users128 is 2048→2043→1956 tok/s. Belief: bytes/round are 1.405/1.405/1.468 GB.

### Acceptance and repetition (K4; `tok/round`, `acc/round`, rep5)

| prompt | m14 tr / accr / rep | d07 tr / accr / rep | w8t4 tr / accr / rep |
|---|---|---|---|
| heat256 | 2.91 / 1.94 / 0.84 (loop, baseline) | 2.51 / 1.52 / 0.48 | 2.69 / 1.69 / 0.51 |
| users128 | 3.88 / 2.88 / 0.32 (JSON structural) | 3.88 / 2.85 / 0.32 | 3.88 / 2.85 / 0.32 |
| code128 | 2.37 / 1.39 / 0.01 | 2.21 / 1.24 / 0.03 | 2.25 / 1.25 / 0.03 |
| math128 | 2.72 / 1.72 / 0.10 | 2.78 / 1.80 / 0.08 | 2.78 / 1.78 / 0.10 |
| photo256 | 1.67 / 0.67 / 0.00 | 1.68 / 0.68 / 0.02 | 1.59 / 0.59 / 0.00 |
| photo128 | 1.86 / 0.84 / 0.00 | 1.60 / 0.59 / 0.00 | 1.60 / 0.59 / 0.00 |
| water128 | 1.75 / 0.77 / 0.15 | 2.13 / 1.12 / 0.09 | 1.73 / 0.72 / 0.00 |
| bottle128 | 1.94 / 0.94 / 0.08 | 2.29 / 1.27 / 0.20 | 2.13 / 1.12 / 0.07 |
| longsum128 | 2.56 / 1.56 / 0.08 | 2.33 / 1.33 / 0.04 | 2.42 / 1.42 / 0.02 |
| elements128 | 3.12 / 2.17 / 0.18 | 3.05 / 2.10 / 0.18 | 3.12 / 2.17 / 0.18 |
| convert128 | 2.67 / 1.65 / 0.02 | 2.98 / 1.98 / 0.02 | 2.78 / 1.78 / 0.02 |
| inventory128 | 2.29 / 1.30 / 0.07 | 3.20 / 2.20 / 0.15 | 3.12 / 2.12 / 0.15 |

No clean-prose loop for d07 or w8t4 (w3/mix2 gate: prose rep5 > 0.4 = loop; heat256 loops on m14 itself).
d07 improves water/longsum/inventory/convert draft acceptance; loses on heat (loop difference),
code and photo128. w8t4 keeps users acceptance unchanged and water/bottle/photo clean.

## Part 1 — w1/w3 W4 GPTQ hyperparameter sweep (512-token calib, 48 modules)

Implementation `gptq13_tune.py` reproduces the original recipe bit-exactly on module 0
(`p,s` identical to cache), then adds damp / clip-set / clip-error-weight axes.
Rel err is weight rel error; PPL is the engine full-model probe after repacking only w1/w3 W4.

| tag | damp | clip set | clip err weight | mean rel (48 mods) | PPL | notes |
|---|---:|---|---|---:|---:|---|
| d01_a | 0.01 | base (4) | none | 0.11869 | 18.068 | baseline reproduction |
| d001_a | 0.001 | base (4) | none | 0.11908 | 18.003 | |
| d003_a | 0.003 | base (4) | none | 0.11897 | — | |
| d03_a | 0.03 | base (4) | none | 0.11806 | 17.956 | damp alone −0.11 |
| d001_b | 0.001 | wide B (11) | none | 0.11618 | 17.930 | |
| d003_b | 0.003 | wide B | none | 0.11608 | 17.891 | clean |
| d01_b | 0.01 | wide B | none | 0.11580 | 17.956 | |
| d03_b | 0.03 | wide B | none | 0.11518 | **17.755** | best PPL; **water128 loop → rejected default** |
| d05_b | 0.05 | wide B | none | 0.11470 | 17.813 | water loop 0.59 |
| d07_b | 0.07 | wide B | none | 0.11430 | **17.873** | **chosen: clean + best speed** |
| d10_b | 0.10 | wide B | none | 0.11379 | 17.838 | clean, users −15% |
| d15_b | 0.15 | wide B | none | 0.11314 | 17.866 | water + longsum loops |
| d20_b | 0.20 | wide B | none | 0.11265 | 17.870 | water loop |
| d30_b | 0.30 | wide B | none | 0.11191 | 17.805 | bottle + longsum loops |
| d50_b | 0.50 | wide B | none | 0.11098 | 17.892 | |
| d100_b | 1.0 | wide B | none | 0.10984 | 17.824 | clean, users −25% |
| d1e9_b | 1e9 (RTN+clip) | wide B | none | **0.10740** | 18.212 | pure clip-RTN: best rel, worst PPL → GPTQ error propagation matters |
| d03_c | 0.03 | wide C (16: 1.0→0.70 step .02) | none | 0.11501 | 17.860 | finer/lower clips no PPL gain |
| d03_d | 0.03 | dense D (21: .75→1.0 step .0125) | none | 0.11505 | 17.902 | |
| d05_c | 0.05 | wide C | none | 0.11453 | 17.882 | |
| d10_c | 0.10 | wide C | none | 0.11363 | 17.909 | |
| d20_c | 0.20 | wide C | none | 0.11248 | 17.883 | |
| d01_ah | 0.01 | base | diag(H) | 0.11956 | 17.975 | |
| d01_bh | 0.01 | wide B | diag(H) | 0.11721 | 17.853 | clean-ish (water .41) |
| d03_bh | 0.03 | wide B | diag(H) | 0.11656 | 17.879 | water loop 0.59 |

Findings: (a) clip search wider/lower is the main systematic gain; (b) damping 0.03–0.10 matters
a lot for PPL but the optimum is narrow/non-monotone (0.03 best, 0.07 chosen for clean gens);
(c) RTN-with-clip-search has the lowest weight error but clearly worse PPL (18.21) — output-weighted
GPTQ correction is doing real work; (d) weighting clip MSE by `diag(H)` helps only at low damp;
(e) extended clip grids (step .02/.0125, down to 0.70) don't improve PPL over the 0.025 grid.

### Clean-prose loop screen of W4 candidates (water/bottle/longsum rep5; K4)

| tag | PPL | water | bottle | longsum | avg5 tok/s | verdict |
|---|---:|---:|---:|---:|---:|---|
| m14 | 18.066 | 0.15 | 0.08 | 0.08 | 1217.5 | baseline (heat loops) |
| d03_b | 17.755 | **0.60** | 0.06 | 0.02 | 1120.8 (92.1%) | reject: water loop + users acc drop |
| d05_b | 17.813 | **0.59** | 0.07 | 0.04 | — | reject loop |
| d10_b | 17.838 | 0.13 | 0.27 | 0.02 | 1163.8 (95.6%) | clean, users −15% |
| d100_b | 17.824 | 0.00 | 0.00 | 0.04 | 1109.8 (91.2%) | clean, users −25% |
| d07_b | 17.873 | 0.09 | 0.20 | 0.04 | **1171.2 (96.2%)** | **chosen** |
| d003_b | 17.891 | 0.00 | 0.05 | 0.06 | 1157.2 (95.0%) | clean fallback |
| d01_b | 17.956 | 0.00 | 0.04 | 0.02 | — | clean, small gain |

## Part 2 — selective W8 w1/w3 layers

Engine change (my source copy only): `lfm3_mix_w13.cu` = canonical `lfm3_mix.cu` +
`w13=<layers>` parse from `groups.txt` (or `W13_W8` hex mask), W8 load via `load_w8_concat(w1,w3)`,
non-GLU `mm16`+`k_silu_batch` in prefill and `gemv_call`+`k_silu_mul` in decode. Built with
`nvcc -O2 -std=c++17 -arch=sm_86 -I src lfm3_mix_w13.cu src/common/load_safetensors.cpp -o lfm3-mix-w13 -ldl`
(21 s). Baseline parity: m14 PPL 18.066 and identical K4 speeds/tokens as canonical.

8-bit w13 scheme comparison (all 24 layers W8; 48 modules; PPL engine probe):
| scheme | mean rel err | PPL (all-W8) |
|---|---:|---:|
| GPTQ-int8 512-tok (clips 1.0,.97,.94,.9) | 0.00743 | 17.396 |
| GPTQ-int8 2048-tok | 0.00934 | 17.399 |
| RTN-int8 g128 (amax/127) | **0.00690** | **17.390** |

→ 2048-calib B8 is fine (unlike B4, where 2048 calib regressed); RTN-INT8 matches/beats GPTQ-INT8
here and is used for the delivered W8 layers.

Single-layer W8 PPL deltas vs m14 (18.066; all 24 layers, RTN; delta = lower is better):
l0 −0.091, l1 −0.080, l2 −0.054, l3 −0.062, l4 −0.035, l5 +0.047, l6 −0.021, l7 −0.049,
l8 −0.044, l9 −0.013, l10 −0.028, l11 −0.031, l12 −0.014, l13 −0.020, **l14 −0.099**,
l15 −0.041, l16 −0.030, l17 −0.011, l18 −0.053, l19 −0.042, l20 −0.053, l21 −0.012,
l22 −0.026, l23 −0.028. Early layers 0–4 and layer 14 are the best bytes; late layers 20–23
are only mediocre (−0.109 for all 4). Unlike w2/conv, early w13 layers are *valuable*.

Cumulative sets (on base W4; +15.73 MB per layer):
| set (layers) | MB | PPL | ΔPPL | clean prose / avg5 |
|---|---:|---:|---:|---|
| first2 (0,1) | 31.5 | 17.908 | −0.158 | |
| first4 (0–3) | 62.9 | 17.815 | −0.251 | bottle40 loop 0.93 |
| first6 (0–5) | 94.4 | 17.846 | −0.220 | l5 hurts |
| last2 (22,23) | 31.5 | 18.013 | −0.053 | |
| last4 (20–23) | 62.9 | 17.957 | −0.109 | |
| top2 (0,14) | 31.5 | 17.880 | −0.186 | |
| top4 (0,1,3,14) | 62.9 | 17.775 | −0.291 | clean-ish (water .27, bottle .06, long .27); avg5 1096.6 (90.2%) |
| top6b (0,1,2,3,14,20) | 94.4 | 17.680 | −0.386 | water loop .45; avg5 1077.8 (88.6%) |
| top8b (0,1,2,3,8,14,18,20) | 126.0 | 17.613 | −0.453 | water loop .43; avg5 1114.8 (91.6%) |
| all24 | 377.5 | 17.390 | −0.676 | bottle loop .93; avg5 896.8 (73.7%) |

On top of tuned W4 d07_b (combo packs W4 for non-W8 layers, W8 for selected):
| combo | MB | PPL | ΔPPL | clean prose | avg5 |
|---|---:|---:|---:|---|---:|
| d07 + W8 top2 (0,14) | 31.5 | 17.772 | −0.294 | clean (.09/.09/.04) | 1138 (93.5%) |
| **d07 + W8 top4 (0,1,3,14)** | 62.9 | **17.686** | **−0.380** | **clean (.00/.07/.02)** | **1135.8 (93.3%)** |
| d03 (17.755) + W8 top4 | 62.9 | 17.624 | −0.442 | water .55 loop, bottle .68 → reject | |
| d03 + W8 top8b | 126.0 | 17.546 | −0.520 | water .54, bottle .93 loops | |
| d07 + W8 top6b | 94.4 | 17.582 | −0.484 | (not fully screened) | |

## Recommendation

1. **Best same-bytes quality upgrade: `/mnt/nvme/lfm3-lab/lfm3-1.7b-q-w13t-d07`** (w1/w3 W4 GPTQ
   damp 0.07·dmean + wide clip grid B; no layout or binary change; canonical `lfm3-mix` works).
   PPL 18.066 → 17.873 (−0.193, mean_nll 2.8940→2.8833), no clean-prose loops, users128 acceptance
   unchanged, avg5 96.2% of m14 (paired; math +2%, photo256 +1%, code −7%, heat loop trajectory
   differs). Extended 12-prompt average is 1147.3 vs 1113.5 (+3.0%) but per-prompt is mixed:
   water128 +21%, bottle128 +18%, inventory128 +40%, photo128 −13%, longsum128 −9%.
2. **Best modest bytes upshift: `/mnt/nvme/lfm3-lab/lfm3-1.7b-q-w13t-d07-w8t4`** (adds RTN-INT8
   w1/w3 on layers 0,1,3,14; +62.9 MB = +5.0% target bytes). PPL 17.686 (−0.380), i.e. +0.35 above
   BF16 17.036; clean on all 12 prompts; avg5 93.3% of m14 (users acceptance 2.85 vs 2.88; photo
   −8.7%, code −9.3%, math −2.1%). Requires patched binary `lfm3-mix-w13` + `groups.txt` `w13=` line.
   This dominates head-W8 m15 (17.936 at +131 MB, ~9% slower, water loop).
3. **Keep m14 as fallback** if zero behavioral change / canonical-binary-only is required; the
   d03_b (17.755) PPL-max variant is rejected as default because of its water128 loop and users
   acceptance drop (−15% tok/s). All-24 W8 is rejected (bytes/speed/loops).
4. Honest caveat: PPL gains here are real but PPL is a coarse gate; prose loops and draft acceptance
   are sensitive to quantization-induced trajectory changes. Validate any replacement on IFEval/GSM8K
   and a wider prompt set before promoting default.

## Exact commands

Build final variants on VIII (2 s each, outside lock):
```
cd /home/neil/qengine-src-w4/quality
BASE=/mnt/nvme/lfm3-lab/lfm3-1.7b-sub-m14 W4_DIR=$PWD/sweep2/d07_b W8_LAYERS= \
  OUT=/mnt/nvme/lfm3-lab/lfm3-1.7b-q-w13t-d07 TAG=w13t-d07 python3 pack_q.py
BASE=/mnt/nvme/lfm3-lab/lfm3-1.7b-sub-m14 W4_DIR=$PWD/sweep2/d07_b \
  W8_DIR=$PWD/sweep8/b8rtn W8_LAYERS=0,1,3,14 \
  OUT=/mnt/nvme/lfm3-lab/lfm3-1.7b-q-w13t-d07-w8t4 TAG=w13t-d07-w8t4 python3 pack_q.py
```
Eval one variant (PPL + 5-prompt suite, K4; ~25 s):
```
flock /tmp/lfm3-gpu1.lock bash -lc 'cd /home/neil/qengine-src-w4/quality && \
python3 qeval.py --bin ./lfm3-mix-w13 --md /mnt/nvme/lfm3-lab/lfm3-1.7b-q-w13t-d07-w8t4 \
  --tag check --prompts heat256,users128,code128,math128,photo256 --kmode K4'
```
Rebuild binary:
```
cd /home/neil/qengine-src && nvcc -O2 -std=c++17 -arch=sm_86 -I src \
  /home/neil/qengine-src-w4/quality/lfm3_mix_w13.cu src/common/load_safetensors.cpp \
  -o /home/neil/qengine-src-w4/quality/lfm3-mix-w13 -ldl
```
Local artifacts (`/home/neil/share/lfm3-runner/w4/quality/`): `gptq13_tune.py`, `sweep_w13.py`,
`configs_w13*.json`, `quant8_w13.py`, `pack_q.py`, `qeval.py`, `probe_*.sh`, `screen_w4.sh`,
`full_var.sh`, `lfm3_mix_w13.cu`, `sweep*/` (all npz), `sweep8/`, `remote_results.jsonl`,
`build_final.sh`, this `RESULTS.md`.
Remote keeps only `/mnt/nvme/lfm3-lab/lfm3-1.7b-q-w13t-d07`,
`/mnt/nvme/lfm3-lab/lfm3-1.7b-q-w13t-d07-w8t4`, and `qengine-src-w4/quality/` (binary, sources,
packer, d07_b + b8rtn npz, results.jsonl); losing model dirs and scratch were deleted.
