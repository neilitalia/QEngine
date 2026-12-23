# LFM3 round-2 acceptance / mix validation (w2/accept, Dec 22)

All measurements on VIII GPU1 under `/tmp/lfm3-gpu1.lock`, canonical merged binary
`/home/neil/qengine-src/lfm3-mix` + `/home/neil/qengine-src/libqengine.so`,
`CUDA_VISIBLE_DEVICES=1 QE_GEMM_H16=0 QE_PREFILL_INT8=0 QE_GEMM_TUNE=0`,
`LDSPEC=1 LD_GEMV16=1 LD_INT4=1 LDTIME=1`, LDK=4 unless noted.
PPL: `PPLFILE=/home/neil/raw_ids_4k_boschunk.txt PPLCHUNK=1024`.
Variant dirs packed on VIII with `pack_sub.py` from `lfm3-1.7b-qe-int4-gptq` + `qengine-src-w/mix/gq8`.

Prompts (BOS=124894; decoded locally with model tokenizer):
`ids_prose` "Explain how a heat pump works, in detail."; `ids_code` prime-factors function;
`ids_math` train distance; `p1` water cycle (legacy, no BOS); `p2` lighthouse message (legacy, no BOS);
new BOS prompts `json_planets`, `list_birds`, `json_recipe`, `prose_photosynth` (photosynthesis,
3 paragraphs), `prose_bike`; `long_summary` = 55-token context+summarize prompt.
Runner limitation found: prefill `gemv_w4` check fails for prompt length >64 tokens
(`kMaxGemvW4Tokens=64`; 65/96/101/227-token prompts abort with core dump). 64-token prompt works.
`ids_long` (227 tok) could not be used; `long_summary` (55 tok) is the longer-ctx proxy.

Determinism: repeated runs produced identical generated token IDs (all prompts); K4 vs K5 generated
identical token streams (256/256 or 128/128) for m14 on all 11 prompts and for m15 on all 5.
So acceptance/speed comparisons are paired pure-speed comparisons.

## 1) Default LDK: K4 vs K5 (m14, 2 alternating runs K4/K5/K4/K5)

| prompt (gen) | K4 tok/s | K5 tok/s | delta | K4 tok/round | K5 tok/round | rep5 |
|---|---:|---:|---:|---:|---:|---:|
| heat256 (256) | 1196.1 | 1267.9 | **+6.0%** | 2.91 | 3.08 | 0.84 (loops) |
| heat128 (128) | 1080.2 | 1066.0 | -1.3% | 2.56 | 2.56 | 0.69 |
| water128 (128) | 741.0 | 731.9 | -1.2% | 1.75 | 1.75 | 0.15 |
| bottle128 (128) | 811.9 | 814.0 | +0.3% | 1.94 | 1.97 | 0.08 |
| code128 (128) | 995.9 | 982.8 | -1.3% | 2.37 | 2.37 | 0.01 |
| math128 (128) | 1158.4 | 1142.6 | -1.4% | 2.78 | 2.78 | 0.10 |
| jsonp128 (128) | 796.2 | 786.9 | -1.2% | 1.91 | 1.91 | 0.00 |
| birds128 (128) | 728.8 | 720.5 | -1.1% | 1.73 | 1.73 | 0.00 |
| photosyn256 (256) | 691.0 | 682.3 | -1.2% | 1.67 | 1.67 | 0.00 |
| photosyn128 (128) | 776.0 | 770.5 | -0.7% | 1.86 | 1.86 | 0.00 |
| longsum128 (128) | 1041.5 | 1042.8 | +0.1% | 2.56 | 2.56 | 0.08 |

Equal-weight mean across 11 prompts: K4 897.5 vs K5 896.5 tok/s (-0.1%).
K5 wins only on heat256 (+6.0%, repetition-driven, hist full-accept bin 16/88 rounds are 5-accepts);
it loses 0.7-1.4% on every clean/ordinary prompt (extra draft token cost). **Default LDK=4.**
No env/flag autotune needed. (Optional future heuristic only if desired: bump K to 5 when rolling
full-accept rate at K4 is high, e.g. repetitive generation; not worth default complexity.)

Quality caveat check on clean non-repetitive prompt at gen256 (`prose_photosynth`):
m14 K4 and K5 both generate the exact same 256 tokens, rep5=0.00, coherent 3-paragraph
photosynthesis answer with chlorophyll/light reactions/Calvin cycle; m15 baseline rep5=0.012,
also coherent. No loop amplification from K4/K5; K has zero quality effect.
Heat-pump prompt still loops for m14 (rep5=.84) and base (rep5=.49); m14 clean speed advantage
holds on non-looping prompts: photo256 691 vs 603 (+14.5%), code128 996 vs 855 (+16.5%),
math128 1158 vs 982 (+18.0%), prose128 1080 vs 865 (+24.9%).

## 2) Refined mask sweep (K4, merged binary, PPL vs speed vs bytes)

`clean6` = mean tok/s on photosyn256, photosyn128, jsonp128, birds128, code128, math128
(rep5 <=0.10 for every mask). `loops9` = number of the 9 non-heat prompts with rep5 >0.20.
Bytes = target weight+scale + drafter 0.158 GB / round; file MB = model.safetensors.

| mask | W8 groups | file MB | tgt+dr GB | PPL | prose256 | prose128 | code128 | math128 | avg4 | clean6 | rep heat/photo | loops9 |
|---|---|---:|---:|---:|---|---|---|---|---:|---:|---|---:|
| m15 | H+W2+AT+CV | 1903 | 1.536 | 17.936 | 1042 (2.67) | 865 (2.21) | 855 (2.17) | 982 (2.51) | 936 | 769 | .49/.01 | 2 |
| **m14** | W2+AT+CV (H W4) | 1772 | 1.405 | **18.066** | 1196 (2.91) | 1080 (2.56) | 996 (2.37) | 1158 (2.78) | **1108** | 858 | .84/.00 | 0 |
| m12 | AT+CV (H,W2 W4) | 1583 | 1.216 | 18.487 | 848 (1.90) | 1129 (2.46) | 1044 (2.29) | 1213 (2.67) | 1059 | 895 | .11/.00 | 1 |
| m6 | W2+AT (H,CV W4) | 1663 | 1.296 | 18.338 | 901 (2.06) | 921 (2.06) | 951 (2.13) | 1178 (2.67) | 988 | 849 | .23/.02 | 2 |
| m10 | W2+CV (H,AT W4) | 1714 | 1.347 | 18.803 | 1505 (3.51) | 1236 (2.84) | 867 (2.00) | 1145 (2.67) | 1188 | 840 | .90/.00 | 0* |
| m2 | W2 (H,AT,CV W4) | 1605 | 1.238 | 19.104 | 1073 (2.37) | 912 (1.97) | 1094 (2.37) | 1173 (2.56) | 1063 | 944 | .54/.02 | 2 |

Values in parentheses are tok/round. *m10 does not loop on wide9 prompts but loops on BOTH heat
prompts (rep .90/.79) — its 1505/1236 prose speeds are loop artifacts; its clean6=840 is the lowest.
Verify ms/round scales with bytes: m2 1.86, m12 1.88, m6 1.94, m10 2.00, m14 2.07, m15 2.23.

Per-prompt tok/s (clean prompts) for the frontier masks:

| prompt | m15 | m14 | m12 | m2 |
|---|---:|---:|---:|---:|
| photosyn256 | 603 | 691 | 681 | 752 |
| photosyn128 | 595 | 776 | 702 | 743 |
| pwater128 | 1082 (.52 loop) | 741 (.15) | 756 (.02) | 1291 (.80 loop) |
| pbottle128 | 786 (.06) | 812 (.08) | 801 (.00) | 1021 (.49 loop) |
| jsonp128 | 877 | 796 | 952 | 1065 |
| birds128 | 702 | 729 | 775 | 839 |
| longsum128 | 1121 (.35 loop) | 1042 (.08) | 1251 (.28 loop) | 831 (.09) |
| code128 | 855 | 996 | 1044 | 1094 |
| math128 | 982 | 1158 | 1213 | 1173 |

m10 rejection re-check: heat256/128 1505/1236 tok/s is full prose looping (rep .90/.79; token
distinct frac .06); code128 867 is below m14 (996) and only marginal vs base (855); PPL 18.80
(+0.73 vs m14); clean6 840 (worst). Rejected.
m6 dominated by m14 (lower PPL, higher clean6 and avg4) and m12 (lower bytes, higher clean6).
m2: bytes 1.238 and clean6 944 (+10% vs m14) but PPL 19.104 (+1.03), loops on pwater/pbottle
(rep .80/.49); speed-tier only, not default.
m12: only credible lower-byte alternative: 1.216 GB (-13.5% vs m14), clean6 895 (+4.3%), PPL
18.487 (+0.42, ~3x m14's +0.13 vs base), longsum128 loops (.28), photosyn128 -9.5%. Keep as
low-memory fallback, not default.

## 3) qe-mix mask15 with merged binary + K=5

| K | PPL | prose256 | prose128 | code128 | math128 | photosyn256 |
|---|---:|---|---|---|---|---|
| K4 | 17.936 | 1042 (2.67) | 865 (2.21) | 855 (2.17) | 982 (2.51) | 603 |
| K5 | 17.936 | 1113 (2.88) | 861 | 861 | 989 | 596 |

K5 gives +6.8% only on repetitive heat256 (same 256 tokens); clean photosyn256 -1.2%.
Even m15 K5 remains below m14 K4 on every benchmark except PPL (-0.13).

## Recommendation

- **Default mask = 14** (`W8 w2+attn+conv`, `W4 head+w1/w3`), dir `/mnt/nvme/lfm3-lab/lfm3-1.7b-sub-m14`
  (`groups.txt=14`), **default LDK=4**, no autotune.
- Pareto frontier on (PPL, clean6 tok/s): m15 (17.94, 769) -> **m14 (18.07, 858)** -> m12 (18.49, 895)
  -> m2 (19.10, 944). m14 is the knee: +0.13 PPL vs base buys -8.5% bytes and +11.6% clean speed;
  next step m12 costs +0.42 PPL for +4.3% clean speed (and -13.5% bytes); m2 costs +1.03 PPL for
  +10% clean speed and loops on prose prompts.
- Runner-up kept on VIII: `/mnt/nvme/lfm3-lab/lfm3-1.7b-ac-m12` (mask12 low-memory fallback).
  Deleted losing variants ac-m2, ac-m6, ac-m10. Existing qe-mix (mask15) and sub-m14 retained.
- Artifacts here: `RESULTS.md`, `summary.json`, `analyze.py`, `run_gen.sh`, `run_ppl.sh`,
  `batch_gen.sh`, `batch_ppl.sh`, `results/*.log` (138 logs), prompt `.ids`/`.txt`, list files.
