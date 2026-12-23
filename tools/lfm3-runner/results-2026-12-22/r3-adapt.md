# w3-adapt — adaptive verify-depth policy tuning (LFM3-1.7B SPEC, m14)

All measurements on VIII GPU1 under `/tmp/lfm3-gpu1.lock`, binary built from the
patched generator in this directory (`lfm3-mix-ad-final`, source `lfm3_mix.cu`),
canonical model /mnt/nvme/lfm3-lab/lfm3-1.7b-sub-m14, libqengine read-only,
env `LDSPEC=1 LD_GEMV16=1 LD_INT4=1 LDTIME=1 QE_GEMM_H16=0 QE_PREFILL_INT8=0
QE_GEMM_TUNE=0 CUDA_VISIBLE_DEVICES=1`. 13 prompts, gen 256 for heat/photo and
128 otherwise. Single runs have ~±1% GPU-clock/session noise; top candidates were
repeated 3x. All runs on the current merged-r2 binary; old w2/accept fixed-K4
numbers were measured on an earlier binary and are ~4.5% slower on clean prompts.

## Recommended policy (now generator default in make_ld.py)

`KMIN=4, KMAX=6, K0=6`, `LDAPOL=2` windowed policy:

- Start at **K=6** (no probing at K4/K5 on high-accept prompts).
- Raise K (if `K<KMAX`): **≥2 of the last 8 rounds have `n_acc >= K-1`** (near-cap rule).
- Lower K (if `K>KMIN`): **last 12 rounds have mean `n_acc <= 1.0` AND max `n_acc <= 2`**.
- Reset the observation window on any K change (dwell ≥ 12 rounds).
- Every K in `KMIN..KMAX` is graph-pre-captured; changing K is just a different graph launch.
- `LDK=n` still forces fixed K; `LDADAPT=0` without LDK still gives fixed K4; `LDAPOL=0/1/2`
  selects old-streak / EMA-EV / window policy for reproducibility.

Rationale from measurements: increasing verify depth costs only ~0.008–0.01 ms/round
(verify T rows are dominated by a fixed head-cost; total ms/round is 2.277 (K3) … 2.293
(K6) … 2.312 (K7)), so K6 is near-optimal almost everywhere. The old policy started at
K4 and raised only on 2 consecutive full accepts, losing 3–5% on elements/inventory and
2% on heat; it also lowered on `n_acc<=K-2`×3, which drops high-accept prompts right
back down. The window policy matches K6 on high-accept prompts and drops to K4/K5 only
on genuinely low-accept clean prompts (photo/jsonp/birds/water/bottle), gaining +0.2–0.6%
there.

## Main table (13 prompts; single run means, tok/s)

| prompt (gen) | fixed K4 | current adaptive | fixed K5 | fixed K6 | fixed K7 | **new default** | win46 r1 | win46 r2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| heat256 (256) | 1249.8 | 1309.2 | 1343.9 | 1340.3 | 1334.9 | 1338.1 | 1339.3 | 1337.5 |
| json_users128 | 1704.7 | 1998.2 | 1808.6 | 1996.7 | 1988.8 | 1992.6 | 1996.8 | 1992.3 |
| json_elements128 | 1379.9 | 1408.4 | 1410.6 | 1479.0 | 1474.6 | 1476.5 | 1451.3 | 1451.4 |
| convert128 | 1160.4 | 1179.0 | 1182.2 | 1177.8 | 1173.2 | 1175.9 | 1177.7 | 1175.6 |
| inventory128 | 997.7 | 997.4 | 1053.2 | 1052.4 | 1027.2 | 1049.8 | 1051.7 | 1050.4 |
| code128 | 1044.5 | 1043.7 | 1044.6 | 1042.3 | 1037.2 | 1039.0 | 1041.2 | 1040.2 |
| math128 | 1200.5 | 1199.2 | 1198.7 | 1196.3 | 1191.0 | 1192.5 | 1195.3 | 1193.6 |
| photo256 (256) | 720.7 | 723.4 | 723.1 | 720.0 | 718.4 | 720.0 | 722.7 | 721.7 |
| water128 | 775.5 | 775.5 | 776.0 | 771.6 | 770.9 | 774.9 | 774.0 | 775.2 |
| bottle128 | 855.1 | 854.2 | 868.6 | 849.5 | 861.8 | 865.2 | 864.9 | 863.8 |
| jsonp128 | 839.4 | 838.7 | 838.9 | 834.8 | 833.0 | 837.7 | 837.1 | 836.9 |
| birds128 | 763.8 | 763.4 | 762.9 | 759.9 | 759.0 | 761.1 | 761.4 | 761.4 |
| longsum128 | 1117.3 | 1116.0 | 1116.2 | 1109.9 | 1109.4 | 1112.7 | 1110.3 | 1110.9 |
| **equal-weight mean** | **1062.25** | **1092.79** | **1086.73** | **1102.35** | **1098.42** | **1102.77** | **1101.82** | **1100.84** |

Candidate-policy means (single run, same 13 prompts):
`fixed K3 1009.8`; `fixed K4 1062.3`; `fixed K5 1086.7`; `fixed K6 1102.3`;
`fixed K7 1098.4`; `current adaptive 1092.8`; `s6_cur (start6, old streak rules) 1088.9`;
`ev36 (EMA EV, alpha=.2) 1019.8`; `fastup (K4, raise on n_acc>=K-1 1x) 1101.1`;
`win36 (KMIN3/KMAX6) 1098.0`; `win56 (KMIN5/KMAX6) 1103.1`;
`win37 (KMIN3/KMAX7) 1101.2`; **new default win46 1102.8 / 3-rep mean 1102.6**.

### Repeated runs (thermal/session noise check)

- fixed K6 ×3: 1102.35, 1103.25, 1102.60 → **mean 1102.73**
- new default policy (win46) ×3: 1105.08, 1101.82, 1100.84 → **mean 1102.58**
- New policy and fixed K6 are statistically tied on the mean (Δ −0.01%); the adaptive
  policy has small consistent wins on low-accept clean prompts and matches K6's K=6
  path on heat/users/elements/convert/inventory/code/math/longsum.
- Worst single-prompt mean change vs fixed K4 over 3 reps: `math128 −0.5%`,
  `longsum128 −0.5%`, `code128 −0.3%` (all far inside the 1–2% ceiling); all other
  prompts ≥ fixed K4, with big wins on heat +7.1%, users +17.1%, elements +5.9%,
  inventory +5.4%.
- `json_elements` win46_r1/r2 both ran at 2.321 ms/round vs 2.28 ms/round on the other
  five runs (identical rounds=38, acc=92, hist); that −1.25% 3-rep dip is a clock/thermal
  artifact, not a policy path difference (same K=6 every round).

## Wider range and policy-rule negatives

- **KMIN=3**: fixed K3 is −8.4% mean vs K6 (heat −13%, users −26%); adaptive KMIN3
  (`win36`) is ~tied/slightly below KMIN4 (`win46`): photo reaches K3 but gains only
  noise-level 0.1–0.4%; other low-accept prompts stop at K5/K4. K3 risks losing
  occasional 4-token runs (bottle K3 −3.8% vs K4 fixed). Keep KMIN=4.
- **KMAX=7**: fixed K7 −0.4% vs K6; `win37` raises users/elements/heat to K7
  (near-cap 2/8 trigger), elements drops −2.3% (1446 vs 1476) and users is flat
  (1992 vs 1993); extra K7 row cost (~+0.01–0.02 ms/round) is not repaid. Keep KMAX=6.
- **Start-at-6 with old streak lowering (`s6_cur`)**: worse (1088.9) because `n_acc<=K-2`
  ×3 drops heat/elements/inventory right back to K4/K5. The lowering rule must be
  sustained-low-like, not K−2.
- **Aggressive raise only (`fastup`: K4 start, `n_acc>=K-1` 1× raise, old lowering)**:
  1101.1 mean; reaches K6 fast on heat (1359.8) and convert (1206.5) but oscillates on
  inventory (998.4) because lowering fires again; raising without fixing lowering is
  not enough.
- **EMA expected-value policy (`ev36`, q_surv EWMA alpha=.2, cost c0=2.25 c1=.01)**:
  1019.8 mean, rejected. Rare full-accept probabilities (q6≈0.07 on heat) are too noisy
  for alpha=.2; when K drops, higher-position q's freeze at a low estimate and the
  policy gets stuck at K4/K5 (users 1477 vs 1997). Slower alpha .05 was still worse;
  a windowed max/mean rule is more robust for these short prompts.

## Pre-capture vs lazy/dynamic capture (task item 4)

Measured with `LDPRECAP=1` (adds a `LDPRECAP pre_capture_ms=...` line) and `LDLAZY=1`:

| setup | pre-capture upfront | first-use captures | gen16 total (pre+gen) | gen128 total |
|---|---:|---|---:|---:|
| K4..K6 pre-capture (4 graphs) | 2.02 ms | — | — | — |
| K3..K7 pre-capture (5 graphs) | 4.15–4.44 ms | — | 22.4 ms | 129.4 ms |
| K3..K7 lazy capture (`LDLAZY=1`) | 0.21 ms (draft graph) | K6 0.50 ms; K5 0.58–0.78 ms | 19.0 ms | 126.0 ms |
| `LD_NOGRAPH` eager gen16 | 0 ms | n/a | 19.4 ms gen (2.42 ms/round) | — |

Wall time is dominated by model load (~1.4 s): gen16 wall 1.43 s pre vs 1.41 s lazy;
gen128 wall 1.52 vs 1.51 s. Pre-capture is ~0.8 ms/graph, i.e. only ~4 ms for the full
K3..K7 range. For very short generations (<32 tokens) lazy capture saves ~3.5 ms
(~15% of the 18–22 ms generate+setup time); for gen≥128 it is <1%. All K pre-capture is
simpler and avoids first-switch capture spikes; lazy is available via `LDLAZY=1` and
was verified token-identical.

## Draft confidence (`dev_margin`) — inspected, predictive, not adopted

`LdCtx.dev_margin` is written per draft row by `k_ld_argmax` / merge as top1−top2 logit
margin; we added an env-gated `LD_MARGLOG=1` dump (32 B copy). Correlation is strong:
e.g. at K6, accepted tokens have mean margin 4.4–6.0 (users/code pos1) vs 1.0–1.4 for
rejected; photo pos1 2.61 accepted vs 1.09 rejected; across positions accepted means
~1.5–6.4 vs rejected ~0.5–1.4. So margins are a usable per-round confidence signal.
Not adopted in the default policy because the verify row cost is only ~0.008–0.01 ms
(~0.4%/row), so even oracle per-round K selection buys <~0.7% mean over K6; margin
gating risks truncating accepted runs and adds a per-round D2H copy for marginal gain.
Worth revisiting only if per-row verify cost rises substantially.

## Token equality check

Every candidate run in `results/` (adaptcur/adaptcur2, ev36, fastup, fixed K3/K4/K5/K6/K7,
s6_cur, win36, win37, win46 ×3, win56, final_default) was compared `LDSPEC_GEN` line-by-line
against fixed K4 on all 13 prompts: **247/247 runs identical, 0 mismatches**. K changes
only choose verify depth; generated token streams are unchanged.

## Artifacts / rebuild

- `w3/adapt/make_ld.py` — patched generator (policy default = win46 above; env knobs
  `LDAPOL`, `LDKMIN/KMAX/K0`, `LD_WIN`, `LD_LO_MEAN`, `LD_DROP_MAX`, `LD_HI_*`, `LD_ALPHA`,
  `LDLAZY`, `LDPRECAP`, `LD_MARGLOG`; all off by default except the new policy).
- `w3/adapt/make_ld.adapt.patch` — canonical-path-normalized diff vs `make_ld.py` @0cf4b5b.
- `w3/adapt/lfm3_ld.cu`, `lfm3_mix.cu` regenerated; `w3/adapt/lfm3-mix-ad-final` binary
  (VIII copy: `/home/neil/qengine-src-w3/adapt/lfm3-mix-ad-final`).
- `w3/adapt/results/*` — per-prompt logs + walls for all policies; `results/diag/*` —
  pre-capture/lazy and margin diagnostics.
- Build: `cd /home/neil/qengine-src-w3/adapt && nvcc -O2 -std=c++17 -arch=sm_86 -I
  /home/neil/qengine-src/src lfm3_mix.cu /home/neil/qengine-src/src/common/load_safetensors.cpp
  -o lfm3-mix-ad-final -ldl`.
