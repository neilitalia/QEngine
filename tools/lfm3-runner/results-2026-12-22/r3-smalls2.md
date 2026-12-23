# round-3 w3/smalls2: smalls2 ported onto gemv2+draft2+adaptive canonical

## Deliverables (local `/home/neil/share/lfm3-runner/w3/smalls2`)
- `lfm3_spec.cu` — canonical + ported smalls2 changes; `patch_lfm3_spec.diff` (vs canonical).
- `make_ld.py`, `patch_make_ld.diff` (clean anchor-only diff vs canonical), `make_mix.py`
  — local copies differ from canonical ONLY in input/output paths (per task copy rule) plus the
  anchor #4 `k_post_batch<<<T, 512` -> `256` update; `make_mix.py` path-only.
- `lfm3_ld.cu`, `lfm3_mix.cu` — regenerated with local scripts (self-contained snapshots).
- `lfm3-mix-s2` — binary built on VIII; md5 `eb10c5bc264703344a56b4aeb05785c6`
  (same file at `/home/neil/qengine-src-w3/smalls2/lfm3-mix-s2`).
- `ab_raw.txt` — raw alternating A/B logs; `prof/` — LDPPROF raw logs.
- `run1.sh`, `verify_core.sh`, `bench_ab.sh` — benchmark/verification scripts (all GPU calls
  wrapped in `flock /tmp/lfm3-gpu1.lock`).

## What changed in lfm3_spec.cu (all xpk production preserved)
1. **`k_conv_small` (T<=8 single-launch conv+state+gflog)** with
   `if (xpk) xpk_put_scalar(xpk, t, d, outv);` — identical call/layout to
   `k_conv_par`/`k_conv_prefill`, so `S.xpkz` for `out_proj` is packed bit-exactly.
   `k_conv_prefill` gained a `gflog` parameter (default nullptr) for rollback parity,
   retaining its `xpk` parameter; `OLDCONV` now passes `gl` too.
2. **Fused prep in templated `k_attn_mma<SMALL>` (T<=8)**: one warp/token rmsnorm tree +
   per-lane rope (exact FMA contractions matching `k_attn_prep_batch` SASS), current-chunk
   K/V in shared `kcur/vcur`, cache writes only from `h%4==0`, `sc` 8 rows. The canonical
   epilogue including `xpk` packing is unchanged (`S.xpkz` for `op`, written for tg0<T).
   `k_attn_mma<false>` is the original T>8 math path + separate prep.
3. **`k_post_batch` 256x2x4 bit-exact tree emulation** (same ws order / sequential sum),
   with xpk packing for BOTH chunks A (`i0A`) and B (`i0A+64`) using the canonical gemv2
   formula; both pref_chunk launches changed 512 -> 256 (make_ld anchor #4 updated to match).
4. Diagnostic env gates added (off by default): `NOCONVSMALL`, `NOFUSEATTN`; `OLDCONV`,
   `OLDATTN` still work; graphed verify path uses GV2 default 15.

## Build / regen
```bash
# local
cd /home/neil/share/lfm3-runner/w3/smalls2
sed -i 's#/home/neil/share/lfm3-runner/#/home/neil/share/lfm3-runner/w3/smalls2/#g' make_ld.py make_mix.py
python3 make_ld.py && python3 make_mix.py
# VIII
cd /home/neil/qengine-src-w3/smalls2
nvcc -O2 -std=c++17 -arch=sm_86 -I /home/neil/qengine-src/src \
  lfm3_mix.cu /home/neil/qengine-src/src/common/load_safetensors.cpp -o lfm3-mix-s2 -ldl
```
To regenerate from canonical files: copy canonical `lfm3_spec.cu ld_block.txt make_ld.py make_mix.py`
into a working dir, apply `patch_lfm3_spec.diff` and `patch_make_ld.diff`, then path-sed + run.

## Correctness verification (all vs canonical baseline `/home/neil/qengine-src/lfm3-mix`)
Fixed LDK=4, `LDSPEC=1 LD_GEMV16=1 LD_INT4=1 LDTIME=1 GV2 default 15`; base and new produce
identical GEN token strings, acceptance histograms, rounds/acc, and PPL on every case:

| case | gen | GENMD5 (both) | hist (both) |
|---|---|---|---|
| prose | 128 | ce1dedfe8b83 | 18 8 9 9 6 |
| code | 128 | 0df9584ea68f | 19 13 9 8 5 |
| math | 128 | e452ba0ee797 | 12 10 11 7 7 |
| json_users | 128 | 2323ff2e27d6 | 6 2 2 3 20 |
| json_elements | 128 | 76b6079a6ec2 | 12 7 0 6 16 |
| json_convert | 128 | e3d83f9a01ef | 15 11 8 4 10 |
| json_inventory | 128 | b78b8cd5b3dc | 16 23 7 4 6 |
| prose_photosynth | 256 | 0dcc406c1d1c | 92 35 16 5 5 |
| prose K=5 | 128 | ce1dedfe8b83 | 18 10 7 10 1 4 |
| prose adaptive | 128 | ce1dedfe8b83 | 18 9 8 9 5 1 |
| nofuseattn / noconvsmall / oldconv / GV2=15 / GV2=0 | 128 | ce1dedfe8b83 | 18 8 9 9 6 |

- PPL (`raw_ids_4k_boschunk`, CH1024): base `tokens=4095 chunk=1024 mean_nll=2.89403 ppl=18.066`,
  new identical `mean_nll=2.89403 ppl=18.066`.
- PREFCHECK/PREFCHECK2: `HASH l1=12e5e528ce03704f l2=388287ee9a70aad1`, argmax MATCH,
  PREFCHECK2 ndiff=0 for both binaries.
- GV2=15 explicit matches default; GV2=0 fallback also gives identical tokens/hist (slower).

## Graphed A/B (alternating base/new, medians; ms/round and tok/s)
| case | base ms/rd | new ms/rd | delta | tok/s base -> new |
|---|---|---|---|---|
| prose256 fixed K=4 (3 reps) | 2.300 | 2.290 | -10 us (-0.43%) | 1267.4 -> 1271.9 |
| prose256 adaptive (3 reps) | 2.300 | 2.290 | -10 us (-0.43%) | 1310.6 -> 1317.0 |
| photosynth256 fixed K=4 (2 reps) | 2.310 | 2.300 | -10 us (-0.43%) | 723.3 -> 727.3 |
| photosynth256 adaptive (2 reps) | 2.320 | 2.305 | -15 us (-0.65%) | 722.5 -> 726.0 |
| prose1024 fixed K=4 (2 reps) | 2.500 | 2.495 | -5 us (-0.20%) | 1388.8 -> 1393.5 |
| code128 adaptive (2 reps) | 2.270 | 2.260 | -10 us (-0.44%) | 1044.8 -> 1049.6 |
| math128 adaptive (2 reps) | 2.270 | 2.260 | -10 us (-0.44%) | 1198.3 -> 1203.3 |
| json_users128 adaptive (2 reps) | 2.290 | 2.280 | -10 us (-0.44%) | 1997.7 -> 2006.6 |
All GEN/hist identical in every rep. Per-run ms/rd values saved in `ab_raw.txt`.

## LDPPROF stage deltas (ungraphed event sums, VT=5 K=4, gen32, 2 reps, `prof/`)
- total stages 180 -> 169 (-11 prep launches); `prep` stage gone from new profile.
- post (48 calls): base sum .201-.202 ms (4.19-4.21 us/call) -> new .212-.215 ms (4.42-4.49 us/call):
  **+11..+13 us sum (+0.23..+0.27 us/call) slower** — 256 threads each handle/pack two 4-k chunks
  (double per-thread xpk stores/address math vs the 512-thread version).
- conv (13 calls): base .080-.083 ms (6.14-6.40 us/call) -> new .076-.077 ms (5.85-5.93 us/call):
  **-4..-7 us sum**.
- attn+prep (11 calls): base attn .071 + prep .049-.052 = .120-.123 ms -> new attn .103-.106 ms
  (no prep): **-17 us sum**.
- Net of the small stages: **-10 us/round** (matches graphed deltas); gemm stages vary ±30 us
  run-to-run (libqengine unchanged).

## Honest notes
- `k_post_batch` 256 with gemv2 xpk is slightly *slower* per call than the 512+xpk version in
  ungraphed stage timing; the net win comes from conv fusion (-~5 us/round) and attn-prep fold
  (-~17 us/round LDPPROF / -1..3 us graphed) outweighing it. A 512-thread post with both xpk
  chunks is not possible (only 512 threads x4 = original one-chunk-per-thread mapping), so
  keeping post256 was required for bit-exact tree emulation plus full xpk coverage.
- K=5 LDPPROF new runs were not completed due to shared GPU-lock queue contention from sibling
  jobs; K=5 token/hist identity and single-run timing (2.258 -> 2.250 ms/rd) were verified.
- LDPPROF numbers are ungraphed event sums; graphed A/B table is authoritative.
