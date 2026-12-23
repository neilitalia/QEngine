# w3-longctx — Long-context SPEC serving characterization (LFM3-1.7B SPEC lane)

Date: 2026-12-22. Target: canonical r2 merged runner `0cf4b5b`, binary VIII `/home/neil/qengine-src/lfm3-mix`
(built from `/home/neil/share/lfm3-runner/lfm3_mix.cu`), model `/mnt/nvme/lfm3-lab/lfm3-1.7b-sub-m14` (PPL 18.066),
drafter `/mnt/nvme/lfm3-lab/lottolabs-dflash` int4 (`LD_INT4=1`), lib `/home/neil/qengine-src/libqengine.so`.
GPU VIII GPU1 only (`CUDA_VISIBLE_DEVICES=1`), every run under `flock /tmp/lfm3-gpu1.lock`.
Runner flags: `LDSPEC=1 LD_GEMV16=1 LD_INT4=1 LDTIME=1 QE_GEMM_H16=0 QE_PREFILL_INT8=0 QE_GEMM_TUNE=0`.

Artifacts: local `/home/neil/share/lfm3-runner/w3/longctx/` (prompt ids, scripts, logs in `local_logs/`, patch),
remote `/home/neil/qengine-src-w3/longctx/` (same logs, binaries `lfm3-mix-lc` (prefill timers), `lfm3-mix-cap` (+graph capture timer),
`lfm3-mix-patch` (save/restore limit + guard), patched source, diff). All measurements are real runs; raw logs are in `logs/` / `local_logs/`.

## Prompt set

Built with `/home/neil/lfm3-eval-venv/bin/python` + `tokenizers` on `lfm3-1.7b-bf16/tokenizer.json`, BOS=124894.
Natural text source `ppl_text_4k.txt` (wikitext article) -> strict prefixes `p64, p128, p256, p512, p1024, p1800`
plus ring-boundary lengths `p250,p255,p256,p257,p500,p511,p512,p513,p768` and long `p2048`, `long4096`, `p8160,p8174,p8176,p8177,p8192,p8193` (from `wikitext_raw.txt`).
`p1800_story` = existing `/home/neil/ids_1800.txt` (1800 tokens; story prompt that loops, high drafter acceptance).
PPL files: `ppl_wt_boschunk{512,1024,2048}.txt` (BOS prepended at every chunk boundary, 4096 tokens each).

## 1. Prefill / TTFT scaling (warm steady state)

LDSPEC prefill uses `LDPREF=1 LCWARM=1` instrumented binary (warms prefill+head+encode, resets state, times
`pref_prompt(P)` + last-token head gemv + drafter `ld_encode(0,P)`). `PREFCHECK=1` on canonical is the independent
non-spec prefill timing (`pref_prompt(P-1)` + sequential-decode logit comparison) and agrees within ~1%.

| P (tokens) | prefill ms | prefill tok/s | head ms | drafter encode ms | TTFT ms (LDSPEC) | PREFCHECK prefill ms / tok/s |
|---|---|---|---|---|---|---|
| 64 | 4.29 | 14,919 | 0.18 | 0.22 | 4.70 | 4.26 / 14,790 |
| 128 | 7.14 | 17,936 | 0.18 | 0.40 | 7.72 | 7.17 / 17,710 |
| 256 | 12.68 | 20,191 | 0.18 | 0.77 | 13.63 | 12.68 / 20,111 |
| 512 | 25.82 | 19,830 | 0.18 | 1.50 | 27.50 | 25.82 / 19,787 |
| 1024 | 52.56 | 19,482 | 0.19 | 2.99 | 55.74 | 52.96 / 19,317 |
| 1800 (story) | 96.87 | 18,582 | 0.18 | 5.22 | 102.27 | 97.90 / 18,376 |
| 2048 | 109.08 | 18,775 | 0.19 | 5.93 | 115.20 | 109.34 / 18,721 |
| 4096 | 232.03 | 17,653 | 0.19 | 11.83 | 244.05 | — |
| 8160 | 521.84 | 15,637 | 0.19 | 23.53 | 545.57 | — |
| 8192 | 523.72 | 15,642 | 0.19 | 23.62 | 547.52 | — |

- Prefill peaks at P=256 (~20.2k tok/s); decays smoothly to 18.6k @1800, 17.7k @4096, 15.6k @8192 as the
  O(P²) attention share grows (8.3% @1800). Drafter encode is linear ~2.9 ms/1024 tokens (~5% of TTFT at 1800).
- Graph capture (`LCAP`) is 3.9-4.1 ms once, measured after prefill/encode and before the decode timer
  (so LDSPEC decode ms excludes it; add ~4 ms to first-request TTFT).
- Cold first-request (fresh process, module lazy-load): p128 prefill 116.14 ms + head 10.35 + encode 0.50 = **127.0 ms**
  TTFT (vs 7.7 ms warm); p1800 prefill 210.48 + head 10.47 + encode 5.64 = **226.6 ms** (vs 102.3 ms warm).
  Cold overhead ~110-120 ms prefill module loading + ~10 ms head kernel, one-time per process.
- `PREFCH=128` vs default 256 (LDSPEC prefill, same prompts): 512: 31.00 vs 25.82 ms (+20%); 1024: 59.60 vs 52.56 (+13%);
  1800: 109.41 vs 96.87 (+13%). PREFCHECK confirms (1800: 110.49 vs 97.90). **Keep PREFCH=256 (default/max clamp).**
- Prefill stage split (`PREFTIME=1 PREFCHECK=1`, canonical, CH256; event overhead makes total ~5% high):

| P | total ms | gemm_w13 | gemm_w2 | gemm_inproj | attn | gemm_qkvg | glu | gemm_outproj | gemm_op | post | conv | prep |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | 27.24 | 9.41 | 5.93 | 3.40 | 1.03 | 1.53 | 1.36 | 1.29 | 1.10 | 0.71 | 0.53 | 0.29 |
| 1024 | 55.47 | 18.82 | 11.88 | 6.76 | 3.09 | 3.06 | 2.72 | 2.58 | 2.18 | 1.43 | 1.06 | 0.58 |
| 1800 | 102.67 | 33.62 | 21.38 | 12.13 | 8.49 | 5.48 | 4.75 | 4.63 | 3.94 | 2.69 | 1.96 | 1.05 |

Prefill is GEMM-compute-bound: weight-streaming stages (w13+w2+inproj+qkvg+outproj+op = 77% @1800); attention 8.3% @1800
and grows quadratically (would be ~30% at 8k; observed throughput drop 20.2k -> 15.6k matches).

## 2. Decode cost and throughput vs context length

All numbers gen64 (adaptive default, LDSPEC line + LDTIME), same runs as section 1. `ms/round` is the clean
context-scaling metric; tok/s depends on acceptance of the prompt (hist in logs).

| ctx / P | draft ms | verify ms | total ms/round | rounds | acc/round | tok/round | decode tok/s | decode ms (gen64) | TTFT+decode ms (e2e gen64) |
|---|---|---|---|---|---|---|---|---|---|
| 64 | 0.292 | 1.978 | 2.277 | 46 | 0.39 | 1.39 | 610.9 | 104.8 | 109.5 |
| 128 | 0.301 | 2.007 | 2.315 | 44 | 0.43 | 1.45 | 628.3 | 101.9 | 109.6 |
| 256 | 0.324 | 2.094 | 2.426 | 30 | 1.17 | 2.13 | 879.4 | 72.8 | 86.4 |
| 512 | 0.368 | 2.169 | 2.545 | 21 | 2.19 | 3.05 | 1,197.5 | 53.4 | 80.9 |
| 1024 | 0.458 | 2.298 | 2.766 | 31 | 1.03 | 2.06 | 746.5 | 85.7 | 141.4 |
| 1800 (story) | 0.593 | 2.500 | 3.101 | 15 | 3.40 | 4.27 | 1,376.0 | 46.5 | 148.8 |
| 2048 (gen128) | 0.632 | 2.564 | 3.204 | 83 | 0.53 | 1.54 | 481.4 | 265.9 | 381.1 |
| 4096 (gen8) | 0.639 | 3.100 | 3.756 | 5 | 0.40 | 1.60 | 426.0 | 18.8 | 262.9 |
| 8160 (gen8) | 0.646 | 4.158 | 4.830 | 3 | 2.00 | 2.67 | 552.2 | 14.5 | 560.1 |

- Per-round cost grows **+0.52 ms from ctx 64 -> 1800** (2.28 -> 3.10 ms) and +2.5 ms at 8k; verify is
  +0.52 ms @1800, draft +0.30 ms @1800. Fixed overhead: save 0.004, rest 0.005, encode 0 (moved into verify graph).
- Verify growth is linear in ctx: ~0.27 ms per 1,000 ctx (63% of the +0.82 ms round growth @1800; 85% of the
  +2.55 ms @8160). Draft growth saturates at LD_WIN=2048 (0.632 @2048, 0.639 @4096, 0.646 @8160).
- gen32 e2e examples: p128 TTFT 7.7 + decode 53.4 = 61.1 ms; p512 27.5+28.0=55.5 ms; p1024 55.7+41.4=97.1 ms;
  p1800 story 102.3+24.9=127.2 ms. (Short gen at long prompt is prefill-dominated.)
- Adaptive vs fixed K4 (gen64): identical tokens at every length. ms/round essentially identical (adaptive K stays 4
  on natural prompts; rises to K5 on the 1800 story prompt). @1800 story adaptive 1376 tok/s vs K4 1291.9 (+6.5%),
  K5 fixed 1287.2, K6 fixed 1369.0 (all 64 tokens identical). @1024 all K4/K5/K6/adaptive identical tokens and
  ~745 tok/s. Keep adaptive default.

## 3. Correctness

### 3a. Greedy token equality (gen32, default CH256)
- `SPEC(adaptive) == SPEC(LDK=4) == plain(PREFILL=1, non-spec)` **exactly, 32/32 tokens**, at
  P = 64,128,250,255,256,257,500,511,512,513,768,1024 and p1800_story (13/13 prompts).
  Boundary lengths 250/255/256/257 (SWA window 256 wrap) and 500/511/512/513 (ring 512 wrap) all exact.
- `LD_NOGRAPH=1` vs graph tokens exact at 256,512,1024,1800(story); at P=2048 gen128 adaptive==K4==no-graph
  (128/128 tokens), crossing the drafter ring boundary 2048 -> 2176 during generation.
- `K5` and `K6` fixed vs adaptive gen64 at 1024 and 1800: identical 64/64 tokens.
- `LD_PPROF`/`LDPPROF` etc. are diagnostic-only and not mixed into these runs.

### 3b. Prefill vs sequential decode (`PREFCHECK=1`, canonical)
Argmax at last prompt position `MATCH` at all lengths tested: 64,128,250,255,256,257,500,511,512,513,768,1024,1800,2048
(2048: argmax 310/310 MATCH, tok0 of LDSPEC p2048 run is also 310; 1800: 117323/117323).
Logit drift (batched GEMM + mma attention vs sequential GEMV/attn) stays small and bounded:
max_abs_diff 0.11-0.25, mean_abs 0.017-0.038 (e.g., 1800: max 0.2254 mean 0.03236; 2048: max 0.1534 mean 0.01960).
`PREFCHECK2=1` (prefill twice in-process): 1024 and 1800 both `max 0.00000 mean 0.000000 ndiff 0` — deterministic.
Logit hashes: pref-l2 hash stable across separate runs (1800 `f9991a6401004715`, 1024 `34ffb93bfaa98aa2`,
512 `f9865af1d353e759`); sequential l1 hash stable too (`942408e8736b633d`, `12ee10d680ed7085`, `6dd52145b662b555`).
CH128 vs CH256: see 3d.

### 3c. Long-context PPL (`PPLFILE=... PPLCHUNK=...`, canonical)
| file | chunk | scored tokens | PPL |
|---|---|---|---|
| `/home/neil/raw_ids_4k_boschunk.txt` (recorded baseline) | 1024 | 4095 | **18.066** (matches recorded 18.066 exactly) |
| `ids/ppl_wt_boschunk512.txt` (wikitext, BOS every chunk) | 512 | 4088 | 24.158 |
| `ids/ppl_wt_boschunk1024.txt` | 1024 | 4092 | 17.912 |
| `ids/ppl_wt_boschunk2048.txt` | 2048 | 4094 | 14.976 |

Monotonic improvement with context/BOS restarts (same wikitext prefix; smaller chunks have more BOS-cold restarts);
no PPL blow-up or sign of ring corruption at 1024/2048. 2048 is the harness's hard PPL max: `smFull = min(len,2048)` and
decode attention dynamic shared = `5*smFull*4`; >2048 would index past the dynamic shared allocation — do not use.

### 3d. Chunk-size numerical sensitivity (PREFCH) — not a SPEC bug
At p1024 gen64, `PREFCH=128` and `PREFCH=256` token streams diverge at token 25 (first 25 identical). Plain non-spec
CH128 matches SPEC CH128 exactly (32/32 and 64/64), plain CH256 matches SPEC CH256 exactly; SPEC adaptive==K4==nograph
within each CH. So both paths are self-consistent; changing chunk size changes bf16 GEMM accumulation at ulp level and
flips one near-tie in the decode trajectory at 1024. At 512 and 1800(story) CH128==CH256 tokens identical.
Rule: never compare token streams across different PREFCH; default CH256 is canonical (and 13% faster at 1800).

## 4. Memory and context limits

Fixed/derived allocations (code, `load_model(M,st,8192)` / `ld_alloc`):
- Target full-attention KV: 6 layers × `maxseq=8192` × 4 kvh × 128 × 2B × (K+V) = **96 MiB** (hard-coded 8192, no wrap).
- Target sliding-window KV ring: 5 layers × 512 slots × 4×128×2B×2 = **5 MiB** (ring 512 for SWA 256; safe for chunk ≤256).
- Drafter context ring `LD_WIN=2048`: ctx ring 2 MiB + 3-layer K/V rings 12 MiB = 14 MiB; save/restore bufs ~1.3 MiB.
- SPEC `g_feat` = `maxctx * 3 * 2048 * 2B` = **12 KB per (P+gen+32) token**, maxctx = P+genlen+32:
  p64 1.9 MB, p1800 22.2 MB, p2048 25.9 MB, p4096 48.5 MB, p8160 96.1 MB, p8192 96.4 MB.
- `vlogits` 16×128000×4 = 7.8 MiB; chunk scratch (256 rows) ~24 MiB; weights 1.772 GB target + 0.150 GB drafter int4.
- `cudaMemGetInfo` inside runs: gpu_total 11,912 MB (12288 MiB card minus reserved), gpu_free 4058 MB @P=64 ->
  4020 @1800 -> 4018 @2048 -> 3994 @4096 -> 3946 @8160. Delta ~94 MB for +8000 prompt tokens ≈ g_feat size;
  absolute free is low because unrelated stale serve runners occupy GPU1 (~7+ GB); no OOM at any tested length.

Empirical limits (VIII GPU1):
- **Prefill**: P=8192 prefill works (523.7 ms, RC=0, first token 17361). P=8193 runs RC=0 silently but writes
  KV slot 8192 (position 8192) past the full-attention `maxseq=8192` for every full layer: `k_attn_prep_batch`
  uses `slot = pos` for kind 1 unchecked (line ~555) and `k_attn_mma` clamps reads `j<S?j:S-1`; the write lands in
  the next kv-dim row's slot 0 (and past the allocation for the last dim), corrupting position-0 keys. No CUDA error
  was raised (2-byte-scale overrun lands in cudaMalloc padding/adjacent rows). **Do not exceed P=8192.**
- **LDSPEC decode/verify**: every round calls `k_ld_save_all(ctx_len)` / `k_ld_restore_all` which touched 16 KV slots
  `ctx_len..ctx_len+15` regardless of the actual verify chunk `VT=K+1<=8`. Canonical is only memory-safe while
  `ctx_len+15 <= 8191` (round-start `ctx_len <= P+gen-2`), i.e. `P+gen <= ~8178`. Beyond that: silent OOB reads/writes
  of full-attn KV (and prep writes pos>=8192 into next-dim slot 0). Observed canonical `p8174 gen8` (max round-start
  ctx 8180; late-round save touches up to 8195) and `p8190 gen4` and `p8193 gen1` all completed RC=0 with plausible
  tokens — **silent corruption, not a crash**.
  When a kept verify token lands at pos>=8192 (n_acc>=1 at ctx 8190 etc.) its KV remains in the wrong dim's slot 0
  permanently (restore only writes t>=keep).
- **Plain non-spec path / PPL**: decode attention `k_attn_fused` dynamic shared is `5*smFull*4` with
  `smFull = min(maxlen,2048)`; valid for positions <=2047. PREFCHECK at P=2048 works because its last step is
  pos 2047 (verified MATCH above). Beyond 2048 the plain path / PPL is unsafe; the LDSPEC verify path
  (`pref_chunk` + `k_attn_mma`, fixed shared arrays, loops over nkeys) is the only path that serves >2048 and it
  works cleanly to ~8k except the save/restore bug above.
- **Drafter ring**: `LD_WIN=2048` caps drafter context attention to the most recent 2048 tokens (by design; index
  masks `&2047` verified correct — p2048 gen128 tokens identical across adaptive/K4/no-graph). Target still sees full
  context; quality/acceptance beyond 2048 may drift because the drafter is context-truncated. LDDPROF ctx=3000 equals
  ctx=2048 (per-layer attn 126 us) confirming the plateau; no corruption.

### Patch delivered (`w3_longctx_save_restore.diff` against canonical `lfm3_mix.cu`)
1. `k_ld_save_all` / `k_ld_restore_all`: save/restore `t < 8` slots instead of 16 (verify chunk is VT=K+1<=8;
   slots >=VT are never overwritten by the verify chunk, so restoring them is unnecessary). Removes the 8-slot OOB
   headroom requirement and halves save/restore traffic.
2. Fail-closed guard in LDSPEC main: if `P + genlen + 8 > 8192`, print error and exit 1
   (conservative safe bound `P+gen<=8184`).
Verified with `lfm3-mix-patch` (built from patched source; same 3 changes + env-gated diagnostic timers from `lfm3-mix-lc`):
- Token-identical to canonical at p64 gen32, p1024 gen64, p1800 story gen64, p2048 gen128, **p8174 gen8**
  (canonical's p8174 run touched OOB slots; patched does not and yields same 8/8 tokens).
- p8176 gen8 allowed and runs clean (max save slot 8189 <=8191); p8177 gen8, p8190 gen4, p8192 gen1 rejected RC=1
  with the guard message.
- p8192 gen1 without guard (lfm3-mix-lc) prefill runs fine; guard intentionally requires headroom for verify.
Patch does not raise `maxseq`; if >8k context is ever needed, raise `load_model(..., maxseq)` (each +8192 slots costs
+96 MiB full-attn KV and linearly more verify attention; prefill already O(P²)). Not tested.

## 5. Long-context stage profiles — where the time goes

### Verify chunk (`LD_PPROF=1`, one ungraphed `pref_chunk` T=5 @ctx, canonical; includes event/gap overhead)
| ctx | total ms | attn (11 layers) | all gemms | other (post/conv/prep/embed/glu) |
|---|---|---|---|---|
| 128 | 2.565 | 0.135 | 1.788 | 0.348 |
| 256 | 2.721 | 0.234 | 1.807 | 0.379 |
| 512 | 2.728 | 0.293 | 1.796 | 0.356 |
| 1024 | 2.859 | 0.425 | 1.776 | 0.363 |
| 1800 | 3.089 | 0.665 | 1.754 | 0.372 |
| 2048 | 3.120 | 0.691 | 1.776 | 0.359 |

Detailed @1800: attn 0.665 (11 layers, 60 us avg; 0.63 in K4/K5/K6 repeat), gemm_w2 0.572, gemm_w13 0.556,
gemm_inproj 0.259, post 0.206, gemm_qkvg 0.135, gemm_outproj 0.126, gemm_op 0.106, conv 0.086, prep 0.056, embed 0.024.
Verify is weight-streaming-gemm bound (~1.76 ms constant) plus growing attention: attn grows 0.135 -> 0.665 ms from
128 -> 1800 (~+0.53 ms), matching LDTIME verify 2.01 -> 2.50. At long ctx the 6 global layers dominate attention
(O(ctx), sliding 5 stay ~constant); K/V is re-read by 4 GQA head-blocks per kv head in `k_attn_mma` (a 4x redundant
load; potential future lever ~0.3-0.4 ms @1800, but a kernel redesign, not a quick safe win).
Verify chunk cost is almost independent of VT: VT=5 / 6 / 7 (K=4/5/6) @1800 -> total 3.089 / 3.080 / 3.107 ms,
attn 0.628/0.631/0.634, gemm_w13 0.558/0.559/0.562 — so larger K is nearly free per round; only acceptance matters.

### Draft (`LDDPROF=1`, ungraphed + events, 30 reps; ctx = target `a`; prompt p64 + LDDPROF_CTX)
| ctx | total us | attn (3 layers) | head | argmax | wqkv×3 | gate×3 | down×3 |
|---|---|---|---|---|---|---|---|
| 128 | 329.5 | 40.2 | 87.8 | 9.1 | 24.0 | 61.1 | 39.2 |
| 256 | 352.4 | 63.0 | 87.2 | 9.2 | 23.8 | 61.2 | 38.9 |
| 512 | 397.7 | 108.5 | 86.7 | 9.1 | 23.9 | 61.0 | 39.0 |
| 1024 | 486.8 | 198.8 | 86.2 | 9.1 | 24.0 | 60.2 | 39.1 |
| 1800 | 623.3 | 336.0 | 86.1 | 9.2 | 23.9 | 59.6 | 39.0 |
| 2048 | 670.1 | 380.5 | 86.0 | 9.3 | 24.4 | 59.8 | 39.1 |
| 3000 | 665.0 | 378.7 | 86.0 | 9.0 | 23.9 | 59.3 | 39.0 |

Drafter attention is the only ctx-dependent stage: 40 us (128) -> 336 us (1800) -> 380 us (2048, plateau from LD_WIN).
At 1800 it is ~54% of draft (~0.34 of 0.59 ms/round, ~11% of the 3.1 ms round). Everything else in the drafter
(weights ~0.25 ms, head 86 us, argmax 9 us) is constant.

### Draft attention config sweep at long ctx
`LDATTEST` (micro, parity nd=0 all variants vs ref): default `k_ld_attn2s<4,8>` 32 blocks is 11.2 us @128,
18.0 @256, 31.6 @512, 57.4 @1000, 113.3 @2048 per layer; `<4,16>` 11.1 @128 / 31.9 @512 / 114.9 @2048 (≈tie short, slower long);
`<8,8>` 14.4/43.0/157.1; `<4,4>` 12.3/35.0/126.0; `<2,2>` 13.8/38.4/136.5.
Real decode p1800 story gen64 (same 64 tokens): default draft 0.596 ms; `<4,16>` 0.601; `<4,4>` 0.651;
`<8,8>` 0.717; `<2,2>` 0.739. **Default is already optimal; no safe config win.**

## 6. Recommendations / quick wins

- Keep defaults: **PREFCH=256** (vs 128: 13% faster prefill @1800, 20% @512), adaptive K (K rise gives +6.5% @1800
  story; K4/5/6 all token-identical), `LD_WIN=2048` (ring wrap correct; cap plateau verified), draft attn `<4,8>`
  (best of 5 configs), draft-encode-in-verify-graph (already).
- Adopt the small patch (`w3_longctx_save_restore.diff`) as a safety fix: removes silent OOB save/restore at deep
  context and fails closed with a clear error instead of corrupting KV. Token-neutral on every tested prompt.
- Operationally: LDSPEC is the only path valid past 2048 context (plain/PPL clamp shared-mem smFull to 2048); document
  max prompt+gen ≈ 8176 (patched guard ≤8184) and the drafter's 2048-token context cap. Long-context cost is moderate:
  +0.82 ms/round at 1800 (+36% vs ctx 64), +2.5 ms/round at 8k; prefill 102 ms @1800, 524 ms @8192.
- Remaining non-quick levers: GQA K/V sharing in `k_attn_mma` verify (0.3-0.4 ms @1800), split-key/parallel draft
  attention at long ctx (up to ~0.17 ms @1800), overlapping drafter prompt encode with the tail of prefill (~5 ms @1800).
- No long-context correctness bug found up to P=2048 crossing all ring boundaries (target SWA 256 ring 512, drafter
  2048, chunk boundaries 256) and up to P=8176 with the patch; the only defect is the >8177 silent-KV-OOB headroom bug above.

## 7. Reproduction / commands

```bash
CAN=/home/neil/qengine-src/lfm3-mix; LIB=/home/neil/qengine-src/libqengine.so
MD=/mnt/nvme/lfm3-lab/lfm3-1.7b-sub-m14
export CUDA_VISIBLE_DEVICES=1 QE_GEMM_H16=0 QE_PREFILL_INT8=0 QE_GEMM_TUNE=0
# SPEC decode at length P (ids file comma list):
LDSPEC=1 LD_GEMV16=1 LD_INT4=1 LDTIME=1 $CAN $MD $LIB 64 "$(cat ids/p1800_story.txt)"
# prefill-vs-sequential + timing:
PREFCHECK=1 $CAN $MD $LIB 8 "$(cat ids/p1024.txt)"          # add PREFTIME=1 for stage table, PREFCHECK2=1 for determinism
# profiles:
LDSPEC=1 LD_GEMV16=1 LD_INT4=1 LD_PPROF=1 $CAN $MD $LIB 8 "$(cat ids/p1800_story.txt)"
LDSPEC=1 LD_GEMV16=1 LD_INT4=1 LDDPROF=1 LDDPROF_CTX=1736 $CAN $MD $LIB 8 "$(cat ids/p64.txt)"
LDSPEC=1 LD_GEMV16=1 LD_INT4=1 LDATTEST=1 $CAN $MD $LIB 8 "$(cat ids/p64.txt)"
# PPL:
PPLFILE=ids/ppl_wt_boschunk2048.txt PPLCHUNK=2048 $CAN $MD $LIB 1 0
```
Every invocation above was wrapped in `flock /tmp/lfm3-gpu1.lock ...`; batch scripts (`runs1..9.sh`, `batch*.sh`) hold
the lock once per batch. `run1x.sh` selects modes (`ldA`, `ldK4`, `ldK5`, `ldK6`, `ldA_pref`, `ldA_cold`, `ldA_ng`,
`ldA_pprof`/`pprofK4/5/6`, `ldA_dprof`, `ldA_att`, `plain`, `prefcheck`, `preftime`, `ppl`). Prompt ids and raw logs
are in `ids/` and `local_logs/` locally (mirrored in `/home/neil/qengine-src-w3/longctx/logs/`).
