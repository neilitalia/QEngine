# r3/integrated — merge notes

Date: 2026-12-23 (UTC-6). Isolated integration tree; canonical `w5/kv4`, active track dirs,
and port 8097 were never touched. All builds ran on VIII under `flock /tmp/lfm3-build.lock`;
all GPU work ran on GPU1 under `CUDA_VISIBLE_DEVICES=1 flock /tmp/lfm3-gpu1.lock`;
HTTP tests used unique port 8131. 8097 stayed down.

## Included tracks (all completed winners)

Base: `r2/slotmix` (attn4 `KVQ4_DIRECT=1` + per-slot context tiers + S<=32/64), which was
itself `w5/attn4` + slotmix diff.

Merged in this order (all read-only sources):
1. `r3/history` (FEAT_Q8 + FEAT_RING_N/DRAFT_SHARE/EARLY_KVFREE + KV4_SCALE8/12/14/COARSE,
   COMBO14) — applied cleanly onto slotmix.
2. `r3/wide` (wide-batch verify: `k_attn_kv4_direct_smallN`, batched sliding + SWA ring guard,
   W4 cross-row custom xpk4 kernels + T<=80 custom / T>=81 all-lib INT8 dispatch, LDSN_WIDE,
   LDSN_VPROF) — applied cleanly after history.
3. `r2/direct` (head-packed batched `k_attn_kv4_direct_smallT`, batched sliding, SWA +64 B pad,
   KVQ4_SLIDEB/KVQ4_XPK) — 3-way merges against `w5/attn4`; conflicts resolved below.
4. `r2/schedk` (MCH=8 deterministic row-batched encode, K(nact) tier map / LDKSCHED,
   LDQORDER, chunked encode, active-set cache) — 3-way merge vs attn4.
5. `r2/graphs` (LDSN_GRAPH capture, qe stream-explicit symbols, pinned ld_draftN table,
   restore-keep kernels, emit_head_enc shared lambda) — 3-way merge vs attn4.
6. `r2/prefix2` (pinned/async shared prefix cache, family/session keys, LDPFX_*) — 3-way
   merge vs attn4.
7. `r3/draft` (ld_draftN kneed compact verify rows, fused top-2 head, 4-head shared drafter
   attention b4, r3_gemm_kernels custom W4A8 tile dispatch, LD_HEADROWS/LD_HTOPFUSE/
   LDBATTN4/LD_CGEMM) — 3-way merge vs slotmix.
8. `r3/headfuse` (fused W4A8 target head+argmax fork, NT<=12/96-row, split-K encode
   hf_gemm_y, packed D2H, LDSN_HEADFUSE) — 3-way merge vs slotmix.
9. `r3/prefill` (`k_attn_kv4_direct_mma_q32` QG32 prefill kernel, KV4_MQ default 32 /
   16 rollback) — targeted merge vs slotmix + adaptation to history rows.
10. `toolcall` bridge (`source/batch_serve_lfm3.py` tool-call parsing) merged with slotmix
    `SLOT_TIERS`/SLOTS->64 and prefix2 `X-Prefix-Key`/`X-Session-ID`/`@key` bridge features.

## Conflict resolutions (key ones)

### direct vs wide/history
- `layer_kv_bytes`: kept history's row-size selection (`KV4_ROW_S14/S12/S8/coarse`) and
  added direct's `+64 B` tail pad for SWA `kind==2` rows.
- `pref_chunkN` full-attention dispatch: direct's T==48-only `hyb48` hybrid is superseded by
  wide's default `LDSN_WIDE=1` hybrid (`hyb_custom` T=17..80, `hyb_lib` T>=81), so wide's
  predicates are used. `KVQ4_XPK` is still parsed/logged for compatibility but no longer
  selects a separate path. Direct's head-packed `k_attn_kv4_direct_smallT` is used for
  KV4-direct full attention when `N>1 && VT<=8` (grid NHEADS/HPP × N; xpk4 output rows match
  wide's `slot*VT` custom-op layout). The per-slot fallback loop remains for N==1/VT>8.
- Sliding attention uses wide's ring-guard-fixed batched `k_attn_smallN4/N<2>` by default;
  direct's `KVQ4_SLIDEB=0` escape hatch (per-slot prep+mma, xpk row offset `sidx*VT`) is kept.
- `kv4_direct_kernels.cuh`: both `smallN` and `smallT` kernels were adapted to history's
  split-scale row API (`kv4d_pack_row_warp(row,srow,...)`, `kv4d_deq_group(row,srow,...)`,
  `d_kv4_row`, `kv4d_split_mode()/split_sb()`, scale-array offset `S*NKV*64`). `S` is passed
  as real per-slot `maxseq` everywhere (wide's old `S=0` call was replaced by smallT with
  `l.maxseq`). `KV4_SCALE14` PPL/short token checks pass on the merged kernels.
- Env block combines history scale flags, direct `KVQ4_XPK/KVQ4_SLIDEB`, and prefill `KV4_MQ`.

### schedk vs slotmix/wide
- Encode: chose schedk's MCH=8 row-batched variants for M=49..64 and its
  `ld_encode_batch_chunked` (<=64 rows/call, d8 fc capped at M<=48, deterministic); graph
  stream-explicit d8 is used (`gemm_d8_stream`). Slotmix's MCH=12 variants were not needed
  once the chunked wrapper was adopted.
- Slotmix's best-fit per-slot-tier admission was kept; schedk `LDQORDER` selection was
  folded into it (qorder picks the highest-priority request that currently fits a free
  slot; overflow requests still error; default 0 = FIFO best-fit). K tier map (`LDKSCHED`
  + built-in defaults) applies only for `nact>1`; nact==1 adaptive path untouched.
- Active-set cache skips per-round pointer-array uploads when `act` is unchanged; anchor
  updates still run every round. READY line combines slotmix caps/max_slot_ctx with
  schedk qorder and graphs `graph=`.

### graphs vs wide/prefix2/slotmix/draft/headfuse
- Graphs' stream-explicit helpers (`gemm_q8_stream`, `gemm_w4_i8_stream`,
  `gemm_w4_i8_glu_stream`, `gemm_d8_stream`) are used in wide `pref_chunkN` and draft
  `ld_draft_gemm` fallbacks so lib GEMMs stay capturable; C-wrapper fallback remains if
  internal symbols are missing.
- Graphs' `emit_head_enc` is the single head+argmax+encode+D2H emitter for both eager and
  graph paths; it was updated for slotmix chunked d8 head (>64 rows), schedk chunked encode,
  headfuse fused-head branch, and headfuse packed D2H (`k_pack_av_dv_multi`).
- `ld_draftN` uses graphs' pinned `g_ldpn_h/g_ldpn_dev` (`ld_draftN_prepare_pn`) enlarged to
  `SLOTMIX_MAX_SLOTS=64` (was hardcoded 16); draft code using old `g_pn_dev` was redirected
  to `g_ldpn_dev`.
- Graph startup warms lazy workspaces before capture: lib `gemm_d8`, headfuse
  `hf_prepare`/`hf_gemm_y`/`hf_head_argmax` (using a small valid fc4-shape W4 warm, not the
  128k head weights), and draft `r3_gemm_i8`/`r3_head_top2` templates/workspaces.
- **Remaining graph limitation**: full-bucket single-graph capture invalidates when draft's
  fused r3g drafter head (`LD_HTOPFUSE=1`, default) and headfuse target kernels are captured
  in the same graph (failure surfaced at `hf_gemm_y`). Resolution: `gfull_use` is disabled
  for that combination; graphs use the two-graph verify + head/encode path (`gb_use` +
  `gh_use`), which is token-exact (16/16 S16) and keeps both optimizations. With
  `LD_HTOPFUSE=0` or `LDSN_HEADFUSE=0` the full-bucket graph still works (tested rc=0).
- Prefix2 admission conflict: kept slotmix best-fit/qorder selection and inserted prefix
  hit/restore (`pfx_match_slot`/`pfx_restore_slot`/`do_prefill_suffix`) using `best` slot;
  captures are performed inside `do_prefill` at configured cuts; session key `@key` works.

### draft + headfuse reconciliation (both kept)
- They optimize different heads: draft's `r3_head_top2` replaces the **drafter** verify head
  (inside `ld_draftN`, rows 1..K only), while headfuse's `hf_head_argmax` replaces the
  **target** verify head in serve. Both are bitwise-identical to their respective references
  (draft HTOPCHK/DKCHECK; headfuse exact lib d8 logits) and are therefore compatible and both
  kept (no need to pick one). Draft's custom layer GEMMs (`ld_draft_gemm`) and attention b4
  are kept alongside headfuse split-K encode (`hf_gemm_y`).
- Encode merge: `ld_encode_batch` uses headfuse `hf_gemm_y` for fc4 when `g_d8_quant`
  (unless `LDSN_NOFCD8`/`LDSN_FCNW4`), else schedk/graphs capped stream-explicit d8 for
  M<=48, else MCH=8 49..64 branches; kv3 uses headfuse `hf_gemm_y` unless `LDSN_NOKV3D8`,
  else MCH=8. `k_ld_taps_norm_multi` combines history's FEAT_Q8/`feat_pos` ring with
  headfuse's `grid.z` k-parallel launch (grid `(VT,nact,3)`).

### prefill vs history/direct/wide
- Appended `k_attn_kv4_direct_mma_q32` and adapted its packed-row reads to history's row API
  (split scales + `d_kv4_row` + `kv4d_get_scale` + scale-array offset by `S*NKV*64`), so
  `KV4_SCALE14` COMBO14 prefill is correct (PPL 18.154 with KV4_SCALE14).
- Dispatch added in `pref_chunk` (prompt prefill; T>8) and `pref_chunkN` VT>8 fallback:
  `g_kv4_mq>=32` (default 32) uses QG32 512-thread kernel; `KV4_MQ=16` restores legacy
  `k_attn_kv4_direct_mma`. Prefill's env-gated `PREFIDS/PREFONLY/PREFTIME` profiling hooks
  were intentionally omitted (prefill RESULTS marks them droppable); `KV4_MQ` is kept.
- Wide hybrid at T=17..80 still applies in `pref_chunkN`; pref_chunk (single-stream prefill)
  path unchanged otherwise.

### Bridge
- Merged `toolcall` source with slotmix SLOTS<=64 / SLOT_TIERS / LDSLOTTIERS and prefix2
  `X-Prefix-Key`/`X-Session-ID`/`prefix_key` -> `@key` forwarding + `prefix_key` REQLOG.
  Unit-test FakeRunner adapted locally (`submit(..., pkey="")`) so the 33 tool tests run
  against the merged bridge; production `Runner.submit` already accepts pkey.

## Final env / flags (all defaults preserve intended behavior)

- Required KV4: `KVQ4=1 KVQ4_DIRECT=1`.
- `LDSN_WIDE` default 1 (0 = wide attention-only/base projections, 2 = all-lib INT8).
- `LDK` unset -> schedk built-in K(nact) map (nact 2->K4; 3-4,6-8,11-16 ->K3;
  5,9-10 ->K2; nact1 adaptive KMIN4..KMAX6). `LDKSCHED`, `LDDYN_HI_K=2`, `LDMIDK=3` kept.
- `LDQORDER` default 0; `LD_HEADROWS/LD_HTOPFUSE/LDBATTN4/LD_CGEMM` default on (draft).
- `LDSN_HEADFUSE` default on (when `g_d8_quant`); `LDSN_NOFCD8`, `LDSN_NOKV3D8` A/B switches.
- `LDSN_GRAPH` default off; graph full-bucket skipped when draft+headfuse both active (two-graph).
- `LDPFX` default off; `LDPFX_*` knobs active when on.
- `FEAT_Q8`, `FEAT_RING_N`, `DRAFT_SHARE`, `EARLY_KVFREE`, `KV4_SCALE14/12/8`,
  `KV4_COARSE` default off (COMBO14 = FEAT_Q8=1 KV4_SCALE14=1 FEAT_RING_N=2304 DRAFT_SHARE=1
  EARLY_KVFREE=1); `KV4_SCALE8/12/COARSE` remain no-go/reference only.
- `KV4_MQ` default 32; `16` = legacy prefill attention rollback.
- `KVQ4_SLIDEB` default 1 under direct; `KVQ4_XPK` accepted/no-op (wide hybrid covers T=48).

## Remaining conflicts / follow-ups

- No unmerged tracks remain (all r2/r3 winners + toolcall bridge are in this tree).
- Graph full-bucket single-graph + draft-fused-head + headfuse combination is gated to the
  two-graph path (see above); if full single-graph is required, disable one of
  `LD_HTOPFUSE=0` or `LDSN_HEADFUSE=0` (tested) until a deeper capture-order fix is done.
- Default concurrency smoke vs old slotmix base is not token-identical at long gen (K3 tier
  map + wide INT8 hybrid + headfuse split-K encode all alter near-ties); single-stream short
  and 16k are exact, PPL is exact, and graph vs eager is 16/16 exact. Use `LD_HIST`-free
  strict knobs if exact base tokens at concurrency are required: `LDSN_WIDE=0`,
  `LDDYN_HI_K=2`, `LDSN_HEADFUSE=0`, `LD_CGEMM=0`, `LD_HTOPFUSE=0` (still subject to
  pre-existing batched-GEMM near-tie noise).
- Prefill profiling-only hooks (`PREFIDS/PREFONLY/PREFTIME`) were omitted; `KV4_MQ` works.
- 8097 remains down for parent review/relaunch.
