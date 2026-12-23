# w3/smalls3: verify-round smalls + save/restore/launch hiding (bit-exact)

## Deliverables (local /home/neil/share/lfm3-runner/w3/smalls3, remote /home/neil/qengine-src-w3/smalls3)
- `lfm3_spec.cu`, `make_ld.py`, `ld_block.txt`, `make_mix.py` (local copies; make_ld/make_mix differ from canonical also in path strings)
- `lfm3_ld.cu`, `lfm3_mix.cu` regenerated (`python3 make_ld.py && python3 make_mix.py`)
- `lfm3-mix-s3` = final binary (also remote `lfm3-mix-s3c`); md5 04c10d8514dd7768c8924a29402dd108
- diffs vs canonical commit 0cf4b5b: `patch_lfm3_spec.diff`, `patch_ld_block.diff`, `patch_make_ld.diff`, `patch_make_mix.diff`
- evidence: `ab2.log` (final A/B), `probe_opt.cu` / `probe_arg2.cu` (argmax/save micro)

## What changed (all in LDSPEC/verify paths; SPEC/prefill paths unchanged math)
1. **Attn K/V save+restore dropped; conv-state only** (`ld_block.txt` `k_ld_save_all`/`k_ld_restore_all`):
   verify overwrites K/V slots for rows [p0, p0+VT-1]; rejected-row slots are never read before
   the next verify batch rewrites them (query p_last covers the whole written range, ring/linear
   history < p0 untouched). Only the recurrent conv state needs rollback (gflog keeps accepted
   rows). Kernels now copy/restore only the 13 conv states (grid 8x24, uint4 save; 1 block per
   256 dims restore): save 19.2 -> 2.29 us, restore 13.0 -> 4.6 us.
2. **Save/restore hidden under the draft graph on a side stream** (`ss`, event `ev_save`):
   save launched right after draft graph launch on ss; previous round's restore is deferred and
   launched on ss just before save (stream order restore->save); `cudaStreamWaitEvent(cs, ev_save)`
   between the draft and verify graph launches orders it with zero host wait (both kernels finish
   inside the 261 us draft).
3. **Single host sync per round** (`ld_block.txt` `k_ld_fill_vt` + LDSPEC loop): verify rows are
   filled on device (`seqs[p0..]={anchor,dev_tok[1..]}; *g_p0d=p0`) as the first verify-graph node
   (also ungraphed path), so the draft->host->verify round trip is removed. One
   `cudaStreamSynchronize` per round (both D2H copies queued after verify); LDDUMP keeps its
   pre-verify sync fallback.
4. **Tap capture folded into `k_post_batch`** (`lfm3_spec.cu` + `make_ld.py`): optional tapout
   params write the updated residual hnew (same bits as `k_feat_capb`) for next-layer taps
   (layers 2/12 for taps 3/13 and layer 23 for post-23 in LD; unchanged generic path for SPEC).
   Removes all 3 `k_feat_capb` launches from verify (6.4 us/round).
5. **`k_argmax_rows` split-buffer exact-tie variant** (`lfm3_spec.cu`): 8 blocks x 128 threads per
   row; each thread keeps the old thread id mapping (i = told + k*1024, strict >), block partials
   merged by last-arriving block via atomic counter with the same tie rule (higher value, then
   lower old-thread id = bix & 1023), counter reset by last block. Bitwise identical including
   exact ties (probe all-zero row, crafted ties); 14.7 -> 11.7 us in situ (10.8 -> 5.9 us micro).
   All launch sites updated to `<<<T*8, 128>>>` (T<=16; arrays sized 16*8).

## Correctness gates (all vs canonical binary `lfm3-mix-s3`, alternating runs on VIII GPU1)
| case | base GENMD5 | new GENMD5 | hist |
|---|---|---|---|
| prose 256 (2 pairs) | 666b765ae183576bc2d1f6e898dd218b | identical | 21 16 13 15 12 8 0 0 both |
| json_users 128 (2 pairs) | 2323ff2e27d684e1c14194cb04d41f2e | identical | 6 2 0 1 6 5 8 0 both |
| prose_photosynth 256 | 0dcc406c1d1cda6a06989724d162fa4d | identical | 92 35 16 5 5 0 0 0 both |
| prose 512 (ring wrap, 143 rd) | cc622d751713810be54b66e7b3a7f209 | identical | 24 28 22 17 22 22 8 0 both |
| prose 128 LDK=4 fixed | ce1dedfe8b838af6392fb58390a8cba8 | identical | 18 8 9 9 6 both |
| code 128 | 0df9584ea68fccf95ed54b2280e46d00 | identical | 19 13 9 8 5 both |
| math 128 | e452ba0ee797165f90b8fc03595c2fa0 | identical | 12 10 11 7 7 both |
| LD_NOGRAPH=1 (adaptive) prose128 | - | ce1dedfe8b... (== graphed) | 18 9 8 9 5 1 |
| PPL raw_ids_4k_boschunk CH1024 | 18.066 (2.89403) | 18.066 (2.89403) | tokens=4095 |
Repeats deterministic (newA1==newA2, newJ1==newJ2).

## Graphed A/B (LDTIME runs, adaptive K default, alternating)
| case | base tok/s (ms/rd) | new tok/s (ms/rd) | delta |
|---|---|---|---|
| prose256 r1 | 1310.2 (2.299) | 1337.8 (2.251) | -48 us, +2.1% |
| prose256 r2 | 1311.0 (2.297) | 1337.4 (2.252) | -45 us, +2.0% |
| json_users128 r1 | 1995.1 (2.291) | 2042.3 (2.238) | -53 us, +2.4% |
| json_users128 r2 | 1997.5 (2.289) | 2040.6 (2.240) | -49 us, +2.2% |
| photo256 | 723.6 (2.312) | 739.6 (2.262) | -50 us, +2.2% |
| prose512 | 1508.9 (2.373) | 1537.0 (2.329) | -44 us, +1.9% |
| prose128 LDK=4 | 1135.0 (2.256) | 1158.4 (2.210) | -46 us, +2.1% |
| code128 | 1044.4 (2.270) | 1066.9 (2.222) | -48 us, +2.2% |
| math128 | 1200.9 (2.268) | 1225.0 (2.223) | -45 us, +2.0% |
Net -44..-53 us/round across all cases (target -20..-60). Note new LDTIME prints draft ~0.01 / verify ~2.24
because the single sync is inside the verify bucket; total ms/round is authoritative.

## Profile evidence (nsys node tracing, gen128 prose, baseline vs new)
- Verify graph kernels: k_feat_capb 6.4 -> 0 us/rd; k_argmax_rows 14.7 -> 11.7 us/rd;
  verify graph total 2006 -> 1995 us/rd (gid5); post 92.6, attn_mma 61.0, prep 26.4, conv_par
  20.5, conv_state 18.1 unchanged (smalls2 parked items untouched).
- Round timeline (nsys, gen128): baseline save 18.6-19.2 us serial between draft and verify and
  restore 13.0-15.1 us serial after verify; new save 2.29 us and restore 4.6 us both run during
  the next/current draft graph on ss; draft->verify gap no longer contains save; one host sync
  removed (~15-25 us clean). Total clean gain measured by A/B ~45-50 us/rd.

## Honest notes / negatives
- `k_argmax_rows` split kernel only saved ~3 us in situ (head/encode contention overlaps it);
  micro 5.85 vs 10.79 us. Kept because bit-exact and free.
- Doing save/restore on the side stream without shrinking them would contend with draft; the
  conv-only versions (2.3/4.6 us) make contention negligible.
- nsys second-resolution node trace understates the clean gain because its host overhead absorbed
  the baseline save/restore gaps; clean alternating LDTIME is the decision metric.
- Not attempted (out of scope / parked): smalls2's conv fusion, prep fold into attn, post256;
  encode priority streams / combined draft+verify graph (would need more capture plumbing).
- `k_argmax_rows` requires T<=16 (all call sites) and rows n any; all calls are VOCAB=128000.
