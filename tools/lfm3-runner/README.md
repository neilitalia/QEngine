# lfm3-runner

Standalone LFM3-1.7B runner over the qengine INT4 checkpoint (`lfm3:int4` target),
plus a thin OpenAI-compatible bridge. This is the fast path we use for
decode/prefill benchmarks and as the baseline for drafter experiments.

Latest 16×128k merged server sources and results: `w5/r3/integrated/` (see its
`RESULTS.md` and `MERGE_NOTES.md`). Quality calibration harness: `../lfm3-bench/`.

## Files

- `lfm3_runner2.cu` — self-contained runner (loads `libqengine.so` via dlopen and uses
  qengine's W4 kernels: `qe_repack_w4`, `qe_gemv_w4_s`, `qe_gemv_w4g_s`, `qe_gemm_w4_s`).
- `serve_lfm3.py` — stdlib HTTP bridge (`/v1/chat/completions` streaming SSE, `/v1/models`).
  Needs `tokenizers<1` and `jinja2` (chat template from the checkpoint, `{% generation %}` tags stripped).

## Build (CUDA 13 host; VIII has nvcc 12.4)

```bash
nvcc -O2 -std=c++17 -arch=sm_86 -I src lfm3_runner2.cu src/common/load_safetensors.cpp -o lfm3-runner2 -ldl
```

## Run

```bash
CUDA_VISIBLE_DEVICES=1 ./lfm3-runner2 <ckpt_dir> ./libqengine.so <genlen> <id,id,...>
```

Modes via env:

- `SERVE=1` — persistent pipe mode for `serve_lfm3.py`: stdin `R <maxgen> <nprompt> <ids...>`;
  stdout `F <tok> <ms>` (first token), `T <tok> <ms>` (subsequent), `E` (end).
- `PREFILL=1` — batched chunked prefill (`PREFCH`, default 256, max 256). Sets
  `QE_GEMM_H16=0 QE_PREFILL_INT8=0 QE_GEMM_TUNE=0` by default (unless already set) so the
  GEMMs match decode's bf16-activation numerics (int8/h16 activation paths diverge ~1e-3).
  `PREFILL_FAST=1` switches to qengine's int8-activation prefill GEMMs (QE_PREFILL_INT8=1):
  ~+40% prefill speed, slightly larger logits drift, generated tokens can flip at near-ties.
- Prefill kernels: query-tiled mma attention (`k_attn_mma`: 16 queries x 64-key tiles,
  `mma.m16n8k16` for Q@K^T and P@V, online softmax in fp32, bf16 P), parallel-over-T
  k7 conv (`k_conv_par` + `k_conv_state`), `k_attn_prep_batch`, `k_post_batch`, `k_glu_batch`.
  `OLDATTN=1`/`OLDCONV=1` fall back to the scalar/tiled versions.
- Prefill speed (3080 Ti, int4 ckpt): 18.9k tok/s @227 tokens (12.0 ms), 16.0k @1800 (112 ms);
  fast int8 mode 26.9k @227, 20.6k @1800. Decode unchanged ~650 tok/s.
- `PREFCHECK=1` — logits parity test: sequential-step prefill vs batched prefill at the
  last prompt position (prints max/mean abs diff, argmax, hashes, prefill ms + tok/s).
  `PREFCHECK2=1` adds an in-process pref-vs-pref A/A check.
- `PREFDBG=1` (+`PREFDBGLAYER`) — per-layer captures / cache dumps for debugging.
- `GEMMTEST=<T>` — times `qe_gemm_w4_s` on the layer shapes at T tokens.
- `PPLFILE=<ids>` `PPLCHUNK=n` — perplexity harness (sequential decode path).

## Notes

- Decode: graph-captured fused step (fused q/k/v/gate+GLU W4 gemvs, k_attn_fused,
  k_conv_step, k_post), ~650 tok/s at gen 256 on RTX 3080 Ti (was 653 before the
  attention-barrier fix).
- Prefill: batched chunks with `qe_gemm_w4_s` + k_attn_prep_batch/k_attn_batch/k_conv_prefill/
  k_post_batch/k_glu_batch. Sliding layers use a 512-slot ring (`S-1` masks) so a
  <=256-token chunk cannot overwrite window history still needed by the chunk.
- Decode attention fixes found while validating prefill: `sc[i]` loop for n > 1024
  (was `if (tid < n)` on 1024 threads) and a missing `__syncthreads()` before the
  softmax sum reuses `ws[]` (caused run-to-run logit drift at long context).
- Server on VIII: `PREFILL=1 python serve_lfm3.py` (PORT env, default 8090; binds 127.0.0.1).
