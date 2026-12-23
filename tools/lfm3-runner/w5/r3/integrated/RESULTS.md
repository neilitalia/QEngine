# r3/integrated — RESULTS (all completed r2/r3 winners + toolcall bridge)

Date: 2026-12-23. Local: `/home/neil/share/lfm3-runner/w5/r3/integrated/`
Remote (VIII): `/home/neil/qengine-src-w5/r3/integrated/`
No canonical/track sources modified; 8097 untouched; GPU1 via
`CUDA_VISIBLE_DEVICES=1 flock /tmp/lfm3-gpu1.lock`; builds via `/tmp/lfm3-build.lock`;
HTTP validation on unique port 8131.

## Deliverables / hashes

Remote binary: `lfm3-mix-kv4-integrated`, 9,213,624 B, md5
`cc0d07c459e19cbacfef47c95ed8f723`.

Source md5 (identical local/remote):
- `lfm3_mix_serveN.cu` `f3d06fda2d57a3fff7028ec03fb5cc51`
- `serveN.inc` `b3fa83627b9e6ec270f2f76f619e6b5d`
- `kv4_direct_kernels.cuh` `46ab4dacb36149db254d08e0e7107bc0`
- `draftk_kernels.cuh` `052be10927cccade15a72162390708f3`
- `r3_gemm_kernels.cuh` `93a288a4fd9334d12bab1cf96d68c53f`
- `batch_serve_lfm3.py` `c3c96a01bc4ff7c2746e55314671f44a`
- `kv4_direct_parity_test.cu` `cc007da37726a77222a6307154680617`
- `integrated.diff` — unified diff vs `r2/slotmix` base (7,182 lines, two new files
  `r3_gemm_kernels.cuh` included as whole-file add).

Also included: `MERGE_NOTES.md`, `slotmix_bench.py`, `http_prefix_test_integrated.py`,
`real_model_test_integrated.py`, `tests/test_tool_calls.py`, `source/batch_serve_lfm3.py`
(copy of merged bridge for tests), `artifacts/`, `logs/`.

## Build (VIII, nvcc 12.4, serialized)

```bash
cd /home/neil/qengine-src-w5/r3/integrated
flock /tmp/lfm3-build.lock -c 'nvcc -O2 -std=c++17 -arch=sm_86 \
  -I /home/neil/qengine-src/src -I . lfm3_mix_serveN.cu \
  /home/neil/qengine-src/src/common/load_safetensors.cpp \
  -o lfm3-mix-kv4-integrated -ldl' > logs/build.log 2>&1
```
Exit status **0** (`BUILD_EXIT=0`; only pre-existing warnings + nvlink libdl.a warning).
Parity harness also built: `kv4_direct_test_integrated` (exit 0,
`logs/build_parity_test.log`).

## Correctness / parity

- **PPL (raw_ids_4k_boschunk, chunk 1024)**:
  - default: `PPL tokens=4095 chunk=1024 mean_nll=2.89888 ppl=18.154` (`logs/ppl_final.log`)
  - `KV4_MQ=16`: `ppl=18.154` (`logs/ppl_mq16.log`)
  - `KV4_SCALE14=1`: `ppl=18.154` (`logs/ppl_scale14.log`, exercises q32 on split-scale rows)
- **Synthetic direct/wide attention parity** (`kv4_direct_test_integrated`,
  `logs/parity_test_integrated.log`): **145 PASS, 0 FAIL**, outputs/cache diffs 0, incl.
  smallT cases and sliding ring-wrap sweep; batched speeds 12.73x (S16 K2 3k), 9.94x
  (S16 K4), 12.81x (S16 K2 16k).
- **Single-stream token parity vs `r2/slotmix` base binary**:
  - short p64/g32 S16: **32/32 exact** (`logs/final_short.json` vs `logs/smoke_short_lfm3-mix-kv4-slotmix.json`), decode 600.5 tok/s.
  - long-16k p16000/g64: **64/64 exact** (`logs/final_long16k.json` vs base run), TTFT ~1.42 s.
  - with `FEAT_Q8=1`: short 32/32 and long16k 64/64 exact vs default (`logs/final_*_q8.json`).
- **Concurrent smoke 16×3k×64** (`logs/final_16x3k.json` vs `logs/smoke_16x3k_lfm3-mix-kv4-slotmix.json`):
  all 16 ok, wall 3.22 s / agg **317.8 tok/s** vs base 270.3 (+17.5%), rounds 57 vs 55;
  token streams 9/16 exact vs base. Differences are the documented near-tie class from the
  merged policy changes (schedk default K3 for nact 11..16, wide INT8 projection hybrid,
  headfuse split-K encode), not a single-stream/PPL regression; strict single-stream is
  exact and graph-vs-eager is 16/16 exact.
- **CUDA graphs** (`LDSN_GRAPH=1`):
  - S16 p128/g128 16 req: `ok=16`, **16/16 token-exact vs eager**, agg 3437.7 vs 3395.1,
    graph rounds 36; `LDSNTIME_GRAPH graph_rounds=36 graph_gpu_ms=3.495` (two-graph
    verify+head path due to full-graph/draft-head capture limitation, see MERGE_NOTES).
  - single short p64/g32: 32/32 exact, decode 617.5 vs eager 599.4 tok/s.
  - Full-bucket single graph works when `LD_HTOPFUSE=0` or `LDSN_HEADFUSE=0` (tested rc=0).
- **Prefix cache** (`LDPFX=1`, HTTP port 8131, `http_prefix_test_integrated.py`): 3/3 HTTP
  200, content `"ok"` exact; runner log shows captures P=256/512, session-keyed captures
  (`k:sess-A`), and hit `[pfx] hit rid=3 P=512 N=530 fam=k:sess-A` (`logs/prefix_integrated.out`).
- **Tool-call bridge**:
  - 33 unit/mock tests pass on merged bridge locally and remotely
    (`tests/test_tool_calls.py`, `Ran 33 tests ... OK`, `logs/unit_tests_integrated.out`).
  - Real model HTTP (`real_model_test_integrated.py`, port 8131, LDPFX=1 + tool actions):
    rc=0; `/health` ok, plain chat, non-stream tool call `get_weather {city:Paris,days:2}`,
    streaming tool-call deltas, multi-turn tool result, named `lookup`, `tool_choice:"none"`
    all correct (`logs/real_integrated.out`, `artifacts/`).

## Performance (final binary, GPU1)

Serve stage profile (`LDSNTIME`, p128/g128, count=slots, ctx 16400):
- **S16**: draft **0.605**, state 0.049, verify **3.004**, head **0.229**, argmax **0.004**,
  enc **0.061**, sync 0.014, head+enc **0.308**, sum **3.966 ms**, agg **3395 tok/s**
  (85 rounds) (`logs/final_prof_s16.json`).
- **S32**: draft **0.851**, state 0.083, verify **3.823**, head **0.289**, argmax **0.003**,
  enc **0.102**, sync 0.014, head+enc **0.408**, sum **5.164 ms**, agg **4907 tok/s**
  (88 rounds) (`logs/final_prof_s32.json`).
  (Baseline r2/slotmix: S16 ~6.39 ms/2602 tok/s; S32 ~9.84 ms/3189 tok/s.)
- **Prefill QG32 A/B** (`KV4_MQ=32` default vs `16` legacy, same binary):
  - 16k p16000: TTFT **1249.7 ms vs 1414.1 ms (-11.6%)**, tokens exact.
  - 32k p32000: TTFT **2953.2 ms vs 3606.0 ms (-18.1%)**, tokens exact.
  (`logs/final_prefill16k_mq*.json`, `logs/final_prefill32k_mq*.json`).
- **K(nact) map check** (`LDDYNLOG=1`, `logs/kmap_*.json`): observed nact2 K4; nact3 K3;
  nact5 K2; nact6 K3; nact10 K2; nact12 K3; nact16 K3; nact1 adaptive K6.

## Memory (GPU1 12,288 MiB; CUDA total 11913 MiB; `used = 11913 - free`)

READY line from slotmix_bench (`logs/mem_*.json`), peak via 50 ms `nvidia-smi` poll:

| Config | caps | READY free | READY used | peak MiB | fit |
|---|---|---:|---:|---:|---|
| 16×64k default | 65552×16 | 2618 | 9295 MiB | 9322 | fits |
| **16×64k FEAT_Q8** | 65552×16 | 2970 | **8943 MiB** | 8970 | fits |
| **16×128k COMBO14** | 131088×16 | 198 | **11715 MiB** | 11744 | fits (strict 128k) |
| **8×128k+8×64k FEAT_Q8** | 131088×8,65552×8 | 1232 | **10681 MiB** | 10708 | fits |

COMBO14 = `FEAT_Q8=1 KV4_SCALE14=1 FEAT_RING_N=2304 DRAFT_SHARE=1 EARLY_KVFREE=1`;
COMBO14 short p64/g32 tokens exact vs default (`logs/final_short_combo14.json`).

## Exact validation commands (copy/paste, VIII)

```bash
cd /home/neil/qengine-src-w5/r3/integrated
export ENV="KVQ4=1 KVQ4_DIRECT=1 LD_GEMV16=1 LD_INT4=1 QE_GEMM_H16=0 QE_PREFILL_INT8=0 QE_GEMM_TUNE=0 LDDIR=/mnt/nvme/lfm3-lab/lottolabs-dflash"

# PPL
CUDA_VISIBLE_DEVICES=1 flock /tmp/lfm3-gpu1.lock env $ENV KVQ4=1 KVQ4_DIRECT=1 \
  LD_INT4=1 PPLFILE=/home/neil/raw_ids_4k_boschunk.txt PPLCHUNK=1024 \
  ./lfm3-mix-kv4-integrated /mnt/nvme/lfm3-lab/lfm3-1.7b-sub-m14 \
  /home/neil/qengine-src/libqengine.so 1 0

# short / long16k / S16 / S32 profiles
CUDA_VISIBLE_DEVICES=1 flock /tmp/lfm3-gpu1.lock env $ENV python3 slotmix_bench.py \
  --runner ./lfm3-mix-kv4-integrated --req-file req_long.txt --slots 16 --count 1 \
  --prompt-len 64 --maxgen 32 --slot-ctx 2048 --out logs/final_short.json
CUDA_VISIBLE_DEVICES=1 flock /tmp/lfm3-gpu1.lock env $ENV python3 slotmix_bench.py \
  --runner ./lfm3-mix-kv4-integrated --req-file req_long.txt --slots 16 --count 1 \
  --prompt-len 16000 --maxgen 64 --slot-ctx 16400 --out logs/final_long16k.json
CUDA_VISIBLE_DEVICES=1 flock /tmp/lfm3-gpu1.lock env $ENV python3 slotmix_bench.py \
  --runner ./lfm3-mix-kv4-integrated --req-file req_long.txt --slots 16 --count 16 \
  --prompt-len 128 --maxgen 128 --slot-ctx 16400 --extra-env LDSNTIME=1 --out logs/final_prof_s16.json
CUDA_VISIBLE_DEVICES=1 flock /tmp/lfm3-gpu1.lock env $ENV python3 slotmix_bench.py \
  --runner ./lfm3-mix-kv4-integrated --req-file req_long.txt --slots 32 --count 32 \
  --prompt-len 128 --maxgen 128 --slot-ctx 16400 --extra-env LDSNTIME=1 --out logs/final_prof_s32.json

# graph S16 + single
CUDA_VISIBLE_DEVICES=1 flock /tmp/lfm3-gpu1.lock env $ENV python3 slotmix_bench.py \
  --runner ./lfm3-mix-kv4-integrated --req-file req_long.txt --slots 16 --count 16 \
  --prompt-len 128 --maxgen 128 --slot-ctx 16400 --extra-env LDSN_GRAPH=1 \
  --extra-env LDSNTIME=1 --out logs/final_graph_s16.json

# FEAT_Q8 / COMBO14 / memory probes: add
#   --extra-env FEAT_Q8=1 ... (and COMBO14 flags; slots16 slot-ctx 131088)
# Tool + prefix HTTP (port 8131)
CUDA_VISIBLE_DEVICES=1 flock /tmp/lfm3-gpu1.lock /home/neil/lfm3-serve-venv/bin/python \
  real_model_test_integrated.py
CUDA_VISIBLE_DEVICES=1 flock /tmp/lfm3-gpu1.lock /home/neil/lfm3-serve-venv/bin/python \
  http_prefix_test_integrated.py
```

## Caveats / limits

- Default concurrency token streams differ from `r2/slotmix` at near-ties (schedk K3 tier
  map + wide INT8 hybrid + headfuse split-K encode); all single-stream/PPL/prefill/prefix
  and graph-vs-eager checks are exact. Detailed strict knobs are listed in MERGE_NOTES.
- CUDA full-bucket single graph is disabled only for default draft-fused-head + headfuse
  combination; two-graph path used (token-exact, graph rounds active). `LD_HTOPFUSE=0` or
  `LDSN_HEADFUSE=0` restores full-bucket graph.
- Prefill profiling hooks (`PREFIDS/PREFONLY/PREFTIME`) were not included in the merge
  (only `KV4_MQ` dispatch/rollback); prefill kernel optimization + 16/32k TTFT gains are in.
- KV4_SCALE8/12/COARSE and KVQ4_XPK remain compatibility/rejected/no-go guarded code; do
  not enable for production. COMBO14 is only for strict 16×128k.
- 8097 stayed down; all tests used GPU1 + unique HTTP port 8131.
