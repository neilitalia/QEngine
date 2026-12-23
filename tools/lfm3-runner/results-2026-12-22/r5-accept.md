# w5-accept — single-stream acceptance levers for LFM3-1.7B SPEC (Lottolabs 157M drafter)

Date: 2026-12-23 (UTC). Target `/mnt/nvme/lfm3-lab/lfm3-1.7b-sub-m14` (PPL 18.066, mask 14),
canonical r3 binary `/home/neil/qengine-src/lfm3-mix` (sha256 4431258a...), lib `./libqengine.so`.
Bench env pinned: `LDSPEC=1 LD_GEMV16=1 LDTIME=1 QE_GEMM_H16=0 QE_PREFILL_INT8=0 QE_GEMM_TUNE=0 CUDA_VISIBLE_DEVICES=1`,
every run under `flock /tmp/lfm3-gpu1.lock`. All prompts gen-fixed (runner does not stop at EOS/im_end).
Raw prompts = current files (BOS+plain text). Templated prompts built with the model's `chat_template.jinja`
exactly like `serve_lfm3.py` (BOS + `<|im_start|>user\n…<|im_end|>\n<|im_start|>assistant\n<think></think><think>` for
`enable_thinking=False`); see `build_prompts.py`.

## TL;DR

- **Drafter precision is not a lever.** BF16 (no `LD_INT4`) is the precision ceiling and gains only
  **+1.1% mean tok/round** (2.883→2.915, 4 prompts, fixed K=4, gen128) while round time goes 2.22→4.12 ms
  (tok/s 1300→707). A custom int8 W8 drafter (296 MB, mean rel err 0.0065; new `LD_INT8` path in a copied
  source) gains **+1.6% tok/round** (2.930) for +0.33 ms/round (+14%); tok/s drops ~12% (1300→1147).
  Even an ideal memory-only int8 kernel (+0.17 ms = +7.6% round) would lose to int4's +1.6% acceptance.
  **Keep int4; no precision change improves tok/s.** All three arms produce token-identical greedy output.
- **Chat template is not a free boost; it is a domain shift.** Served (template) vs raw benchmark:
  prose −35% tok/round (2.51→1.64; 741 tok/s, matching served prose ~686–723), photosynthesis −12%,
  code −3% (flat), math +21%, json_users +17% at gen128, json_planets +68%. 6-prompt equal-weight mean
  rises 2.66→2.90, but raw numbers are **optimistic for chat/prose** (raw continuations echo the prompt and
  loop: heat-pump raw output rep4=0.71–0.86, 1376 tok/s at gen256) and **pessimistic for structured JSON/math**
  (clean answers immediate). With EOS stop at gen256 the template JSON run is also truncated JSON → rambling
  (users 5.33@128 → 3.32@256). Short system message ~neutral (code +14%, math −7%, prose/users ±0); thinking
  prefill hurts JSON (5.33→3.20). **Served template acceptance is the honest number; raw benchmarks
  overstate the prose/summarization part of the weighted mix.**
- **Published drafters / DSpark**: Liquid DSpark (327.7M, block9, 5 layers, 128k vocab, markov+confidence)
  headline 5.92 greedy is **tree-15 on a 4-bit target in their Metal engine**; on the same quantized target
  in llama.cpp it trails Liquid DFlash2 per round (2.26 vs 2.4 prose; 4.9 vs 5.9 code; 3.9 vs 4.3 pattern)
  and has ~2× our draft bytes plus serial markov work. rasyosef DSpark (0.3B, block8, 4 layers, 32k draft
  vocab) reports 2.83 acceptance length on a **BF16** target with sampling. Neither shows a plausible
  >Lottolabs (2.29 weighted) win on m14 without a new lane and a measured target-side gain; no cheap probe
  on m14 exists (our target is qengine format, not GGUF).
- **Remaining gap**: weighted ~2.29 tok/round at 2.25 ms/round ≈ 1,020 tok/s; 2,000 needs **4.5 tok/round**
  at today's round time (or 3.4–3.5 at the 1.7–1.77 ms physical floor). That is **+48% to +95% acceptance**.
  No cheap non-training acceptance lever found: precision +0–1.6% (negative net), template neutral weighted,
  tree best +6.5%, conditional re-anchor +37% acceptance at +2.1 ms/round (net loss). Closing 2,000 needs
  either the round-efficiency path plus a target-quant trajectory improvement, or a drafter actually
  matched/trained to the m14 target (out of scope by user directive).

---

## 1. Drafter precision: int4 vs BF16 vs int8

### How the paths work (inspected in `lfm3_mix.cu` / `lfm3_ld.cu`)
- `LD_INT4` set → `C.quant=1`, loads `model.int4.safetensors` (W4 g128, mean rel err **0.1025**), forward via
  custom `k_ld_gemv4`/`k_ld_gemv4i` + GLU-fused kernels; encode overlaps the verify graph on a side stream.
- `LD_INT4` unset → BF16 path exists: loads `model.safetensors` (fc + 3 layers), head gathered from the
  target's 16-bit embed rows into 65,536×2048 BF16; forward via bf16 `g16` mma; encode is synchronous
  after accept (~0.28 ms/round).
- int8 did not exist. Built in this task: standalone packer `make_ld_int8.py` (engine W8 g128: absmax/127,
  `u=q+128` packed I32 [N,K/4], BF16 scale [N,K/128]; mean rel err **0.0065**, file **296.1 MB**) →
  `/mnt/nvme/lfm3-lab/lottolabs-dflash-i8/{model.int8.safetensors,symlinks}`. Patched copy
  `lfm3_mix_i8.cu` (+10 anchored replacements, canonical untouched) adds `LD_INT8=1`: loads W8 drafter,
  routes matmuls through engine `g_gemv_q8_s`, reuses graph/encode structure. Built `lfm3-mix-i8`
  (sha256 32a2da8e...). Acceptance matches the BF16 arm per prompt and generated tokens are identical to
  int4/BF16 on all prompts — forward is correct.

### Results — fixed LDK=4, gen128, raw prompts (4 prompts)
| prompt | int4 tok/r · acc/r · rounds · ms/r · tok/s · hist | int8 tok/r · acc/r · rounds · ms/r · tok/s · hist | BF16 tok/r · acc/r · rounds · ms/r · tok/s · hist |
|---|---|---|---|
| prose | 2.56 · 1.54 · 50 · 2.24 · 1143 · 18 8 9 9 6 0 0 0 | 2.67 · 1.67 · 48 · 2.53 · 1056 · 16 6 12 6 8 0 0 0 | 2.61 · 1.61 · 49 · 4.09 · 639 · 16 7 13 6 7 0 0 0 |
| code | 2.37 · 1.39 · 54 · 2.20 · 1076 · 19 13 9 8 5 0 0 0 | 2.33 · 1.35 · 55 · 2.54 · 915 · 18 16 9 8 4 0 0 0 | 2.33 · 1.35 · 55 · 4.11 · 566 · 18 16 9 8 4 0 0 0 |
| math | 2.72 · 1.72 · 47 · 2.20 · 1235 · 12 10 11 7 7 0 0 0 | 2.84 · 1.84 · 45 · 2.55 · 1116 · 10 11 8 8 8 0 0 0 | 2.84 · 1.84 · 45 · 4.12 · 691 · 10 12 6 9 8 0 0 0 |
| json_users | 3.88 · 2.88 · 33 · 2.22 · 1746 · 6 2 2 3 20 0 0 0 | 3.88 · 2.88 · 33 · 2.59 · 1500 · 6 2 1 5 19 0 0 0 | 3.88 · 2.88 · 33 · 4.16 · 933 · 6 2 2 3 20 0 0 0 |
| **mean** | **2.883 tok/r · 2.22 ms · 1300 tok/s** | **2.930 (+1.6%) · 2.55 ms · 1147 tok/s** | **2.915 (+1.1%) · 4.12 ms · 707 tok/s** |

Adaptive default (LDK unset, K 4–6), gen128:
| prompt | int4 tok/r · ms/r · tok/s | int8 tok/r · ms/r · tok/s | BF16 tok/r · ms/r · tok/s |
|---|---|---|---|
| prose | 2.51 · 2.25 · 1114 | 2.61 · 2.53 · 1031 | 2.61 · 4.14 · 631 |
| code | 2.37 · 2.22 · 1069 | 2.33 · 2.55 · 912 | 2.33 · 4.12 · 564 |
| math | 2.72 · 2.22 · 1226 | 2.84 · 2.56 · 1110 | 2.84 · 4.13 · 689 |
| json_users | 4.57 · 2.23 · 2047 | 4.57 · 2.59 · 1766 | 4.41 · 4.16 · 1060 |
| **mean** | **3.042 · 1364 tok/s** | **3.087 · 1205 tok/s** | **3.047 · 736 tok/s** |

gen256 adaptive: prose int4 3.08/1376 → int8 3.12/1193 → BF16 3.12/742; json_users 3.94/1717 → 4.00/1460 → 3.94/912.

**Verdict**: int4 costs ≈1% mean tok/round vs the BF16 ceiling; per-domain effects are tiny and mixed
(prose +4–5% in int8/BF16, math +4%, code/users flat or −2%). BF16 as an arm is a net loss of ~46% tok/s.
int8: measured +0.33 ms/round (more than the +0.17 ms memory-only delta because the generic q8 gemv path is
slower than the tuned W4 kernels and draft is 8-row head-heavy) for +1.6% acceptance — **net −12% tok/s**
(adaptive mean). Even with a perfect int8 kernel (+0.17 ms/round ≈ +7.6% round cost) it cannot pay for
itself. Precision lever: CLOSED. Keep int4, 150 MB.

## 2. Prompt format: raw vs chat template

Same 6 questions, int4, adaptive default, gen128. `tpl` = bridge-equivalent template with
`enable_thinking=False`; `tplsys` adds a one-line system message; `tplthink` uses `enable_thinking=True`
(assistant prefix `<think>`).

| prompt | raw tok/r · tok/s | tpl tok/r · tok/s | tplsys tok/r · tok/s | raw K / hist | tpl K / hist |
|---|---|---|---|---|---|
| prose (heat pump) | 2.51 · 1114 | 1.64 · 741 | 1.64 · 739 | 6 / 19 11 7 9 1 3 1 0 | 4 / 45 22 8 1 2 0 0 0 |
| prose_photosynth | 1.86 · 839 | 1.64 · 741 | – | 5 / 37 20 3 4 5 0 0 0 | 4 / 39 30 8 1 0 0 0 0 |
| code | 2.37 · 1069 | 2.29 · 1028 | 2.61 · 1171 | 6 / 19 13 10 7 4 1 0 0 | 5 / 21 16 8 7 1 3 0 0 |
| math | 2.72 · 1226 | 3.28 · 1440 | 3.05 · 1365 | 6 / 13 10 10 7 5 1 1 0 | 6 / 5 8 8 8 8 2 0 0 |
| json_users | 4.57 · 2047 | 5.33 · 2289 | 5.33 · 2371 | 6 / 6 2 0 2 4 6 8 0 | 6 / 0 3 2 1 4 3 11 0 |
| json_planets | 1.91 · 845 | 3.20 · 1433 | – | 4 / 28 21 15 2 1 0 0 0 | 6 / 11 5 7 5 7 2 3 0 |

- gen256: prose raw 3.08 / 1376 vs tpl 1.67 / 743; json_users raw 3.94 / 1717 vs tpl 3.32 / 1438.
- tplthink gen128: prose 1.78 (vs tpl 1.64), json_users 3.20 (vs 5.33) → not a lever.
- 6-prompt equal-weight mean: raw 2.657 tok/r, tpl 2.897 tok/r; raw 1190 tok/s, tpl 1279 tok/s.

**Mechanism (decoded outputs)**: raw prompts are out-of-distribution continuations. The model echoes the
instruction back ("Do not include any other text.\n{…", "Include the following: …") and the heat-pump raw
run degenerates into a repeating loop ("How the heat pump moves heat from a colder place to a hotter
place. / …from a hotter place to a colder place.") with 4-gram repetition 0.71 at gen128 and 0.86 at
gen256 — exactly the kind of text the drafter accepts well (1376 tok/s). Template output is clean answer
prose (rep4 0.01–0.02) at 1.64–1.67 tok/round. For structured answers the template triggers immediate
JSON/math formatting, raising acceptance (planets 1.91→3.20; users 4.57→5.33; math 2.72→3.28). Code is flat.
The gen256 template JSON drop is forced-length behaviour after the JSON array ends (runner doesn't stop at
EOS); a served request stops at `<|im_end|>` near the end of the array.

**Served-quality implication**: the bridge always uses the template, so **our raw benchmark overstates
served prose/summarization acceptance** (raw 1114–1376 vs served-template 741; BetterBench chat 723 /
prose 686 are consistent) and **understates structured math/JSON-planet/users at 128 tokens**. Weighted net
is near-neutral (template is not a speed lever); quote served numbers from the template path, not raw
prompts, for chat/prose workloads. Prompt format lever: CLOSED (no gain to harvest; it's a measurement
correction).

## 3. Published LFM3-compatible drafters (HF search, 2026-12-23)

Searched HF model API (`search=LFM3&limit=1000`, LiquidAI/Lottolabs/rasyosef/community, DFlash/DSpark,
LFM3-1.7B-Drafter). Nothing new from Lottolabs (only our LFM3-1.7B-DFlash-Drafter + TT model). Candidates:

| repo | arch / size | format | published acceptance | fit to our lane |
|---|---|---|---|---|
| **Lottolabs/LFM3-1.7B-DFlash-Drafter** (ours) | 157M, 3 layers, block 8, 65k vocab, taps 2/12/23 | HF BF16 315MB / our int4 150MB | card 2.34 greedy avg (chat 2.20/code 2.62/math 2.69/tool 3.03/multi 2.03); **ours m14 2.29 weighted** | ported, best measured |
| LiquidAI/LFM3-1.7B-DSpark | 327.7M, 5 full-attn layers, block 9, 128k vocab, taps 2/6/10/18/22, markov rank256 + confidence head | BF16 655MB; GGUF Q4_0 193MB, Q8 357MB | M5 Max 4-bit target, **tree of 15**: greedy 5.92 (MATH 6.08, GSM8K 5.95, HumanEval 5.77, MT-Bench 4.91) | needs 5 taps, 9-row block, markov+confidence, full head; llama.cpp chain A/B on QAD-Q4_0: 2.26 prose / 4.9 code / ~3.9 pattern per round (below DFlash2 2.4/5.9/4.3); net prose loss vs plain |
| rasyosef/LFM3-1.7B-DSpark | ~0.3B, 4 layers (3 sliding 256 + 1 full), block 8, 32k draft vocab, taps 3/11/19/23, markov+confidence | HF 632MB (+optimizer .pt — do not download); GGUF BF16/F16/Q8 | BF16 target, sampled T0.1 top-k50: acceptance length 2.83 overall (4.10 math, 3.24 HumanEval, 2.97 rag, 2.68 tool, 2.47 summ) | 4 taps; needs new lane (sliding attn, markov, confidence, 32k vocab); cheaper port than Liquid DSpark; not validated on int4 target |
| LiquidAI/LFM3-1.7B-DFlash2 | 5 layers, block 16, selector lattice rank256/top16, taps 2/6/10/18/22 | BF16 677MB; GGUF | vendor tree-16 high; **our lanes**: 1.82 tok/r old GPTQ target (vs Lottolabs 1.80), 2.03 tok/r qe-mix (vs Lottolabs 2.25); w5/dflash2 testing m14 | already has a lane in lfm3_spec; historically ≤ Lottolabs on our target |
| gagni/lfm3-1.7b-eagle-loco (+ -gptq-loco) | EAGLE-3/MTP-1 drafter, 1,920-neuron block, taps 2/12/21, own draft vocab (EN/FR), trained 270K replies | LOCO int4 pack (`loco-*.safetensors`, ~500MB total incl int4 target); no GGUF; LOCO binary not public | ~60–65% draft acceptance, chain 3; ~2× CPU decode | not standalone / not our format; 1-step chain (sequential), no block-verify; no evidence beats block8 |
| vaultpls/LFM3-1.7B-DSpark-loop-taps | rasyosef DSpark GGUF with 4 metadata ints retargeted for looped target | GGUF Q8 344MB | ~2.0–2.1 accepted length | irrelevant (looped target) |
| Soulfate24/…-Paretrix-GGUF, webmp3/Sakura-…, alexLam03/…-MLX-4bit | re-quants of Liquid DSpark / DFlash2 | GGUF/MLX | same drafters | no new quality |

### DSpark assessment (from data)
- **Acceptance on a quantized target**: the only same-target head-to-head we have (llama.cpp, QAD-Q4_0
  target, chain, n=8) puts DSpark **behind** Liquid DFlash2 per round on every domain tested
  (2.26 vs 2.40 prose; 4.9 vs 5.9 code; 3.9 vs 4.3 pattern) and DSpark's net prose speed is *below plain*
  (226 vs 292–302 tok/s); it only won among drafters on prose and was behind DFlash2 on code/JSON
  (JSON 397 vs 526 tok/s). DFlash2 itself measured ≈ Lottolabs on our older GPTQ int4 target (1.82 vs 1.80
  tok/round) and below it on qe-mix (2.03 vs 2.25). The vendor 5.92 is not a chain number: it is **tree-of-15
  on a 4-bit target** in their M5 Max Metal engine; on a quantized target the vendor itself reports no
  speedup (llama.cpp Q4_0). rasyosef's 2.83 is on a **BF16 target with sampling**; quantized-target greedy
  acceptance is typically lower (our own drafter: card 2.34 vs m14 2.29 weighted, and its prose raw is
  loop/format-sensitive).
- **Architecture/cost**: DSpark is 327.7M (262M backbone + 65.5M markov) vs 157M; 5 full-attn layers are
  simpler kernels than our 3-layer + no convs (already no convs for Lottolabs), but it needs 5 taps (we
  capture 3), block 9 (verify VT=9; current graphs cap K≤7/VT≤8), **full 128k vocab** (shares target lm_head;
  draft logits read the 134MB int4 head vs our 67MB 65k head) and a **markov rank-256 head** whose per-position
  dependency serializes draft positions plus a confidence head. Estimated int4 draft bytes ≈ 131MB body + 33MB
  markov + 134MB target head ≈ 298MB vs Lottolabs 146MB (~2×), i.e. +0.17ms/round memory floor and likely
  +0.3–0.5ms with serial markov/extra launches (~15–20% of the 2.25ms round) before any verify-depth cost.
  It would need >+15–20% weighted tok/round to beat Lottolabs; the available quantized-target evidence is
  negative and the BF16/tree claims do not transfer to our all-int4 greedy chain.
- **Verdict**: DSpark does **not** plausibly beat Lottolabs block8 on m14 weighted acceptance (~2.29) on
  present data; the confidence head grants per-position gating (our adaptive K already does coarse gating)
  and the markov head adds serial cost. No cheap compatibility probe exists on m14 (our target is qengine
  format; llama.cpp cannot load it), so no new lane was built in the timebox. If one DSpark variant were
  ported later, rasyosef's 0.3B block8/32k-vocab/4-tap is the smaller lift and the more relevant candidate
  (BF16-target 2.83 overall; expect lower on m14); Liquid's 5-layer/128k-vocab/markov variant is larger and
  its evidence is tree/target-specific.

## 4. Remaining gap toward 2,000 single-stream

- Current weighted: ~**2.29 tok/round** (r3 expected ~1,050 tok/s) at ~2.25 ms/round; HTTP BetterBench
  r3-equivalent ~993–1,050 tok/s. 2,000 tok/s at 2.25 ms/round = **4.50 tok/round**; at the physical
  1.77 ms/round floor (1.405 GB/round ÷ 870 GB/s) = **3.54 tok/round**; at 1.7 ms = **3.4**.
  Gap from 2.29: **+48% (to 3.4) … +92% (to 4.4)**; from 2.36: +44% … +86%.
- Cheap non-training acceptance levers quantified here:
  - precision int4→int8: +1.6% tok/round, +14% round time → **−12% tok/s**; int4→BF16: +1.1%, **−46% tok/s**.
  - prompt template: no weighted gain; fixes a measurement bias (raw overstates prose, understates JSON-planets/math).
  - tree spec: best 8-row tree +6.5% tok/round (parent spike).
  - conditional re-anchored drafting: +37% tok/round (3.13) for +2.1 ms/round → net loss single-stream.
  - DSpark/DFlash2/EAGLE: no demonstrated >Lottolabs acceptance on our quantized target; DSpark expected
    equal/lower with ~2× draft bytes.
- Levers left without training: (a) round cost 2.25→~1.77 ms (+27%, gets ~1,300 tok/s at current acceptance;
  needed for 2,000 and still short without acceptance gain), (b) target-quant trajectory (m14 is already
  W8 on w2/attn/conv, W4 head+w13; PPL 18.066; earlier sweep showed better-PPL masks cost bytes or regress
  clean prose; acceptance is limited by target trajectory but going more W8 costs GB/round — W8-all ≈
  1.8–2 GB/round breaks 2,000's byte budget), (c) K/adaptive tuning (K=7 draws more acceptance but costs
  round time; adaptive already capped 4–6), (d) a drafter matched/trained on m14 taps (only lever with
  demonstrated >10–20% acceptance potential; user previously declined training).

## Artifacts (local `/home/neil/share/lfm3-runner/w5/accept/`, remote `/home/neil/qengine-src-w5/accept/`)

- `RESULTS.md` (this file), `results_parsed.json` (all 62 runs parsed, with decoded outputs), `logs/*.log` (raw runner output incl. `LDSPEC_GEN`).
- `build_prompts.py`, `prompts/` (raw + `*.tpl.ids`, `*.tplsys.ids`, `*.tplthink.ids`, `manifest.json`), `mk_prompts` lineage.
- `bench_suite.py`, `jobs_precision1.txt`, `jobs_template.txt`, `jobs_template_i4.txt`, `jobs_i8.txt`, `parse_logs.py`.
- `make_ld_int8.py` (W8 packer), `make_i8_patch.py` (anchor-assert generator), `lfm3_mix_i8.cu` (patched copy; sha256 7d4e7a30...), local backup `lfm3_mix_orig_backup.cu`.
- Remote VIII: `/home/neil/qengine-src-w5/accept/lfm3-mix-i8` (sha256 32a2da8e...), `/mnt/nvme/lfm3-lab/lottolabs-dflash-i8/` (model.int8.safetensors 296,138,936 B, sha256 19267a64...; symlinks to canonical `model.safetensors` + `draft_vocab.json`). Canonical `/home/neil/qengine-src/lfm3-mix` and sources untouched.

## Caveats
- Single run per cell; each run is 29–55 rounds (45–55 typical). Differences of ±0.05–0.12 tok/round are
  near run-to-run noise (e.g. int8 vs BF16 differ by <0.02 on code/math/users; int4 vs int8 prose +0.11).
  The 4-prompt means are consistent with the BF16 ceiling argument.
- Runner generates a fixed `gen` length and never stops at EOS; gen256 runs include post-answer text
  (template JSON ramble) and raw prose loops — served requests stop at `<|im_end|>`.
- The int8 prototype uses the generic `g_gemv_q8_s` (not a custom int8 draft kernel); its token/s is a
  fair-ish lower bound, but the acceptance comparison is kernel-independent and the byte-floor argument
  rules out int8 even with ideal kernels.
- Prompt-level equal-weight means are not BetterBench weightings; weighted statement above uses the
  recorded r3 anchors.
