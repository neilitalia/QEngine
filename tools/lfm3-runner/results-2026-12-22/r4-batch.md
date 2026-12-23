# w4/batch recovered results (subagent hit output limit before writing summary)

Raw measurements: micro_run2.log (r3 canonical weights, m14, GPU1, wake 100-200 reps).

## Row-scaling (us per call; r3 custom kernels unless noted lib)
in_proj (6144x2048 W8): r3 m1 17.37, m5 17.36, m8 17.34 (flat); lib m10 17.82 (+3%), m20 20.07 (+16%)
out_proj (2048x2048 W8): r3 m1 6.82, m5 6.94, m8 7.15 (+5%); lib m10 7.49 (+10%), m20 10.88 (+60%)
qkvg (3088x2048 W8): r3 m1 10.30, m5 10.36, m8 10.37; lib m10 10.25, m20 12.85 (+25%)
op (2048x2048 W8): r3 m1 7.14, m5 7.16, m8 7.24; lib m10 7.62, m20 10.90 (+53%)
w2 (2048x7680 W8): r3 m1 21.65, m5 21.72, m8 21.88 (+1%); lib m10 22.43 (+4%), m16 27.38 (+26%), m20 36.92 (+71%)
w13g (15360x2048 W4 GLU): r3 m1 20.46 .. m8 20.48 (flat, ~792GB/s); lib m10 25.48 (+24%), m20 27.31 (+33%)
head (128000x2048 W4): r3 m1 160.6, m5 165.9, m8 170.0 (+6%); lib m10 175.3 (+9%), m20 221.7 (+38%)
verify attn short-ctx r3 small: flat ~28us for T=1..8; large ~25-31us for T=5..40.
Stacking correctness: w13g/head stacked 2x m5 -> m10 bit-identical (0); w2 lib q8 m10 vs 2xm5 maxdiff 7e-7.

## Projection (weighted acceptance 2.3 tok/round/slot, target 1.405GB/round; single r3 verify ~1.92ms, draft .29, smalls .15)
S=1 (m~5-7): 1,030-1,100 weighted HTTP (raw ~1,150-1,250 on clean/mixed)
S=2 (m~10): gemv ~1.87ms + smalls .30 + draft .58 + misc .1 = ~2.85ms; 4.6 tok -> ~1,600 tok/s aggregate
S=4 (m~20, current lib row kernels): gemv ~2.45ms + smalls .60 + draft 1.16 + misc .1 = 4.3ms; 9.2 tok -> ~2,100 tok/s aggregate
S=4 with custom efficient row>8 kernels (flat w2/w13g like m<=8) + batched draft (~.6): round ~3.0-3.5ms -> **2,600-3,100 tok/s aggregate**
Blockers: per-slot KV/conv/draft state buffers; gemv custom kernels' xpk layout only validates T<=8 (lib kernels degrade >8 on w2/w13g/head); attention slots must not share KV; draft lane per-slot rings; host loop/graphs per T.
