import os, sys, json, time
import numpy as np
import torch
sys.path.insert(0, '/home/neil/src/QEngine/tools')
from qformats import st, spec, rtn
from qformats.st import bf16_to_f32, f32_to_bf16

SRC_BF16 = '/home/neil/models/lfm3-1.7b-bf16/model.safetensors'
QE = '/home/neil/models/lfm3-1.7b-qe-int4-gptq/model.safetensors'
CALIB = '/home/neil/share/lfm3-runner/calib'
CLIPS = (1.0, 0.95, 0.9, 0.85)
G = 128
torch.set_num_threads(24)
t0 = time.time()
def log(*a): print(f'[{time.time()-t0:6.1f}s]', *a, flush=True)

src = st.Source(SRC_BF16)
old = st.Source(QE)
meta = json.load(open(os.path.join(CALIB, 'meta.json')))
Xb = np.load(os.path.join(CALIB, meta['lm_head']['file']))
X = bf16_to_f32(Xb).astype(np.float32)
T, K = X.shape
H = (X.T @ X) / np.float32(T)
dm = float(np.mean(np.diag(H)))
H[np.diag_indices(K)] += np.float32(0.01 * dm + 1e-8)
L = torch.linalg.cholesky(torch.from_numpy(H))
Hinv = torch.cholesky_inverse(L).numpy().astype(np.float32)
dead = np.diag(Hinv) <= 0
if dead.any():
    Hinv[dead, :] = 0; Hinv[:, dead] = 0; Hinv[dead, dead] = 1
log('Hinv ready')

Wfull = bf16_to_f32(np.asarray(src.get('model.embed_tokens.weight')).astype(np.uint16)).astype(np.float32)
N = Wfull.shape[0]
CH = 16000
packed_all = np.zeros((N, K // 8), np.int32)
scale_all = np.zeros((N, K // G), np.uint16)
for c0 in range(0, N, CH):
    c1 = min(c0 + CH, N)
    Wq = Wfull[c0:c1].copy()
    n = c1 - c0
    Q = np.zeros((n, K), np.int8)
    scales = np.zeros((n, K // G), np.uint16)
    for g0 in range(0, K, G):
        g1 = min(g0 + G, K)
        blk = Wq[:, g0:g1]
        amax = np.abs(blk).max(1).astype(np.float32)
        best_e = None; best_s = None
        for c in CLIPS:
            s = np.maximum(amax * (c / 7.0), 1e-12).astype(np.float32)
            sb = bf16_to_f32(f32_to_bf16(s)).astype(np.float32)
            sb = np.maximum(sb, 1e-30)
            q = np.clip(np.rint(blk / sb[:, None]), -8, 7)
            e = np.square(q * sb[:, None] - blk).sum(1)
            if best_e is None:
                best_e, best_s = e, sb
            else:
                m = e < best_e
                best_e = np.where(m, e, best_e)
                best_s = np.where(m, sb, best_s)
        sb = best_s
        scales[:, g0 // G] = f32_to_bf16(sb)
        blkQ = np.zeros((n, g1 - g0), np.int8)
        errs = np.zeros((n, g1 - g0), np.float32)
        for jj in range(g1 - g0):
            j = g0 + jj
            w = Wq[:, j]
            q = np.clip(np.rint(w / sb), -8, 7).astype(np.int8)
            blkQ[:, jj] = q
            wq = q.astype(np.float32) * sb
            err = (w - wq) / np.float32(Hinv[j, j])
            errs[:, jj] = err
            if jj + 1 < (g1 - g0):
                Wq[:, j + 1:g1] -= err[:, None] * Hinv[j, j + 1:g1][None, :]
        Q[:, g0:g1] = blkQ
        if g1 < K:
            Wq[:, g1:] -= errs @ Hinv[g0:g1, g1:]
    u = (Q.astype(np.int16) + 8).astype(np.uint8)
    packed_all[c0:c1] = spec.pack(u, 4)
    scale_all[c0:c1] = scales
    rel = float(np.linalg.norm(Q.astype(np.float32) * (bf16_to_f32(scales).repeat(1, G) if False else 1) - 0) * 0)  # skip rel
    log(f'rows {c0}-{c1} done')
del Wfull
# write checkpoint: all tensors from GPTQ trunk ckpt + new lm_head packed/scale
out = {}
for k in old.keys():
    out[k] = (np.asarray(old.get(k)), old.dtype(k))
out['lm_head.weight_packed'] = (packed_all, 'I32')
out['lm_head.weight_scale'] = (scale_all, 'BF16')
st.save_file(out, QE + '.tmp')
os.replace(QE + '.tmp', QE)
log('HEAD_GPTQ_DONE', os.path.getsize(QE) / 1e6, 'MB')
