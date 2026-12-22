import os, sys, json, time, shutil
import numpy as np
import torch
sys.path.insert(0, '/home/neil/src/QEngine/tools')
from qformats import st, spec, rtn
from qformats.st import bf16_to_f32, f32_to_bf16

SRC_BF16 = '/home/neil/models/lfm3-1.7b-bf16'
OLD_QE = '/home/neil/models/lfm3-1.7b-qe-int4'
OUT = '/home/neil/models/lfm3-1.7b-qe-int4-gptq'
CALIB = '/home/neil/share/lfm3-runner/calib'
CLIPS = (1.0, 0.95, 0.9, 0.85)
G = 128
torch.set_num_threads(24)

t0 = time.time()
def log(*a):
    print(f'[{time.time()-t0:7.1f}s]', *a, flush=True)

os.makedirs(OUT, exist_ok=True)
src = st.Source(os.path.join(SRC_BF16, 'model.safetensors'))
old = st.Source(os.path.join(OLD_QE, 'model.safetensors'))
meta = json.load(open(os.path.join(CALIB, 'meta.json')))
mods = sorted(k[:-len('.weight_packed')] for k in old.keys() if k.endswith('.weight_packed'))
log('modules', len(mods))

# start output from the old checkpoint's tensors (static BF16 etc), override quant modules
out = {}
for k in old.keys():
    out[k] = (np.asarray(old.get(k)), old.dtype(k))

def gptq_module(name, W, Xb):
    N, K = W.shape
    T = Xb.shape[0]
    X = bf16_to_f32(Xb).astype(np.float32)
    H = (X.T @ X) / np.float32(T)
    dmean = float(np.mean(np.diag(H)))
    H[np.diag_indices(K)] += np.float32(0.01 * dmean + 1e-8)
    try:
        L = torch.linalg.cholesky(torch.from_numpy(H))
        Hinv = torch.cholesky_inverse(L).numpy()
    except Exception as e:
        log(name, 'cholesky failed, adding jitter', e)
        H[np.diag_indices(K)] += np.float32(0.1 * dmean + 1e-6)
        L = torch.linalg.cholesky(torch.from_numpy(H))
        Hinv = torch.cholesky_inverse(L).numpy()
    d = np.diag(Hinv)
    dead = d <= 0
    if dead.any():
        Hinv[dead, :] = 0; Hinv[:, dead] = 0; Hinv[dead, dead] = 1
    Hinv = Hinv.astype(np.float32)

    Wq = W.astype(np.float32).copy()
    Q = np.zeros((N, K), np.int8)
    scales = np.zeros((N, K // G), np.float32)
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
        blkQ = np.zeros((N, g1 - g0), np.int8)
        errs = np.zeros((N, g1 - g0), np.float32)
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
    packed = spec.pack(u, 4)   # I32 [N, K/8]
    scale_raw = scales.astype(np.uint16)  # bf16 bits
    deq = spec.int4_g128(packed, scale_raw, 'BF16')
    rel = float(rtn.rel_err(W.astype(np.float32), deq))
    return packed, scale_raw, rel

# trunk only for now (lm_head kept as old RTN); per-module cache for resume
CACHE = os.path.join(OUT, 'cache'); os.makedirs(CACHE, exist_ok=True)
order = sorted([m for m in mods if m != 'lm_head'], key=lambda m: 0 if 'w2' not in m else 2)
rels = {}
cf = os.path.join(CACHE, 'rels.json')
if os.path.exists(cf):
    rels = json.load(open(cf))
for i, m in enumerate(order):
    cpath = os.path.join(CACHE, m + '.npz')
    if os.path.exists(cpath):
        z = np.load(cpath)
        packed, sc, rel = z['p'], z['s'], float(z['r'])
    else:
        Wt = src.get(m + '.weight')
        W = bf16_to_f32(np.asarray(Wt).astype(np.uint16)).astype(np.float32)
        Xb = np.load(os.path.join(CALIB, meta[m]['file']))
        assert Xb.shape[1] == W.shape[1], (m, W.shape, Xb.shape)
        packed, sc, rel = gptq_module(m, W, Xb)
        np.savez(cpath, p=packed, s=sc, r=np.array(rel))
        del W, Xb
    out[m + '.weight_packed'] = (packed, 'I32')
    out[m + '.weight_scale'] = (sc, 'BF16')
    rels[m] = rel
    json.dump(rels, open(cf, 'w'))
    if i % 4 == 0 or rel > 0.12:
        log(f'{m}: shape {packed.shape} rel_err {rel:.4f}')
    del packed, sc
log('quantized all', len(rels), 'mean rel_err', float(np.mean(list(rels.values()))))
st.save_file(out, os.path.join(OUT, 'model.safetensors'))
for fn in ('config.json', 'chat_template.jinja', 'configuration_lfm3.py', 'generation_config.json',
           'lfm3_conv.py', 'modeling_lfm3.py', 'special_tokens_map.json', 'tokenizer.json',
           'tokenizer_config.json', 'LICENSE'):
    p = os.path.join(OLD_QE, fn)
    if os.path.exists(p):
        shutil.copy(p, os.path.join(OUT, fn))
    elif os.path.exists(os.path.join(SRC_BF16, fn)):
        shutil.copy(os.path.join(SRC_BF16, fn), os.path.join(OUT, fn))
json.dump(rels, open(os.path.join(OUT, 'gptq_rels.json'), 'w'), indent=0)
log('GPTQ_DONE', os.path.getsize(os.path.join(OUT, 'model.safetensors')) / 1e6, 'MB')
