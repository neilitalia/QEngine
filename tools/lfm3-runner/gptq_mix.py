import os, sys, json, time
import numpy as np
import torch
sys.path.insert(0, '/home/neil/src/QEngine/tools')
from qformats import st, spec
from qformats.st import bf16_to_f32, f32_to_bf16

BF16 = '/home/neil/models/lfm3-1.7b-bf16/model.safetensors'
CALIB = os.environ.get('CALIB', '/home/neil/share/lfm3-runner/calib2k')
OUT = os.environ.get('GQ_OUT', '/home/neil/share/lfm3-runner/gptq_mix_out')
MIXJSON = '/home/neil/models/lfm3-1.7b-qe-mix/mix.json'
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(24)
t0 = time.time()
def log(*a): print(f'[{time.time()-t0:7.1f}s]', *a, flush=True)

w8 = json.load(open(MIXJSON))['w8']
lt = json.load(open('/home/neil/models/lfm3-1.7b-bf16/config.json'))['layer_types']
w4 = []
for i in range(len(lt)):
    w4 += [f'model.layers.{i}.feed_forward.w1', f'model.layers.{i}.feed_forward.w3']
mods = [(m, 8) for m in w8] + [(m, 4) for m in w4]
meta = json.load(open(os.path.join(CALIB, 'meta.json')))
log('modules', len(mods), 'w8', len(w8), 'w4', len(w4))

src = st.Source(BF16)

def gptq_rows(W, Xf, Hinv, bits, name):
    """GPTQ over rows of W [N,K] f32 with Hessian inverse Hinv [K,K]; returns Q int8 [N,K], scales uint16 [N,K/128]."""
    N, K = W.shape
    G = 128
    qmax = 7 if bits == 4 else 127
    qmin = -8 if bits == 4 else -127
    clips = (1.0, 0.95, 0.9, 0.85) if bits == 4 else (1.0, 0.97, 0.94, 0.9)
    Wq = W.astype(np.float32).copy()
    Q = np.zeros((N, K), np.int8)
    scales = np.zeros((N, K // G), np.float32)
    for g0 in range(0, K, G):
        g1 = min(g0 + G, K)
        blk = Wq[:, g0:g1]
        amax = np.abs(blk).max(1).astype(np.float32)
        best_e = None; best_s = None
        for c in clips:
            s = np.maximum(amax * (c / float(qmax)), 1e-12).astype(np.float32)
            sb = bf16_to_f32(f32_to_bf16(s)).astype(np.float32)
            sb = np.maximum(sb, 1e-30)
            q = np.clip(np.rint(blk / sb[:, None]), qmin, qmax)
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
            q = np.clip(np.rint(w / sb), qmin, qmax).astype(np.int8)
            blkQ[:, jj] = q
            wq = q.astype(np.float32) * sb
            err = (w - wq) / np.float32(Hinv[j, j])
            errs[:, jj] = err
            if jj + 1 < (g1 - g0):
                Wq[:, j + 1:g1] -= err[:, None] * Hinv[j, j + 1:g1][None, :]
        Q[:, g0:g1] = blkQ
        if g1 < K:
            Wq[:, g1:] -= errs @ Hinv[g0:g1, g1:]
    return Q, scales.astype(np.uint16)

def pack_q(Q, bits):
    N, K = Q.shape
    if bits == 4:
        u = (Q.astype(np.int16) + 8).astype(np.uint8)
        return spec.pack(u, 4).astype(np.int32)
    u = (Q.astype(np.int16) + 128).astype(np.uint8)
    w4_ = u.reshape(N, K // 4, 4).astype(np.uint32)
    return (w4_[..., 0] | (w4_[..., 1] << 8) | (w4_[..., 2] << 16) | (w4_[..., 3] << 24)).astype(np.int32)

def deq_err(W, Q, scales_bits, bits):
    N, K = W.shape
    sb = bf16_to_f32(scales_bits).astype(np.float32)  # [N, G]
    dq = Q.astype(np.float32).reshape(N, K // 128, 128) * sb[..., None]
    return float(np.linalg.norm((W.reshape(N, K // 128, 128) - dq).reshape(N, -1)) / (np.linalg.norm(W) + 1e-30))

def hessian(Xb):
    X = bf16_to_f32(Xb).astype(np.float32)
    T, K = X.shape
    H = (X.T @ X) / np.float32(T)
    dm = float(np.mean(np.diag(H)))
    H[np.diag_indices(K)] += np.float32(0.01 * dm + 1e-8)
    for jitter in (0.0, 0.05, 0.2, 1.0):
        try:
            if jitter > 0:
                H[np.diag_indices(K)] += np.float32(jitter * dm + 1e-6)
            L = torch.linalg.cholesky(torch.from_numpy(H))
            Hinv = torch.cholesky_inverse(L).numpy().astype(np.float32)
            break
        except Exception as e:
            log('chol retry', jitter, e)
    else:
        raise RuntimeError('cholesky failed')
    d = np.diag(Hinv)
    dead = d <= 0
    if dead.any():
        Hinv[dead, :] = 0; Hinv[:, dead] = 0; Hinv[dead, dead] = 1
    return Hinv

for m, bits in mods:
    cpath = os.path.join(OUT, f'{m}.b{bits}.npz')
    if os.path.exists(cpath):
        continue
    if m == 'lm_head':
        Wbits = np.asarray(src.get('model.embed_tokens.weight')).astype(np.uint16)
        W = bf16_to_f32(Wbits).astype(np.float32)
    else:
        Wbits = np.asarray(src.get(m + '.weight')).astype(np.uint16)
        W = bf16_to_f32(Wbits).astype(np.float32)
    Xb = np.load(os.path.join(CALIB, meta[m]['file']))
    N, K = W.shape
    if m == 'lm_head':
        Hinv = hessian(Xb)
        Qall = np.zeros((N, K), np.int8); Sall = np.zeros((N, K // 128), np.uint16)
        CH = 16000
        for c0 in range(0, N, CH):
            c1 = min(c0 + CH, N)
            Qc, Sc = gptq_rows(W[c0:c1], None, Hinv, bits, m)
            Qall[c0:c1] = Qc; Sall[c0:c1] = Sc
            log(f'{m}: rows {c0}-{c1} done')
        Q, S = Qall, Sall
    else:
        Hinv = hessian(Xb)
        Q, S = gptq_rows(W, None, Hinv, bits, m)
    rel = deq_err(W, Q, S, bits)
    np.savez(cpath, p=pack_q(Q, bits), s=S, r=np.array(rel), bits=np.array(bits))
    log(f'{m} bits{bits}: rel {rel:.4f}')
    del W, Q, S

# summary
rels = {}
for m, bits in mods:
    z = np.load(os.path.join(OUT, f'{m}.b{bits}.npz'))
    rels[m] = float(z['r'])
log('GPTQ_MIX_DONE mean rel', float(np.mean(list(rels.values()))))
json.dump(rels, open(os.path.join(OUT, 'rels.json'), 'w'), indent=0)
