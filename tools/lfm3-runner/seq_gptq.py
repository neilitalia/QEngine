import os, sys, json, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, '/home/neil/src/QEngine/tools')
from qformats import st, spec
from qformats.st import bf16_to_f32, f32_to_bf16

BF16 = '/home/neil/models/lfm3-1.7b-bf16'
IDS = '/home/neil/share/lfm3-runner/calib_ids_2k.txt'
OUT = '/home/neil/share/lfm3-runner/seq_out'
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(24)
CH = 128
t0 = time.time()
def log(*a): print(f'[{time.time()-t0:7.1f}s]', *a, flush=True)

ids = [int(x) for x in open(IDS).read().split()]
chunks = [ids[i:i + CH] for i in range(0, len(ids), CH)]
chunks = [c for c in chunks if len(c) >= 2]
log('calib tokens', len(ids), 'chunks', len(chunks))

def gptq_rows(W, Hinv, bits):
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
        return spec.pack((Q.astype(np.int16) + 8).astype(np.uint8), 4).astype(np.int32)
    u = (Q.astype(np.int16) + 128).astype(np.uint8)
    w4_ = u.reshape(N, K // 4, 4).astype(np.uint32)
    return (w4_[..., 0] | (w4_[..., 1] << 8) | (w4_[..., 2] << 16) | (w4_[..., 3] << 24)).astype(np.int32)

def deq(Q, scales_bits):
    N, K = Q.shape
    sb = bf16_to_f32(scales_bits).astype(np.float32)
    return (Q.astype(np.float32).reshape(N, K // 128, 128) * sb[..., None]).reshape(N, K)

def hessian(X):
    T, K = X.shape
    Xf = X.astype(np.float32)
    H = (Xf.T @ Xf) / np.float32(T)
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
        raise RuntimeError('chol fail')
    d = np.diag(Hinv)
    dead = d <= 0
    if dead.any():
        Hinv[dead, :] = 0; Hinv[:, dead] = 0; Hinv[dead, dead] = 1
    return Hinv

model = AutoModelForCausalLM.from_pretrained(BF16, trust_remote_code=True, dtype=torch.float32,
                                             low_cpu_mem_usage=True)
model.eval()
named = dict(model.named_modules())
lt = json.load(open(BF16 + '/config.json'))['layer_types']

def quant_mod(name, Xf, bits):
    Wmod = named[name]
    W = Wmod.weight.detach().float().numpy().astype(np.float32)
    Hinv = hessian(Xf)
    Q, S = gptq_rows(W, Hinv, bits)
    Wd = deq(Q, S)
    rel = float(np.linalg.norm(Wd - W) / (np.linalg.norm(W) + 1e-30))
    np.savez(os.path.join(OUT, f'{name}.b{bits}.npz'), p=pack_q(Q, bits), s=S, r=np.array(rel), bits=np.array(bits))
    Wmod.weight.data.copy_(torch.from_numpy(Wd))
    log(f'{name} b{bits}: rel {rel:.4f}')
    return Wd

with torch.no_grad():
    for li in range(len(lt)):
        b = f'model.layers.{li}.'
        mods = ([b + 'conv.in_proj', b + 'conv.out_proj'] if lt[li] == 'conv'
                else [b + 'self_attn.q_proj', b + 'self_attn.k_proj', b + 'self_attn.v_proj',
                      b + 'self_attn.o_proj', b + 'self_attn.gate_proj'])
        mods += [b + 'feed_forward.w1', b + 'feed_forward.w3', b + 'feed_forward.w2']
        caps = {m: [] for m in mods}
        hooks = []
        def mkhook(nm, store):
            def h(mod, inp, out):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float().numpy()
                store[nm].append(x)
            return h
        for m in mods:
            hooks.append(named[m].register_forward_hook(mkhook(m, caps)))
        for ch in chunks:
            model(input_ids=torch.tensor([ch], dtype=torch.long))
        for h in hooks:
            h.remove()
        Xs = {m: np.concatenate(caps[m], 0) for m in mods}
        for m in mods:
            if m.endswith('feed_forward.w2'):
                continue
            bits = 4 if (m.endswith('feed_forward.w1') or m.endswith('feed_forward.w3')) else 8
            quant_mod(m, Xs[m], bits)
        # w2 on quantized w1/w3 activations
        x_ffn = Xs[b + 'feed_forward.w1'].astype(np.float32)
        W1 = named[b + 'feed_forward.w1'].weight.detach().float().numpy()
        W3 = named[b + 'feed_forward.w3'].weight.detach().float().numpy()
        g = x_ffn @ W1.T
        u = x_ffn @ W3.T
        act = (g / (1.0 + np.exp(-g))) * u
        Xw2 = bf16_to_f32(f32_to_bf16(act.astype(np.float32))).astype(np.float32)
        quant_mod(b + 'feed_forward.w2', Xw2, 8)
        log(f'LAYER {li} done')
log('SEQ_GPTQ_DONE')
