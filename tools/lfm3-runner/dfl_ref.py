import sys, struct
sys.path.insert(0, '/home/neil/src/QEngine/tools')
import numpy as np
from qformats import st

DUMP = '/home/neil/share/lfm3-runner/spec_dump.bin'
DFL = '/home/neil/models/lfm3-1.7b-dflash2/model.safetensors'
TGT = '/home/neil/models/lfm3-1.7b-bf16/model.safetensors'

d = open(DUMP, 'rb').read()
off = 0
ctx, anchor, P, _ = struct.unpack_from('<4i', d, off); off += 16
def rd(dt, n):
    global off
    a = np.frombuffer(d, dt, n, off).copy(); off += a.nbytes; return a
feat = rd(np.uint16, ctx * 5 * 2048).reshape(ctx, 5, 2048)
hout_d = rd(np.uint16, 16 * 2048).reshape(16, 2048)
xc_d = rd(np.uint16, 5 * 16 * 2048).reshape(5, 16, 2048)
gate_d = rd(np.float32, 16 * 256).reshape(16, 256)
kk_d = rd(np.uint16, 5 * ctx * 512).reshape(5, ctx, 512)
vv_d = rd(np.uint16, 5 * ctx * 512).reshape(5, ctx, 512)
dv_d = rd(np.int32, 16)
print('ctx', ctx, 'anchor', anchor, 'dv', dv_d.tolist())

b2f = lambda u: (np.asarray(u, np.uint32) << 16).view(np.float32)
def f2b(x):
    x = np.asarray(x, np.float32)
    u = x.view(np.uint32).copy()
    u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000
    return (u >> 16).astype(np.uint16)

src = st.Source(DFL)
def W(nm):
    a = np.asarray(src.get(nm))
    return b2f(a.astype(np.uint16)).astype(np.float32)

eps = 1e-5
def rms(x, w):
    return (x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)) * w

def rope(x, pos, theta=1e6):
    # x [..., 64*2]; half-split pairs (i, i+64)
    half = x.shape[-1] // 2
    j = np.arange(half, dtype=np.float32)
    fr = 1.0 / (theta ** (2.0 * j / x.shape[-1]))
    ang = pos[:, None] * fr[None, :]  # [T, half]
    c, s = np.cos(ang), np.sin(ang)
    x0, x1 = x[..., :half], x[..., half:]
    return np.concatenate([x0 * c - x1 * s, x1 * c + x0 * s], axis=-1)

def conv(x, dyn, base, side, T):
    # x [T,2048] f32 (in-place safe copy); dyn [T,512]; base [2,2,2048]
    out = np.zeros_like(x)
    for o in range(2):
        if o == 0:
            vals = x
        else:
            vals = np.zeros_like(x); vals[1:] = x[:-1]
        coeff = np.zeros((T, 2048), np.float32)
        for g in range(128):
            coeff[:, g*16:(g+1)*16] = dyn[:, side*256 + o*128 + g][:, None]
        out += (base[side, o][None, :] + coeff) * vals
    return out

ft = b2f(feat.reshape(ctx, 5, 2048).astype(np.uint16)) if False else None
featf = b2f(feat.astype(np.uint16)).reshape(ctx, 5 * 2048)  # ctx,10240
fc = W('fc.weight')
inp_g = rms(featf @ fc.T, W('hidden_norm.weight'))
print('inp_g range', inp_g.min(), inp_g.max())

# encoder K/V per layer
kctx_r, vctx_r = [], []
for l in range(5):
    p = f'layers.{l}.'
    wk = W(p + 'self_attn.k_proj.weight'); wv = W(p + 'self_attn.v_proj.weight')
    kn = W(p + 'self_attn.k_layernorm.weight')
    k = (inp_g @ wk.T).reshape(ctx, 4, 128)
    k = rms(k, kn[None, None, :])
    k = rope(k.reshape(ctx * 4, 128), np.repeat(np.arange(ctx, dtype=np.float32), 4)).reshape(ctx, 512)
    v = inp_g @ wv.T
    kctx_r.append(k); vctx_r.append(v)
    dk = b2f(kk_d[l][:, None, :].reshape(ctx, 4, 128) if False else kk_d[l])
    # dump layout: [ctx][512] = [kvh*128+d]
    kr_d = b2f(kk_d[l]); vr_d = b2f(vv_d[l])
    def cmp(name, a, b):
        dm = float(np.abs(a - b).max()); cs = float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        print(f'  {name}: maxdiff {dm:.4f} cos {cs:.5f}')
    print(f'L{l} enc:')
    cmp('k', k, kr_d); cmp('v', v, vr_d)

# target embed for block tokens
tsrc = st.Source(TGT)
keys = list(tsrc.keys())
ek = [k for k in keys if 'embed_tokens' in k][0]
emb = b2f(np.asarray(tsrc.get(ek)).astype(np.uint16)).astype(np.float32)
ids = np.full(16, 124893, np.int64); ids[0] = anchor
x = emb[ids].copy()
pos0 = ctx
positions = np.arange(pos0, pos0 + 16, dtype=np.float32)

allcaps = []
for l in range(5):
    p = f'layers.{l}.'
    wq = W(p + 'self_attn.q_proj.weight'); wk = W(p + 'self_attn.k_proj.weight')
    wv = W(p + 'self_attn.v_proj.weight'); wo = W(p + 'self_attn.out_proj.weight')
    qn = W(p + 'self_attn.q_layernorm.weight'); kn = W(p + 'self_attn.k_layernorm.weight')
    in_n = W(p + 'input_layernorm.weight'); post_n = W(p + 'post_attention_layernorm.weight')
    akp = W(p + 'attention_conv.kernel_projection.weight'); fkp = W(p + 'mlp_conv.kernel_projection.weight')
    abase = W(p + 'attention_conv.base_kernel'); fbase = W(p + 'mlp_conv.base_kernel')
    w1 = W(p + 'mlp.w1.weight'); w3 = W(p + 'mlp.w3.weight'); w2 = W(p + 'mlp.w2.weight')

    xn = rms(x, in_n)
    dyn = xn @ akp.T
    xc = conv(xn, dyn, abase, 0, 16)
    q = (xc @ wq.T).reshape(16, 16, 128)
    k = (xc @ wk.T).reshape(16, 4, 128)
    v = (xc @ wv.T).reshape(16, 4, 512 // (4 * 128) * 128) if False else (xc @ wv.T).reshape(16, 4, 128)
    q = rms(q, qn[None, None, :]); k = rms(k, kn[None, None, :])
    q = rope(q.reshape(16 * 16, 128), np.repeat(positions, 16)).reshape(16, 16, 128)
    k = rope(k.reshape(16 * 4, 128), np.repeat(positions, 4)).reshape(16, 4, 128)
    # attention over ctx + block, non-causal
    att = np.zeros((16, 2048), np.float32)
    for h in range(16):
        kvh = h // 4
        Kc = kctx_r[l][:, kvh*128:(kvh+1)*128]
        Vc = vctx_r[l][:, kvh*128:(kvh+1)*128]
        Kb = k[:, kvh]
        Vb = v[:, kvh]
        Kall = np.concatenate([Kc, Kb], 0); Vall = np.concatenate([Vc, Vb], 0)
        sc = (q[:, h] @ Kall.T) / np.sqrt(128.0)
        sc = sc - sc.max(-1, keepdims=True)
        e = np.exp(sc); p = e / e.sum(-1, keepdims=True)
        att[:, h*128:(h+1)*128] = p @ Vall
    o = att @ wo.T
    cur = conv(o, dyn, abase, 1, 16)
    x = x + cur
    xn2 = rms(x, post_n)
    dyn2 = xn2 @ fkp.T
    xn2c = conv(xn2, dyn2, fbase, 0, 16)
    g = xn2c @ w1.T; u = xn2c @ w3.T
    act = (g / (1.0 + np.exp(-g))) * u
    out = act @ w2.T
    out = conv(out, dyn2, fbase, 1, 16)
    x = x + out
    allcaps.append(x.copy())
    cap = b2f(xc_d[l])
    dm = float(np.abs(x - cap).max())
    cs = float((x * cap).sum() / (np.linalg.norm(x) * np.linalg.norm(cap) + 1e-12))
    print(f'L{l} residual: maxdiff {dm:.4f} cos {cs:.5f}')

hout_r = rms(x, W('norm.weight'))
hout_dc = b2f(hout_d)
dm = float(np.abs(hout_r - hout_dc).max())
cs = float((hout_r * hout_dc).sum() / (np.linalg.norm(hout_r) * np.linalg.norm(hout_dc) + 1e-12))
print(f'HOUS: maxdiff {dm:.4f} cos {cs:.5f}')
sel = W('candidate_selector.hidden_projection.weight')
gate_r = hout_r @ sel.T
gdm = float(np.abs(gate_r - gate_d).max())
gcs = float((gate_r * gate_d).sum() / (np.linalg.norm(gate_r) * np.linalg.norm(gate_d) + 1e-12))
print(f'GATE: maxdiff {gdm:.4f} cos {gcs:.5f}')
np.save('/home/neil/share/lfm3-runner/hout_ref.npy', hout_r)
