import sys, struct
sys.path.insert(0, '/home/neil/src/QEngine/tools')
import numpy as np
from qformats import st

DUMP = '/home/neil/share/lfm3-runner/spec_dump.bin'
DFL = '/home/neil/models/lfm3-1.7b-dflash2/model.safetensors'
TGT = '/home/neil/models/lfm3-1.7b-bf16/model.safetensors'
d = open(DUMP, 'rb').read(); off = 0
ctx, anchor, P, _ = struct.unpack_from('<4i', d, off); off += 16
def rd(dt, n):
    global off
    a = np.frombuffer(d, dt, n, off).copy(); off += a.nbytes; return a
feat = rd(np.uint16, ctx * 5 * 2048)
hout_d = rd(np.uint16, 16 * 2048)
xc_d = rd(np.uint16, 5 * 16 * 2048)
gate_d = rd(np.float32, 16 * 256)
kk_d = rd(np.uint16, 5 * ctx * 512); vv_d = rd(np.uint16, 5 * ctx * 512); dv_d = rd(np.int32, 16)
l0 = np.frombuffer(d, np.uint8, 4 * 1024 * 1024, off)

b2f = lambda u: (np.asarray(u, np.uint32) << 16).view(np.float32)
def slot_bf(offb, shape):
    a = np.frombuffer(l0, np.uint16, int(np.prod(shape)), offb)
    return b2f(a).reshape(shape)
def slot_f(offb, shape):
    return np.frombuffer(l0, np.float32, int(np.prod(shape)), offb).reshape(shape).copy()

src = st.Source(DFL)
def W(nm):
    return b2f(np.asarray(src.get(nm)).astype(np.uint16)).astype(np.float32)
eps = 1e-5
def rms(x, w):
    return (x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)) * w
def rope(x, pos, theta=1e6):
    half = x.shape[-1] // 2
    j = np.arange(half, dtype=np.float32)
    fr = 1.0 / (theta ** (2.0 * j / x.shape[-1]))
    ang = pos[:, None] * fr[None, :]
    c, s = np.cos(ang), np.sin(ang)
    return np.concatenate([x[..., :half] * c - x[..., half:] * s, x[..., half:] * c + x[..., :half] * s], axis=-1)
def conv(x, dyn, base, side, T):
    out = np.zeros_like(x)
    for o in range(2):
        vals = x if o == 0 else np.concatenate([np.zeros_like(x[:1]), x[:-1]], 0)
        coeff = np.zeros((T, 2048), np.float32)
        for g in range(128):
            coeff[:, g * 16:(g + 1) * 16] = dyn[:, side * 256 + o * 128 + g][:, None]
        out += (base[side, o][None, :] + coeff) * vals
    return out

def cmp(nm, a, b):
    dm = float(np.abs(a - b).max()); cs = float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    flag = '' if cs > 0.99 else '   <<<<'
    print(f'{nm:12s} maxdiff {dm:9.3f} cos {cs:.5f}{flag}')

featf = b2f(feat.astype(np.uint16)).reshape(ctx, 5 * 2048)
inp_g = rms(featf @ W('fc.weight').T, W('hidden_norm.weight'))
kctx_r, vctx_r = [], []
for l in range(5):
    p = f'layers.{l}.'
    k = (inp_g @ W(p + 'self_attn.k_proj.weight').T).reshape(ctx, 4, 128)
    k = rms(k, W(p + 'self_attn.k_layernorm.weight')[None, None, :])
    k = rope(k.reshape(ctx * 4, 128), np.repeat(np.arange(ctx, dtype=np.float32), 4)).reshape(ctx, 512)
    v = inp_g @ W(p + 'self_attn.v_proj.weight').T
    kctx_r.append(k); vctx_r.append(v)

tsrc = st.Source(TGT)
ek = [k for k in tsrc.keys() if 'embed_tokens' in k][0]
emb = b2f(np.asarray(tsrc.get(ek)).astype(np.uint16)).astype(np.float32)
ids = np.full(16, 124893, np.int64); ids[0] = anchor
x = emb[ids].copy()
pos0 = ctx
positions = np.arange(pos0, pos0 + 16, dtype=np.float32)

p = 'layers.0.'
wq = W(p + 'self_attn.q_proj.weight'); wk = W(p + 'self_attn.k_proj.weight')
wv = W(p + 'self_attn.v_proj.weight'); wo = W(p + 'self_attn.out_proj.weight')
qn = W(p + 'self_attn.q_layernorm.weight'); kn = W(p + 'self_attn.k_layernorm.weight')
in_n = W(p + 'input_layernorm.weight'); post_n = W(p + 'post_attention_layernorm.weight')
akp = W(p + 'attention_conv.kernel_projection.weight'); fkp = W(p + 'mlp_conv.kernel_projection.weight')
abase = W(p + 'attention_conv.base_kernel'); fbase = W(p + 'mlp_conv.base_kernel')
w1 = W(p + 'mlp.w1.weight'); w3 = W(p + 'mlp.w3.weight'); w2 = W(p + 'mlp.w2.weight')

xn = rms(x, in_n); cmp('L0 xn', xn, slot_bf(0, (16, 2048)))
dyn = xn @ akp.T; cmp('L0 dyn', dyn, slot_f(131072, (16, 512)))
xc = conv(xn, dyn, abase, 0, 16); cmp('L0 conv_in', xc, slot_bf(2 * 131072, (16, 2048)))
fq = xc @ wq.T; cmp('L0 fq', fq, slot_f(3 * 131072, (16, 2048)))
fk = xc @ wk.T; cmp('L0 fk', fk, slot_f(4 * 131072, (16, 512)))
fv = xc @ wv.T; cmp('L0 fv', fv, slot_f(5 * 131072, (16, 512)))
q = rms(fq.reshape(16, 16, 128), qn[None, None, :])
q = rope(q.reshape(16 * 16, 128), np.repeat(positions, 16)).reshape(16, 16, 128)
k = rms(fk.reshape(16, 4, 128), kn[None, None, :])
k = rope(k.reshape(16 * 4, 128), np.repeat(positions, 4)).reshape(16, 4, 128)
qb = q.reshape(16, 2048); kb = k.reshape(16, 512); vb = fv
cmp('L0 qb', qb, slot_bf(6 * 131072, (16, 2048)))
cmp('L0 kb', kb, slot_bf(7 * 131072, (16, 512)))
cmp('L0 vb', vb, slot_bf(8 * 131072, (16, 512)))
att = np.zeros((16, 2048), np.float32)
for h in range(16):
    kvh = h // 4
    Kc = kctx_r[0][:, kvh * 128:(kvh + 1) * 128]; Vc = vctx_r[0][:, kvh * 128:(kvh + 1) * 128]
    Kall = np.concatenate([Kc, k[:, kvh]], 0); Vall = np.concatenate([Vc, fv[:, kvh * 128:(kvh + 1) * 128]], 0)
    sc = (q[:, h] @ Kall.T) / np.sqrt(128.0)
    sc = sc - sc.max(-1, keepdims=True)
    e = np.exp(sc); pr = e / e.sum(-1, keepdims=True)
    att[:, h * 128:(h + 1) * 128] = pr @ Vall
cmp('L0 ob', att, slot_bf(9 * 131072, (16, 2048)))
o = att @ wo.T; cmp('L0 wo_out', o, slot_f(10 * 131072, (16, 2048)))
cur = conv(o, dyn, abase, 1, 16); cmp('L0 conv_out', cur, slot_bf(11 * 131072, (16, 2048)))
x = x + cur; cmp('L0 resid1', x, slot_bf(12 * 131072, (16, 2048)))
xn2 = rms(x, post_n); cmp('L0 xn2', xn2, slot_bf(13 * 131072, (16, 2048)))
dyn2 = xn2 @ fkp.T; cmp('L0 dyn2', dyn2, slot_f(14 * 131072, (16, 512)))
xn2c = conv(xn2, dyn2, fbase, 0, 16); cmp('L0 conv2_in', xn2c, slot_bf(15 * 131072, (16, 2048)))
gu = xn2c @ np.concatenate([w1, w3], 0).T; cmp('L0 fbig', gu, slot_f(2097152, (16, 12288)))
g = gu[:, :6144]; u = gu[:, 6144:]
act = (g / (1.0 + np.exp(-g))) * u; cmp('L0 act', act, slot_bf(3145728, (16, 6144)))
out = act @ w2.T; cmp('L0 fout2', out, slot_f(3407872, (16, 2048)))
cur2 = conv(out, dyn2, fbase, 1, 16); cmp('L0 conv2_out', cur2, slot_bf(3670016, (16, 2048)))
x = x + cur2; cmp('L0 resid2', x, slot_bf(3735552, (16, 2048)))
