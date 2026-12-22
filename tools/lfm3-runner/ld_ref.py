import sys, json, struct
sys.path.insert(0, '/home/neil/src/QEngine/tools')
import numpy as np
from qformats import st

DUMP = '/home/neil/share/lfm3-runner/ld_dump.bin'
DFL = '/home/neil/models/lottolabs-dflash/model.safetensors'
TGT = '/home/neil/models/lfm3-1.7b-bf16/model.safetensors'
VOCAB = json.load(open('/home/neil/models/lottolabs-dflash/draft_vocab.json'))

d = open(DUMP, 'rb').read(); off = 0
a, anchor, P, _ = struct.unpack_from('<4i', d, off); off += 16
def rd(dt, n):
    global off
    x = np.frombuffer(d, dt, n, off).copy(); off += x.nbytes; return x
taps_bits = rd(np.uint16, a * 3 * 2048).reshape(a, 3, 2048)
lc_d = rd(np.float32, 3 * 8 * 2048).reshape(3, 8, 2048)
h_d = rd(np.float32, 8 * 2048).reshape(8, 2048)
hout_d = rd(np.uint16, 8 * 2048).reshape(8, 2048)
logits_d = rd(np.float32, 8 * 65536).reshape(8, 65536)
dv_d = rd(np.int32, 8)
print('dump a', a, 'anchor', anchor, 'dv_d', dv_d.tolist())

b2f = lambda u: (np.asarray(u, np.uint32) << 16).view(np.float32)
def f2b(x):
    x = np.asarray(x, np.float32); u = x.view(np.uint32).copy()
    u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000
    return (u >> 16).astype(np.uint16)
def rb(x):  # round to bf16 and back
    return b2f(f2b(x)).astype(np.float32)

src = st.Source(DFL)
def W(nm):
    return b2f(np.asarray(src.get(nm)).astype(np.uint16)).astype(np.float32)
tsrc = st.Source(TGT)
ek = [k for k in tsrc.keys() if 'embed_tokens' in k][0]
emb_all = b2f(np.asarray(tsrc.get(ek)).astype(np.uint16)).astype(np.float32)
eps = 1e-5
def rms(x, w, e=eps):
    return (x * (1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + e))) * w
def rope(x, pos, theta=1e4):
    # x [..., 128]; half-split rotate_half
    half = x.shape[-1] // 2
    j = np.arange(half, dtype=np.float32)
    fr = 1.0 / (theta ** (2.0 * j / x.shape[-1]))
    pos = np.asarray(pos, np.float32)
    ang = pos[..., None] * fr  # [..., half]
    c, s = np.cos(ang), np.sin(ang)
    x0, x1 = x[..., :half], x[..., half:]
    return np.concatenate([x0 * c - x1 * s, x1 * c + x0 * s], axis=-1)

def cmp(nm, ref, got):
    dm = float(np.abs(ref - got).max())
    cs = float((ref * got).sum() / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))
    flag = '' if cs > 0.99 else '  <<<<'
    print(f'{nm:14s} maxdiff {dm:9.4f} cos {cs:.5f}{flag}')

# encoder
taps = b2f(taps_bits)  # [a,3,2048]
tn = taps * (1.0 / np.sqrt((taps * taps).mean(-1, keepdims=True) + 1e-6))
tn = rb(tn).reshape(a, 3 * 2048)
fc = W('fc.weight')
ctx = rb(rms(tn @ fc.T, W('hidden_norm.weight')))
print('ctx stats', ctx.min(), ctx.max())
gain = W('ctx_gain'); mask = W('mask')
h = emb_all[anchor][None, :] + gain[None, :] * ctx[a - 1][None, :] + mask  # [8,2048]
h = h.astype(np.float32)
pos_b = np.arange(a, a + 8, dtype=np.float32)
pos_c = np.arange(0, a, dtype=np.float32)

for l in range(3):
    p = f'layers.{l}.'
    x = rb(rms(h, W(p + 'n1.weight')))
    q = (x @ W(p + 'q.weight').T).reshape(8, 16, 128)
    q = rms(q, W(p + 'q_norm.weight')[None, None, :])
    q = rope(q, np.repeat(pos_b[:, None], 16, 1))
    kb = (x @ W(p + 'k.weight').T).reshape(8, 4, 128)
    kb = rms(kb, W(p + 'k_norm.weight')[None, None, :])
    kb = rope(kb, np.repeat(pos_b[:, None], 4, 1))
    vb = (x @ W(p + 'v.weight').T).reshape(8, 4, 128)
    kc = (ctx @ W(p + 'k.weight').T).reshape(a, 4, 128)
    kc = rms(kc, W(p + 'k_norm.weight')[None, None, :])
    kc = rope(kc, np.repeat(pos_c[:, None], 4, 1))
    vc = (ctx @ W(p + 'v.weight').T).reshape(a, 4, 128)
    att = np.zeros((8, 2048), np.float32)
    for hh in range(16):
        kv = hh // 4
        K = np.concatenate([kc[:, kv], kb[:, kv]], 0)
        V = np.concatenate([vc[:, kv], vb[:, kv]], 0)
        sc = (q[:, hh] @ K.T) / np.sqrt(128.0)
        sc = sc - sc.max(-1, keepdims=True)
        e = np.exp(sc); pr = e / e.sum(-1, keepdims=True)
        att[:, hh * 128:(hh + 1) * 128] = pr @ V
    h = h + att @ W(p + 'o.weight').T
    cmp(f'L{l} after attn' if False else f'L{l} resid', h, lc_d[l])
    x2 = rb(rms(h, W(p + 'n2.weight')))
    g = x2 @ W(p + 'gate.weight').T; u = x2 @ W(p + 'up.weight').T
    act = (g / (1.0 + np.exp(-g))) * u
    h = h + act @ W(p + 'down.weight').T

cmp('H final', h, h_d)
hout = rb(rms(h, W('norm.weight')))
cmp('HOUT', hout, b2f(hout_d))
head = emb_all[np.array(VOCAB, np.int64)]
logits = hout @ head.T
for t in range(8):
    am_r = int(np.argmax(logits[t])); am_d = int(np.argmax(logits_d[t]))
    cs = float((logits[t] * logits_d[t]).sum() / (np.linalg.norm(logits[t]) * np.linalg.norm(logits_d[t]) + 1e-12))
    print(f'row {t}: ref tok {VOCAB[am_r]} got tok {VOCAB[am_d]} logit cos {cs:.5f} maxdiff {np.abs(logits[t]-logits_d[t]).max():.3f}')
print('ref draft rows1..7:', [VOCAB[int(np.argmax(logits[t]))] for t in range(1, 8)])
print('cuda draft rows1..7:', dv_d[1:].tolist())
