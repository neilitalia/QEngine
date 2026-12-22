import os, sys, json, struct, time
sys.path.insert(0, '/home/neil/src/QEngine/tools')
import numpy as np
from qformats import st
from qformats.st import bf16_to_f32, f32_to_bf16

BF16 = '/home/neil/models/lfm3-1.7b-bf16/model.safetensors'
OLD = '/home/neil/models/lfm3-1.7b-qe-int4-gptq'
OUT = '/home/neil/models/lfm3-1.7b-qe-mix'
sel = os.environ.get('MIX_W8', 'full')
if sel == 'full':
    OUT = os.environ.get('MIX_OUT', OUT)
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
def log(*a): print(f'[{time.time()-t0:6.1f}s]', *a, flush=True)

old = st.Source(os.path.join(OLD, 'model.safetensors'))
src = st.Source(BF16)
cfg = json.load(open('/home/neil/models/lfm3-1.7b-bf16/config.json'))
lt = cfg['layer_types']

def kind(i):
    return 'conv' if lt[i] == 'conv' else 'attn'

def q8(Wf):
    N, K = Wf.shape
    assert K % 128 == 0
    blk = Wf.reshape(N, K // 128, 128).astype(np.float32)
    amax = np.abs(blk).max(-1)
    s = (amax / 127.0).astype(np.float32)
    sb_bits = f32_to_bf16(s)
    sb = bf16_to_f32(sb_bits).astype(np.float32)
    inv = np.where(sb > 0, 1.0 / np.maximum(sb, 1e-30), 0.0).astype(np.float32)
    q = np.clip(np.rint(blk * inv[..., None]), -127, 127).astype(np.int8)
    deq = q.astype(np.float32) * sb[..., None]
    rel = float(np.linalg.norm((blk - deq).reshape(N, -1)) / (np.linalg.norm(blk) + 1e-30))
    u = (q.astype(np.int16) + 128).astype(np.uint8).reshape(N, K)
    w4 = u.reshape(N, K // 4, 4).astype(np.uint32)
    pk = (w4[..., 0] | (w4[..., 1] << 8) | (w4[..., 2] << 16) | (w4[..., 3] << 24)).astype(np.int32)
    return pk.reshape(N, K // 4), sb_bits.reshape(N, K // 128), rel

# determine W8 module list
w8 = []
if os.environ.get('MIX_ONLY'):
    only = set(os.environ['MIX_ONLY'].split(','))
else:
    only = None
for i in range(len(lt)):
    k = kind(i)
    mods = (['conv.in_proj', 'conv.out_proj'] if k == 'conv'
            else ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'self_attn.gate_proj'])
    mods += ['feed_forward.w2']
    for m in mods:
        if only is None or any(tag in m for tag in only):
            w8.append(f'model.layers.{i}.{m}')
w8_head = only is None or 'head' in only
if w8_head:
    w8.append('lm_head')
log('W8 modules:', len(w8), 'head:', w8_head, 'sel:', sel)

# overrides: name -> (dtype, shape, bytes)
over = {}
rels = {}
for mod in w8:
    if mod == 'lm_head':
        Wbits = np.asarray(src.get('model.embed_tokens.weight')).astype(np.uint16)
        Wf = bf16_to_f32(Wbits).astype(np.float32)
    else:
        Wbits = np.asarray(src.get(mod + '.weight')).astype(np.uint16)
        Wf = bf16_to_f32(Wbits).astype(np.float32)
    pk, sc, rel = q8(Wf)
    rels[mod] = rel
    over[mod + '.weight_packed'] = ('I32', list(pk.shape), pk.tobytes())
    over[mod + '.weight_scale'] = ('BF16', list(sc.shape), sc.tobytes())
    log(f'{mod}: {Wf.shape} q8 rel {rel:.4f}')
    del Wf, Wbits, pk, sc
log('quantized W8 set; mean rel', float(np.mean(list(rels.values()))))

# write output: all old tensors except overridden keys
hdrj = {}
data = bytearray()
entries = []
for k in old.keys():
    if k in over:
        continue
    arr = np.asarray(old.get(k))
    dt = old.dtype(k)
    entries.append((k, dt, list(arr.shape), arr.tobytes()))
for k, (dt, sh, raw) in over.items():
    entries.append((k, dt, sh, raw))
entries.sort(key=lambda e: e[0])
for k, dt, sh, raw in entries:
    a = len(data); data += raw; b = len(data)
    hdrj[k] = {'dtype': dt, 'shape': sh, 'data_offsets': [a, b]}
hb = json.dumps(hdrj, separators=(',', ':')).encode()
pad = (-len(hb)) % 8
hb += b' ' * pad
with open(os.path.join(OUT, 'model.safetensors'), 'wb') as f:
    f.write(struct.pack('<Q', len(hb))); f.write(hb); f.write(data)
for fn in os.listdir(OLD):
    if fn == 'model.safetensors': continue
    src_p = os.path.join(OLD, fn)
    if os.path.isfile(src_p):
        import shutil; shutil.copy(src_p, os.path.join(OUT, fn))
json.dump({'w8': w8, 'rels': rels}, open(os.path.join(OUT, 'mix.json'), 'w'))
log('WROTE', os.path.getsize(os.path.join(OUT, 'model.safetensors')) / 1e6, 'MB ->', OUT)
