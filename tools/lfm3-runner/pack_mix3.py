import os, sys, json, struct, shutil, time
sys.path.insert(0, '/home/neil/src/QEngine/tools')
import numpy as np
from qformats import st

OLD = '/home/neil/models/lfm3-1.7b-qe-int4-gptq'
MIX1 = '/home/neil/models/lfm3-1.7b-qe-mix'
GQ = '/home/neil/share/lfm3-runner/gptq_mix_out'
SEQ = '/home/neil/share/lfm3-runner/seq_out'
OUT = os.environ.get('OUT', '/home/neil/models/lfm3-1.7b-seq-mix')
W4_SEQ_ONLY = os.environ.get('W4_SEQ_ONLY') == '1'
t0 = time.time()
def log(*a): print(f'[{time.time()-t0:5.1f}s]', *a, flush=True)

os.makedirs(OUT, exist_ok=True)
w8 = json.load(open(MIX1 + '/mix.json'))['w8']
lt = json.load(open('/home/neil/models/lfm3-1.7b-bf16/config.json'))['layer_types']
w4 = []
for i in range(len(lt)):
    w4 += [f'model.layers.{i}.feed_forward.w1', f'model.layers.{i}.feed_forward.w3']
mods = [(m, 8) for m in w8] + [(m, 4) for m in w4]

old = st.Source(OLD + '/model.safetensors')
over = {}
rels = {}
missing = []
for m, bits in mods:
    if m == 'lm_head' or (bits == 8 and W4_SEQ_ONLY):
        srcp = os.path.join(GQ, f'{m}.b{bits}.npz')
    else:
        srcp = os.path.join(SEQ, f'{m}.b{bits}.npz')
        if not os.path.exists(srcp):
            missing.append(m)
            continue
    z = np.load(srcp)
    p = z['p']; s = z['s']; rels[m] = float(z['r'])
    over[m + '.weight_packed'] = ('I32', list(p.shape), np.ascontiguousarray(p).tobytes())
    over[m + '.weight_scale'] = ('BF16', list(s.shape), np.ascontiguousarray(s).tobytes())
if missing:
    log('MISSING', len(missing), missing[:5]); sys.exit(1)
log('loaded', len(over), 'overrides, mean rel', float(np.mean(list(rels.values()))))

hdrj = {}
data = bytearray()
entries = []
for k in old.keys():
    if k in over:
        continue
    arr = np.asarray(old.get(k))
    entries.append((k, old.dtype(k), list(arr.shape), arr.tobytes()))
for k, (dt, sh, raw) in over.items():
    entries.append((k, dt, sh, raw))
entries.sort(key=lambda e: e[0])
for k, dt, sh, raw in entries:
    a = len(data); data += raw; b = len(data)
    hdrj[k] = {'dtype': dt, 'shape': sh, 'data_offsets': [a, b]}
hb = json.dumps(hdrj, separators=(',', ':')).encode()
hb += b' ' * ((-len(hb)) % 8)
with open(os.path.join(OUT, 'model.safetensors'), 'wb') as f:
    f.write(struct.pack('<Q', len(hb))); f.write(hb); f.write(data)
for fn in os.listdir(OLD):
    if fn == 'model.safetensors': continue
    p = os.path.join(OLD, fn)
    if os.path.isfile(p):
        shutil.copy(p, os.path.join(OUT, fn))
json.dump({'w8': w8, 'rels': rels, 'seq': True, 'w4_seq_only': W4_SEQ_ONLY}, open(os.path.join(OUT, 'mix.json'), 'w'))
log('WROTE', os.path.getsize(os.path.join(OUT, 'model.safetensors')) / 1e6, 'MB ->', OUT)
