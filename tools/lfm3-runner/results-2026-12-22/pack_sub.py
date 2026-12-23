#!/usr/bin/env python3
# Build a subset-mix model dir from base GPTQ-int4 model + selected W8 GPTQ modules.
# Group mask: bit0=head(lm_head), bit1=w2(all layers), bit2=attn(q/k/v/o/gate, 11 layers),
#             bit3=conv(in_proj/out_proj, 13 layers).  w1/w3 stay W4 from base.
# Env: BASE (base model dir), GQ (dir with *.b8.npz), OUT (output dir), MASK (0-15, default 15).
import os, sys, json, struct, shutil, time
import numpy as np

t0 = time.time()
def log(*a): print(f'[{time.time()-t0:5.1f}s]', *a, flush=True)

BASE = os.environ.get('BASE', '/home/neil/models/lfm3-1.7b-qe-int4-gptq')
HERE = os.path.dirname(os.path.abspath(__file__))
GQ = os.environ.get('GQ', os.path.join(HERE, 'gq8'))
OUT = os.environ['OUT']
MASK = int(os.environ.get('MASK', '15'), 0)

def grp_of(m):
    if m == 'lm_head': return 1
    if 'feed_forward.w2' in m: return 2
    if 'self_attn.' in m: return 4
    if 'conv.in_proj' in m or 'conv.out_proj' in m: return 8
    return 0

def selected(m):
    # bit4 (16): attn q/k/v/gate W8 when bit2 (4) off; bit5 (32): attn o_proj W8 when bit2 off
    if m == 'lm_head': return bool(MASK & 1)
    if 'feed_forward.w2' in m: return bool(MASK & 2)
    if 'self_attn.' in m:
        if MASK & 4: return True
        if 'self_attn.o_proj' in m: return bool(MASK & 32)
        return bool(MASK & 16)
    if 'conv.in_proj' in m or 'conv.out_proj' in m: return bool(MASK & 8)
    return False

def read_header(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        return n, json.loads(f.read(n))

base_st = os.path.join(BASE, 'model.safetensors')
hdr_n, hdr = read_header(base_st)
data_off = 8 + hdr_n
log('base', base_st, 'tensors', len(hdr), 'header', hdr_n, 'mask', MASK)

# find quantized modules from header (*.weight_packed)
mods = sorted({k[:-len('.weight_packed')] for k in hdr if k.endswith('.weight_packed')})
w8_mods = [m for m in mods if selected(m)]
log('modules', len(mods), 'w8', len(w8_mods), 'groups',
    sorted({grp_of(m) for m in w8_mods}))

over = {}   # tensor key -> (dtype, shape, bytes)
rels = {}
missing = []
for m in w8_mods:
    src = os.path.join(GQ, f'{m}.b8.npz')
    if not os.path.exists(src):
        missing.append(m); continue
    z = np.load(src)
    p = z['p']; s = z['s']; rels[m] = float(z['r'])
    assert p.dtype == np.int32 and s.dtype == np.uint16, (m, p.dtype, s.dtype)
    p = np.ascontiguousarray(p); s = np.ascontiguousarray(s)
    over[m + '.weight_packed'] = ('I32', list(p.shape), p.tobytes())
    over[m + '.weight_scale'] = ('BF16', list(s.shape), s.tobytes())
if missing:
    log('MISSING', len(missing), missing[:5]); sys.exit(1)
log('loaded', len(over), 'overrides', 'mean rel', round(float(np.mean(list(rels.values()))), 5) if rels else 0)

# Build entries in sorted-name order. Non-overridden tensors stream from base file.
entries = []
for k, v in hdr.items():
    if k in over: continue
    nb = v['data_offsets'][1] - v['data_offsets'][0]
    entries.append((k, v['dtype'], v['shape'], nb, v['data_offsets'][0], None))
for k, (dt, sh, raw) in over.items():
    entries.append((k, dt, sh, len(raw), 0, raw))
entries.sort(key=lambda e: e[0])

hdrj = {}
off = 0
for k, dt, sh, nb, boff, raw in entries:
    hdrj[k] = {'dtype': dt, 'shape': sh, 'data_offsets': [off, off + nb]}
    off += nb
hb = json.dumps(hdrj, separators=(',', ':')).encode()
hb += b' ' * ((-len(hb)) % 8)

os.makedirs(OUT, exist_ok=True)
out_st = os.path.join(OUT, 'model.safetensors')
CH = 8 << 20
with open(base_st, 'rb') as fi, open(out_st, 'wb') as fo:
    fi.seek(data_off)
    fo.write(struct.pack('<Q', len(hb))); fo.write(hb)
    for k, dt, sh, nb, boff, raw in entries:
        if raw is not None:
            fo.write(raw)
        else:
            fi.seek(data_off + boff)
            left = nb
            while left > 0:
                buf = fi.read(min(CH, left))
                if not buf: raise RuntimeError(f'short read on {k}')
                fo.write(buf); left -= len(buf)
log('wrote safetensors', os.path.getsize(out_st) / 1e6, 'MB')

for fn in os.listdir(BASE):
    if fn == 'model.safetensors': continue
    p = os.path.join(BASE, fn)
    if os.path.isfile(p):
        shutil.copy(p, os.path.join(OUT, fn))
json.dump({'w8': w8_mods, 'groups': MASK, 'rels': rels, 'gptq': True, 'calib_tokens': 2048},
          open(os.path.join(OUT, 'mix.json'), 'w'))
open(os.path.join(OUT, 'groups.txt'), 'w').write(str(MASK) + '\n')
log('DONE ->', OUT, 'w8_modules', len(w8_mods))
