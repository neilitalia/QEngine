import os, sys, json, struct, time
sys.path.insert(0, '/home/neil/src/QEngine/tools')
import numpy as np
from qformats import st, spec, rtn
from qformats.st import bf16_to_f32

DFL = '/home/neil/models/lottolabs-dflash/model.safetensors'
TGT = '/home/neil/models/lfm3-1.7b-bf16/model.safetensors'
OUT = '/home/neil/models/lottolabs-dflash/model.int4.safetensors'
VOCAB = json.load(open('/home/neil/models/lottolabs-dflash/draft_vocab.json'))
t0 = time.time()
def log(*a): print(f'[{time.time()-t0:6.1f}s]', *a, flush=True)

src = st.Source(DFL)
tgt = st.Source(TGT)
ek = [k for k in tgt.keys() if 'embed_tokens' in k][0]
emb = np.asarray(tgt.get(ek)).astype(np.uint16)
assert emb.shape == (128000, 2048), emb.shape

tensors = {}  # name -> (dtype, shape, raw bytes)
def put_raw(name, dtype, arr):
    tensors[name] = (dtype, list(arr.shape), arr.tobytes())

rels = {}
def quant(name, w32, N, K):
    pk, sc = rtn.int4(w32.astype(np.float32), 'BF16')
    deq = spec.int4_g128(pk, sc, 'BF16')
    rel = float(rtn.rel_err(w32.astype(np.float32), deq))
    rels[name] = rel
    put_raw(name + '.weight_packed', 'I32', np.ascontiguousarray(pk.astype(np.int32)))
    put_raw(name + '.weight_scale', 'BF16', np.ascontiguousarray(sc.astype(np.uint16)))
    put_raw(name + '.weight_shape', 'I64', np.array([N, K], dtype=np.int64))
    log(f'{name}: {N}x{K} rel_err {rel:.4f}')

hdr = json.loads(open(DFL, 'rb').read(8 + struct.unpack('<Q', open(DFL, 'rb').read(8))[0])[8:])
# header already parsed? re-parse cleanly
f = open(DFL, 'rb'); n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n)); f.close()
for name in sorted(h):
    if name == '__metadata__': continue
    if name in ('mask',):
        raw = np.asarray(src.get(name)).astype(np.uint16)
        put_raw(name, 'BF16', raw); continue
    if name.endswith('.weight'):
        arr = np.asarray(src.get(name))
        if arr.ndim == 2:
            N, K = arr.shape
            if K % 128 == 0:
                quant(name, bf16_to_f32(arr.astype(np.uint16)), N, K)
                continue
        put_raw(name, 'BF16', arr.astype(np.uint16))
    else:
        arr = np.asarray(src.get(name))
        put_raw(name, 'BF16', arr.astype(np.uint16))

# head: target embed rows in draft vocab order
head = emb[np.array(VOCAB, np.int64)]
quant('head', bf16_to_f32(head), 65536, 2048)

# write safetensors
hdrj = {}
data = bytearray()
for name in sorted(tensors):
    dt, sh, raw = tensors[name]
    a = len(data); data += raw; b = len(data)
    hdrj[name] = {'dtype': dt, 'shape': sh, 'data_offsets': [a, b]}
hdrj = {'__metadata__': {'format': 'pt', 'quant': 'rtn-int4-g128'}} if False else hdrj
hb = json.dumps(hdrj, separators=(',', ':')).encode()
pad = (-len(hb)) % 8
hb += b' ' * pad
with open(OUT, 'wb') as fo:
    fo.write(struct.pack('<Q', len(hb))); fo.write(hb); fo.write(data)
json.dump(rels, open('/home/neil/models/lottolabs-dflash/int4_rels.json', 'w'), indent=0)
log('WROTE', OUT, os.path.getsize(OUT) / 1e6, 'MB, mean rel', float(np.mean(list(rels.values()))))
