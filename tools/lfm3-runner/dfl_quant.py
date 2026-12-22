import sys, os
sys.path.insert(0, '/home/neil/src/QEngine/tools')
import numpy as np
from qformats import st, rtn

SRC = '/home/neil/models/lfm3-1.7b-dflash2/model.safetensors'
DST = '/home/neil/models/lfm3-1.7b-dflash2-qe-int4'
os.makedirs(DST, exist_ok=True)

src = st.Source(SRC)
names = sorted(src.keys())
out = {}
QUANT_SUFFIX = ('.self_attn.q_proj.weight', '.self_attn.k_proj.weight', '.self_attn.v_proj.weight',
                '.self_attn.out_proj.weight', '.mlp.w1.weight', '.mlp.w2.weight', '.mlp.w3.weight',
                '.attention_conv.kernel_projection.weight', '.mlp_conv.kernel_projection.weight')
n_q = 0
for nm in names:
    arr = np.asarray(src.get(nm))
    dt = src.dtype(nm)
    if dt == 'BF16':
        w = st.bf16_to_f32(np.asarray(arr, dtype=np.uint16))
        is_quant = (nm == 'fc.weight' or nm == 'candidate_selector.hidden_projection.weight' or
                    nm in ('candidate_selector.predecessor_codebook', 'candidate_selector.successor_codebook') or
                    nm.endswith(QUANT_SUFFIX))
        if is_quant and w.ndim == 2 and w.shape[1] % 128 == 0:
            packed, scale = rtn.int4(w.astype(np.float32), sdt='BF16', search=True)
            base = nm[:-len('.weight')] if nm.endswith('.weight') else nm
            out[base + '.weight_packed'] = (np.asarray(packed, dtype=np.int32), 'I32')
            out[base + '.weight_scale'] = (np.asarray(scale, dtype=np.uint16), 'BF16')
            n_q += 1
        else:
            out[nm] = (np.asarray(arr, dtype=np.uint16), 'BF16')
    else:
        out[nm] = (arr, dt)
st.save_file(out, os.path.join(DST, 'model.safetensors'))
print('quantized', n_q, 'tensors; total out tensors', len(out))
print('out size', os.path.getsize(os.path.join(DST, 'model.safetensors')) / 1e6, 'MB')
