import sys, json, struct
import numpy as np
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, '/home/neil/src/QEngine/tools')
from qformats import st

ids = [int(x) for x in open('/home/neil/share/lfm3-runner/ids_prose.txt').read().replace(',', ' ').split()]
print('prompt ids', len(ids), ids)
MDIR = '/home/neil/models/lfm3-1.7b-bf16'
torch.set_num_threads(24)
model = AutoModelForCausalLM.from_pretrained(MDIR, trust_remote_code=True, dtype=torch.float32, low_cpu_mem_usage=True)
model.eval()
caps = {}
def hook(i):
    def f(mod, inp, out):
        x = out[0] if isinstance(out, tuple) else out
        caps[i] = x[0].detach().float().numpy()
    return f
for i in (2, 12, 23):
    model.model.layers[i].register_forward_hook(hook(i))
with torch.no_grad():
    model(input_ids=torch.tensor([ids], dtype=torch.long))
ref = np.concatenate([caps[i] for i in (2, 12, 23)], axis=-1)  # [P, 6144]
ref = ref.astype(np.float32)
print('HF taps', ref.shape, 'stats', ref.min(), ref.max())

# dump taps from CUDA (raw residual rows)
d = open('/home/neil/share/lfm3-runner/ld_dump.bin', 'rb').read()
a, anchor, P, _ = struct.unpack_from('<4i', d, 0)
b2f = lambda u: (np.asarray(u, np.uint32) << 16).view(np.float32)
off = 16
tb = np.frombuffer(d, np.uint16, a * 3 * 2048, off).reshape(a, 3, 2048)
got = b2f(tb.astype(np.uint16)).reshape(a, 3 * 2048).astype(np.float32)
print('cuda taps rows', got.shape, 'prompt P', P, 'a', a)
for k in range(3):
    r_ = ref[:a, k*2048:(k+1)*2048]; g_ = got[:, k*2048:(k+1)*2048]
    dm = np.abs(r_ - g_).max()
    cs = (r_ * g_).sum() / (np.linalg.norm(r_) * np.linalg.norm(g_) + 1e-12)
    print(f'tap {k} (after layer {[2,12,23][k]}): maxdiff {dm:.4f} cos {cs:.6f}')
