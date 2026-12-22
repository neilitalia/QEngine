import os, sys, json, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, '/home/neil/src/QEngine/tools')
from qformats.st import f32_to_bf16, bf16_to_f32

MDIR = '/home/neil/models/lfm3-1.7b-bf16'
OUT = sys.argv[1] if len(sys.argv) > 1 else '/home/neil/share/lfm3-runner/calib'
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(24)

ids = [int(x) for x in open(sys.argv[2] if len(sys.argv) > 2 else '/home/neil/share/lfm3-runner/calib_ids.txt').read().split()]
print('calib tokens', len(ids), flush=True)

model = AutoModelForCausalLM.from_pretrained(MDIR, trust_remote_code=True, dtype=torch.float32,
                                             low_cpu_mem_usage=True)
model.eval()

caps = {}
def mk_hook(name):
    def hook(mod, inp, out):
        x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float32).numpy()
        if name not in caps:
            caps[name] = [x]
        else:
            caps[name].append(x)
    return hook

modules = []
for name, mod in model.named_modules():
    if isinstance(mod, torch.nn.Linear):
        modules.append(name)
        mod.register_forward_hook(mk_hook(name))
print('hooked linears:', len(modules), modules[:6], '...', modules[-3:], flush=True)

CH = 128
t0 = time.time()
with torch.no_grad():
    for cs in range(0, len(ids), CH):
        ch = ids[cs:cs + CH]
        if len(ch) < 2:
            break
        inp = torch.tensor([ch], dtype=torch.long)
        model(input_ids=inp)
        print(f'chunk @{cs} done {time.time()-t0:.1f}s', flush=True)

meta = {}
for name in modules:
    x = np.concatenate(caps.pop(name), 0)  # [T, K] f32
    xb = f32_to_bf16(x)  # uint16 bf16 bits (engine-precision inputs)
    fn = os.path.join(OUT, name.replace('.', '_') + '.npy')
    np.save(fn, xb)
    meta[name] = {'file': os.path.basename(fn), 'T': int(x.shape[0]), 'K': int(x.shape[1])}
    print(name, x.shape, flush=True)
json.dump(meta, open(os.path.join(OUT, 'meta.json'), 'w'), indent=0)
print('CAPTURE_DONE', flush=True)
