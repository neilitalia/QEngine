#!/bin/bash
set -u
LAB=/mnt/nvme/lfm3-lab
BIN=$LAB/llama.cpp-lfm3/build/bin/llama-server
PORT=8051
CUDA_VISIBLE_DEVICES=1 nohup $BIN -m $LAB/models/LFM3-1.7B-BF16.gguf -md $LAB/models/LFM3-1.7B-DFlash2-Q4_K_M.gguf --spec-type draft-dflash2 --spec-draft-n-max 15 -ngl 99 -fa on -c 8192 --port $PORT --host 127.0.0.1 > /tmp/bf16-spec.log 2>&1 &
pid=$!
for i in $(seq 1 90); do sleep 1; curl -sf -o /dev/null http://127.0.0.1:$PORT/health && break; done
python3 - <<'PYEOF'
import json, urllib.request
ids = list(map(int, open('/home/neil/ids_prose.txt').read().strip().split(',')))
body = {"prompt": ids, "n_predict": 128, "temperature": 0, "top_k": 1}
r = urllib.request.Request("http://127.0.0.1:8051/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
d = json.load(urllib.request.urlopen(r, timeout=300))
t = d.get('timings', {})
dn = t.get('draft_n', 0); da = t.get('draft_n_accepted', 0)
rounds = max(1, round(dn / 15))
print("BF16_TGT DFlash2: draft_n=%d acc=%d gen=%d acc/round=%.2f tps=%.1f" % (dn, da, d.get('tokens_predicted', 0), da / rounds, t.get('predicted_per_second', 0)))
PYEOF
kill $pid 2>/dev/null; wait $pid 2>/dev/null
echo BF16SPEC_DONE
