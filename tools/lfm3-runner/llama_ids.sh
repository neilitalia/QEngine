#!/bin/bash
set -u
LAB=/mnt/nvme/lfm3-lab
BIN=$LAB/llama.cpp-lfm3/build/bin/llama-server
PORT=8049
CUDA_VISIBLE_DEVICES=1 nohup $BIN -m $LAB/models/LFM3-1.7B-QAD-Q4_0.gguf -md $LAB/models/LFM3-1.7B-DFlash2-Q4_K_M.gguf --spec-type draft-dflash2 --spec-draft-n-max 15 -ngl 99 -fa on -c 8192 --port $PORT --host 127.0.0.1 > /tmp/spec-same3.log 2>&1 &
pid=$!
for i in $(seq 1 40); do sleep 1; curl -sf -o /dev/null http://127.0.0.1:$PORT/health && break; done
python3 - <<'PYEOF'
import json, urllib.request
ids = list(map(int, open('/home/neil/ids_prose.txt').read().strip().split(',')))
body = {"prompt": ids, "n_predict": 128, "temperature": 0, "top_k": 1}
r = urllib.request.Request("http://127.0.0.1:8049/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
d = json.load(urllib.request.urlopen(r, timeout=240))
t = d.get('timings', {})
print("LLAMA_IDS prompt_n=", t.get('prompt_n'), "draft_n=", t.get('draft_n'), "acc=", t.get('draft_n_accepted'), "gen=", d.get('tokens_predicted'), "tps=%.1f" % t.get('predicted_per_second', 0))
print("TEXT:", repr(d.get('content', '')[:160]))
PYEOF
kill $pid 2>/dev/null; wait $pid 2>/dev/null
echo IDS_DONE
