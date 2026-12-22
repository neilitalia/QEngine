#!/bin/bash
set -u
LAB=/mnt/nvme/lfm3-lab
BIN=$LAB/llama.cpp-lfm3/build/bin/llama-server
PORT=8050
CUDA_VISIBLE_DEVICES=1 nohup $BIN -m $LAB/models/LFM3-1.7B-BF16.gguf -ngl 99 -fa on -c 8192 --port $PORT --host 127.0.0.1 > /tmp/bf16-tgt.log 2>&1 &
pid=$!
for i in $(seq 1 60); do sleep 1; curl -sf -o /dev/null http://127.0.0.1:$PORT/health && break; done
python3 - <<'PYEOF'
import json, urllib.request
ids = list(map(int, open('/home/neil/ids_prose.txt').read().strip().split(',')))
for tgtname, port in (("BF16", 8050),):
    body = {"prompt": ids, "n_predict": 48, "temperature": 0, "top_k": 1}
    r = urllib.request.Request("http://127.0.0.1:%d/completion" % port, json.dumps(body).encode(), {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(r, timeout=300))
    print(tgtname, "TEXT:", repr(d.get('content', '')[:160]))
PYEOF
kill $pid 2>/dev/null; wait $pid 2>/dev/null
echo BF16_DONE
