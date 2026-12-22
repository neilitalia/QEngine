#!/bin/bash
# A/B: llama.cpp-lfm3 speculative drafters on the LFM3-1.7B-QAD-Q4_0 target (GPU1)
set -u
LAB=/mnt/nvme/lfm3-lab
BIN=$LAB/llama.cpp-lfm3/build/bin/llama-server
TGT=$LAB/models/LFM3-1.7B-QAD-Q4_0.gguf
DFL=$LAB/models/LFM3-1.7B-DFlash2-Q4_K_M.gguf
DSP=$LAB/models/LFM3-1.7B-DSpark-Q4_0.gguf
PORT=8045

run_cfg() {  # $1=name  $2=draft gguf or "-"  $3=spec-type  $4=n_max
  local name=$1 draft=$2 stype=$3 nmax=$4
  local args=(-m $TGT -ngl 99 -fa on --jinja -c 8192 --port $PORT --host 127.0.0.1)
  if [ "$draft" != "-" ]; then
    args+=(-md $draft --spec-type $stype --spec-draft-n-max $nmax)
  fi
  CUDA_VISIBLE_DEVICES=1 nohup $BIN "${args[@]}" > /tmp/spec-$name.log 2>&1 &
  local pid=$!
  for i in $(seq 1 60); do
    sleep 1
    if curl -sf -o /dev/null http://127.0.0.1:$PORT/health; then break; fi
  done
  python3 - "$name" <<'EOF'
import json, sys, urllib.request
name = sys.argv[1]
def ask(content, max_tokens=256):
    body = json.dumps({"model": "t",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens, "temperature": 0, "top_k": 1,
        "chat_template_kwargs": {"enable_thinking": False}}).encode()
    r = urllib.request.urlopen(urllib.request.Request(
        "http://127.0.0.1:8045/v1/chat/completions", body,
        {"Content-Type": "application/json"}), timeout=300)
    return json.load(r)
cases = [
    ("prose", "Explain how a heat pump works, in detail."),
    ("json", "Output only JSON with keys name, age, city describing a fictional person named Ada, 36, from Lyon."),
    ("code", "Write a Python function that merges two sorted lists without duplicates, with comments."),
    ("list", "List 20 common tools in a mechanic's toolbox, one per line."),
    ("pattern", "Continue this sequence to 60: 2, 4, 6, 8,"),
]
for cname, content in cases:
    d = ask(content)
    u = d.get("usage", {})
    t = d.get("timings", {})
    dn = t.get("draft_n", 0); da = t.get("draft_n_accepted", 0)
    acc = (da / dn) if dn else 0.0
    print(f"RES {name:9s} {cname:8s} tps={t.get('predicted_per_second',0):7.1f} "
          f"prompt_tps={t.get('prompt_per_second',0):7.1f} gen={u.get('completion_tokens',0):3d} "
          f"draft_n={dn} acc_n={da} acc_tok={t.get('draft_accepted_per_second',0):.0f} keys={','.join(sorted(t.keys()))}")
EOF
  kill $pid 2>/dev/null
  wait $pid 2>/dev/null
  sleep 2
}

run_cfg base   -   -             0
run_cfg dflash2 $DFL draft-dflash2 15
run_cfg dspark  $DSP draft-dspark  8
echo AB_DONE
