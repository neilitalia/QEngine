#!/bin/bash
# evaluate new checkpoint on VIII: PPL + greedy text + spec acceptance
set -u
Q=/home/neil/qengine-src
LB=/mnt/nvme/lfm3-lab
cd $Q
for name in lfm3-1.7b-qe-int4 lfm3-1.7b-qe-int4-gptq; do
  echo "===== $name"
  echo -n "PPL(4k boschunk,1024): "
  PPLFILE=/home/neil/raw_ids_4k_boschunk.txt PPLCHUNK=1024 CUDA_VISIBLE_DEVICES=1 ./lfm3-runner2 $LB/$name ./libqengine.so 1 0 2>&1 | tail -1
  echo -n "PPL(2k,512): "
  PPLFILE=/home/neil/ppl_ids_2k.txt PPLCHUNK=512 CUDA_VISIBLE_DEVICES=1 ./lfm3-runner2 $LB/$name ./libqengine.so 1 0 2>&1 | tail -1
  echo -n "GEN: "
  CUDA_VISIBLE_DEVICES=1 ./lfm3-runner2 $LB/$name ./libqengine.so 24 $(cat /home/neil/ids_prose.txt) 2>&1 | grep GEN_IDS
  echo -n "SPEC: "
  SPECTIME=1 SPECGEMV=1 QE_GEMM_H16=0 QE_PREFILL_INT8=0 QE_GEMM_TUNE=0 SPEC=1 CUDA_VISIBLE_DEVICES=1 ./lfm3-spec $LB/$name ./libqengine.so 128 $(cat /home/neil/ids_prose.txt) 2>&1 | grep -E 'SPEC gen|SPECTIME' | tr '\n' ' '
  echo
done
echo EVAL_DONE
