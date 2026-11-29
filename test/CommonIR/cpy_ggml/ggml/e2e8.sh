#!/bin/bash
cd ~/commonir-amd/llamacpp/build/bin
M=/home/kevin/flagmega-395/checkpoint/qwen3.8-27b-IQ4_XS-pure.gguf
bash ~/w8a8-395/gpu_idle.sh > ../../e2e8_gpu.txt 2>&1
for rep in 1 2; do
  for ub in 512 2048; do
    echo "### ggml ub=$ub rep=$rep"
    GGML_CPY_OPS= ./llama-bench -m $M -p 2048,4096 -n 0 -b 4096 -ub $ub -r 2 -ngl 99 -fa 1 -o md 2>&1 | grep -E "qwen|error"
  done
  echo "### CPY gemm,gemv,rms_norm,fa,gdn ub=2048 rep=$rep"
  GGML_CPY_OPS=gemm,gemv,rms_norm,fa,gdn GGML_CPY_OPS_STATS=1 ./llama-bench -m $M -p 2048,4096 -n 0 -b 4096 -ub 2048 -r 2 -ngl 99 -fa 1 -o md 2>&1 | grep -E "qwen|error|CPY ops stats"
done
touch ../../e2e8.done
