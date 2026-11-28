#!/bin/bash
cd ~/commonir-amd/llamacpp/build/bin
M=/home/kevin/flagmega-395/checkpoint/qwen3.8-27b-IQ4_XS-pure.gguf
bash ~/w8a8-395/gpu_idle.sh > ../../e2e5_gpu.txt 2>&1
for rep in 1 2; do
 for m in "" "gemv,rms_norm" "gemv,rms_norm,fa"; do
  echo "### mode=[${m:-ggml}] rep=$rep"
  GGML_CPY_OPS=$m GGML_CPY_OPS_STATS=1 ./llama-bench -m $M -p 0 -n 64 -d 0,8192,32768 -r 2 -ngl 99 -fa 1 -o md 2>&1 | grep -E "qwen|CPY ops stats|error"
 done
done
touch ../../e2e5.done
