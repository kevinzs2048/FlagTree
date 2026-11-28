#!/bin/bash
cd ~/commonir-amd/llamacpp/build/bin
M=/home/kevin/flagmega-395/checkpoint/qwen3.8-27b-IQ4_XS-pure.gguf
T=~/commonir-amd/llamacpp/llama.cpp/README.md
bash ~/w8a8-395/gpu_idle.sh > ../../kld_gpu.txt 2>&1
A="-m $M -ngl 99 -fa on -f $T -c 128 -b 128 -ub 1 --chunks 8"
./llama-perplexity $A --kl-divergence-base ../../kld_base.bin > ../../kld_base.log 2>&1
for m in cpy nofusion; do
  if [ $m = cpy ]; then E="GGML_CPY_OPS=gemv,rms_norm"; else E="GGML_CUDA_DISABLE_FUSION=1"; fi
  env $E ./llama-perplexity $A --kl-divergence-base ../../kld_base.bin --kl-divergence > ../../kld_$m.log 2>&1
done
touch ../../kld.done
