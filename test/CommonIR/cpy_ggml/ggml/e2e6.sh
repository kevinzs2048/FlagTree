#!/bin/bash
cd ~/commonir-amd/llamacpp/build/bin
M=/home/kevin/flagmega-395/checkpoint/qwen3.8-27b-IQ4_XS-pure.gguf
T=~/commonir-amd/llamacpp/llama.cpp/README.md
bash ~/w8a8-395/gpu_idle.sh > ../../e2e6_gpu.txt 2>&1
for rep in 1 2 3; do
 for m in "" "gemv,rms_norm,fa,gdn"; do
  echo "### mode=[${m:-ggml}] rep=$rep"
  GGML_CPY_OPS=$m GGML_CPY_OPS_STATS=1 ./llama-bench -m $M -p 0 -n 128 -r 3 -ngl 99 -fa 1 -o md 2>&1 | grep -E "qwen|CPY ops stats|error"
 done
done
echo "### KLD all CPY ops"
GGML_CPY_OPS=gemv,rms_norm,fa,gdn ./llama-perplexity -m $M -ngl 99 -fa on -f $T -c 128 -b 128 -ub 1 --chunks 8 --kl-divergence-base ../../kld_base.bin --kl-divergence 2>&1 | grep -E "Mean    KLD|Maximum KLD|Same top p"
echo "### KLD gdn only"
GGML_CPY_OPS=gdn ./llama-perplexity -m $M -ngl 99 -fa on -f $T -c 128 -b 128 -ub 1 --chunks 8 --kl-divergence-base ../../kld_base.bin --kl-divergence 2>&1 | grep -E "Mean    KLD|Maximum KLD|Same top p"
rm -rf ../../prof6; GGML_CPY_OPS=gemv,rms_norm,fa,gdn ~/aot-eval/venv/bin/rocprofv3 --kernel-trace --stats -d ../../prof6 -o run -f csv -- ./llama-bench -m $M -p 0 -n 32 -r 1 -ngl 99 -fa 1 -o md > ../../prof6.log 2>&1
touch ../../e2e6.done
