#!/bin/bash
cd ~/commonir-amd/llamacpp/build/bin
M=/home/kevin/flagmega-395/checkpoint/qwen3.8-27b-IQ4_XS-pure.gguf
bash ~/w8a8-395/gpu_idle.sh > ../../e2e4_gpu.txt 2>&1
for op in MUL_MAT MUL_MAT_VEC_FUSION RMS_NORM_MUL; do GGML_CPY_OPS=all GGML_CPY_OPS_STATS=1 ./test-backend-ops test -b ROCm0 -o $op 2>&1 | grep -E "tests passed|CPY ops stats|FAIL" | head -4; done
rm -rf ../../prof4; GGML_CPY_OPS=gemv,rms_norm ~/aot-eval/venv/bin/rocprofv3 --kernel-trace --stats -d ../../prof4 -o run -f csv -- ./llama-bench -m $M -p 0 -n 32 -r 1 -ngl 99 -fa 1 -o md > ../../prof4.log 2>&1
for rep in 1 2 3; do
 for m in "" "gemv,rms_norm"; do
  echo "### mode=[${m:-ggml}] rep=$rep"
  GGML_CPY_OPS=$m GGML_CPY_OPS_STATS=1 ./llama-bench -m $M -p 0 -n 128 -r 3 -ngl 99 -fa 1 -o md 2>&1 | grep -E "qwen|CPY ops stats|error"
 done
done
P="The three laws of thermodynamics state that"
for m in "" "gemv,rms_norm"; do
  GGML_CPY_OPS=$m ./llama-completion -m $M -ngl 99 -fa on -p "$P" -n 96 --temp 0 -no-cnv --no-warmup -s 1 2>/dev/null > ../../gen4_${m:-ggml}.txt
done
cmp ../../gen4_ggml.txt "../../gen4_gemv,rms_norm.txt" && echo "greedy text identical"
touch ../../e2e4.done
