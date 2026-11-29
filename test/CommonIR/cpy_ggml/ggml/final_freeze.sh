#!/bin/bash
# Frozen, single measurement of the CPY ops vs ggml-hip (AMD HIP C++), gfx1151. One output directory.
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
O=$HOME/commonir-amd/final-$(date +%Y%m%d-%H%M)
mkdir -p $O
L=$HOME/commonir-amd/llamacpp
B=$L/build/bin
M=/home/kevin/flagmega-395/checkpoint/qwen3.8-27b-IQ4_XS-pure.gguf
T=$L/llama.cpp/README.md
exec > $O/run.log 2>&1
echo "== provenance"; date
(cd $L/llama.cpp && git log --oneline -1); (cd ~/commonir-amd/v2/FlagTree && git log --oneline -1)
md5sum ~/commonir-amd/cpy-ggml/aot/cpyops.cpp $B/libggml-hip.so $L/op_bench
bash ~/w8a8-395/gpu_idle.sh

echo "== correctness: JIT tests, CommonIR mode 1 and 0"
cd ~/commonir-amd/cpy-ggml
source ~/commonir-amd/v2/env.sh
for m in 1 0; do FLAGTREE_COMMON_IR=$m TRITON_CACHE_DIR=$O/jit_cache_m$m python -m pytest -q test_ggml_ops_jit.py 2>&1 | tail -1; done
deactivate
echo "== correctness: test-backend-ops (ROCm0 vs CPU), all CPY ops on, prefill GEMM forced from M = 2"
cd $B
for op in MUL_MAT MUL_MAT_VEC_FUSION RMS_NORM RMS_NORM_MUL RMS_NORM_MUL_ADD FLASH_ATTN_EXT GATED_DELTA_NET SOFT_MAX GET_ROWS ROPE; do
  r=$(GGML_CPY_GEMM_MIN_M=2 GGML_CPY_OPS=all GGML_CPY_OPS_STATS=1 ./test-backend-ops test -b ROCm0 -o $op 2>&1)
  echo "$op: $(echo "$r" | grep -oE '[0-9]+/[0-9]+ tests passed') | FAIL lines: $(echo "$r" | grep -c FAIL) | $(echo "$r" | grep 'CPY ops stats' | grep -oE '[a-z_0-9*>-]+=[1-9][0-9]*' | tr '\n' ' ')"
done

echo "== op level: op_bench, cold cache (>=256 MiB touched per graph), same binary, 3 rounds interleaved"
cd $L
CFG=(
 "gemv|gemv iq4_xs 6144 5120" "gemv|gemv iq4_xs 17408 5120" "gemv|gemv iq4_xs 5120 17408" "gemv|gemv iq4_xs 248320 5120"
 "gemv|gemv q4_0 17408 5120" "gemv|gemv q4_0 5120 17408" "gemv|gemv q8_0 17408 5120" "gemv|gemv q8_0 5120 17408"
 "gemm|gemm iq4_xs 17408 5120 512" "gemm|gemm iq4_xs 17408 5120 1024" "gemm|gemm iq4_xs 17408 5120 2048"
 "gemm|gemm iq4_xs 5120 17408 512" "gemm|gemm iq4_xs 5120 17408 2048"
 "rms_norm|rms 5120 1 1" "rms_norm|rms 256 24 1" "rms_norm|rms 5120 512 1"
 "fa|fa 256 24 4 256" "fa|fa 2048 24 4 256" "fa|fa 32768 24 4 256" "fa|fa 2048 32 8 128" "fa|fa 32768 32 8 128"
 "fa|fap 512 512 24 4 256" "fa|fap 2048 2048 24 4 256" "fa|fap 512 4096 24 4 256" "fa|fap 2048 2048 32 8 128"
 "gdn|gdn 16 48 128" "gdn|gdn 16 48 128 512"
 "soft_max|sm 4096 1 24" "soft_max|sm 4096 32 24" "soft_max|sm 512 512 24"
 "get_rows|gr iq4_xs 5120 248320 1" "get_rows|gr iq4_xs 5120 248320 512" "get_rows|gr f32 786432 4 1" "get_rows|gr q8_0 5120 32000 512"
 "rope|rope 40 256 24 1 64" "rope|rope 40 256 24 512 64" "rope|rope 2 128 32 512 128" "rope|rope 0 128 32 512 128"
)
for rep in 1 2 3; do
  for c in "${CFG[@]}"; do
    fam=${c%%|*}; args=${c#*|}
    GGML_CPY_OPS= ./op_bench $args 2>&1 | tail -1
    GGML_CPY_GEMM_MIN_M=2 GGML_CPY_OPS=$fam ./op_bench $args 2>&1 | tail -1
  done
done > $O/ops_raw.txt
python3 $L/sum_sweep.py $O/ops_raw.txt

echo "== end to end: decode (tg128, depth 0 / 8192), 3 reps x 2 rounds"
ALL=gemv,rms_norm,fa,gdn,gemm,soft_max,get_rows,rope
cd $B
for rep in 1 2; do
  for m in "" $ALL; do
    echo "## mode=[${m:-ggml}] rep=$rep"
    GGML_CPY_OPS=$m GGML_CPY_OPS_STATS=1 ./llama-bench -m $M -p 0 -n 128 -d 0,8192 -r 3 -ngl 99 -fa 1 -o md 2>&1 | grep -E 'qwen|CPY ops stats'
  done
done
echo "== end to end: prefill pp2048 / pp4096 (ggml at ub 512 and 2048; CPY at ub 2048), 2 rounds"
for rep in 1 2; do
  for ub in 512 2048; do
    echo "## ggml ub=$ub rep=$rep"; GGML_CPY_OPS= ./llama-bench -m $M -p 2048,4096 -n 0 -b 4096 -ub $ub -r 2 -ngl 99 -fa 1 -o md 2>&1 | grep qwen
  done
  echo "## CPY $ALL ub=2048 rep=$rep"; GGML_CPY_OPS=$ALL GGML_CPY_OPS_STATS=1 ./llama-bench -m $M -p 2048,4096 -n 0 -b 4096 -ub 2048 -r 2 -ngl 99 -fa 1 -o md 2>&1 | grep -E 'qwen|CPY ops stats'
done
echo "== KLD decode path (ub 1, 8 x 128 tok) and prefill path (ub 1024, 4 x 1024 tok)"
A1="-m $M -ngl 99 -f $T -c 128 -b 128 -ub 1 --chunks 8"
./llama-perplexity $A1 -fa on --kl-divergence-base $O/kld_dec.bin > /dev/null 2>&1
echo "# decode floor (ggml -fa off)"; ./llama-perplexity $A1 -fa off --kl-divergence-base $O/kld_dec.bin --kl-divergence 2>&1 | grep -E 'Mean    KLD|Same top p'
echo "# decode CPY all"; GGML_CPY_OPS=$ALL ./llama-perplexity $A1 -fa on --kl-divergence-base $O/kld_dec.bin --kl-divergence 2>&1 | grep -E 'Mean    KLD|Same top p'
A2="-m $M -ngl 99 -f $T -c 1024 -b 1024 -ub 1024 --chunks 4"
./llama-perplexity $A2 -fa on --kl-divergence-base $O/kld_pp.bin > /dev/null 2>&1
echo "# prefill floor (ggml -fa off)"; ./llama-perplexity $A2 -fa off --kl-divergence-base $O/kld_pp.bin --kl-divergence 2>&1 | grep -E 'Mean    KLD|Same top p'
echo "# prefill CPY all"; GGML_CPY_OPS=$ALL ./llama-perplexity $A2 -fa on --kl-divergence-base $O/kld_pp.bin --kl-divergence 2>&1 | grep -E 'Mean    KLD|Same top p'
date; echo DONE
touch $O/done
echo $O > $HOME/commonir-amd/final-latest.txt
