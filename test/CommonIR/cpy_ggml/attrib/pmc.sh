#!/bin/bash
cd ~/commonir-amd/attrib
B=~/commonir-amd/llamacpp/op_bench
P=~/aot-eval/venv/bin/rocprofv3
bash ~/w8a8-395/gpu_idle.sh > pmc_gpu.txt 2>&1
run() { # tag env... -- args
  tag=$1; shift
  rm -rf pmc_$tag
  env "$@" $P --pmc "SQ_WAVES SQ_INSTS_VALU SQ_INSTS_SALU SQ_INSTS_TEX_LOAD" --pmc "SQ_WAVE_CYCLES SQ_BUSY_CYCLES GRBM_GUI_ACTIVE SQ_INSTS_LDS" --pmc "FETCH_SIZE" --pmc "MemUnitBusy" --pmc "MemUnitStalled" --kernel-include-regex "mul_mat_vec|gemv|quantize|rms_norm" -d pmc_$tag -o run -f csv -- $B $ARGS > pmc_$tag.log 2>&1
}
ARGS="gemv iq4_xs 17408 5120"
run ggml_gemv GGML_CPY_OPS=
run cpy1_gemv GGML_CPY_OPS=gemv GGML_CPY_OPS_GEMV_F32=1
run cpy2_gemv GGML_CPY_OPS=gemv
ARGS="rms 5120 1 1"
run ggml_rms GGML_CPY_OPS=
run cpy_rms GGML_CPY_OPS=rms_norm
touch pmc.done
