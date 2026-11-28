#!/bin/bash
# full paged-decode comparison; results in $RUNS/full_*.json
cd "$(dirname "$0")"
source $HOME/commonir-amd/v2/env.sh
export PYTHONPATH=$HOME/commonir-amd/FlagGems-notle/src GEMS_VENDOR=amd
RUNS=${RUNS:-$PWD/runs}; mkdir -p $RUNS
bash build_hip.sh > $RUNS/build.log 2>&1
ALL=vllm_rocm,vllm_v2,vllm_v1,triton_vllm,gems,torch_sdpa,strong,strong2_w2,coop_w1,coop_w4,cpy
bash ~/w8a8-395/gpu_idle.sh > $RUNS/gpu_wait.txt 2>&1
run() {  # tag, extra args
  tag=$1; shift
  FLAGTREE_COMMON_IR=1 TRITON_CACHE_DIR=$HOME/commonir-amd/cpy-attn/cache_q1 python bench_attn.py --impls $ALL "$@" --json $RUNS/full_${tag}.json > $RUNS/full_${tag}.log 2>&1
  FLAGTREE_COMMON_IR=0 TRITON_CACHE_DIR=$HOME/commonir-amd/cpy-attn/cache_q0 CPY_NAME=cpy_m0 python bench_attn.py --impls cpy_m0 --ceiling 0 "$@" --json $RUNS/full_${tag}_m0.json > $RUNS/full_${tag}_m0.log 2>&1
}
run bf16g4 --batch 1,4,16,64 --ctx 512,2048,8192,32768
run f16g4 --dtype float16 --batch 1,4,16,64 --ctx 2048,32768
run bf16g8 --gqa 8 --batch 1,4,16,64 --ctx 2048,32768
run vary --vary 1 --batch 4,16,64 --ctx 4096,32768
touch $RUNS/full_done
