#!/bin/bash
# two full passes of the three-way comparison, every op group in a fresh process (no state carried between groups:
# an earlier group's allocations changed later absolute times by up to 34%), + a monitor of foreign /dev/kfd holders
O=$HOME/commonir-amd/threeway-$(date +%Y%m%d-%H%M); mkdir -p $O
cd ~/commonir-amd/cpy-ggml
source ~/commonir-amd/v2/env.sh
export PYTHONPATH=$HOME/commonir-amd/FlagGems-notle/src GEMS_VENDOR=amd FLAGTREE_COMMON_IR=1 TRITON_CACHE_DIR=$PWD/cache_3w
bash ~/w8a8-395/gpu_idle.sh > $O/gpu_idle.txt 2>&1
( while [ ! -f $O/done ]; do
    for d in /proc/[0-9]*; do p=${d#/proc/}; ls -l $d/fd 2>/dev/null | grep -q /dev/kfd || continue
      c=$(tr '\0' ' ' < $d/cmdline 2>/dev/null | cut -c1-100); case "$c" in *three_way.py*) ;; *) echo "$(date +%T) foreign kfd holder $p: $c";; esac; done
    sleep 2; done ) > $O/foreign_gpu.txt 2>&1 &
(md5sum cpy_ggml_ops.py three_way.py; cd ~/commonir-amd/v2/FlagTree && git log --oneline -1) > $O/provenance.txt
for pass in A B; do
  for grp in rms softmax get_rows rope gdn fa_decode fa_prefill gemm quant_ref; do
    python three_way.py $grp $O/p${pass}_$grp.json >> $O/pass_$pass.log 2>&1
  done
  python3 - $O $pass <<'PY'
import json, sys, glob
O, p = sys.argv[1], sys.argv[2]
rows = []
for g in ["rms", "softmax", "get_rows", "rope", "gdn", "fa_decode", "fa_prefill", "gemm", "quant_ref"]:
    rows += json.load(open(f"{O}/p{p}_{g}.json"))
json.dump(rows, open(f"{O}/pass_{p}.json", "w"), indent=1)
PY
done
touch $O/done
echo $O > ~/commonir-amd/threeway-latest.txt
