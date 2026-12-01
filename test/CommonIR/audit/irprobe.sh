#!/bin/bash
# For each CPY op: run its first test under MLIR_ENABLE_DUMP, count tile.* / struct ops in the frontend IR
# V=v2 probes the old tree (custom types as tt.*); default v3 has them as tile.* (CommonIR dialect).
source $HOME/commonir-amd/${V:-v3}/env.sh
export PYTHONPATH=$HOME/commonir-amd/FlagGems-notle/src GEMS_VENDOR=amd
T=$HOME/commonir-amd/${V:-v3}/FlagTree/test/CommonIR
OUT=$HOME/commonir-amd/audit-ir-${V:-v3}; rm -rf $OUT; mkdir -p $OUT
bash ~/w8a8-395/gpu_idle.sh > $OUT/gpu_wait.txt 2>&1
for f in test_gpu_cpy_add32.py cpy_moe_align/test_cpy_moe_align.py cpy_topk/test_cpy_topk.py cpy_ops/test_cpy_topk_softmax.py cpy_ops/test_cpy_cumsum.py cpy_attn/test_cpy_attn.py; do
  d=$(dirname $T/$f); n=$(basename $f .py)
  id=$(cd $d && python -m pytest -q --co $(basename $f) 2>/dev/null | grep '::' | grep -v -- '-strong\|strong\]\|\[strong' | grep -i cpy | head -1)
  [ -z "$id" ] && id=$(cd $d && python -m pytest -q --co $(basename $f) 2>/dev/null | grep '::' | head -1)
  for m in 1 0; do
    (cd $HOME/commonir-amd/${V:-v3}/FlagTree && FLAGTREE_COMMON_IR=$m TRITON_CACHE_DIR=$OUT/cache_${n}_$m MLIR_ENABLE_DUMP=1 TRITON_ALWAYS_COMPILE=1 python -m pytest -q -s -x "$id" > $OUT/${n}_m$m.log 2>&1)
    r=$(tail -1 $OUT/${n}_m$m.log)
    tile=$(grep -v '^//' $OUT/${n}_m$m.log | grep -oE '"?tile\.[a-z_]+' | sort | uniq -c | tr '\n' ' ')
    st=$(grep -oE '(tt|tile)\.struct_gep|!(tt|tile)\.struct' $OUT/${n}_m$m.log | sort | uniq -c | tr '\n' ' ')
    pass=$(grep -c 'IR Dump Before ConvertCommonIRToTTGIR\|IR Dump Before .*[Cc]ommon[Ii][Rr]' $OUT/${n}_m$m.log)
    echo "$n mode$m | id=$id | $r | commonir-pass-dumps=$pass | tile ops: ${tile:-none} | struct: ${st:-none}"
  done
done
