#!/bin/bash
# Build the HIP code objects (ROCm SDK hipcc from ~/commonir-amd/hip-venv), gfx1151.
set -e
cd "$(dirname "$0")"
export LD_LIBRARY_PATH=$HOME/opt/cpython-3.12.12/lib
H=${HIPCC:-$HOME/commonir-amd/hip-venv/bin/hipcc}
for f in pa_strong pa_strong2 pa_rocm_navi pa_vllm_v2; do
  $H --genco --offload-arch=gfx1151 -O3 -mcode-object-version=5 $f.hip -o $f.hsaco
done
