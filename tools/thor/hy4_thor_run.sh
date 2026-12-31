#!/bin/bash
# tools/thor/hy4_thor_run.sh - the Hy4-flash measurement matrix on one Jetson AGX Thor (sm_110).
# Every run is its own engine process; the logs of each are kept under ~/bench/<name>/.
# Numbers land in ~/bench/<name>.log; docs/thor-hy4-run.md is written from those.
set -u
cd "$(dirname "$0")/../.." || exit 1
B=$HOME/bench
mkdir -p "$B"
M=/home/sedanrobot2/basalt-models/Hy4-flash-NVFP4.basalt
MB=/home/sedanrobot2/basalt-models/Hy4-flash-Hybrid-25L-Q4_K-16L-Q3_K.basalt
PB=130                 # the board's power label (MAXN)
E8="--kv fp8 --max-context 524288 --expert-cache auto --ram-reserve-mib 4096"

run() {                            # run <name> <bench args...> -- <engine args...>
  local name=$1; shift
  echo "=================== $name  $(date -u +%H:%M:%S)"
  ./bin/basalt-bench --logs "$B/$name" --no-windows --seed 1 --power-label "$PB" "$@" > "$B/$name.log" 2>&1
  echo "--- $name done $(date -u +%H:%M:%S)"; grep -E '^\| (pp|conv|struct|prose)' "$B/$name.log"
}

# 1. the context ladder on the official NVFP4 pack, and the decode fixtures, and the same with a 512K pool
run A-ladder      --model "$M" -p 16384,65536,131072,262144,524288 -- $E8
run A-decode      --model "$M" -t conv,struct,prose -- $E8

# 2. the switches, each at 16K prefill plus the conversation fixture (the ablation's baseline is A-ladder/A-decode)
run S-kv-fp16     --model "$M" -p 16384 -t conv -- --kv fp16 --max-context 262144 --expert-cache auto --ram-reserve-mib 4096
run S-exp-0       --model "$M" -p 16384 -t conv -- --kv fp8 --max-context 262144 --expert-cache 0 --ram-reserve-mib 4096
run S-exp-1200    --model "$M" -p 16384 -t conv -- --kv fp8 --max-context 262144 --expert-cache 1200 --ram-reserve-mib 4096
BASALT_THOR_NO_CUBLASLT_FP4=1
run S-nocublas    --model "$M" -p 16384 -t conv -- --kv fp8 --max-context 262144 --expert-cache auto --ram-reserve-mib 4096
unset BASALT_THOR_NO_CUBLASLT_FP4
run S-ple-ram     --model "$M" -p 16384 -t conv -- --kv fp8 --max-context 262144 --expert-cache auto --ple-io ram --ram-reserve-mib 4096
run S-spec0       --model "$M" -t conv -- $E8 --spec 0
run S-spec12      --model "$M" -t conv -- $E8 --spec 12

# 3. the FP4 route back on (what sm_110 pays for the substituted block-scaled MMA), for the record
export BASALT_THOR_MOE_MODE=fp4
run S-fp4-route   --model "$M" -p 16384 -t conv -- $E8
unset BASALT_THOR_MOE_MODE

# 4. the smaller pack tier (the SQ-64-to-96 row of the user's table)
run B-ladder      --model "$MB" -p 16384,65536,131072,262144,524288 -- $E8
run B-decode      --model "$MB" -t conv,struct,prose -- $E8

echo "ALL DONE $(date -u +%H:%M:%S)"
