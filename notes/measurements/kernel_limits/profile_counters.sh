#!/usr/bin/env bash
# Run from the repository root in the pinned CUDA environment.
set -euo pipefail
out=${1:?Supply a new output directory}
mkdir "$out"
export PYTHONPATH=src:benchmarks:.
libs=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
for lib in "$libs"/nvidia/*/lib; do
    export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
done
ncu --version > "$out/version.txt"
if ! ncu --query-metrics --devices 0 > "$out/metrics.txt" 2>&1 ||
    grep -q "==ERROR==" "$out/metrics.txt"; then
    cat "$out/metrics.txt" >&2
    exit 1
fi
metrics=(
    sm__warps_active.avg.pct_of_peak_sustained_active
    l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum
    l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum
    dram__bytes_read.sum dram__bytes_write.sum lts__t_bytes.sum
)
for axis in states components width; do
    for warps in 1 2 4; do
        base="$out/$axis-$warps"
        ncu --profile-from-start off --kernel-name 'regex:^kernel__[0-9]+$' \
            --metrics "$(IFS=,; echo "${metrics[*]}")" --csv --log-file "$base.csv" \
            python notes/measurements/kernel_limits/profile_stages.py \
            "$axis" "$warps" --ncu > "$base.jsonl"
        for metric in "${metrics[@]}"; do
            if [[ $(grep -Fc "\"$metric\"" "$base.csv") != 4 ]] || grep -Eiq '"n/a"|==ERROR==' "$base.csv"; then
                echo "Missing stage counters in $base.csv" >&2
                exit 1
            fi
        done
    done
done
