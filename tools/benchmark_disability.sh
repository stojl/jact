#!/usr/bin/env bash
# One process per variant so allocator peaks are independent.
set -euo pipefail
export JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
out=${1:?Supply an output directory}
shift
extra=("$@")
mkdir -p "$out"
export JAX_ENABLE_X64=0
PYTHONPATH="benchmarks:${PYTHONPATH:-}" python -c 'from compare_solvers import environment;import json;print(json.dumps(environment()))' > "$out/environment.json"
python - <<'PY' > "$out/packages.txt"
from importlib.metadata import version
for line in open(".github/cuda/0.7.2.txt"):
    package, pin = line.strip().split("==")
    installed = version(package.split("[")[0])
    assert installed == pin, (package, installed, pin)
    print(line.strip())
PY
run() {
    echo "$JAX_ENABLE_X64 $*" >&2
    python benchmarks/benchmark_disability.py "${extra[@]}" "$@"
}
for model in '' '--shared' '--shared --compressed'; do
    for spec in '0 8192' '0 1025' '1 1025'; do
        read -r JAX_ENABLE_X64 batch <<< "$spec"
        for variant in 'ordinary jax' 'pointwise jax' 'manual jax' 'automatic jax' 'manual pallas' 'automatic pallas'; do
            read -r mode engine <<< "$variant"
            run --batch "$batch" --mode "$mode" --engine "$engine" $model
        done
        if [[ $batch == 8192 ]]; then
            for engine in jax pallas; do
                for mode in manual automatic; do
                    run --batch "$batch" --mode "$mode" --engine "$engine" $model --block 1024
                done
            done
        fi
    done
done > "$out/results.jsonl"
export JAX_ENABLE_X64=0
python benchmarks/benchmark_gpu.py --batches 8192 --variants pallas > "$out/profiles.jsonl"
