#!/usr/bin/env bash
# Run from the checkout with the desired JAX CUDA environment active.
set -euo pipefail
export JAX_PLATFORMS=cuda,cpu JAX_ENABLE_X64=0
out=${1:?Supply an output directory}
mkdir -p "$out"
nvidia-smi > "$out/device.txt"
python -m pip freeze > "$out/packages.txt"
auto=()
stack=$(python -c 'import jax; print(jax.__version__, jax.devices()[0].device_kind)')
if [[ "$stack" == "0.4.38 NVIDIA RTX A4000" ]]; then
    auto=(--verify-auto)
fi
for run in 1 2; do
    python benchmarks/benchmark_gpu.py --batches 8192 --transfers "${auto[@]}" \
        > "$out/profiles-$run.jsonl"
    python benchmarks/benchmark_gpu.py --profiles chain compact --batches 17 1024 8192 \
        --variants pallas --scenarios probability --transfers > "$out/controls-$run.jsonl"
    python benchmarks/benchmark_gpu.py --profiles disability --batches 1024 \
        --scenarios raw events compressed --transfers > "$out/outputs-$run.jsonl"
    python benchmarks/benchmark_gpu_fitted.py > "$out/fitted-$run.jsonl"
    python benchmarks/benchmark_gpu_fitted.py --batches 1025 --hidden 4 32 \
        --policy-block 256 > "$out/blocked-$run.jsonl"
    python benchmarks/benchmark_gpu_grouped.py > "$out/grouped-$run.jsonl"
    python benchmarks/benchmark_gpu_outputs.py > "$out/reducers-$run.jsonl"
    JAX_ENABLE_X64=1 python benchmarks/benchmark_gpu_outputs.py > "$out/reducers64-$run.jsonl"
    python benchmarks/benchmark_gpu_scale.py > "$out/scale-$run.jsonl"
    python benchmarks/benchmark_gpu_fitting.py > "$out/fitting-$run.jsonl"
    python benchmarks/benchmark_gpu_reducer.py > "$out/reducer-$run.jsonl"
done
for hidden in 4 20; do
    for variant in jax pallas time policy lookahead; do
        python benchmarks/benchmark_gpu_grouped.py --hidden "$hidden" --peak "$variant" \
            > "$out/grouped-peak-$hidden-$variant.jsonl"
    done
done
