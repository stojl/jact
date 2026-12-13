# Jact handoff · Stabilize the single-GPU forward solver

Please complete Phase 1 of the Jact development roadmap. Establish a reproducible baseline for the current opt-in Pallas solver before we change query planning. Run the validation, investigate regressions, make focused fixes with regression tests where needed, and leave a written go/no-go recommendation for Phase 2.

## Starting point

- Repository is `stojl/jact`, branch `perf/gpu-solver-throughput`. The last reviewed commit was `c3ca008fd40b2523e560d0acaa32766ee9ebcf3f`. Check the actual branch, HEAD and working tree. Preserve local changes, including untracked design notes.
- Read `AGENT.md`, `docs/api_spec.md` and the **Validation handoff** in `notes/reflections/callback_execution.md`. Follow `notes/design/roadmap.md` if present. It may still be untracked. This handoff contains the Phase 1 scope for a fresh checkout. The older `execution_handoff.md` describes a completed portability milestone.
- The generated solver already supports built-in probability outputs, cashflows, events and duration limits. Earlier A4000 results cleared the speed targets, but the measurements predate the final resource, sharding and batching changes. Final installed-wheel CUDA suites and the full Python 3.10 rerun remain outstanding. The second 0.4.38 benchmark run was incomplete.
- Preserve ordinary `model.solve` as the numerical and differentiation reference. Keep the public API, locality promise and automatic selection rules unchanged. Distinguish forced native Pallas execution from hybrid execution and whole-solve JAX fallback.

## Run the checks

Use Bash from the repository root. The following blocks share `work` and `out` in the same shell. Use fresh environments and a new output directory for each candidate. Keep environments out of version control.

```bash
git status --short --branch
git rev-parse HEAD
unset PYTHONPATH
work=$(mktemp -d)
out="$PWD/notes/measurements/stabilization/$(git rev-parse --short HEAD)-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out"
printf 'Environments: %s\nEvidence: %s\n' "$work" "$out"
git rev-parse HEAD > "$out/revision.txt"
git status --short --branch > "$out/status.txt"
```

**CPU and distribution.** Run each Python version independently. Use the Python 3.12 wheel for both CUDA stacks. If a Python version is unavailable, complete the other checks and record the missing coverage.

```bash
for version in 3.12 3.10; do
  (
    set -eo pipefail
    "python$version" -m venv "$work/cpu-$version"
    source "$work/cpu-$version/bin/activate"
    python -m pip install --upgrade pip
    python -m pip install -e '.[dev]'
    python -m build --outdir "$work/dist-$version"
    python -m twine check "$work/dist-$version"/*
    python tools/check_installed_typing.py --python-version "$version" "$work/dist-$version"/*.whl
    if [[ "$version" == 3.12 ]]; then
      pyright
      ruff check src tests
    fi
    JAX_PLATFORMS=cpu python -m pytest -q -rs
  ) > "$out/cpu-$version.log" 2>&1
  echo "CPU $version exit code $?"
done
```

**CUDA correctness.** Use one visible NVIDIA GPU, CUDA 12 and Python 3.12. Run both pinned stacks. The import assertion and pytest override prevent the checkout from masking wheel issues. Inspect each log and resolve failures before accepting results.

```bash
nvidia-smi
sha256sum "$work/dist-3.12"/*.whl > "$out/wheel.sha256"
for stack in 0.4.38 0.7.2; do
  (
    set -eo pipefail
    python3.12 -m venv "$work/cuda-$stack"
    source "$work/cuda-$stack/bin/activate"
    python -m pip install "$work/dist-3.12"/*.whl -r ".github/cuda/$stack.txt"
    python -m pip check
    export JAX_PLATFORMS=cuda,cpu JAX_ENABLE_X64=0
    python -c 'import jact, pathlib, sys; p = pathlib.Path(jact.__file__).resolve(); print(p); assert pathlib.Path(sys.prefix).resolve() in p.parents'
    python -m pytest -o pythonpath= -q -rs --require-cuda tests/test_pallas*.py tests/test_execution_plan.py
    JAX_ENABLE_X64=1 python -m pytest -o pythonpath= -q --require-cuda tests/test_execution_plan.py tests/test_gpu_precision.py
    JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=3 \
      python -m pytest -o pythonpath= -q tests/test_pallas_sharding.py -k 'valid_padding or interpreted'
  ) > "$out/cuda-$stack.log" 2>&1
  echo "CUDA $stack exit code $?"
done
```

**Performance.** Run this block once per passing stack, setting `stack` to `0.4.38` and then `0.7.2`. The full sweep can be expensive. If GPU time is limited, prioritize correctness on both stacks, then two fresh runs of `python benchmarks/benchmark_gpu.py --batches 8192 --transfers` per stack. Save each run to a separate JSONL file and list outstanding controls.

```bash
stack=0.4.38
(
  set -eo pipefail
  source "$work/cuda-$stack/bin/activate"
  bash tools/benchmark_cuda.sh "$out/bench-$stack"
)
```

If a check fails, diagnose it and continue independent work. After any solver fix, rebuild and reinstall the wheel, then repeat validation against that source. Keep earlier artifacts separate. Without CUDA, complete CPU and packaging checks and identify the remaining GPU commands. CPU interpretation cannot establish native GPU coverage.

## Decide whether the baseline is ready

- Compare state order, PyTree structure, keys, shapes, dtypes, finiteness and every leaf. Use the existing float32 bounds of `rtol=3e-5`, `atol=1e-6` and normalized mass error at most `1e-5`. Check non-unit initial totals and preserve tighter existing tests.
- On the RTX A4000, check both disability and asymmetric profiles at 8,192 policies over 360 monthly steps. Target at least **3×** over ordinary JAX for probabilities and **2×** for combined solves. Compare with the fastest eligible JAX variant and the prototype too. Label other hardware separately.
- Verify outputs before timing. Use three warmups and at least 15 synchronized alternating samples per variant in each fresh process. Report resident and end-to-end timings, median, p95, throughput, compilation, first call, break-even calls and memory. Distinguish measured peaks from compiler estimates. Retain unfavorable results.

## Deliver and stop

Write `notes/reflections/gpu_stabilization.md` with the tested revision, wheel hash, hardware and software, test counts, native versus fallback coverage, benchmark comparisons, fixes, remaining gaps and links to artifacts. Update Phase 1 checkboxes in `notes/design/roadmap.md` only for verified items. Report **ready**, **blocked** or **regression found** with supporting evidence and the next action.

Stop before Phase 2. Its first change will capture existing reducer and cashflow behavior before introducing private query and contribution planning. Leave XGBoost, public query syntax, CPU blocking, multi-GPU expansion, native derivatives and unrelated kernel tuning for later. Do not publish, tag or push a release.
