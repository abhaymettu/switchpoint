# Working on Switchpoint

Start in the repository root. The [quickstart](README.md#quickstart) uses a two-row CPU tie. [API examples](docs/USAGE.md) cover native autocast, explicit casts and the limits of row replay.

## Run and verify

Use a fresh environment with Python 3.10+ and a compatible PyTorch CPU wheel. The full CPU suite passed on Python 3.10 with PyTorch 2.14.1 and Python 3.14 with PyTorch 2.16. Run these commands in a disposable checkout if `repro.py` already exists.

```sh
python -m venv .venv
. .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[test]' numpy
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python examples/quickstart.py
python -I repro.py
pytest -q tests/test_regressions.py
pytest -q
```

Expect FP32 and Fixed to print `[1, 0]`, BF16 to print `[0, 0]` and the plan to promote `@linear`. The isolated replay prints `[1] [0] [1]` and `verified`. All 28 regression cases and the full suite should pass without model downloads, credentials or a GPU. The generated script contains real inputs and weights. Keep it local and remove only the copy you generated.

For a functional check of both scale adapters, use a fresh output directory.

```sh
python -m benchmarks.cuda_batch scale ../scale-smoke --smoke
```

Expect G1 and G2 to print `ok`. Check `G1.json` and `G2.json` for an empty `errors` object and `auto` under `results` (`scale.env.json` records only the smoke flag). The runner preserves partial failures. CPU smoke results have no CUDA timing interpretation. [Benchmark instructions](docs/BENCHMARKS.md) separate local checks, optional public downloads and measurements requiring a CUDA device.

## Code map

- Start at `src/switchpoint/coverage.py` for `autocast_problem`, structured calls and eager fallback. Use `autocast.py` for FX sites, decision taps, gate fitting and native programs. `conditioning.py` adds experimental normalization probes.
- For explicit casts, follow `solver.py` through `graph.py`, `search.py` and `runtime.py`. Keep their arithmetic separate from native AMP. `repro.py` in the package implements export.
- Add small failing examples under `tests/`. Workload generators, locked row sets and their tests live under `workloads/`. The paired measurement entry point is `benchmarks/cuda_batch.py`. Keep regenerated splits separate and compare them with the committed files before changing any baseline.
- [Payback and ViT](docs/BENCHMARKS.md#when-a-repair-pays-back) live in `benchmarks/payback_study.py`. Run `python -m benchmarks.payback_study crossing 0.439979024 26.9745255 16.918051` offline and expect `44`. Only `vision` downloads data and uses CUDA.

## Invariants

- Preserve the original FP32 eval model and native autocast endpoint. Check observation parity at both precisions. A decision is a discrete tensor per row. Compare every component.
- Repair is non-monotone. More promotions can break controls. Recheck every candidate on changed rows and all original agreements, including every calibration batch. Keep held-out inputs out of selection. Describe which masks were actually checked.
- Fit gates only for independent rows. Dynamic replay can change kernels with batch shape. Report missed flips and new disagreements alongside replay counts.
- For the CUDA oracle set both `torch.backends.cuda.matmul.allow_tf32 = False` and `torch.backends.cudnn.allow_tf32 = False`. Label TF32 separately. Keep synchronized host latency, CUDA events, CPU time and counted FLOPs distinct.
- Keep personal paths, credentials, private data, environment directories, weights, generated reproducers and benchmark output out of version control. Use relative paths in the tree.
