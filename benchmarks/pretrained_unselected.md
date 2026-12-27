# Replay the unselected pretrained pack

[Protocol and row ranges](../workloads/pretrained_unselected.md) · [Loader](../workloads/pretrained_unselected.py) · [Runner](run_pretrained_unselected.py)

This audit scores all three models in one fresh process. Each output directory is single-use. Run from the repository root on Linux, with at least 1 GiB for the public input cache. Model downloads use anonymous pinned URLs. All fifteen files have SHA-256 checks. To run disconnected, copy a complete cache and add `--offline`.

The historical results in [Benchmarks](../docs/BENCHMARKS.md#pretrained-models) used earlier solver versions. The commands here use `--current` to load `src/switchpoint` from this checkout, even without Git history or an installed package. They preserve the input splits and scoring rules. They measure a new solver run.

## CPU

Use Python 3.12.12 for the pinned study environment. Install the CPU wheels first, then the remaining packages from the [original environment freeze](../workloads/requirements.txt). Keep weights and results outside the checkout.

```sh
uv venv --python 3.12.12 .venv
uv pip install torch==2.8.0+cpu torchvision==0.23.0+cpu --index-url https://download.pytorch.org/whl/cpu
uv pip install -r workloads/requirements.txt
.venv/bin/python -m pytest -q tests/test_pretrained_unselected.py
.venv/bin/python -m benchmarks.run_pretrained_unselected --current --cache ../public-cache --out ../audit-cpu
```

## CUDA

In a fresh environment, install matching CUDA builds of torch and torchvision plus the other packages listed in the [protocol](../workloads/pretrained_unselected.md#exact-sources). The CPU freeze pins CPU wheels. With the populated cache, run

```sh
python -m benchmarks.run_pretrained_unselected --current --device cuda --offline --cache ../public-cache --out ../audit-cuda
```

The runner uses `cuda_harness.configure()` before GPU initialization. In addition to per-batch correctness and synchronized request walls, each policy gets 20 warmups and 100 timed CUDA-event requests cycling through the held-out batches. Input transfer is outside timing. Run as a subprocess when the calling notebook has already initialized CUDA. No GPU allocation is performed by this code.

## Reading the output

- `run.json` gives the expected denominator, versions, failures and held-out results. For a current run, `frozen` is null and `source_sha256` identifies the Python source used by the selected `solver`. A refused graph is an audit result. It stays in the denominator and has no repair score. Other incomplete policies or workloads produce a nonzero process exit.
- `files.jsonl` lists every download or cache hit. Each model folder contains independent FX and solver diagnostics in `discovery.json`, per-request JSON by policy, raw item-level `outcomes.csv` and group summaries in `results.json`. Offsets follow the lock, while `row` is the original dataset position.
- Compare flips and label losses separately. A recovered FP32 decision can discard an improvement over FP32. Inspect `lost_correct_B0` and `regressions` even if the net loss is zero. Missing comparisons have a smaller paired denominator.
- FLOPs come from one extra FP32 request at the fixed shape. Replay shares count the extra work in the denominator. They describe deliberate promotions of counted arithmetic only. CPU memory fields give resident snapshots and a cumulative process high water mark.
- The default solver uses explicit BF16 casts. Its empty-mask endpoint, if available, is `explicit_fast`. The repaired policy is `explicit`.

## Native AMP comparison

Reuse the CPU environment and cache in a separate process. Keep the output
separate from the explicit-cast run.

```sh
.venv/bin/python -m benchmarks.run_pretrained_unselected --current --native --offline --cache ../public-cache --out ../audit-native
```

`SP_fast` is the empty promotion mask. Compare its predictions with B0.
`SP` requires a completed solve. A timeout can leave only `SP_fast`.
Read the backend, fallback reason, distinct operators, trial masks and pass
counts in `discovery.json`. The counter includes a forward interrupted by
the 180 second CPU deadline. Eager observation checks each request twice at
each precision. The separate bare FX diagnostic has its own wall time.
