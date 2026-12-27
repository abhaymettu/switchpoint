# CUDA precision measurements

Run from the project root with PyTorch and the four `workloads` modules available.
Export on the same CPU installation used for development selection. The pack stores
FP32 state, selected tensors, row IDs and scoring context. Export verifies that
reconstruction preserves CPU decisions at all three precisions.

```sh
python -m pytest -q benchmarks
python -m benchmarks.cuda_dev export dev.pt
python -m benchmarks.cuda_dev functional dev.pt --output cpu.json
python -m benchmarks.cuda_dev cuda dev.pt --output cuda.json --sweep
```

Use a fresh Python process on a dedicated CUDA device with native BF16. The last
command emits raw samples and per-row decisions. Only the CUDA command times
execution. Keep `dev.pt` and the JSON files outside version control. There is no
split argument. This adapter only exports discovery and controls.

## Reading the report

- Each case has its own batch, shape, unit, row IDs and separate method results.
  A vector agrees only if every element agrees. Wilson intervals describe the
  observed agreement counts. These deliberately selected rows cannot estimate
  population failure rates. Recovery is B0 cost minus method cost, so negative
  recovery means regression.
- B1 runs FP32 with both matmul and cuDNN TF32 disabled. TF32 repeats the oracle
  with only matmul TF32 enabled. B0 uses ordinary CUDA autocast. R1 promotes
  the head at every invocation. Named subsets use the original workload's
  full-precision wrappers. `body_scoped` instead places autocast only around the
  head. Comparing the two implementations tests repeated scope overhead.
- The stage trace records actual output dtypes and shapes. Kernel names, when
  available, come from a separate profiler pass. Hardware capability or an
  autocast setting alone cannot establish Tensor Core instruction use. FLOPs
  cover operations PyTorch counts. A stage with no counted work makes the
  promoted fraction unavailable, particularly for fused recurrent kernels.
- Discovery figures cover the explicit one-pass-per-candidate diagnostic sweep
  including wrapper construction, copies and decision readback. Timings cover
  the original model and decision on resident inputs, excluding scoring,
  instrumentation, loading and transfers. Each row uses 20 warmups then 100
  CUDA event pairs with stream work synchronized at the boundaries. Peak MiB
  includes the resident model and inputs, measured via the PyTorch allocator.
- `--sweep` repeats only the eight discovery rows. It runs both method orders,
  selects the best internal-only and overall body patches by development agreement
  (discovery first, then controls, then fewer stages), and narrows reproducible
  changes in speed relative to B1 on an eight-example grid. A crossing requires
  agreement in both orders. A throughput win only matters if fidelity holds.
  The budget guard may leave the sweep incomplete. Inspect `complete`,
  `sweep_truncated`, top-level errors and per-case errors before interpreting it.

## Reusing the timer

`cuda_harness.measure(fn)` calls `fn(index)` for one complete request on the
current CUDA stream. Prepare inputs outside the function. Use
`cuda_harness.compare(rows)` on a mapping of matched timing records that
includes B0 and B1 to compute p50 overhead and speedup.

For a runtime gate, use `measure_gate(fn, iterations=...)` with a multiple of
100 requests. The callable takes an index and an optional override and returns
the output and a scalar trigger flag. Always compute the gate, then honor the
override if present. Use a deterministic request sequence. The empirical run
uses natural decisions, and six forced runs exercise 0%, 100%, 1%, 5%, 10% and
25% triggers. A separate replay collects actual flags without timing a host
read. Preserve the separate distributions for each input slice. The development
CLI measures static repairs only.

## Native AMP functional comparison

From the checkout, use a fresh output directory. The archive argument is a trusted
directory containing the original blind challenge and its archived solution
(`search.py`, `repair.py`, `repro.py`). The
comparison imports those Python files. Never run an untrusted archive.

```sh
export PYTHONPATH=src:.
OUT=../comparison
ARCHIVE=benchmarks/r4
python -m benchmarks.compare freeze "$OUT" --archive "$ARCHIVE"
python -m benchmarks.compare evaluate "$OUT"
python -I benchmarks/verify_comparison.py "$OUT" --tables > slices.md
python -m pytest -q tests workloads benchmarks
```

Freeze runs only discovery and controls, plus the original blind batch. It
saves weights, input tensors, masks, threshold sweeps, search trials, source
digests, reproducers and subprocess logs. Evaluation checks the frozen
manifest and refuses to replace a prior run. It scores all 4096 held-out rows
before partitioning them by native BF16 agreement. Blind evaluation uses IDs
1024 through 5120 inclusive with query seed 9999 on the original index and
four new indexes. The verifier reads the raw decisions, contexts and tensors
without importing the solver. It checks content separation, cost, triggers,
exact mismatch IDs, analytic matrix work against FlopCounterMode, discovery
counts and intervals. Read the generated tables alongside `config.json`.
The verifier checks numerical outputs. It cannot reconstruct how the independent baseline was developed.

The head-only recomputation baseline uses per-step top-two margins for greedy
decoding, masked top-two scores for search, and distances to the decision
boundary for sign and feasibility decisions. It sweeps development margin
breakpoints and unconditional replay. Ties prefer fewer control errors, then
fewer discovery errors, then less recomputation. Bisection and ddmin use the
same grouped interventions as Switchpoint. Dynamic FP32 work excludes the
initial BF16 pass, monitor, row selection and scatter. The comparison cannot
establish speed, memory savings or CUDA fidelity.

## Combined native AMP probes

Use a public development pack from `cuda_dev.export_dev` in a fresh process.
The synthetic runner reads saved retrieval and sequence requests, builds G1
and G2 from fixed seeds, then records decisions, triggers and CUDA events.

```sh
PYTHONPATH=src python -m benchmarks.cuda_all dev.pt synthetic.json
```

Append `--smoke` for CPU plumbing with small stress models and no CUDA timing.
The discovery and control splits are development examples. A transferred CPU gate is
labelled in `gate_origin` when device calibration gives no gate. For G1 and
G2, `SP-static` comes from automatic discovery. `manual-sparse` and
`SP-gated` are stage-specific controls. The device probes use public
profiling shapes and seeds. For the three label-scored models, use the
[separate native replay](pretrained_unselected.md#native-amp-comparison)
with `--device cuda` in another fresh process on the same runtime.
