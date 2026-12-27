# Switchpoint: finding which PyTorch ops need FP32

When BF16 autocast flips a routing choice, retrieval ID or predicted class, the usual reflex is to cast the final linear head back to FP32. That can change nothing, because the rounding happened several operations earlier in a projection, an attention score product or a normalization step.

I built [Switchpoint](https://github.com/abhaymettu/switchpoint) to find those internal operations automatically inside native PyTorch autocast and measure when searching for a patch actually pays back. Give it an FP32 model, example inputs and a discrete decision function; it searches for a small FP32 promotion mask that recovers every flipped row while keeping original agreements intact, then exports a standalone PyTorch reproducer.

On two synthetic NVIDIA L4 workloads, promoting less than 1% of matrix FLOPs recovered every observed BF16 flip and kept strong speedups over strict FP32. The broader measurement work shows just as clearly when to skip search and stick with stock FP16, TF32 or whole-model FP32.

## How the search works

Switchpoint traces ordinary tensor models with `torch.fx`, checks observation parity against eager FP32 and native autocast on every supplied calibration and control request, and falls back automatically to `EagerProblem` when a model uses structured calls, in-place modules or data-dependent Python branches.

Every trial rechecks both the rows that flipped and every row that originally agreed, including supplied control batches. Precision repair is non-monotone: promoting more operations can break an earlier agreement.

Once a passing mask is found, Switchpoint shrinks it and can emit a standalone `repro.py` script that runs with PyTorch alone. On the [two-row quickstart](../examples/quickstart.py), BF16 rounds scores `1.0` and `1.001` into a tie (`[0, 0]` instead of `[1, 0]`), Switchpoint promotes `('@linear',)`, and the exported reproducer shrinks the two rows down to the single failing row.

## When a repair pays back on an L4

Finding a patch takes discovery passes before the first request returns, so a static repair only wins if its per-batch saving recovers that setup cost against the fastest stock setting or replay rule that already meets your fidelity requirement.

A follow-up single-L4 study recorded in [docs/BENCHMARKS.md](../docs/BENCHMARKS.md) compared automatic static repair (`auto`) against strict FP32 (TF32 disabled for both matmul and cuDNN), TF32, BF16, stock FP16, head promotion (`R1`), selective head replay (`R2`) and full-row FP32 replay (`R3` and calibrated `-cal` variants).

Both timing orders (primary / reverse) reused one discovery fit on one synthetic batch per model. Because the follow-up also used an updated search and fresh setup timings, changes in payback reflect more than the new alternatives alone. The follow-up runner is outside this source distribution, so those GPU timings are recorded measurements rather than offline reruns.

| Policy | G1 flips (16,384 rows) | G1 ms (prim / rev) | G2 flips (96 rows) | G2 ms (prim / rev) |
| --- | ---: | --- | ---: | --- |
| Strict FP32 | 0 | 36.301 / 39.308 | 0 | 66.310 / 67.098 |
| TF32 | 14 | 15.772 / 16.804 | 0 | 27.780 / 27.714 |
| BF16 | 594 | 10.433 / 10.666 | 3 | 17.807 / 17.637 |
| FP16 | 45 | 10.597 / 10.883 | 0 | 18.346 / 18.330 |
| R3-cal | 8 | 47.882 / 49.932 | 0 | 24.603 / 24.446 |
| R3-F16-cal | 0 | 49.232 / 51.036 | 0 | 18.246 / 18.177 |
| auto | 0 | 10.593 / 10.598 | 0 | 17.353 / 17.379 |

On G1 routing, BF16 flipped 594 rows, TF32 flipped 14 and stock FP16 still flipped 45. Calibrated full-row replay had to rerun 16,093 to 16,237 of 16,384 rows (98.22% to 99.10%) and ran slower than strict FP32. Switchpoint found the projection and router in 9 forwards (101.891 ms), promoting 0.780% of GEMM FLOPs to run 3.43 / 3.71 times as fast as strict FP32 and paying back in 4 batches in both orders (budget 5 given the 0.938 ms primary margin at batch 4).

On G2 recall, stock FP16 matched all 160 development and 96 measured FP32 decisions with zero search cost. Automatic repair found a single attention score product (`@matmul_6`, 0.00131% of GEMM FLOPs) in 18 forwards (410.108 ms), and the small per-batch saving stretched payback against stock FP16 to 413 / 432 batches (primary / reverse).

Across all three headline G2 comparisons — stock FP16 alone (413 / 432), all qualifying ordinary alternatives with setup charged where fixed `R3-F16` finishes last (445 / 484), and fastest steady `R3-F16-cal` without charging its 65.858 ms calibration setup (459 / 514) — crossings span 413 to 514 batches.

Against fixed `R3-F16` with setup charged, primary and reverse orders have opposing median winners across batches 445 to 483. At batch 500, both orders favor `auto` by 51.296 / 14.192 ms total, while 78 / 50 of 100 reused block pairs per order favor `auto` (reused block pairs cannot estimate odds). Among the three headline comparisons, only conventional free-calibration `R3-F16-cal` (459 / 514) has opposing median winners at batch 500.

An earlier L4 study omitted FP16 and full-row replay. In primary order, automatic repair ran 3.504 times as fast on G1 and 3.785 times as fast on G2 over strict FP32, and 1.542 times as fast on G1 and 1.594 times as fast on G2 over TF32, paying back in 10 / 10 batches on G1 vs strict FP32 and 44 / 45 batches on G2 vs TF32. The offline calculator in [benchmarks/payback_study.py](../benchmarks/payback_study.py) reproduces that earlier 44-batch crossing directly.

When the sensitive site is already known, hand-picked static promotion starts with zero discovery cost. On G1, `auto` was slower than manual promotion in primary order (`∞`) and needed 1,898 batches in reverse; against G2's hand-picked `read` patch, `auto` needed 1,858 / 3,085 batches, and 11 of 100 reverse G2 block pairs never paid back.

## Where search did not pay back

Static repair and runtime gating slowed all 14 smaller L4 batch groups, and none of the four pretrained cases demonstrated finite payback.

- **Smaller L4 workloads:** Across all 14 batch groups covering `radio`, `retrieval`, `sequence`, `braking` and blind retrieval, static repair and both runtime replay modes (host gather and full-batch capacity) ran slower than whole-model FP32 even before counting discovery time. Runtime gating also lost to static promotion on G1 and G2.
- **Pretrained models at batch 16:** On MobileNetV3 Small (512 rows), DistilBERT (256 rows) and DistilGPT2 (128 rows), strict FP32 beat BF16 on median L4 latency for all three models. On CPU, MobileNetV3 repair promoted four convolutions (11.81% of counted work) and cut disagreements from 27 to 3, but gave up 8 beneficial BF16 changes so label errors rose from 118 to 119.
- **Unresolved and zero-flip pretrained cases:** DistilBERT had 0 BF16 flips on both CPU and L4. The frozen CPU DistilGPT2 search hit its 180-second deadline, and the earlier explicit-cast solver produced no usable L4 repair on any of the three batch-16 models.
- **ViT-B/16 at batch 64 on L4:** BF16 ran 2.820 times as fast as strict FP32 and 1.365 times as fast as TF32 on 1,920 development images. Across 1,920 held-out images, BF16 changed 3 predictions and all 3 became correct (0 losses), while TF32 matched 3,840/3,840 FP32 decisions across both splits, so the protocol stopped before discovery.

## Catching flips under distribution shift

For independent batch rows where static promotion is not enough or inputs shift, Switchpoint includes an experimental normalization-conditioning monitor (`SP-cond`) that watches both score gaps and projection amplification before last-axis L2 normalization, LayerNorm or RMSNorm.

Running `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m benchmarks.conditioning_study` reproduces the offline CPU retrieval shift comparison against score-gap gating (`SP-gated`) and an independently written retrieval guard (`R4`). Each cell shows rows replayed / remaining disagreements against full-batch FP32.

| Draw | Rows | BF16 flips | SP-gated | SP-cond | R4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unseen queries | 20,485 | 247 | 4,340 / 0 | 2,641 / 0 | 4,614 / 0 |
| Cancellation shift | 9,216 | 2,814 | 3,328 / 1,476 | 6,988 / 0 | 7,777 / 0 |
| Gaussian shift | 10,240 | 302 | 3,657 / 0 | 2,261 / 0 | 4,723 / 0 |

On 20,485 unseen queries, `SP-cond` recovered all 247 flips while replaying 12.89% of rows against 22.52% for `R4`. On the Gaussian draw, an earlier frozen version of the gate missed 3 flips (replaying 12.94% on unseen queries); the current margin formula caught them on this sample.

## Limits

- Both L4 payback studies reused one synthetic batch per model in one process on one NVIDIA L4. Totals exclude loading, compilation, transfers and between-device variation, and cannot guarantee agreement on fresh inputs.
- The follow-up FP16 and full-row replay (R3) runner and the earlier frozen study engines are outside this source distribution, so those GPU and historical pretrained tables were recorded in December 2026 rather than rerun offline here.
- Repair is observational and non-monotone. A passing mask only covers supplied examples and controls, and matching FP32 can still increase task mistakes, as on MobileNetV3 (118 to 119 label errors).
- Runtime row replay assumes independent batch-first rows and changes batch shape, which can select different kernels. On the L4, runtime gating lost to static promotion on G1 and G2 (while still running 3.26 to 3.62 times as fast as strict FP32), and both replay modes lost to whole-model FP32 on all 14 smaller batch groups.
- `SP-cond` only matches direct linear or matmul projections feeding last-axis L2 norm, LayerNorm or RMSNorm, uses a single power step above 128×128, and cannot rule out rounding in later scores.

## Try it

Install in a fresh Python 3.10+ environment with a CPU PyTorch wheel and run the offline checks from the repository root. Run the quickstart in a directory without an existing `repro.py`: `examples/quickstart.py` writes `repro.py` containing embedded inputs and weights and refuses to overwrite an existing file.

```sh
pip install -e '.[test]' numpy
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python examples/quickstart.py
python -I repro.py
python -m benchmarks.conditioning_study
pytest -q
```

All 195 offline tests pass without model downloads, credentials or a GPU. See [docs/USAGE.md](../docs/USAGE.md) for the native autocast and explicit-cast APIs and [docs/BENCHMARKS.md](../docs/BENCHMARKS.md) for the full tables and CUDA recipes.
