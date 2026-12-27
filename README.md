# Switchpoint

**Find which PyTorch operations to run in FP32 when mixed precision changes a decision.**

[Quickstart](#quickstart) · [API examples](docs/USAGE.md) · [Benchmarks](docs/BENCHMARKS.md) · [License](#license)

<p>
  <picture>
    <source media="(max-width: 767px)" srcset="docs/hero-small.svg">
    <img src="docs/hero.svg" alt="Disagreements with FP32 before and after static repair. NVIDIA L4 routing 594 to 0, recall 3 to 0. CPU MobileNetV3 27 to 3.">
  </picture>
</p>

On two synthetic L4 workloads, promoting less than 1% of matrix FLOPs recovered every observed flip. On held-out CPU images, MobileNetV3 disagreements fell from 27 to 3, though label errors rose from 118 to 119.

## How it works

**Compare decisions.** Give Switchpoint an FP32 model, example inputs and a function that picks a class, route or token. It compares the result with native PyTorch autocast.

**Keep the controls.** The search tries FP32 operations inside autocast and rechecks every supplied row, because adding precision can break an earlier agreement. Check any returned plan again on unseen inputs.

**Keep the failing input.** Export a standalone PyTorch reproducer. In the example below it shrinks two rows down to the one that flipped.

## Quickstart

From the checkout with Python 3.10+ and a CPU build of PyTorch that supports BF16 autocast, run the [two-row example](examples/quickstart.py) in a directory without an existing `repro.py`. The script writes `repro.py` with embedded inputs and model weights, refuses to overwrite an existing file, and runs quietly if optional `numpy` is installed alongside `pip install -e .`.

```sh
pip install -e .
python examples/quickstart.py
```

The first row scores 1 and 1.001. BF16 rounds them to a tie. The second row has a clear winner.

```text
FP32 [1, 0]
BF16 [0, 0]
Fixed [1, 0]
Promoted ('@linear',)
```

Run `python -I repro.py` to verify the flip with PyTorch alone. Review `repro.py` before sharing because it embeds inputs and model weights.

## What we measured

### When a repair pays back

**Try stock precision first.** Check decisions and task errors at your deployment batch size. When the sensitive operation is unknown, weigh discovery time against the per-request saving. A [follow-up L4 comparison](docs/BENCHMARKS.md#fp16-and-full-row-replay) added stock FP16 and full-row replay (R3); its runner is outside this distribution.

- **G1 routing.** Static repair paid back against strict FP32 in **4 batches** in both timing orders; budget **5** given the small margin. Stock FP16 still disagreed with FP32 on 45 rows.
- **G2 recall.** Start with stock FP16, which matched every measured FP32 decision. Search took **413 / 432 batches** to pay back against stock FP16 (primary / reverse), up from **44 / 45** against TF32 in the earlier TF32-only study. Across the [three G2 comparisons](docs/BENCHMARKS.md#payback-by-alternative), payback spans **413–514 batches**, and the winner near batch 500 depends on timing.

The [earlier L4 study](docs/BENCHMARKS.md#one-nvidia-l4) omitted stock FP16 and full-row replay; there, search paid back in **10 / 10 batches** on G1 against strict FP32 and **44 / 45** on G2 against TF32. Each study timed one synthetic batch per model on one GPU, so recheck on fresh inputs. If you already know which operation to promote, [try it directly](docs/BENCHMARKS.md#known-operations).

None of the four pretrained models showed finite payback, and repair slowed all four smaller workloads (radio, retrieval, sequence and braking) plus the blind retrieval test even before counting search time.

**When to skip search.** On the preselected ViT-B/16 at batch 64 on an L4, BF16 ran 2.820× as fast as strict FP32 and 1.365× as fast as TF32 on development images.

BF16 changed three of 1,920 held-out predictions. All three became correct, with zero losses. TF32 matched 3,840/3,840 FP32 decisions across both splits, so the [study stopped before discovery](docs/BENCHMARKS.md#vit-b16-at-batch-64).

### Two synthetic workloads

These [earlier L4 speedups](docs/BENCHMARKS.md#l4-scale) compare automatic static repair with strict FP32 (B1) and TF32. The final column counts the fraction of matrix FLOPs promoted to FP32.

| Test | vs B1 | vs TF32 | FP32 |
|---|---:|---:|---:|
| G1 | 3.504× | 1.542× | 0.780% |
| G2 | 3.785× | 1.594× | 0.0013% |

G1 needed the projection and router. G2 needed one attention score product. Runtime gating lost to static promotion on both. On all 14 smaller batch groups, both replay modes also lost to whole-model FP32.

### Pretrained models at batch 16

Strict FP32 was faster than BF16 on all three models on the L4. The table counts BF16 decisions that differed from FP32 on the same preselected held-out rows.

| Model | Rows | CPU | L4 |
|---|---:|---:|---:|
| MobileNetV3 Small | 512 | 27 | 26 |
| DistilBERT | 256 | 0 | 0 |
| DistilGPT2 | 128 | 9 | 11 |

The CPU image repair recovered 24 decisions but gave up eight beneficial changes. Plain BF16 made 118 label errors, the repair 119. DistilBERT needed no repair. The original CPU DistilGPT2 search timed out.

### When the inputs change

On 20,485 unseen CPU retrieval queries, the experimental conditioning gate (SP-cond) and an independently written retrieval guard (R4) recovered all 247 flips. The gate can still miss rounding in later scores.

| Replay rate | SP-cond | R4 |
|---|---:|---:|
| Frozen study | 12.94% | 22.52% |
| Current code | 12.89% | 22.52% |

On a Gaussian shift, the frozen gate missed three flips. The revised gate caught them on this sample. [Full results and reproduction commands](docs/BENCHMARKS.md) separate the earlier measurements from the rerun.

## License

[MIT](LICENSE)
