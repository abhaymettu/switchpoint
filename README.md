# Switchpoint

Once a router picks a different expert, a more precise final layer is too late. Switchpoint finds which PyTorch operations need FP32 when mixed precision changes a decision.

In this [synthetic translator](workloads/gpu_scale.py#L60-L90), each expert uses a different dictionary. The final layer only sees the chosen expert’s output. BF16 changed **594 decisions**. Running the final layer in FP32 still left **594**.

<p>
  <picture>
    <source media="(max-width: 767px)" srcset="docs/hero-small.svg">
    <img src="docs/hero.svg" alt="Of 16,384 synthetic tokens on one NVIDIA L4, 594 had a different output decision in BF16 than in strict FP32. An FP32 head left 594 disagreements. An FP32 projection and router before expert selection (0.780% of matrix FLOPs) left 0.">
  </picture>
</p>

In nine forward passes, Switchpoint found the two operations to run in FP32. The projection and router accounted for **0.780% of matrix FLOPs** and restored all 594 decisions.

On [one NVIDIA L4](docs/BENCHMARKS.md#fp16-and-full-row-replay), median latency for 16,384 tokens was **10.59 ms** after repair, 10.43 ms in BF16 and 36.30 ms in strict FP32 after warmup.

## When to stick with FP16

Compare FP16, BF16 and TF32 with strict FP32 at your deployment batch size. On [14 smaller L4 batch groups](docs/BENCHMARKS.md#smaller-batches), full FP32 beat static repair and both replay modes even with free search.

If you [know the sensitive operation](docs/BENCHMARKS.md#known-operations), disable autocast around it and pass its floating inputs in FP32. Use Switchpoint when you need to find that operation and can reuse the plan.

The routing task picks an expert. The [recall task](workloads/gpu_scale.py#L142-L182) uses attention to retrieve a value by matching a query to stored keys. The table counts disagreements with strict FP32 on one synthetic L4 batch per task.

| Precision | Routing | Recall |
|---|---:|---:|
| BF16 | 594 / 16,384 | 3 / 96 |
| FP16 | 45 / 16,384 | 0 / 96 |
| TF32 | 14 / 16,384 | 0 / 96 |
| Switchpoint | 0 / 16,384 | 0 / 96 |

On routing, search took 102 ms and [paid for itself](docs/BENCHMARKS.md#payback-by-alternative) in four batches against strict FP32. Five batches covered the observed timing variation.

On recall, stock FP16 already matched every decision. Promoting just the query-key score product saved about 1 ms per batch. Recovering the 410 ms search took 413 batches in one timing order and 432 in reverse.

### Do you want the same answer or fewer mistakes?

On 512 held-out [MobileNetV3 Small](docs/BENCHMARKS.md#cpu-results) images on CPU, promoting four convolutions cut disagreements with FP32 from **27 to 3**. Label errors rose from **118 to 119**.

On [ViT-B/16 at batch 64](docs/BENCHMARKS.md#vit-b16-at-batch-64), TF32 on the L4 matched all 3,840 FP32 decisions across both splits. BF16 changed three of 1,920 held-out predictions. All three became correct. [DistilBERT](docs/BENCHMARKS.md#pretrained-models) had zero BF16 flips on 256 held-out rows on both CPU and L4.

## Searching inside autocast

Give [`autocast_problem`](src/switchpoint/coverage.py) an FP32 model in eval mode, example inputs and a function that picks a class, route or token per row.

Fit the plan outside [autocast](docs/USAGE.md#native-autocast). Use a batch where both precisions agree as `control` and reserve `fresh` for testing.

```python
import torch
import switchpoint as sp

p = sp.autocast_problem(
    model, batch, decide,
    controls=[control],
)
plan = p.solve()
with torch.no_grad(), p.amp():
    ids = decide(plan(fresh))
```

Switchpoint checks the PyTorch FX trace against eager execution in both precisions on each batch. If tracing fails or the observations disagree, it can use the original eager model.

The [FX pass](src/switchpoint/autocast.py) taps the scores feeding rankings and comparisons to prioritize upstream operations. Repeated calls to one module share a precision setting. The resulting plan disables autocast locally at the selected operations and inherits your autocast settings everywhere else.

### More precision can undo a fix

In this [explicit-cast example](examples/counterexample.py), the first promotion fixes the failing case but breaks a control. The second undoes the fix. Only the third gets all three cases right.

| FP32 ops | Case | Broken controls |
|---:|---|---:|
| 0 | Wrong | 0 |
| 1 | Fixed | 1 |
| 2 | Wrong | 1 |
| 3 | Fixed | 0 |

The search rechecks **every calibration and control row** for each candidate. It can miss a working subset. Test any plan it finds on held-out inputs.

### A fixed plan or a second pass?

A static plan runs the selected operations in FP32 for every row. The experimental [conditioning gate](src/switchpoint/conditioning.py) reruns selected rows in FP32 from their original inputs. When a projection nearly cancels out, normalization can amplify small errors. The gate widens the range of score gaps that trigger replay.

On [20,485 fresh synthetic retrieval queries](docs/BENCHMARKS.md#retrieval-under-shift) on CPU, the gate replayed 12.89% of rows. A [separate guard](benchmarks/r4/repair.py) that checks router and reranking margins and projection norms replayed 22.52%. Both recovered all 247 BF16 flips.

Replay counts exclude monitoring cost. Replay requires independent rows. Even then, changing batch size can change which kernels run.

### A bug report that runs without the model code

The [exporter](src/switchpoint/repro.py) tries to isolate a single row that preserves the FP32, autocast and repaired decisions. It lowers the run to ATen operations and verifies the result. The script needs only PyTorch on the original backend.

## Quickstart

The [CPU example](examples/quickstart.py) scores the first row at `1.000` and `1.001`. BF16 rounds both to `1.000`, so argmax takes class 0 instead of class 1. Running just `@linear` in FP32 restores class 1 and leaves the second row alone.

Use Python 3.10+ and a PyTorch build that supports BF16 autocast on CPU. From a fresh checkout, run

```sh
pip install -e .
python examples/quickstart.py
```

```text
FP32 [1, 0]
BF16 [0, 0]
Fixed [1, 0]
Promoted ('@linear',)
```

The example saves just the row that flipped in `repro.py` and refuses to overwrite an existing file. Review the script before sharing it because it embeds inputs and weights.

```sh
python -I repro.py
```

Expect `reference, autocast, repaired [1] [0] [1]` and a line starting with `verified ('@linear',) rows kept/total (1, 2)`.

<details>
<summary>Run the CPU tests</summary>

For the offline suite, follow [AGENTS.md](AGENTS.md) or run

```sh
pip install -e '.[test]' numpy
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
pytest -q
```

Expect 195 tests to pass without model downloads or a GPU.

</details>

## Measurement limits

The [routing and recall timings](docs/BENCHMARKS.md) come from one repeated synthetic batch per model on one GPU. The script used to time the L4 follow-up isn’t included in this repository. None of the four pretrained models showed a repair that paid back its search cost.

## License

[MIT](LICENSE)
