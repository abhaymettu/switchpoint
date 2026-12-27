# Discrete decisions under PyTorch autocast

Four self-contained stress tests use generated data and one small, locally trained
GRU. Each has independent targets, so a mismatch with FP32 can turn out to help,
hurt or leave the cost unchanged. The models run without network access.

From the repository root, use a virtual environment with PyTorch and pytest.
The frozen CPU reference uses Python 3.14.6, torch 2.16.0+cpu, pytest 9.2.0,
one thread and an x86-64 AVX2 CPU. A different backend can change margins,
which rows still flip and timings.

```bash
uv venv .venv
uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
uv pip install pytest==9.2.0
source .venv/bin/activate
python -m pytest -q workloads
python -m workloads.measure ../decision-run
```

The second command writes every decision, target context and per-row cost to
`decisions.csv`. The file `measurements.json` includes restored and newly changed
decisions, increases and decreases in cost, timing samples, per-call Python
allocation peaks and whole-process peak RSS.

## A single case

```python
import torch
from workloads import load
from workloads.baselines import predict

torch.set_num_threads(1)
case = load("retrieval", "discovery")
with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
    choices = case.decision_fn(case.model(*case.example_inputs))
print(case.consequence_fn(choices, case.context).item())  # 1.0 misses/query
print(predict(case, "fp32").eq(case.ids).sum().item())    # 8
print(predict(case, "head_fp32").eq(case.ids).sum().item())  # 0
```

`case.fn` aliases the ordinary module. Only pass `example_inputs` into the
model. The decision tensor has one row per example, sometimes a vector.
`case.costs(decisions, case.context)` returns one cost per row.
`case.consequence_fn` returns their mean. Lower is better. Count a row as
changed if **any** element differs from FP32.

| Name | Computation and decision | Cost per row | FP32 head intervention |
| --- | --- | --- | --- |
| `radio` | A 32-channel matched filter recovers the eight bits of one weak Walsh-coded stream. Other channels have uniform amplitudes up to 512 times its amplitude. | Wrong bits versus the transmitted byte | Recompute the entire matched filter. This is the endpoint calibration. |
| `retrieval` | Project 64 features to 32 dimensions, normalize, route to one of 128 posting lists, then rerank within that list. Each query perturbs one of 8,192 gallery vectors. | 1 if the returned gallery ID differs from the source, else 0 | Recompute every candidate score in the selected list. |
| `sequence` | A trained encoder and greedy decoder reverse eight symbols over a four-symbol alphabet. Each prediction feeds the next step. | Hamming distance to the true reversal | Recompute the readout before **each** of the eight choices. |
| `braking` | Roll out 17 constant decelerations at 0.1 s intervals for 2 s. Choose the mildest that stays behind a position limit. Index k means k/2 m/s². | Metres past the limit from double-precision kinematics, max(0, 2v − k − limit) | Recompute the last dynamics projection before the slack comparison. |

The planner simulates a finite deadline in a simplified world. Unnecessarily
hard braking incurs zero overrun. The radio generator exercises severe
interference. Neither generator estimates real-world event frequency.

## Separation and reproduction

- `discovery` is the first eight harmful CPU BF16 changes in a 4,096-row
  development pool, from zero FP32 cost to at least one bit, one miss, two
  symbols or half a metre of overrun. Selection uses only FP32 and BF16.
- `controls` contains the first 64 unchanged rows from the same pool. Agreement
  with FP32 does not imply a correct answer.
- `heldout_unseen` uses all 4,096 fresh rows, with no failure filtering. Reserve
  this split for final evaluation. The retrieval gallery stays fixed and the
  query IDs are disjoint. The sequence task partitions a permutation of the
  full vocabulary, excluding both evaluation pools from training. Radio and
  braking use separate random seeds.

The GRU weights are stored as JSON. To reproduce the 300 Adam updates with
teacher forcing and regenerate the development indices independently, run

```bash
python -m workloads.sequence ../reversal.json
cmp ../reversal.json workloads/reversal.json
python -m workloads.freeze ../splits.json
cmp ../splits.json workloads/splits.json
```

## Measurement scope

All three modes use the same FP32 parameters. `bf16` enables ordinary autocast
for the full invocation. `head_fp32` disables autocast in the head, converts
its inputs to FP32 and actually runs the operation again at that precision.
The upstream state stays as computed. A decision that agrees with FP32 can
still be wrong against the task target.

Timings include autocast, inference and decision extraction on an entire split.
They exclude setup, copying, cost evaluation and serialization. Each mode gets
two warmups and five timed calls. A separate call measures Python allocations
with tracemalloc, which excludes native tensor storage. Peak RSS includes
the interpreter, model construction and all modes in the process.

On a dedicated BF16-capable CUDA device, run
`python -m workloads.measure ../decision-gpu --device cuda`. The runner
disables TF32 and synchronizes timed calls. Validate the actual kernels and
recheck all three splits on that device. The GRU backend can differ, the
planner uses tiny matrices and the CPU fixtures carry no GPU speed guarantee.
