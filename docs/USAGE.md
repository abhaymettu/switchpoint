# Using Switchpoint

## Native autocast

Use this path for an FP32 inference model normally called inside PyTorch AMP.
The following example runs from the checkout with PyTorch and Switchpoint installed.

```python
import torch
from workloads import load
from switchpoint import autocast_problem

a = load("retrieval", "discovery")
controls = load("retrieval", "controls")
problem = autocast_problem(a.model, a.example_inputs, a.decision_fn,
                          controls=[controls.example_inputs])
plan = problem.solve()
print(plan.promoted)  # ('encoder', 'router') on the frozen CPU build
with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
    ids = a.decision_fn(plan(*a.example_inputs))
print(ids.tolist() == a.ids.tolist())  # True
# Writes repro.py in the current directory, overwriting any existing file.
plan.export_reproducer("repro.py")
```

The static program inherits ambient autocast. Each promoted module or functional
matrix kernel disables autocast locally and receives floating inputs in FP32.
Repeated calls of one module share the intervention. This preserves native AMP
behavior through normalization, indexing and unrolled tensor control flow.
Use original FP32 weights, eval mode and a discrete tensor decision per row.
Pass additional requests as `examples=[...]` without concatenating batches.
Only `controls` must already agree.

For calibration, a dictionary supplies keyword arguments. Use `Call(args, kwargs)`
to mix positional and keyword arguments. At inference, call the plan just like
the model, with `plan(*args, **kwargs)`. Unpack the dictionary or the fields of
`Call` first. Both forms below repair the same rounding tie.

```python
import torch
from switchpoint import Call, autocast_problem

class ScaledLinear(torch.nn.Linear):
    def forward(self, x, *, scale):
        return super().forward(x * scale)

model = ScaledLinear(2, 2, bias=False).eval()
with torch.no_grad():
    model.weight.copy_(torch.eye(2))
x = torch.tensor([[1.0, 1.001]])
inputs = {"x": x, "scale": 1.0}
request = Call((x,), {"scale": 1.0})
problem = autocast_problem(model, inputs, lambda y: y.argmax(-1), examples=[request])
plan = problem.solve()
with torch.no_grad(), problem.amp():
    print(plan(**inputs).argmax(-1).tolist())                         # [1]
    print(plan(*request.args, **request.kwargs).argmax(-1).tolist())  # [1]
```

For ordinary tensor inputs the factory checks FX against native FP32 and AMP
on every supplied calibration and control request. In-place modules, structured calls and outputs, data-dependent
branches and failed trace checks use `EagerProblem` and the original Python
forward. Inspect `problem.fallback_reason` on this path. Eager interventions
group by operator and parameter, so unweighted operations of one kind share
a switch. An empty mask runs the unwrapped model. Fidelity is observational.
Persistent state mutation and aliased input views are unsupported. Writes into
a low-precision buffer can round promoted results again. Native attention and
recurrent modules can be promoted as a unit. They still need a working AMP
kernel on the device. The solver does not change global fast-path settings.
Sites cover common linear, convolution, attention and recurrent operations.
An unrecognized AMP operation can leave no sufficient mask. Eager search exhausts up to eight sites in increasing subset size. On larger
graphs it probes both ends in doubling blocks and shrinks a passing block.
It can miss a valid subset and does not promise a global minimum. A candidate must recover
all changed rows and keep every original agreement, including controls.

For FX plans and **independent batch rows only**, call `choice = plan.fit_gate()`.
The gate traces inputs to rankings and scalar comparisons, fits a band on the
first divergent choice in each changed row across all requests, pools repeated modules and validates
full FP32 row replay on discovery and controls. It replays when the gap is at
most twice the largest observed changed gap or two units of relative precision times
a local score scale, whichever is larger. Comparisons use the larger magnitude
of score and cutoff. Rankings bound the finite span by twice the magnitude
at the closest boundary. BF16 and FP16 taps also floor the scale at that
magnitude. FP32 taps can still carry upstream rounding error. This empirical rule can miss new flips.
Inputs and outputs must be batch-first tensors or output trees of such tensors.
A replay changes the batch shape and may use a different numerical kernel.

`choice.runtime` is the experimental gated program, or `None` when unsupported
or rejected. Inside autocast, `choice.runtime.run(*args)` returns output and a
Boolean row mask. Calling the program directly returns only the output.
Use `choice.select(plan)` for the conservative static default. With measured
`fast_cost`, `monitor_cost`, `replay_cost` and `static_cost` in the same units,
the selector uses gating only if fast plus monitoring plus expected replay is
cheaper. Supply `trigger_rate` for the deployment mix, otherwise the selector
uses the control trigger fraction. This linear estimate can miss synchronization
and nonlinear batch costs. Validate on the target hardware.

Reuse the mask or JSON-compatible gate config with
`AutocastGraph(model).compile(plan.promoted)` or
`AutocastGraph(model).gate(decision_fn, choice.config)` on a matching graph.
Recheck fidelity on new weights, devices, dtypes and input distributions.
The standalone repro embeds model data and an observed tensor execution,
including actual AMP casts. `export_reproducer` overwrites any existing file at
the target path, so pass a fresh path or directory. It attempts to shrink to one
row and checks the original decisions before writing. Treat the file like a
checkpoint.

## Explicit-cast example

Install PyTorch for your device and run `python -m pip install -e '.[test]'`.
Save the following as `demo.py` and run it with Python.

```python
import torch
from switchpoint import Problem

def model(x):
    distance = x - 1.0
    return torch.where(distance > 0, 16.0, -16.0)

def decide(y):
    return y > 0

x = torch.tensor([1.001])
p = Problem(model, x, decide, controls=[torch.tensor([0.75])])
plan = p.solve()
print(p.solve("fast")(x).item(), plan(x).item(), plan.promoted)
print(plan.minimality, plan.sufficient)
# Writes flip.py in the current directory, overwriting any existing file.
plan.emit_reproducer("flip.py")
```

Expected on the tested CPU with BF16 and FP32

```text
-16.0 16.0 ('sub',)
inclusion-minimal True
```

Run `python flip.py` separately. `emit_reproducer` overwrites any existing file
at the destination path and embeds the needed weights and example values, so
use a fresh path and treat the script like model data. By default it freezes the inputs to the
affected region. Fast and repaired executions share those values. Use
`compact=False` for the full observed cone. Supply
`decision_source="def decide(y): ..."` for callbacks whose code and dependencies
cannot be extracted automatically.

## Explicit-cast contract

- Pass a deterministic FX-traceable function or module and a tensor or tuple of
  positional inputs. Use full-precision source tensors and weights. The prototype
  copies modules into eval mode. Run outside ambient autocast. Both generated
  endpoints are checked against eager execution on each supplied example.
- `fast_dtype` accepts `torch.bfloat16` or `torch.float16`. `reference_dtype`
  accepts `torch.float32` or `torch.float64`. The reference baseline uses the
  requested dtype even though the method name is `whole_fp32`.
- `decision_fn` receives the output or an intermediate value selected with
  `tap="fx_node_name"`. Use `torch.fx.symbolic_trace(model).graph` to find names.
  Return a discrete scalar, tensor or nested structure. Tensor decisions are checked
  elementwise across the entire batch. The program continues to return the
  original output structure.
- Add inputs via `examples=[...]`. Designate known agreements via `controls=[...]`.
  Every candidate must recover every reference decision including the controls.
  Controls that already disagree raise an error.
- `plan.promoted` identifies call sites. `plan.program` is the generated inference
  module. Keep that module for deployment to release search state. Use
  `p.compile(plan.promoted)` to apply a saved mask to the same graph. Inspect
  `plan.report()` for trial outcomes and `p.evidence()` for per-site differences.
- An inclusion-minimal mask has no successful strict subset on the supplied
  examples. It can have smaller or cheaper competitors elsewhere in the graph.
  For targeted search, `Problem.solve` defaults to `exact_limit=10`, but
  [search](../src/switchpoint/search.py) caps the subset proof at
  `min(4, exact_limit)` sites **after shrinking**. Raising the argument cannot
  extend that cap. Check `plan.minimality` for `"inclusion-minimal"`.
  Above the cap, `"one-deletion-minimal"` means every single deletion failed,
  although removing several sites together might work.
  For a five- or six-site proof, call `switchpoint.search.shrink(mask, check, exact_limit=6)`
  directly with a passing mask and a predicate that rechecks all examples and
  controls. It returns a possibly smaller mask and the proof label. Its default
  limit is four and its cap is `min(6, exact_limit)`. Neither path proves
  inclusion minimality for a returned mask larger than six sites.
  Additional promotions can reverse a repair. New inputs need separate evaluation.
- Tensor control flow such as `torch.where` works. Data-dependent Python branches,
  mutation, random state, parameter updates, aliased writes and arbitrary Python
  side effects are outside the contract. Changed tensor shapes can reuse the graph
  when its FX operations and dtype assumptions still apply. A single trace cannot
  certify another shape, backend or model revision.

## Compare and reuse explicit-cast programs

`p.solve(method)` accepts `fast`, `whole_fp32`, `final_op_promotion`,
`selective_output_recompute`, `polygraphy_prefix_suffix`, `ddmin_search`,
`polygraphy_search` (a separate hybrid), and `switchpoint_targeted`. The
Polygraphy-inspired searches run on PyTorch call sites. No TensorRT engine is needed.
The endpoint is the last precision site feeding the observation. For structured
or discrete scores provide `margin_fn`. The selective rival otherwise recomputes
unconditionally and records that fallback.

`plan.gated(threshold=0.01)` checks the fast output gap. Specify a named
`monitor` and a matching `margin_fn` to inspect an earlier value.
`plan.fit_gate()` uses already collected evidence to choose a single empirical
monitor. A trigger replays affected operations from saved boundary values.
`fallback="reference"` pays for a reference replay instead. The default gap is
the minimum top-two difference over the last axis or absolute distance to zero
for a scalar. A single risky row triggers the entire batch. The host decision can
synchronize CUDA. None of these policies guarantees recovery on unseen inputs.

```sh
python -m pytest -q
python examples/counterexample.py
python examples/benchmark.py results --repeats 51
```

The benchmark compares recovery, controls, discovery passes, latency, incremental
allocator peak, resident weights and estimated promoted FLOPs. Pass `--device cuda`
on a BF16-capable CUDA host. Timing excludes discovery and the external decision
callback. Only the gated programs pay for monitoring and replay. Check wall time
on the target hardware before adopting a mask.
