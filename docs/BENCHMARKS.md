# Decision fidelity and latency

[Run the checks](#run-the-checks) · [Payback](#when-a-repair-pays-back) · [L4 scale](#l4-scale) · [Smaller batches](#smaller-batches) · [Pretrained models](#pretrained-models) · [Retrieval under shift](#retrieval-under-shift)

Compare native BF16 (B0) and FP16 autocast with strict FP32 (B1) and TF32 at the deployment batch size. Count disagreements and task errors separately. A changed answer can improve the label. A repair can lose that improvement.

These are fixed experiments from December 26, 2026. The original scale and batch-16 pretrained measurements predate the current search and margin changes. The retrieval tables distinguish the original and updated code. No timing here measures training, first-call compilation, model loading or a fleet of GPUs.

## Run the checks

From the repository root in a fresh Python environment with a suitable PyTorch wheel installed, run

```sh
pip install -e '.[test]' numpy
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
pytest -q
python -m benchmarks.conditioning_study
python -m benchmarks.cuda_batch scale ../scale-smoke --smoke
```

The study prints unseen, cancellation and Gaussian counts. CPU smoke uses reduced models and draws. Look for G1 and G2 `ok`, empty `errors` and an `auto` entry under `results` in `G1.json` and `G2.json` (`scale.env.json` records only the smoke flag). A runner can retain successful policies alongside an error. Check every requested result before comparing methods.

For actual timing use a dedicated CUDA device with native BF16, separate fresh processes and empty output directories. The following commands start with the current library and the [public scale recipe](../benchmarks/cuda_scale.py). The development run also needs the CPU export and the bundled [independent search baseline](../benchmarks/r4/repair.py).

```sh
python -m benchmarks.cuda_batch scale ../scale-l4
ROOT=$PWD
mkdir ../development-run
python -m benchmarks.cuda_dev export ../development-run/dev.pt
cp -R benchmarks/r4 ../development-run/archive
(
  cd ../development-run
  PYTHONPATH="$ROOT:$ROOT/src" python -m benchmarks.cuda_batch development results
)
```

The [pretrained recipe](../benchmarks/pretrained_unselected.md) runs the current explicit-cast and native AMP solvers on the original public inputs. It needs at least 1 GiB for the download cache. The batch-16 CPU tables and paired L4 sweep below record earlier engines. A new run measures the checked-out solver and cannot recreate the original search or timings exactly.

The L4 environment used Python 3.13.18, torch 2.14.1+cu130, torchvision 0.29.1+cu130, CUDA 13.0, cuBLAS 13.1.1.3, cuDNN 9.24.0.43 and driver 580.82.07. Pretrained replay used transformers 4.57.3, tokenizers 0.22.2, safetensors 0.8.0, Pillow 12.0.0, pyarrow 22.0.0 and NumPy 2.4.6.

## When a repair pays back

**Compare with the fastest alternative that meets your requirement.** Exact agreement means matching every strict FP32 decision. Task preservation allows no individual loss. The net requirement allows gains to offset losses as long as total cost does not increase. All three rules agree on both synthetic workloads because strict FP32 predicted every target correctly.

One batch is a complete request with resident inputs. Pairs give primary / reverse policy order. Each study reused one synthetic batch per model in one process on one NVIDIA L4. Repeated calls cannot measure between-device variation, estimate production error rates or guarantee agreement on fresh inputs. None of the [four pretrained models](#smaller-and-pretrained-requests) demonstrated finite payback.

### FP16 and full-row replay

**Use this follow-up for deployment.** The [earlier study](#one-nvidia-l4) omitted stock FP16 and full-row replay. The follow-up also used an updated search and measured setup again, so the change in payback reflects more than the new alternatives. Neither this checkout nor the earlier snapshot includes the follow-up runner.

Full-row replay runs the entire model in strict FP32 on selected original inputs. The fixed gates select a final top-two gap `<= 0.10` on BF16 (R3) or FP16 (R3-F16). Each `-cal` gate uses a strict cutoff one FP32 step above the largest development disagreement gap, or zero if there were none. Timing includes selection, replay, merge and argmax. **Exact means equal argmax.** Changing batch shape during replay sometimes changed logits slightly even when the decisions agreed.

Flips count differences from strict FP32. New counts flips on rows where BF16 agreed. Replay counts full rows. Times are synchronized host medians per batch. R1 promotes the head and R2 selectively replays it. The ordinary alternatives are stock settings and R1 through R3, including the gate variants. `auto` is the automatic static repair.

| Policy | G1 flips | New | Replay | G1 ms | G2 flips | New | Replay | G2 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Strict FP32 | 0 | 0 | — | 36.301 / 39.308 | 0 | 0 | — | 66.310 / 67.098 |
| TF32 | 14 | 2 | — | 15.772 / 16.804 | 0 | 0 | — | 27.780 / 27.714 |
| BF16 | 594 | 0 | — | 10.433 / 10.666 | 3 | 0 | — | 17.807 / 17.637 |
| FP16 | 45 | 9 | — | 10.597 / 10.883 | 0 | 0 | — | 18.346 / 18.330 |
| R1 | 594 | 0 | — | 11.336 / 11.553 | 4 | 1 | — | 17.655 / 17.650 |
| R2 | 594 | 0 | — | 10.661 / 10.959 | 3 | 0 | — | 17.793 / 17.550 |
| R3 | 594 | 0 | 0 | 10.720 / 10.912 | 3 | 0 | 2 | 21.090 / 20.962 |
| R3-cal | 8 | 0 | 16,093 | 47.882 / 49.932 | 0 | 0 | 8 | 24.603 / 24.446 |
| R3-F16 | 45 | 9 | 0 | 10.983 / 11.278 | 0 | 0 | 0 | 18.275 / 18.227 |
| R3-F16-cal | 0 | 0 | 16,237 | 49.232 / 51.036 | 0 | 0 | 0 | 18.246 / 18.177 |
| auto | 0 | 0 | — | 10.593 / 10.598 | 0 | 0 | — | 17.353 / 17.379 |

**G1 routing.** Neither fixed gate fired. R3-cal replayed 16,093/16,384 rows (98.22%) and missed 8 flips. R3-F16-cal replayed 16,237/16,384 (99.10%). It matched every decision but ran slower than strict FP32. Search found the projection and router in 9 forwards (101.891 ms). Promoting 0.780% of GEMM FLOPs to FP32 gave a 3.43× / 3.71× speedup over strict FP32.

**G2 recall.** Start with stock FP16 for simplicity. It matched all 160 development and 96 measured decisions. Fixed R3-F16 won the first request among the ordinary alternatives above. Neither FP16 gate replayed a row. The calibrated gate's 0.10 / 0.15 ms advantage over stock mixes within-run drift with a different execution path. The gates cast to FP32 before argmax while stock takes argmax in FP16. Replay cannot explain the difference. On BF16, R3-cal matched every decision after replaying 8/96 rows and beat TF32.

G2 search took 18 forwards (410.108 ms) and promoted only the query-key score product `@matmul_6` (0.00131% of GEMM FLOPs). Every `auto` sample beat every stock FP16 sample on both the host and CUDA event clocks in both orders. The saving per batch was small enough that recovering setup took hundreds of requests.

#### Payback by alternative

Total time is one measured setup plus the number of batches times the warm host median. The first request counts one batch. Totals exclude loading, data generation, compilation, transfers, warmup and deployment validation. Both orders reuse the same fit. Stock and fixed full-row gates have zero setup.

**Conventional** payback divides discovery time by the saving per batch and rounds up, giving the rival free setup. A nonpositive saving means no finite crossing (∞). A missing repair has no measured crossing (—). **Charged** payback subtracts each rival's measured setup from discovery time and takes the last crossing across all qualifying ordinary alternatives. Use unrounded times for both calculations.

| Workload and comparison | Saved ms per batch | Batches | Block ranges |
|---|---:|---:|---:|
| G1 vs strict FP32, both calculations | 25.707 / 28.711 | **4 / 4** | 4–5 / 4–4 |
| G2 vs stock FP16 alone | 0.993 / 0.951 | **413 / 432** | 292–546 / 290–625 |
| G2 vs all qualifying ordinary alternatives, charged (fixed R3-F16 last) | 0.923 / 0.849 | **445 / 484** | 276–775 / 335–913 |
| G2 vs fastest steady R3-F16-cal, conventional | 0.893 / 0.799 | **459 / 514** | 295–623 / 345–973 |

On G2, R3-F16-cal had the lowest steady median among qualifying ordinary alternatives. Charging its 65.858 ms calibration cost made fixed R3-F16 the last alternative to beat.

For each named rival, compare all 100 pairs of medians from ten consecutive blocks of ten host calls per policy, holding setup fixed. All crossings in these ranges were finite. The charged row shows the fixed gate's range. Pairs reuse blocks and cannot estimate probabilities.

- **G1.** At batch 4 the primary order saved just 0.938 ms in total. Budget 5 batches to cover the observed range.
- **G2.** With setup charged, the orders disagree on the winner at batches 445–483. At batch 500 the median projection saves only 51.3 / 14.2 ms against fixed R3-F16. Only 78 / 50 of 100 block pairs favor `auto`.

#### Known operations

The comparisons above assume the sensitive site is unknown. If you already have either of these hand-picked repairs, compare directly. Both matched every measured decision with zero search cost.

| Existing repair | Host ms | Batches for auto to pay back |
|---|---:|---:|
| G1 SP-static (projection and router) | 10.522 / 10.651 | ∞ / 1,898 |
| G2 read | 17.573 / 17.512 | 1,858 / 3,085 |

On G1, `auto` was slower in primary order. Against G2's `read`, 11 reverse-order block pairs never paid back.

### One NVIDIA L4

**Earlier study with TF32 but no FP16 or full-row replay.** TF32 left 14 disagreements on G1 and none on G2. The 44 / 45 batches below apply only to that G2 comparison. Using strict FP32 alone would give 10 batches on G2.

Cold time is wall time for search. Stock and repair times are synchronized medians in milliseconds per batch. For G1 and G2 the repair is the automatic static plan. Each reverse pass reuses the same discovery. The [scale measurements](#l4-scale) give the full policy comparison.

| Workload and order | Cold ms | Stock | Stock ms | Repair ms | Saved ms | Batches |
|---|---:|---|---:|---:|---:|---:|
| G1 primary | 250.204 | Strict FP32 | 35.591 | 10.157 | 25.434 | **10** |
| G1 reverse | 250.204 | Strict FP32 | 37.094 | 10.117 | 26.977 | **10** |
| G2 primary | 439.979 | TF32 | 26.975 | 16.918 | 10.056 | **44** |
| G2 reverse | 439.979 | TF32 | 26.744 | 16.909 | 9.835 | **45** |

Use these unrounded inputs from the earlier run with the [offline calculator](../benchmarks/payback_study.py). Arguments are discovery seconds, stock milliseconds and repair milliseconds.

```sh
python -m benchmarks.payback_study crossing 0.250203609 35.591191 10.156794   # 10
python -m benchmarks.payback_study crossing 0.439979024 26.9745255 16.918051  # 44
python -m benchmarks.payback_study crossing 0.439979024 26.7436845 16.909174  # 45
```

In this earlier run a hand-picked G2 read took 17.016 ms in primary order and 16.875 ms in reverse, beating the discovered plan in reverse. The value of search here is finding an unknown site.

For a sensitivity check, split each 100-call series into ten consecutive blocks and compare all pairs of stock and repair block medians. With discovery cost fixed, G1 crossed at 10–11 batches in primary order and 10 in reverse. G2 crossed at 42–47 and 42–49. These ranges describe one run. They omit variation in discovery cost, inputs and hardware.

### Smaller and pretrained requests

The cold timer covered static search and gate fitting together. It also included R2 calibration for radio, retrieval, sequence and braking. Each group reuses its workload's fit. Even with free search, neither static repair nor gated replay saved time. The [smaller batch table](#smaller-batches) also covers full-capacity replay.

| Request | Cold ms | Stock | Stock ms | Static ms | Gated ms | Batches |
|---|---:|---|---:|---:|---:|---:|
| Radio discovery | 1,099.498 | FP32 | 0.146 | 0.246 | 1.134 | ∞ |
| Radio controls | 1,099.498 | FP32 | 0.144 | 0.253 | 1.188 | ∞ |
| Retrieval discovery | 457.644 | FP32 | 0.491 | 0.709 | 2.939 | ∞ |
| Retrieval controls | 457.644 | FP32 | 0.493 | 0.734 | 2.964 | ∞ |
| Retrieval repeat 1,024 | 457.644 | FP32 | 0.487 | 0.719 | 2.964 | ∞ |
| Retrieval repeat 4,096 | 457.644 | FP32 | 0.728 | 1.291 | 3.023 | ∞ |
| Sequence discovery | 11,808.034 | FP32 | 2.974 | 6.736 | 14.531 | ∞ |
| Sequence controls | 11,808.034 | FP32 | 3.100 | 6.710 | 14.343 | ∞ |
| Sequence repeat 1,024 | 11,808.034 | FP32 | 3.173 | 6.927 | 14.989 | ∞ |
| Sequence repeat 4,096 | 11,808.034 | TF32 | 3.642 | 7.477 | 15.733 | ∞ |
| Braking discovery | 417.374 | TF32 | 0.893 | 2.269 | 3.086 | ∞ |
| Braking controls | 417.374 | TF32 | 0.873 | 2.270 | 3.058 | ∞ |
| Blind fit 1,024 | 37.522 | FP32 | 0.492 | 0.739 | 2.941 | ∞ |
| Blind fresh 4,096 | 37.522 | FP32 | 0.722 | 1.303 | 2.990 | ∞ |

None of the four pretrained runs established a finite repair payback. The original explicit-cast solver failed on the first three. No native repair latency was measured for them on the L4. ViT met both requirements with existing settings. Its choices below were frozen on development data before measuring held-out latency.

| Model and batch | Cold attempt ms | Exact stock ms | Task stock ms | Repair ms | Batches |
|---|---:|---|---|---:|---:|
| MobileNetV3 Small 16 | 201.397 | FP32 6.318 | FP32 6.318 | — | — |
| DistilBERT 16 | 19.705 | TF32 6.526 | TF32 6.526 | — | — |
| DistilGPT2 16 | 20.142 | FP32 12.038 | TF32 12.003 | — | — |
| ViT-B/16 64 | Skipped | TF32 158.736 | BF16 113.379 | — | — |

### ViT-B/16 at batch 64

The preregistered test chose a compute-heavy workload before inspecting any predictions. One NVIDIA L4 ran torchvision ViT-B/16 with IMAGENET1K_V1 weights on Imagenette validation images. Each decision was the top class over all 1,000 logits. A seeded shuffle (42626) of 3,925 rows assigned the first 1,920 to development and the next 1,920 to held-out evaluation. Each stage used 30 intact batches. All 3,840 images were distinct.

**Gate A passed.** On development data, a candidate had to exceed 1.15× against both strict FP32 and TF32. BF16 reached **2.820× and 1.365×** respectively. FP16 reached **2.775× and 1.344×**.

**Gate B stopped discovery.** Search required a development failure and no other tested setting besides strict FP32 that met the same requirement. TF32 matched every reference decision. BF16 and FP16 each changed one wrong answer to a correct one, so neither caused a label loss. The study stopped at six policies and evaluated them unchanged on held-out images.

| Policy | Dev ms | Dev losses / gains | Held ms | Held losses / gains | Held mistakes |
|---|---:|---:|---:|---:|---:|
| Strict FP32 | 311.113 | 0 / 0 | 326.360 | 0 / 0 | 164 |
| TF32 | 150.620 | 0 / 0 | 158.736 | 0 / 0 | 164 |
| BF16 | 110.324 | 0 / 1 | 113.379 | 0 / 3 | 161 |
| FP16 | 112.098 | 0 / 1 | 117.774 | 0 / 0 | 164 |
| FP32 head (R1) | 110.261 | 1 / 0 | 113.433 | 0 / 0 | 164 |
| Selective head (R2) | 110.937 | 1 / 0 | 113.779 | 0 / 0 | 164 |

There were no neutral flips. TF32 matched **3,840/3,840** reference decisions. All three held-out BF16 changes became correct and belonged to one class. This sample cannot establish a general accuracy gain. Under independent sampling, zero losses in 1,920 gives a one-sided 95% upper bound of 0.156% per image. R1 matched on held-out data but had already lost a correct development answer.

Each policy received five warmups and 15 timed calls per order per stage, first in table order and then in reverse. Times pool both orders and include the synchronized decision. R2 repeats only the head at a top-two logit gap of at most 0.10. The original protocol SHA-256 was `6fe583b12eac69e0115d8fc02cf735bf45a2cede952c9fc54fb11314ccdd4fe8`.

To repeat the protocol on a local CUDA device, install matching PyTorch and torchvision builds plus pyarrow, Pillow and NumPy. The following command downloads about 449 MB into a new directory. It checks the public inputs and split digest, writes `delivery.zip` and uses the installed solver only if both gates pass. Check `results.json` inside the archive for `status` equal to `complete`.

```sh
python -m benchmarks.payback_study vision ../vit-run
```

The separate `existing`, `account` and `verify` commands analyze historical evidence directories. They require original CPU and L4 records that are outside the source distribution. The calculator and local vision run are independent of those records.

## L4 scale

**Earlier study.** See the [follow-up](#fp16-and-full-row-replay) for FP16 and full-row replay.

On one NVIDIA L4, automatic static promotion recovered all 594 G1 flips and all three G2 flips with zero new disagreements. B1 matched all synthetic targets. Primary median speedups ranged from 3.504× to 3.785× over B1 and 1.542× to 1.594× over TF32-enabled FP32. Unrepaired B0 had similar latency and different answers.

- **G1** routes 16,384 tokens through a mixture of experts. Eager search chose the projection and router in 50 forwards (0.250 s).
- **G2** queries 96 independent memories in a six-block transformer. FX chose only the score product `@matmul_6` in 18 forwards (0.440 s). That product accounts for 6,291,456 of 480,256,327,680 counted matrix FLOPs. Hand-selecting the full read costs twice that share.

The original automatic search received intact development batches without stage hints. Development and measured draws used distinct seeds. R1 promotes the head, R2 selectively recomputes it using a development threshold. SP-static here is the manual joint-stage patch. **auto** is the discovered patch. SP-gated selectively replays those joint stages. Fixed counts recovered B0 flips, New counts broken agreements. FP32 GEMM % counts deliberately promoted matrix work. Dashes mean unreported or inapplicable.

| Workload | Policy | Fixed | New | FP32 GEMM % | Wall ms | × B1 | × TF32 | Δ B0 % | Peak |
|---|---|---|---|---|---|---|---|---|---|
| G1 | B1 | 594/594 | 0 | – | 35.591 (37.094) | 1.000 (1.000) | 0.440 (0.424) | 247.474 (254.271) | 613.46 |
| G1 | B1-tf32 | 582/594 | 2 | – | 15.657 (15.746) | 2.273 (2.356) | 1.000 (1.000) | 52.862 (50.382) | 613.46 |
| G1 | B0 | 0/594 | 0 | 0.000000 | 10.243 (10.470) | 3.475 (3.543) | 1.529 (1.504) | 0.000 (0.000) | 547.58 |
| G1 | R1 | 0/594 | 0 | – | 11.120 (11.352) | 3.201 (3.268) | 1.408 (1.387) | 8.560 (8.416) | 547.58 |
| G1 | R2 | 0/594 | 0 | – | 10.591 (10.621) | 3.361 (3.492) | 1.478 (1.482) | 3.394 (1.438) | 547.58 |
| G1 | SP-static | 594/594 | 0 | 0.779692 | 10.064 (10.266) | 3.536 (3.613) | 1.556 (1.534) | -1.745 (-1.956) | 549.25 |
| G1 | auto | 594/594 | 0 | 0.779692 | 10.157 (10.117) | 3.504 (3.667) | 1.542 (1.556) | -0.840 (-3.379) | 544.78 |
| G1 | SP-gated | 594/594 | 0 | 0.078792 | 10.911 (11.221) | 3.262 (3.306) | 1.435 (1.403) | 6.525 (7.172) | 547.36 |
| G2 | B1 | 3/3 | 0 | – | 64.032 (63.502) | 1.000 (1.000) | 0.421 (0.421) | 275.314 (276.025) | 581.64 |
| G2 | B1-tf32 | 3/3 | 0 | – | 26.975 (26.744) | 2.374 (2.374) | 1.000 (1.000) | 58.108 (58.363) | 581.64 |
| G2 | B0 | 0/3 | 0 | 0.000000 | 17.061 (16.888) | 3.753 (3.760) | 1.581 (1.584) | 0.000 (0.000) | 498.26 |
| G2 | R1 | 0/3 | 1 | – | 17.025 (16.887) | 3.761 (3.760) | 1.584 (1.584) | -0.211 (-0.004) | 498.26 |
| G2 | R2 | 0/3 | 0 | – | 17.061 (16.901) | 3.753 (3.757) | 1.581 (1.582) | -0.001 (0.078) | 498.26 |
| G2 | read | 3/3 | 0 | 0.002620 | 17.016 (16.875) | 3.763 (3.763) | 1.585 (1.585) | -0.264 (-0.077) | 498.45 |
| G2 | SP-static | 3/3 | 0 | 1.386002 | 17.513 (17.363) | 3.656 (3.657) | 1.540 (1.540) | 2.648 (2.817) | 504.64 |
| G2 | auto | 3/3 | 0 | 0.001310 | 16.918 (16.909) | 3.785 (3.755) | 1.594 (1.582) | -0.837 (0.128) | 416.19 |
| G2 | SP-gated | 3/3 | 0 | 0.172951 | 17.698 (17.531) | 3.618 (3.622) | 1.524 (1.526) | 3.735 (3.810) | 500.58 |

Parentheses give a second pass with reversed execution order. Wall times are synchronized medians, speedups divide baseline time by policy time, and peak is primary allocated MiB including resident weights and inputs. TF32 permission left 14 disagreements on G1, including two new ones. Kernel selection is device-specific.

**Timing protocol.** Eager eval, gradients off, deterministic algorithms, cuDNN benchmark off and cuBLAS workspace `:4096:8`. B1 has `allow_tf32=False` for both CUDA matmul and cuDNN. B1-tf32 enables both. Each policy receives 20 warmups, 100 timed CUDA event pairs and a separate 100 host calls synchronized through completion. Both series include the decision on resident inputs and exclude discovery, scoring and transfers. Repeats on one device do not estimate between-device variation.

**Runtime gating lost the latency comparison.** G1 flagged 1,657 rows including 1,063 agreements. G2 flagged 12 including nine agreements. Both gates were slower than automatic static promotion in both orders. On G2 the gate replays more work than the single score product.

### CPU scale check

Separate, smaller CPU experiments used distinct original draws. This table is a historical functional result. The reduced smoke command above uses other shapes. S1 and S3 are original disagreements, S2 and S4 original agreements. S1/S2 were for discovery and S3/S4 were held out. B0 through Automatic SP count decision errors.

| Task | Group | Rows | B0 | R1 | R2 | B1 | Manual gate | Automatic SP | Fixed | New |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G1 | S1 | 54 | 54 | 54 | 54 | 0 | 0 | 0 | 54 | 0 |
| G1 | S2 | 1482 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| G1 | S3 | 49 | 49 | 49 | 49 | 0 | 0 | 0 | 49 | 0 |
| G1 | S4 | 1487 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| G2 | S1 | 14 | 14 | 14 | 14 | 0 | 0 | 0 | 14 | 0 |
| G2 | S2 | 146 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| G2 | S3 | 12 | 12 | 12 | 12 | 0 | 0 | 0 | 12 | 0 |
| G2 | S4 | 148 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |

The automatic CPU masks promoted 0.779692% of counted FLOPs on G1 and 0.001186% on G2. These percentages depend on shape. CPU discovery time and CUDA request latency measure different things.

## Smaller batches

All 14 L4 groups favored whole FP32 over both runtime replay modes and static repair over both replay modes. Gather selects uncertain rows on the host-visible path and runs FP32 on the compacted inputs. Capacity computes a full FP32 batch alongside AMP and selects outputs on device. It always pays for all rows. These numbers cannot isolate synchronization from launch overhead.

Flips counts B0 differences from B1. R1 fixed, R2 fixed and Static fixed count how many of those differences each method restored. Latencies are synchronized wall medians.

| Case | Group | Flips | R1 fixed | R2 fixed | Static fixed | B1 ms | B0 ms | R4 ms | Static ms | Gather ms | Capacity ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| radio | discovery | 8 | 8 | 8 | 8 | 0.146 | 0.200 | – | 0.246 | 1.134 | 0.845 |
| radio | controls | 0 | 0 | 0 | 0 | 0.144 | 0.205 | – | 0.253 | 1.188 | 0.904 |
| retrieval | discovery | 4 | 0 | 0 | 4 | 0.491 | 0.636 | – | 0.709 | 2.939 | 2.460 |
| retrieval | controls | 1 | 0 | 0 | 1 | 0.493 | 0.641 | – | 0.734 | 2.964 | 2.522 |
| retrieval | repeat1024 | 512 | 0 | 0 | 512 | 0.487 | 0.643 | – | 0.719 | 2.964 | 2.522 |
| retrieval | repeat4096 | 2048 | 0 | 0 | 2048 | 0.728 | 1.223 | – | 1.291 | 3.023 | 2.683 |
| sequence | discovery | 1 | 1 | 1 | 1 | 2.974 | 6.095 | – | 6.736 | 14.531 | 14.196 |
| sequence | controls | 0 | 0 | 0 | 0 | 3.100 | 6.085 | – | 6.710 | 14.343 | 13.914 |
| sequence | repeat1024 | 128 | 128 | 128 | 128 | 3.173 | 6.150 | – | 6.927 | 14.989 | 14.605 |
| sequence | repeat4096 | 512 | 512 | 512 | 512 | 3.766 | 6.690 | – | 7.477 | 15.733 | 15.359 |
| braking | discovery | 8 | 0 | 0 | 8 | 0.944 | 1.404 | – | 2.269 | 3.086 | 2.746 |
| braking | controls | 0 | 0 | 0 | 0 | 0.946 | 1.403 | – | 2.270 | 3.058 | 2.739 |
| blind | fit1024 | 14 | 0 | 0 | 14 | 0.492 | 0.656 | 2.020 | 0.739 | 2.941 | 2.489 |
| blind | fresh4096 | 48 | 0 | 0 | 48 | 0.722 | 1.213 | 2.415 | 1.303 | 2.990 | 2.650 |

Discovery and controls here come from development. The 1,024 and 4,096 repeat batches tile eight examples each. They measure batch cost. They cannot estimate failure rates. On 4,096 fresh retrieval queries, R4 repeated 906 rows and the learned gate flagged 890. Both restored all 48 flips, including three changes that had helped task accuracy.

## Pretrained models

The [protocol](../workloads/pretrained_unselected.md) selected three public deployments before observing mixed precision outcomes. This convenience sample covers Imagenette top-1 classification, SST-2 sentiment and the first BPE token of the withheld LAMBADA word. It cannot estimate a population failure rate. All 896 held-out rows remain in the denominator. Thirty-two BF16 flips occurred on both devices. FP32 decisions agreed across devices.

| Held out | N | CPU flips | Shared | L4 flips | 95% flip range % | Lost | 95% loss range % | Gained | Neutral | CPU B0 ÷ B1 | L4 B0 ÷ B1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MobileNetV3 Small | 512 | 27 | 26 | 26 | 3.49–7.34 | 7 | 0.66–2.79 | 8 | 11 | 5.48× | 1.64× |
| DistilBERT | 256 | 0 | 0 | 0 | 0.00–1.48 | 0 | 0.00–1.48 | 0 | 0 | 4.96× | 1.40× |
| DistilGPT2 | 128 | 9 | 6 | 11 | 4.87–14.73 | 0 | 0.00–2.91 | 0 | 11 | 84.94× | 1.29× |

Lost, gained and neutral refer to L4 label correctness relative to B1. Intervals are 95% Wilson ranges under a row-independence approximation. Ratios above one favor strict FP32. CPU ratios use the original scored held-out batch medians, L4 ratios the synchronized timing sweep, each at batch 16. Software and measurement protocols differ. Avoid dividing the CPU and GPU times to infer a hardware speedup.

The distributed protocol removes machine and study labels from the original. The loader verifies the distributed copy. The original pre-measurement SHA-256 was `98baaaba346afb7aadee0253f314b94edbcd04fd612ee6461f9160bf1569eac6`. Sampling, model choices, row ranges and scoring are unchanged.

### CPU results

Python 3.12.12, torch 2.8.0+cpu, four threads. The frozen native AMP solver saw the first two requests per model (16 rows from each development split). SP_fast is its unpatched endpoint. SP is the returned program. F16 uses FP16 autocast. R1 promotes the head. At a top-two gap of at most 0.10, R2 repeats the head and R3 repeats the whole row.

Miss counts label errors, Flip counts differences from B1, and Loss, Gain and Other partition those flips by changes in correctness. Δ miss compares label errors to B1. Fixed and New compare disagreements to B0. B0 lost and gained count changes in label correctness relative to B0. The last two columns are Wilson intervals in percent.

#### MobileNetV3 Small

| Policy | N | Miss | Flip | Loss | Gain | Other | Δ miss | Fixed | New | B0 lost | B0 gained | Flip 95% (%) | Loss 95% (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 512 | 118 | 27 | 7 | 9 | 11 | -2 | 0 | 0 | 0 | 0 | 3.65–7.56 | 0.66–2.79 |
| R1 | 512 | 119 | 28 | 8 | 9 | 11 | -1 | 0 | 1 | 1 | 0 | 3.81–7.79 | 0.79–3.05 |
| R2 | 512 | 119 | 28 | 8 | 9 | 11 | -1 | 0 | 1 | 1 | 0 | 3.81–7.79 | 0.79–3.05 |
| R3 | 512 | 120 | 16 | 4 | 4 | 8 | 0 | 11 | 0 | 5 | 3 | 1.93–5.02 | 0.30–1.99 |
| B1 | 512 | 120 | 0 | 0 | 0 | 0 | 0 | 27 | 0 | 9 | 7 | 0.00–0.74 | 0.00–0.74 |
| F16 | 512 | 120 | 2 | 1 | 1 | 0 | 0 | 25 | 0 | 8 | 6 | 0.11–1.41 | 0.03–1.10 |
| SP_fast | 512 | 118 | 27 | 7 | 9 | 11 | -2 | 0 | 0 | 0 | 0 | 3.65–7.56 | 0.66–2.79 |
| SP | 512 | 119 | 3 | 0 | 1 | 2 | -1 | 24 | 0 | 8 | 7 | 0.20–1.71 | 0.00–0.74 |

Four convolutions accounted for 11.809394% of counted work. SP restored 24 flips, removed seven label losses and gave up eight gains. B0 had the fewest label errors.

#### DistilBERT

| Policy | N | Miss | Flip | Loss | Gain | Other | Δ miss | Fixed | New | B0 lost | B0 gained | Flip 95% (%) | Loss 95% (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 256 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00–1.48 | 0.00–1.48 |
| R1 | 256 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00–1.48 | 0.00–1.48 |
| R2 | 256 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00–1.48 | 0.00–1.48 |
| R3 | 256 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00–1.48 | 0.00–1.48 |
| B1 | 256 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00–1.48 | 0.00–1.48 |
| F16 | 256 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00–1.48 | 0.00–1.48 |
| SP_fast | 256 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00–1.48 | 0.00–1.48 |
| SP | 256 | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00–1.48 | 0.00–1.48 |

No promotion was needed. All policies agreed on all 256 decisions.

#### DistilGPT2

| Policy | N | Miss | Flip | Loss | Gain | Other | Δ miss | Fixed | New | B0 lost | B0 gained | Flip 95% (%) | Loss 95% (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 128 | 114 | 9 | 1 | 0 | 8 | 1 | 0 | 0 | 0 | 0 | 3.74–12.82 | 0.14–4.29 |
| R1 | 128 | 113 | 3 | 0 | 0 | 3 | 0 | 7 | 1 | 0 | 1 | 0.80–6.66 | 0.00–2.91 |
| R2 | 128 | 113 | 4 | 0 | 0 | 4 | 0 | 6 | 1 | 0 | 1 | 1.22–7.76 | 0.00–2.91 |
| R3 | 128 | 113 | 1 | 0 | 0 | 1 | 0 | 8 | 0 | 0 | 1 | 0.14–4.29 | 0.00–2.91 |
| B1 | 128 | 113 | 0 | 0 | 0 | 0 | 0 | 9 | 0 | 0 | 1 | 0.00–2.91 | 0.00–2.91 |
| F16 | 128 | 113 | 2 | 0 | 0 | 2 | 0 | 7 | 0 | 0 | 1 | 0.43–5.52 | 0.00–2.91 |
| SP_fast | 128 | 114 | 9 | 1 | 0 | 8 | 1 | 0 | 0 | 0 | 0 | 3.74–12.82 | 0.14–4.29 |
| SP | 0/128 | — | — | — | — | — | — | — | — | — | — | — | — |

The frozen search hit its 180-second CPU deadline during a redundant empty-mask replay. No repair was scored. The current implementation reuses the observed empty endpoint. A shorter search does not establish a held-out repair.

### L4 results

The earlier explicit-cast solver produced no usable plan on these three deployments. There is no L4 native AMP repair score for this pack. B1 beat B0 on median latency on each model. F16 flipped two, zero and two decisions respectively. CPU and CUDA BF16 do not reliably flip the same rows.

Worse, Better and Equal cost flips partition disagreements with B1. Cost is total label errors. Lost B0 counts lost label successes. Flags count selected rows and Control flags restrict those to original agreements. Latency columns are milliseconds, with median, p95 and interquartile range in that order.

#### MobileNetV3 Small

| Group | Method | N | Flips | Fixed | New on controls | Worse | Better | Equal cost flips | Lost B0 | Cost | Flags | Control flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| heldout | B1 | 512 | 0 | 26 | 0/486 | 0 | 0 | 0 | 8 | 120 | – | – |
| heldout | B1-tf32 | 512 | 0 | 26 | 0/486 | 0 | 0 | 0 | 8 | 120 | – | – |
| heldout | B0 | 512 | 26 | 0 | 0/486 | 7 | 8 | 11 | 0 | 119 | – | – |
| heldout | F16 | 512 | 2 | 24 | 0/486 | 1 | 1 | 0 | 7 | 120 | – | – |
| heldout | R1 | 512 | 26 | 0 | 0/486 | 7 | 8 | 11 | 0 | 119 | – | – |
| heldout | R2 | 512 | 26 | 0 | 0/486 | 7 | 8 | 11 | 0 | 119 | 14 | 5 |
| heldout | R3 | 512 | 17 | 9 | 0/486 | 5 | 4 | 8 | 4 | 121 | 14 | 5 |

| Group | Method | Wall median · p95 · IQR | × B1 | × TF32 | Δ B0 % | Event median · p95 · IQR | × B1 | × TF32 | Δ B0 % | Peak MiB | Extra MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| heldout | B1 | 6.3179 / 6.6076 / 0.1536 | 1.000 | 1.017 | -38.97 | 6.2613 / 6.5764 / 0.1459 | 1.000 | 1.036 | -39.52 | 660.649 | 30.844 |
| heldout | B1-tf32 | 6.4242 / 6.5809 / 0.1260 | 0.983 | 1.000 | -37.94 | 6.4891 / 6.7062 / 0.1820 | 0.965 | 1.000 | -37.32 | 660.649 | 30.844 |
| heldout | B0 | 10.3516 / 10.7245 / 0.2200 | 0.610 | 0.621 | +0.00 | 10.3526 / 10.7112 / 0.2228 | 0.605 | 0.627 | +0.00 | 645.281 | 15.476 |
| heldout | F16 | 9.0691 / 9.4023 / 0.2069 | 0.697 | 0.708 | -12.39 | 9.1085 / 9.4883 / 0.2394 | 0.687 | 0.712 | -12.02 | 645.280 | 15.475 |
| heldout | R1 | 10.4340 / 10.6636 / 0.2123 | 0.606 | 0.616 | +0.80 | 10.4792 / 10.7651 / 0.2148 | 0.598 | 0.619 | +1.22 | 645.281 | 15.476 |
| heldout | R2 | 10.6205 / 11.0635 / 0.3358 | 0.595 | 0.605 | +2.60 | 10.7218 / 11.2658 / 0.3971 | 0.584 | 0.605 | +3.57 | 645.281 | 15.476 |
| heldout | R3 | 10.7151 / 17.4150 / 6.4067 | 0.590 | 0.600 | +3.51 | 10.6568 / 17.5718 / 6.2109 | 0.588 | 0.609 | +2.94 | 645.281 | 15.476 |

#### DistilBERT

| Group | Method | N | Flips | Fixed | New on controls | Worse | Better | Equal cost flips | Lost B0 | Cost | Flags | Control flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| heldout | B1 | 256 | 0 | 0 | 0/256 | 0 | 0 | 0 | 0 | 24 | – | – |
| heldout | B1-tf32 | 256 | 0 | 0 | 0/256 | 0 | 0 | 0 | 0 | 24 | – | – |
| heldout | B0 | 256 | 0 | 0 | 0/256 | 0 | 0 | 0 | 0 | 24 | – | – |
| heldout | F16 | 256 | 0 | 0 | 0/256 | 0 | 0 | 0 | 0 | 24 | – | – |
| heldout | R1 | 256 | 0 | 0 | 0/256 | 0 | 0 | 0 | 0 | 24 | – | – |
| heldout | R2 | 256 | 0 | 0 | 0/256 | 0 | 0 | 0 | 0 | 24 | 1 | 1 |
| heldout | R3 | 256 | 0 | 0 | 0/256 | 0 | 0 | 0 | 0 | 24 | 1 | 1 |

| Group | Method | Wall median · p95 · IQR | × B1 | × TF32 | Δ B0 % | Event median · p95 · IQR | × B1 | × TF32 | Δ B0 % | Peak MiB | Extra MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| heldout | B1 | 6.7944 / 7.0206 / 0.0849 | 1.000 | 0.960 | -28.69 | 6.6683 / 6.9030 / 0.1636 | 1.000 | 0.987 | -30.49 | 306.248 | 18.000 |
| heldout | B1-tf32 | 6.5260 / 6.8108 / 0.0851 | 1.041 | 1.000 | -31.50 | 6.5787 / 6.7537 / 0.0952 | 1.014 | 1.000 | -31.43 | 306.248 | 18.000 |
| heldout | B0 | 9.5275 / 9.8549 / 0.2399 | 0.713 | 0.685 | +0.00 | 9.5939 / 9.8493 / 0.1731 | 0.695 | 0.686 | +0.00 | 388.831 | 100.583 |
| heldout | F16 | 9.2676 / 9.5922 / 0.1140 | 0.733 | 0.704 | -2.73 | 9.3777 / 9.5841 / 0.2063 | 0.711 | 0.702 | -2.25 | 388.831 | 100.583 |
| heldout | R1 | 9.4942 / 9.7349 / 0.1771 | 0.716 | 0.687 | -0.35 | 9.5913 / 10.1772 / 0.2547 | 0.695 | 0.686 | -0.03 | 388.831 | 100.583 |
| heldout | R2 | 9.6975 / 10.2483 / 0.2124 | 0.701 | 0.673 | +1.78 | 9.7618 / 10.2963 / 0.2598 | 0.683 | 0.674 | +1.75 | 388.831 | 100.583 |
| heldout | R3 | 9.6698 / 15.9565 / 0.1959 | 0.703 | 0.675 | +1.49 | 9.7265 / 16.0230 / 0.2207 | 0.686 | 0.676 | +1.38 | 388.831 | 100.583 |

#### DistilGPT2

| Group | Method | N | Flips | Fixed | New on controls | Worse | Better | Equal cost flips | Lost B0 | Cost | Flags | Control flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| heldout | B1 | 128 | 0 | 11 | 0/117 | 0 | 0 | 0 | 0 | 113 | – | – |
| heldout | B1-tf32 | 128 | 1 | 11 | 1/117 | 0 | 0 | 1 | 0 | 113 | – | – |
| heldout | B0 | 128 | 11 | 0 | 0/117 | 0 | 0 | 11 | 0 | 113 | – | – |
| heldout | F16 | 128 | 2 | 10 | 1/117 | 0 | 0 | 2 | 0 | 113 | – | – |
| heldout | R1 | 128 | 2 | 11 | 2/117 | 0 | 0 | 2 | 0 | 113 | – | – |
| heldout | R2 | 128 | 1 | 11 | 1/117 | 0 | 0 | 1 | 0 | 113 | 20 | 9 |
| heldout | R3 | 128 | 0 | 11 | 0/117 | 0 | 0 | 0 | 0 | 113 | 20 | 9 |

| Group | Method | Wall median · p95 · IQR | × B1 | × TF32 | Δ B0 % | Event median · p95 · IQR | × B1 | × TF32 | Δ B0 % | Peak MiB | Extra MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| heldout | B1 | 12.0383 / 13.0413 / 0.7203 | 1.000 | 0.997 | -22.20 | 11.4483 / 12.4686 / 0.7921 | 1.000 | 0.984 | -16.40 | 388.238 | 36.813 |
| heldout | B1-tf32 | 12.0033 / 12.9831 / 0.8153 | 1.003 | 1.000 | -22.43 | 11.2671 / 12.2360 / 0.8264 | 1.016 | 1.000 | -17.73 | 388.238 | 36.813 |
| heldout | B0 | 15.4736 / 16.4273 / 0.7615 | 0.778 | 0.776 | +0.00 | 13.6950 / 14.6095 / 0.7665 | 0.836 | 0.823 | +0.00 | 516.271 | 164.846 |
| heldout | F16 | 14.8434 / 15.6625 / 0.6921 | 0.811 | 0.809 | -4.07 | 13.4395 / 14.4992 / 0.8023 | 0.852 | 0.838 | -1.87 | 516.271 | 164.846 |
| heldout | R1 | 14.3134 / 15.4101 / 0.7076 | 0.841 | 0.839 | -7.50 | 13.4584 / 14.4718 / 0.7099 | 0.851 | 0.837 | -1.73 | 462.440 | 111.016 |
| heldout | R2 | 16.2333 / 17.4961 / 0.8330 | 0.742 | 0.739 | +4.91 | 15.9898 / 17.2132 / 0.7813 | 0.716 | 0.705 | +16.76 | 516.271 | 164.846 |
| heldout | R3 | 27.4797 / 28.4458 / 0.9392 | 0.438 | 0.437 | +77.59 | 27.1852 / 28.2883 / 0.8358 | 0.421 | 0.414 | +98.50 | 516.271 | 164.846 |

## Retrieval under shift

The [study](../benchmarks/conditioning_study.py) runs CPU BF16 autocast with one thread, Python 3.14.6 and PyTorch 2.16.0+cpu. It fits once on 1,024 synthetic queries (13 flips, 1,011 agreements) from index seed 9831 and query seed 384. It freezes the configuration and tests 4,097 fresh queries per index across seeds 9831, 101, 102, 103 and 104. The original index is shared for one batch. Cancellation attenuates the projection row space at seven strengths and adds a near-null batch. Those draws reuse noise, so the rows are correlated. Gaussian queries use seed 2026.

R4 is an independent solution to the original retrieval task, written without the Switchpoint approach. It watches both router and reranking margins and uses the ratio of input norm to projected norm. SP-gated monitors score gaps. SP-cond also monitors amplification before normalization, relative to its calibration median. All three can rerun selected rows from the original input in FP32.

Each method column gives **rows replayed / final disagreements** against full-batch FP32. Replay counts measure how often a method intervenes. They omit monitoring cost.

| Version | Draw | Rows | B0 flips | SP-gated | SP-cond | R4 |
|---|---|---:|---:|---:|---:|---:|
| Frozen | Unseen | 20,485 | 247 | 4,525 / 0 | 2,651 / 0 | 4,614 / 0 |
| Frozen | Cancellation | 9,216 | 2,814 | 3,369 / 1,466 | 6,985 / 0 | 7,777 / 0 |
| Frozen | Gaussian | 10,240 | 302 | 3,695 / 0 | 2,237 / 3 | 4,723 / 0 |
| Current | Unseen | 20,485 | 247 | 4,340 / 0 | 2,641 / 0 | 4,614 / 0 |
| Current | Cancellation | 9,216 | 2,814 | 3,328 / 1,476 | 6,988 / 0 | 7,777 / 0 |
| Current | Gaussian | 10,240 | 302 | 3,657 / 0 | 2,261 / 0 | 4,723 / 0 |

Run `python -m benchmarks.conditioning_study` from the repository root to reproduce the **Current** rows. The **Frozen** rows record the same draws before the margin changes. That earlier implementation is outside this source distribution.

**How the gate selects rows.** On a monitored path SP-cond halves the score scale, multiplies by twice BF16 epsilon, applies a fitted minimum and then widens the band by the conditioning gain. A small gap can trigger replay even when the unpatched decision was correct. On the current cancellation draw, SP-cond replayed 6,988 of 9,216 rows to finish with zero disagreements.

**Why errors remain possible.** A later ranking can change even when the first decision agrees. The current margin calculation bounds the score range using the closest boundary and accounts for local magnitude at low precision. The revised run revisits known samples, so zero disagreements here cannot guarantee agreement on new inputs. Recasting already-rounded scores to FP32 can hide upstream precision loss.

**Supported paths.** The experimental [conditioning module](../src/switchpoint/conditioning.py) matches a direct `nn.Linear`, functional linear or matrix product with a frozen right operand feeding last-axis L2 normalization, single-axis LayerNorm or RMSNorm. Explicit division by the same vector's keepdim L2 norm can include a minimum clamp. An intervening activation, residual, separate bias add or norm plus epsilon breaks that match. Use immutable weights and independent, batch-first rows. Padding can trigger a whole row. Equivalence under scaling was observed for powers of two (0.25, 1, 4 and 16) on the frozen study. Other scalings can change rounding.

For matrices with both dimensions at most 128 the projection norm uses a scaled FP64 calculation. Larger matrices use a deterministic single power step, which can underestimate the norm. For an unchanged bias-free projection the common factor cancels against its fitted median. Refit after weight changes. Neither monitor certifies a decision.
