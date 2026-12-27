Promoting less than 1% of matrix FLOPs to FP32 inside PyTorch autocast recovered every observed BF16 flip on two synthetic NVIDIA L4 workloads. On a two-row CPU quickstart, Switchpoint also exports a standalone single-row PyTorch reproducer.

On G1 routing (16,384 rows), BF16 flipped 594 decisions, stock FP16 flipped 45, and calibrated full-row replay reran 98.22% to 99.10% of rows. Automatic repair ran 3.43 to 3.71 times as fast as strict FP32 and paid back its 101.891 ms search in 4 batches (budget 5).

On G2 recall, stock FP16 matched every measured FP32 decision with zero search cost; alongside updated search and setup timings, payback spanned 413 to 514 batches across three comparisons, up from 44 to 45 in an earlier TF32-only study.

Static repair slowed all 14 smaller L4 groups, and none of four pretrained cases showed finite payback: strict FP32 beat BF16 at batch 16, ViT-B/16 stopped before discovery, and MobileNetV3 CPU repair cut flips from 27 to 3 while raising label errors from 118 to 119. Offline, `SP-cond` recovered all 247 unseen flips at 12.89% replay against 22.52% for `R4`.
