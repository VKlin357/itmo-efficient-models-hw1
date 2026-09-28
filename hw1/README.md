# HW1 — Analytical performance model of a small CNN

**Status:** 132/132 actual GPU measurements, independent numerical consistency checks passed. Handwritten derivation PDF still required before submission; see DERIVATIONS.md.

## Hardware and reproduction

- GPU: NVIDIA GeForce RTX 4090, 23.52 GiB visible memory; driver 595.112.13.
- PyTorch 2.8.0+cu128; CUDA 12.8; cuDNN 91002; Python 3.12.3.
- FP32, TF32 disabled, cuDNN benchmark disabled. One GPU; no mixing of hardware. The RTX 4090 exceeds the ≤16 GB hardware guidance in the assignment; results apply to the actual GPU and not a T4/P100.
- Run in a CUDA-compatible Python virtual environment:

```bash
python -m pip install -r requirements.txt
python smoke_test.py
python measure.py
python calibrate.py
python review_analysis.py
```

The published hardware metadata omits the private device UUID. For a fresh reproduction use `measure.py` without `--resume`; the latter requires identical original metadata. No real images or training are used. See `assignment.md` for the supplied requirements and `DERIVATIONS.md` for the analytic derivation.

## Method

The CNN follows the layer table (no BatchNorm is listed; none added). Convolutions use bias=False, padding=k//2, and in-place ReLU. The head uses global average pooling and two linear layers. Input tensors are random FP32. We count two FLOPs per MAC, linear bias additions and average pooling arithmetic, but exclude comparisons from FLOPs. The theoretical functions are:

- F(S,B) = 17714 BS² + 313700 B FLOPs.
- M(S,B) = 4161296 + 52 BS² bytes (ideal live tensors; no workspace or hidden temporaries).
- Q(S,B) = 364 BS² + 8592 B + 4161296 logical bytes.
- L = sum over operators of max(launch floor, FLOPs/effective compute rate, logical bytes/effective bandwidth).
- E = effective baseline power × predicted latency + effective energy/FLOP × F + effective energy/byte × Q.

Calibration uses only 63 base-grid points (S=[32, 64, 128, 224, 256, 384, 512], B=[1, 2, 4, 8, 16, 32, 64, 128, 256]). The 69 points containing an additional coordinate (S=[80, 272, 352, 400], B=[29, 56, 179]) are held out. Latency uses 15 synchronized wall-clock trials after 5 warmups. Energy is measured on the entire GPU using nvml_total_energy, over repeated-forward blocks of at least 3 s, amortized per forward. The idle power is not subtracted. Only training data are used to estimate theta.

## Results

| Quantity | Calibration MAPE | Held-out MAPE | Held-out signed bias |
|---|---:|---:|---:|
| FLOPs | 0.00% | 0.00% | +0.00% |
| Memory | 47.99% | 38.72% | -38.72% |
| Latency | 9.21% | 9.29% | +3.02% |
| Energy | 11.26% | 10.58% | -0.69% |

![FLOPs](results/figures/flops.png)
![Memory](results/figures/memory.png)
![Latency](results/figures/latency.png)
![Energy](results/figures/energy.png)

Worst absolute relative residual among held-out points (memory in bytes, latency in seconds, energy in joules):

| Quantity | S | B | Measured | Predicted | Signed error |
|---|---:|---:|---:|---:|---:|
| Memory | 80 | 2 | 3.20164e+07 | 4.8269e+06 | -84.92% |
| Latency | 272 | 64 | 0.00641336 | 0.00357969 | -44.18% |
| Energy | 272 | 64 | 2.44085 | 1.57826 | -35.34% |

## Discussion

FLOP agreement verifies the semantic arithmetic against tensor-shape accounting, not hardware instruction counts. The held-out latency and energy errors are close to calibration errors; this supports generalization within this grid, not arbitrary extrapolation or transfer across GPUs. Memory is materially less accurate: the analytical expression counts ideal live tensors but excludes hidden temporary buffers and cuDNN workspace. As a sensitivity analysis (not a fitted model and not a replacement for the primary formula), an int64 max-pooling index tensor of 2 BS² elements would add 16 BS² bytes. Including that term gives held-out MAPE 21.79% vs 38.72% for the original expression. This checks one plausible accounting mechanism; actual allocation traces are needed to establish whether it explains the difference. The primary metric above remains unchanged.

The fitted roofline labels held-out points as launch-dominated (23), memory-dominated (46) and compute-dominated (0). These are model-based assignments, not hardware-counter evidence. A transition into a regime with no assigned points is not established by this experiment. Kernel choices, occupancy, caching, layout transforms and overlapping operations can explain discrepancies but are not individually identified. The fitted coefficients are effective rates rather than physical measurements; the original report provides conditioning diagnostics. Whole-device NVML readings are temporally coarse and include baseline/background energy, especially important for short forwards. Energy uses predicted, not observed, validation latency.

All 132 configurations fit the actual GPU. Consequently the OOM boundary was not validated against positive OOM examples; the analytic memory prediction is a lower bound and total VRAM is not the same as available allocator capacity. A smaller GPU may show OOM, but that is not claimed as an observed outcome. The hardware choice and lack of an observed compute-bound transition limit the conclusions.

![Regimes](results/figures/regimes.png)
![OOM](results/figures/oom_full_boundary.png)

The full capacity curve is extrapolated beyond the tested batch-size range, rather than a measured OOM threshold. Maximum observed peak allocation was 4.26 GiB.

![Memory sensitivity](results/figures/memory_sensitivity.png)

The pooling-index hypothesis is a post-hoc diagnostic on the existing data, not a new independently validated primary model.

## Artifacts

- `results/measurements.csv`: raw measurements; `results/predictions.csv`: model predictions and regime labels.
- `results/theta.json`: fitted parameters; `results/metrics.json`: original metrics; `results/independent_validation.json`: independent recomputation and sensitivity analysis.
- `results/REPORT.md`: original generated report; `results/figures/`: original measured/predicted plots and two supplementary diagnostics generated by `review_analysis.py`.
- `models.py`, `equations.py`, `measure.py`, `calibrate.py`, `smoke_test.py`: reproducible implementation.
- `DERIVATIONS.md`: mathematical guide; `hw1_handwritten.pdf`: missing — must be added by the student.
