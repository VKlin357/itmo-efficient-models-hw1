# Experimental results



GPU: NVIDIA GeForce RTX 4090; PyTorch 2.8.0+cu128; CUDA 12.8; cuDNN 91002; driver 595.112.13. FP32, TF32 disabled.



Grid: 132, statuses: {'OK': 132}. Training: 63 base points before exclusions; validation: 69 additional-coordinate points before exclusions.



| Quantity | Train MAPE | Held-out MAPE | Held-out n |
|---|---:|---:|---:|
| flops_observed | 0.00% | 0.00% | 69 |
| memory_bytes | 47.99% | 38.72% | 69 |
| latency_s | 9.21% | 9.29% | 69 |
| energy_j | 11.26% | 10.58% | 69 |

## Discussion
The fitted roofline assigns validation points to the following dominant regimes: {'launch': {'n': 23, 'MAPE_pct': 6.706769847771222, 'median_APE_pct': 6.957541085923924, 'RMSE': 2.8916887857930547e-05, 'bias_pct': 1.286090603231801}, 'memory': {'n': 46, 'MAPE_pct': 10.585688725470979, 'median_APE_pct': 6.407941191479677, 'RMSE': 0.0007827534155544208, 'bias_pct': 3.87983446913918}}. These assignments are model-based, not hardware-counter measurements. If a regime is absent, the grid did not establish it; no transition is claimed without evidence.
Observed OOM comparison: {'observed': 0, 'predicted_lower_bound_exceeds_capacity': 0, 'both': 0, 'observed_only': 0, 'predicted_only': 0}. Analytical live memory excludes cuDNN workspace and allocation rounding, so it is a lower bound, not a promise of fitting. GPU capacity is not identical to available allocation capacity.
Latency Jacobian condition: 46.4; energy design condition: 298. Large values imply weakly identifiable physical coefficients. Treat them as effective fitting parameters rather than measured hardware specifications.
The per-layer roofline ignores layout transformations, kernel choice changes, caching, occupancy, and overlap. Abrupt residual changes can be caused by cuDNN heuristics, but profiling is needed to establish causality. Whole-GPU energy includes idle/background power; NVML temporal resolution and repeated-forward batching can bias small cases. Energy model uses the fitted latency, not measured validation latency.
FLOPs reference uses actual tensor shapes and module metadata, not GPU instruction counters. The model predicts semantic arithmetic; actual kernels can perform different numbers of operations.

See `figures/` and `metrics.json` for measured/predicted curves, parity, residuals, OOM, and regime breakdown.
