# Derivations — use as a guide for your own handwritten PDF

Let S be the square image side (multiple of 16), B batch size, FP32 = 4 bytes, 2 FLOPs/MAC. No BN is specified in the architecture table. We count semantic floating-point arithmetic: convolution and linear MACs, bias additions, average pooling sums/division; max and ReLU comparisons excluded. These conventions are also used by the shape reference in the code.

## 1. FLOPs and parameter count

A convolution has K² C_in C_out parameters and 2 B H_out W_out K² C_in C_out FLOPs. The output activations and parameter counts:

| Layer | Output elements | Parameters | FLOPs |
|---|---:|---:|---:|
| Conv7 s2 | 8 BS² | 4704 | 2352 BS² |
| MaxPool | 2 BS² | 0 | 0 (comparisons) |
| Conv5 | 4 BS² | 51200 | 6400 BS² |
| Conv3 s2 | 2 BS² | 73728 | 2304 BS² |
| Conv1 | 4 BS² | 32768 | 1024 BS² |
| Conv3 s2 | BS² | 589824 | 4608 BS² |
| Conv1 | 2 BS² | 131072 | 1024 BS² |
| GlobalAvgPool | 512 B | 0 | 2 BS² |
| Linear 512→256 | 256 B | 131328 | 262400 B |
| Linear 256→100 | 100 B | 25700 | 51300 B |

Total parameters P = 1,040,324. Thus **F(S,B) = 17,714 BS² + 313,700 B**.

## 2. Memory
The caller keeps the original input of 3 BS² elements. Convolutions and pooling allocate their outputs before releasing the previous activation. ReLU is in-place; flatten is a view. Peak among the ideal live tensors occurs at the first pool: original input 3 BS², conv1 output 8 BS², pool output 2 BS². During the first conv the input is counted only once. Subsequent pairs are smaller; the head has fewer elements for S≥32. Parameters remain resident. Thus **M(S,B) = 4,161,296 + 52 BS² bytes**. This excludes hidden pool indices, workspace, allocator rounding and other temporaries, so compare to measured max_memory_allocated as a lower-bound model. OOM can occur even below total VRAM.

## 3. Logical bytes moved
For an out-of-place layer with input X elements, output Y elements, W parameters, ideal traffic Q = 4(X+Y+W). In-place ReLU reads and writes its Y elements, Q=8Y. Flatten is a view. No claim that Q equals actual DRAM traffic. Table below expresses every operator's cost as a triple (a,b,c) representing a BS² + b B + c; use this for the explicit latency formula.

| Operator | F coefficients (a,b,c) | Q coefficients (a,b,c) |
|---|---|---|
| conv1 | (2352, 0, 0) | (44, 0, 18816) |
| relu1 | (0, 0, 0) | (64, 0, 0) |
| maxpool | (0, 0, 0) | (40, 0, 0) |
| conv2 | (6400, 0, 0) | (24, 0, 204800) |
| relu2 | (0, 0, 0) | (32, 0, 0) |
| conv3 | (2304, 0, 0) | (24, 0, 294912) |
| relu3 | (0, 0, 0) | (16, 0, 0) |
| conv4 | (1024, 0, 0) | (24, 0, 131072) |
| relu4 | (0, 0, 0) | (32, 0, 0) |
| conv5 | (4608, 0, 0) | (20, 0, 2359296) |
| relu5 | (0, 0, 0) | (8, 0, 0) |
| conv6 | (1024, 0, 0) | (12, 0, 524288) |
| relu6 | (0, 0, 0) | (16, 0, 0) |
| avgpool | (2, 0, 0) | (8, 2048, 0) |
| fc1 | (0, 262400, 0) | (0, 3072, 525312) |
| relu7 | (0, 0, 0) | (0, 2048, 0) |
| fc2 | (0, 51300, 0) | (0, 1424, 102800) |

Summing the Q column gives **Q(S,B)=364 BS² + 8,592 B + 4,161,296 bytes**.

## 4. Latency
Use a per-operator roofline: t_i = max(t_launch, F_i/R, Q_i/W). R is effective arithmetic throughput (FLOP/s), W effective bandwidth (byte/s), t_launch is the effective floor (s). With the 17 rows of the table, **L(S,B;θ) = Σ_i max(t_launch, (a_i BS² + b_i B + c_i)/R, (d_i BS² + e_i B + g_i)/W)**. Assumes sequential execution, approximate overlap of computation and traffic within each operator, constant effective rates, fixed launch floor; no extra layout transforms or workspace traffic. Each term is launch-, compute- or memory-dominated according to its maximum; the network label is the regime contributing the largest sum of modeled time. Fit positive θ on only the base grid by minimizing Σ(log L - log measured latency)². Unseen-coordinate validation points are not used in fitting.

## 5. Energy
**E(S,B;θ_E)=P₀ L(S,B;θ)+ε_F(17,714 BS²+313,700 B)+ε_Q(364 BS²+8,592 B+4,161,296)**, where P₀ is effective power (W), ε_F is J/FLOP, ε_Q is J/byte. Nonnegative coefficients are calibrated using only base points with valid energy readings; relative residuals weighted by 1/E_meas. The measured target is whole-GPU energy per forward from NVML repeated-forward blocks, with no idle subtraction. Coefficients need not equal physical hardware constants: F and Q are correlated, and activity, frequency, temperature and power may vary. Discuss identifiability and extrapolation using the real results.

Handwrite these derivations, including the assumptions, check sums, and scan them to `hw1_handwritten.pdf`. The Markdown guide is not a substitute for handwritten work.
