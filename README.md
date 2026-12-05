# DeepONet observer design for a parabolic PDE–ODE system with sensor delay

This repository contains the revised numerical implementation of the observer design: a cascade of three DeepONets, a numerical reference solver, observer-error simulations, and reproducible gain-generation benchmarks. The released checkpoints use **trainable Branch and Trunk networks with tanh activations** and direct supervision of function values and spatial derivatives.

The baseline model is trained at sensor delay `D = 1` for the coefficient family

$$
\lambda(\varepsilon;\Gamma)
=\frac{4\cos(\Gamma\arccos\varepsilon)+2.4}{2},
\qquad \Gamma\in[3,9],\quad \varepsilon\in[0,1].
$$

The reported baseline evaluation uses `Gamma = 5`, which is excluded from both training and validation. The experiments establish numerical performance for the specified cases and discretizations; the finite-grid results do not certify the uniform continuous approximation assumptions of the stability theorem.

## Repository layout

```text
trunk/                         Current model, training, inference and experiment entry points
numerics/                      Reference solver, gain assembly, error dynamics and norm helpers
plotting/                      Figure-generation helpers
timing/
  original_iteration.py        Five original notebook solver definitions, retained for timing
  notebook_iterative_gains.py  Adapter for the original iterative gain calculation
output/trunk_D1/               Released checkpoints and training/evaluation records
results/                       Recorded figures, numerical summaries and timing results
```

New evaluations and simulations write to `output/trunk_D1/` and `output/trunk_refresh/`. Run the commands below from the repository root. The original notebook is replaced by these scripts; the five numerical solver definitions needed for the historical benchmark are preserved in `timing/original_iteration.py`.

## Environment

The recorded run used Python **3.9.21**, NumPy **2.0.1**, SciPy **1.13.1**, PyTorch **2.5.1**, and Matplotlib **3.9.4**. A virtual environment is recommended. With that environment active:

```bash
python -m pip install numpy==2.0.1 scipy==1.13.1 matplotlib==3.9.4 torch==2.5.1
```

The current training, inference, evaluation and plotting workflow runs on the CPU, uses double precision, and sets numerical-library thread counts to one. Reproducing the **historical** Adam/Euler timing also requires an NVIDIA GPU, a compatible driver, and a CUDA-enabled PyTorch installation. Check that installation before running the benchmark:

```bash
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

Jupyter and a LaTeX installation are not required for the script-based workflow or for generating the scientific figures. Versions, hardware, numerical tolerances and thread settings can affect results and wall-clock timings.

The optional notebook entry point is [`main3_trainable_trunk.ipynb`](main3_trainable_trunk.ipynb); it uses the current Python interpreter and repository-relative paths.

## Quick reproduction with the released checkpoints

Keep `P.pt`, `delta.pt`, `Lw.pt`, and `training_report.json` together in `output/trunk_D1/`. Run these commands sequentially:

```bash
python trunk/model.py
python trunk/evaluate.py
python trunk/refresh_outputs.py all
```

The first command checks spatial derivatives against PyTorch automatic differentiation, verifies boundary identities, and checks gradients through both subnetworks. It does not train or write artifacts.

The evaluation command recomputes the `D = 1`, `Gamma = 5` numerical reference, kernel errors, boundary residuals, five additional held-out cases, and 20-second observer-error trajectories. It writes the numerical report and profile archives in `output/trunk_D1/`.

The last command regenerates Figure 1, Figure 2 and the delay-sensitivity table. The main outputs are:

| Output | Location |
|---|---|
| Baseline errors and independent checks | `output/trunk_D1/report.json` |
| Baseline reference and neural profiles | `output/trunk_D1/reference_D1_final.npz`, `prediction_D1.npz` |
| Figure 1 | `output/trunk_refresh/figure1/figure1.pdf` and `.png` |
| Figure 1 error norms | `output/trunk_refresh/figure1/error_norms.csv` |
| Figure 1 data and numerical summary | `output/trunk_refresh/figure1/figure1_inputs.npz`, `refresh_summary.json` |
| Figure 2 | `output/trunk_refresh/delay/figure2_delay_sensitivity.pdf` and `.png` |
| Delay table and full diagnostics | `output/trunk_refresh/delay/table3_values.csv`, `sensitivity_results.json` |
| Timing measurements | `output/trunk_refresh/timing/timing_results.json` |

Individual figures can be regenerated separately:

```bash
python trunk/refresh_outputs.py figure1
python trunk/refresh_outputs.py delay
```

After a simulation has generated its saved inputs, figures can be redrawn without rerunning the model or dynamics:

```bash
python trunk/refresh_outputs.py all --plot-only
```

`--plot-only` requires the generated archives under `output/trunk_refresh/`; it does not reconstruct missing simulation data from the recorded PDF or PNG files in `results/`.

For programmatic inference at `D = 1`:

```python
import torch
from numerics.reference import coefficient
from trunk.inference import TrunkCascade

torch.set_num_threads(1)
model = TrunkCascade("output/trunk_D1")
prediction = model(coefficient(model.x, gamma=5.0))

print(prediction["P"].shape)      # (201, 201), physical domain: vartheta <= epsilon
print(prediction["delta"].shape)  # (201,)
print(prediction["Lw"].shape)     # (201, 2)
print(prediction["Lv"].shape)     # (201, 2)
```

The input is a length-201 coefficient array sampled on `model.x`. The returned `Lw_epsilon` contains the first spatial derivative. Entries of `P` outside its triangular physical domain are storage zeros, not physical kernel values; plotting masks this exterior region, and error norms use the physical domain only. The saved Figure 1 arrays with names such as `uhatarr` denote error trajectories using learned gains, not estimated plant states.

## Training the released architecture

Training is optional when using the supplied checkpoints. To reproduce the training schedule, run an initial pass followed by refinement:

```bash
python trunk/train.py
python trunk/train.py --resume --adam-steps 0 --lbfgs-blocks 200
python trunk/evaluate.py
python trunk/refresh_outputs.py all
```

These commands replace the checkpoints in `output/trunk_D1/`. Preserve the released copies if you want to compare them with a new run. Reference labels are generated if `supervised_data.npz` is absent and reused otherwise. A new training run using cached labels records zero label-generation time; resuming a run carries forward only the label-generation time already recorded for that run. To measure a fresh label-generation cost, use an output directory without a pre-existing label archive. `trunk/train.py --help` lists the output-directory, stage, rank and optimizer options; the evaluation and benchmark entry points use `output/trunk_D1/` by default.

The cascade is

$$
\lambda\longmapsto\hat P\longmapsto\hat\delta\longmapsto\hat L_w,
\qquad
\hat L_v(\varepsilon)=(\hat L_w(0)+C)e^{A(\varepsilon-1)}
\quad(D=1).
$$

| Operator | Branch input | Branch widths | Trunk widths |
|---|---|---|---|
| `P` | 201 coefficient samples | 201–64–64–32 | 2–64–64–32 |
| `delta` | 120 triangular samples of predicted `P` | 120–64–64–32 | 1–64–64–32 |
| `Lw` | 201 predicted `delta` samples | 201–64–64–32 | 1–64–64–32 |

Both hidden layers use `tanh`; the output layers are linear. Each stage jointly optimizes its Branch and Trunk parameters. The two components of `Lw` share a spatial Trunk: its 66 Branch outputs contain two initial values and two rank-32 coefficient vectors. The implementation evaluates differentiable analytic first and second spatial derivatives, including the coordinate-rescaling factors.

The `P` parameterization enforces its diagonal and right-boundary values:

$$
\hat P(\varepsilon,\vartheta)
=g(\varepsilon)+(\varepsilon-\vartheta)(1-\varepsilon)N_P(\varepsilon,\vartheta),
\qquad
g(\varepsilon)=-\frac12\int_\varepsilon^1\lambda(s)\,ds.
$$

For `Lw`, the output is

$$
\hat L_w(\varepsilon)
=(1-\varepsilon^2)a+(\varepsilon-\varepsilon^2)b
+\varepsilon^2(1-\varepsilon)N_w(\varepsilon),
\qquad
b=\hat P(0,0)a-p_1(a+C)e^{-A},
$$

where `a = Lw(0)` and `p1 = 0.02`. This enforces `Lw(1) = 0` and the analytic boundary-gain identity at `D = 1`. `Lv` is evaluated analytically rather than learned by a fourth network.

The dataset contains 98 equally spaced values of `Gamma` in `[3,9]`: 84 training profiles and 14 validation profiles. Normalization statistics use training data only; validation selects retained checkpoints. `Gamma = 5` and the additional evaluation cases `3.37, 4.13, 6.27, 7.33, 8.51` are excluded from both sets. Downstream inputs are predictions of the frozen preceding operators; their supervision targets remain the numerical reference functions for the same coefficient profiles.

Reference labels use a characteristic-cell trapezoidal Goursat solve, corrected Volterra quadrature, and DOP853 integration with iterative least-squares shooting for `Lw`. Training uses 400 internal spatial intervals. The main independent `Gamma = 5` reference uses 1600 internal intervals and is sampled at 201 output nodes.

The supervised loss sums mean squared errors of values and first and second derivatives. The weights for `P`, ordered as value, epsilon, vartheta, epsilon–epsilon, epsilon–vartheta, vartheta–vartheta, are `(1, 0.1, 0.1, 0.01, 0.01, 0.01)`. For `delta` and `Lw`, the value/first/second derivative weights are `(1, 0.1, 0.01)`. Each term is divided by the square of that operator's training-set function-value RMS. There is **no additional PDE-residual loss or boundary-penalty loss** in this implementation.

Each stage first uses 4000 full-batch Adam updates at initial learning rate `0.002`, reduced by a factor of `0.3` after updates 2001 and 3001, followed by 60 L-BFGS blocks with at most 25 iterations per block. The refinement command adds 200 L-BFGS blocks per stage in cascade order. For `P`, Adam uses 351 triangular spatial points and L-BFGS/validation use 1326; the one-dimensional outputs use 201 points. Training seeds are specified in `trunk/train.py`. Numerical-library and hardware differences may change the optimizer trajectory, even with the same seeds.

## Baseline approximation errors and Figure 1

The recorded `D = 1`, `Gamma = 5` results on the `h = 0.005` output grid are:

| Error field | Discrete maximum norm | Discrete H1 norm | Discrete W2,infinity norm |
|---|---:|---:|---:|
| `P - P_hat` | 3.869e-4 | 1.043e-3 | 7.993e-2 |
| `delta - delta_hat` | 8.931e-4 | 2.396e-3 | 5.584e-2 |
| `Lw - Lw_hat` | 6.098e-5 | 1.095e-4 | 2.955e-3 |

The boundary-identity residual computed with a second-order one-sided finite difference is **1.718e-5**. This finite-difference diagnostic differs from the analytic hard-constraint residual, which is checked separately. Norm definitions and finite-difference stencils are implemented in the numerical helpers; these values are finite-grid diagnostics relative to a refined numerical reference, not estimates of a certified theorem threshold.

Figure 1 uses `D = 1`, `Gamma = 5`, `T = 10`, `dt = 0.001`, `dx = 0.005`, and the fixed injection vector `[7.3247, -3.5530]`. The last three panels show the `H1` norm of the PDE error, the `L2` norm of the delayed-state error, and the Euclidean norm of the ODE error, each comparing reference and learned gains. The reference and neural cases use the same gain assembly, initial conditions and discrete error dynamics.

## Gain-generation timing

Run the benchmark **separately from training, evaluation and simulation**, with the released or newly evaluated checkpoints available:

```bash
python trunk/benchmark.py
```

This command requires CUDA because it reproduces the historical notebook iteration. The preserved functions perform the original NumPy kernel/Volterra calculation and CUDA Adam/Euler shooting, with learning rate `0.1`, weight decay `1e-8`, at most 10000 updates, and boundary-loss stopping threshold `1e-7`. The historical shooting method is not replaced by a direct linear solve. The recorded runs reached the stopping criterion after 427 updates.

The recorded workstation used an Intel Core i7-12700 CPU and NVIDIA T600 GPU:

| Method | Recorded mean ± sample standard deviation, seconds | Warm-up / measured calls |
|---|---:|---:|
| Original notebook NumPy/CUDA Adam–Euler iteration | 158.68 ± 58.35 | 1 / 3 |
| Refined numerical reference, CPU | 1.015364 ± 0.019389 | 1 / 10 |
| Current full Branch–Trunk inference, CPU | 0.014844 ± 0.000675 | 5 / 100 |

All three online measurements cover the coefficient input, `P`, `delta`, `Lw`, `Lv`, and common final assembly of `pa` and `pb` at 201 output nodes for `D = 1`, `Gamma = 5`. They exclude observer time integration, imports, fixed-grid setup, model loading, training and result I/O. CUDA calls are synchronized for the historical timing. The current neural measurement evaluates both subnetworks on every call, without caching spatial-Trunk outputs.

The accumulated measured offline cost is **1392.88 s**, including one reference-label generation and initial/refinement training with validation. Model loading and inference preparation take another **0.020 s** in the recorded run. The offline sum excludes model construction and normalization before the timers, interstage predictions, checkpoint I/O, imports and independent evaluation; it is not a complete end-to-end wall-clock measurement.

Using the recorded costs, the break-even estimate is

$$
\left\lceil\frac{T_{\mathrm{offline}}+T_{\mathrm{setup}}}
{T_{\mathrm{solve}}-T_{\mathrm{infer}}}\right\rceil,
$$

giving **9** evaluations relative to the historical iteration and **1393** relative to the refined reference. These estimates assume repeated reuse of the trained `D = 1` model within the tested coefficient family. The algorithms, internal discretizations and CPU/GPU execution paths differ: these are implementation-cost measurements, not an accuracy-matched algorithm-only speedup. Inference time is not claimed to be independent of output-grid size or delay.

## Delay sensitivity and its limits

The delay experiment tests `D = 0.5, 1, 2, 3` over 40 seconds at `Gamma = 5`. All network weights and the resulting `D = 1` profiles `P_hat`, `delta_hat`, and `Lw_hat` remain frozen. For each known delay, the code:

1. Recomputes a delay-specific numerical reference.
2. Chooses a shared ODE injection gain from that reference's `Lv(0)`, placing the reference ODE poles at `-1.5` and `-1`.
3. Updates the learned analytic gain `Lv_hat(epsilon) = (Lw_hat(0) + C) exp(A D (epsilon - 1))`.
4. Reassembles both `pa` and `pb` and updates the transport speed `1/D`.

No network is retrained across these delays, and the injection-gain selection still uses a numerical reference. This is a frozen-model sensitivity experiment, not a fully reference-free delay-adaptive design. The delay-study injection gain is recomputed even at `D = 1`, so that curve need not be identical to Figure 1's fixed-injection baseline.

For the frozen neural profiles, the recorded baseline-grid results are:

| D | Peak combined-norm ratio | 1% settling time, seconds | Discrete decay margin |
|---:|---:|---:|---:|
| 0.5 | 2.28 | 8.27 | 0.768 |
| 1 | 3.48 | 8.68 | 0.906 |
| 2 | 6.98 | 13.41 | 0.453 |
| 3 | 13.82 | 35.65 | 0.189 |

The combined norm is the square root of the sum of the squared PDE `H1`, delayed-state `L2`, and ODE Euclidean error norms. The settling time is the first sampled time after which its ratio to the initial value stays below 1% for the rest of the simulated window. The margin is `-log(rho(B_D))/dt`, calculated from the implemented discrete one-step matrix; it is not a certified continuous-PDE stability margin.

The `D = 3` refinement check is material: halving only `dt` gives settling time **35.66 s** and margin **0.189**. Halving both `dx` and `dt`, while linearly interpolating the same assembled gains, gives margin **0.165** and final combined-norm ratio **0.017203** at 40 s; the 1% criterion is not reached within that window. This checks dynamics resolution with fixed gain profiles, not convergence of a newly reconstructed or retrained gain design.

Although the kernel equation for `P` is independent of `D`, the complete gain problem is not: the boundary condition `Lw'(0) = P(0,0)Lw(0) - p1(Lw(0)+C) exp(-A D)` also depends on delay. Positive margins in four discrete test cases do not establish stability for every delay, a maximum admissible delay, or a uniform continuous approximation guarantee. A delay-conditioned `Lw` operator would require delay-specific training data and corresponding validation.
