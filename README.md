# ADP-CBF Lane-Change Reproduction

This repository contains a Python reproduction of the simulation study in:

> Li Xianning, Wang Yebin, Jiang Zhong-Ping.  
> **Adaptive dynamic programming with control barrier functions for safety-critical control applications**.  
> *Science China Information Sciences*, 2026, 56: 1043-1054.  
> DOI: `10.1360/SSI-2025-0475`

The reproduced example is a lane-change obstacle-avoidance task. A data-driven ADP policy iteration method learns a reference feedback controller, and a learned HOCBF/CBF safety filter minimally modifies the steering input to avoid a circular obstacle.

## What Is Included

- Data-driven ADP policy iteration based on the paper's Eq. (16)-(17).
- Safe exploration data collection with an initial stabilizing controller.
- HOCBF-based obstacle-avoidance safety filter.
- Learning of the vehicle-specific term `e1ddot = A[1,:]x + B[1]u` from input-state data.
- Reproduction-style plots for:
  - ADP feedback gain convergence.
  - HOCBF parameter selection for `gamma1 = 1, 10, 100`.
  - Closed-loop trajectory and steering input with/without CBF.

## Main Script

Run the main reproduction script from the repository root:

```bash
python reproduce_ssi_2025_0475.py
```

The generated figures are saved to:

```text
ssi_2025_0475_figures/
```

## Example Results

After running the script, the key terminal output should look similar to:

```text
ADP rank([Jxx,Jxu]) = 14 / required 14
Data-driven ADP K after 11 iterations = [[10.0001  3.1308 30.2022  3.8517]]
Paper-reported K_lat* used for closed-loop figure = [[10.    3.1  30.26  3.85]]
Min h0 without CBF = -4.8871
Min h0 with learned HOCBF-CBF = 0.4106
```

The sign of `h0` indicates safety:

- `h0 >= 0`: outside the inflated obstacle region.
- `h0 < 0`: inside the unsafe obstacle region.

## Generated Figures

### ADP Gain Convergence

![ADP PI gain convergence](ssi_2025_0475_figures/fig1_adp_pi_gain_convergence.png)

### HOCBF Parameter Selection

![HOCBF parameter selection](ssi_2025_0475_figures/fig2_hocbf_parameter_selection_3d.png)

### Closed-Loop Obstacle Avoidance

![Closed-loop results](ssi_2025_0475_figures/fig3_closed_loop_results.png)

## Mathematical Core

The lateral vehicle dynamics are modeled as:

```math
\dot{x}_{lat} = A_{lat}x_{lat} + B_{lat}u_{lat},
```

where:

```math
x_{lat} = [e_1, \dot e_1, e_2, \dot e_2]^T.
```

The ADP reference controller has the form:

```math
u_{ref} = -Kx_{lat}.
```

The obstacle safety function is:

```math
h_0 = (X-X_{ob})^2 + (Y-Y_{ob})^2 - r^2.
```

Because the steering input does not directly appear in `h0dot`, the simulation uses a high-order CBF:

```math
h_1 = \dot h_0 + \gamma_1 h_0,
```

```math
h_2 = \dot h_1 + \gamma_2 h_1 \ge 0.
```

The online safety filter solves the scalar quadratic program:

```math
u_{safe}
=
\arg\min_u \frac{1}{2}(u-u_{ref})^2
```

subject to:

```math
u_{min} \le u \le u_{max},
```

```math
h_2(x,u) \ge 0.
```

In the implementation, this HOCBF condition is written as:

```math
a(x)u + b(x) \ge 0.
```

Since the steering input is scalar, the QP is solved by projection onto the feasible interval.

## Installation

The script requires Python 3.10+ and the following packages:

```bash
pip install -r requirements.txt
```

Then run:

```bash
python reproduce_ssi_2025_0475.py
```

## Repository Layout

```text
.
|-- reproduce_ssi_2025_0475.py       # Main reproduction script
|-- requirements.txt                  # Python dependencies
|-- ssi_2025_0475_figures/            # Generated figures
|-- ADP_CBF_论文阅读笔记.md             # Reading notes
`-- README.md
```

## Important Reproduction Note

The paper reports the ADP-CBF architecture, training parameters, and the learned feedback gain:

```math
K^*_{lat} = [10.00,\ 3.10,\ 30.26,\ 3.85].
```

However, it does **not** provide the numerical vehicle parameters:

```text
m, Iz, lf, lr, Caf, Car
```

Therefore, this repository uses a plausible calibrated passenger-car parameter set so that the CARE/ADP gain is close to the reported gain. If the exact vehicle parameters become available, replace them in `VehicleParams` inside `reproduce_ssi_2025_0475.py`.

Because of this missing information, the project should be understood as a faithful engineering reproduction of the simulation workflow, not an exact numerical clone of the authors' original environment.

## Citation

If this reproduction is useful, please cite the original paper:

```bibtex
@article{li2026adpcbf,
  title   = {Adaptive dynamic programming with control barrier functions for safety-critical control applications},
  author  = {Li, Xianning and Wang, Yebin and Jiang, Zhong-Ping},
  journal = {Science China Information Sciences},
  volume  = {56},
  pages   = {1043--1054},
  year    = {2026},
  doi     = {10.1360/SSI-2025-0475}
}
```
