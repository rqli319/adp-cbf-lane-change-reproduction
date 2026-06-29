"""
Python reproduction for SSI-2025-0475.

Paper:
    Li, Wang, Jiang, "Adaptive dynamic programming with control barrier
    functions for safety-critical control applications", Sci Sin Inform, 2026.

What this script reproduces:
    1. Safe exploration data collection for the lane-change example.
    2. Data-driven ADP policy iteration using Eq. (16)-(17).
    3. HOCBF safety-filter learning using the vehicle-specific structure in
       Remark 7, by identifying e1ddot = A[1, :] x + B[1] u from data.
    4. Closed-loop comparison with and without the CBF safety filter.

Important limitation:
    The paper does not report m, Iz, lf, lr, Caf, or Car. The default values
    below are a plausible passenger-car parameter set calibrated so that the
    CARE gain is close to the paper-reported
    K_lat* = [10.00, 3.10, 30.26, 3.85]. Replace them if the authors' exact
    vehicle parameters become available.

Run:
    python reproduce_ssi_2025_0475.py

Outputs:
    ./ssi_2025_0475_figures/
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

try:
    from scipy.linalg import solve_continuous_are
except Exception:  # pragma: no cover
    solve_continuous_are = None


@dataclass
class VehicleParams:
    # Calibrated plausible passenger-car parameters. The paper omits them.
    m: float = 1218.443251770671
    Iz: float = 2007.406606892175
    lf: float = 0.9
    lr: float = 1.8
    Caf: float = 145922.23438840566
    Car: float = 177311.84967127902
    # m: float = 1650.0          # kg
    # Iz: float = 3234.0         # kg m^2
    # lf: float = 1.11           # m
    # lr: float = 1.59           # m
    # Caf: float = 80000.0       # N/rad
    # Car: float = 80000.0       # N/rad
    # Table 1 in the paper.
    Vx: float = 60.0 / 3.6
    sample_dt: float = 0.01
    num_intervals: int = 200
    Xob: float = 20.0
    Yob: float = -2.5
    r: float = 3.0
    umin: float = -0.3
    umax: float = 0.3
    gamma1: float = 100.0
    gamma2: float = 7.0

    Q: np.ndarray | None = None
    R: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.Q is None:
            self.Q = np.diag([100.0, 20.0, 20.0, 30.0])
        if self.R is None:
            self.R = np.array([[1.0]])


def bicycle_matrices(p: VehicleParams) -> tuple[np.ndarray, np.ndarray]:
    """Linear bicycle lateral model, Eq. (30)."""
    m, Iz, lf, lr, Caf, Car, Vx = p.m, p.Iz, p.lf, p.lr, p.Caf, p.Car, p.Vx
    A = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [
                0.0,
                -(2 * Caf + 2 * Car) / (m * Vx),
                (2 * Caf + 2 * Car) / m,
                -(2 * Caf * lf + 2 * Car * lr) / (m * Vx),
            ],
            [0.0, 0.0, 0.0, 1.0],
            [
                0.0,
                -(2 * Caf * lf - 2 * Car * lr) / (Iz * Vx),
                (2 * Caf * lf - 2 * Car * lr) / Iz,
                -(2 * Caf * lf**2 + 2 * Car * lr**2) / (Iz * Vx),
            ],
        ],
        dtype=float,
    )
    B = np.array([[0.0], [2 * Caf / m], [0.0], [2 * Caf * lf / Iz]], dtype=float)
    return A, B


def quadratic_feature(x: np.ndarray) -> np.ndarray:
    """psi(x) = [x1^2, x1*x2, ..., xn^2], matching the paper's svec."""
    n = x.size
    return np.array([x[i] * x[j] for i in range(n) for j in range(i, n)], dtype=float)


def smat_from_svec(v: np.ndarray, n: int) -> np.ndarray:
    """Inverse of svec where off-diagonal entries were doubled."""
    M = np.zeros((n, n), dtype=float)
    k = 0
    for i in range(n):
        for j in range(i, n):
            M[i, j] = v[k] if i == j else 0.5 * v[k]
            M[j, i] = M[i, j]
            k += 1
    return M


def trapz_rows(values: np.ndarray, dt: float) -> np.ndarray:
    if hasattr(np, "trapezoid"):
        return np.trapezoid(values, dx=dt, axis=0)
    return np.trapz(values, dx=dt, axis=0)


def rk4_step(A: np.ndarray, B: np.ndarray, x: np.ndarray, u: float, dt: float) -> np.ndarray:
    def f(xx: np.ndarray) -> np.ndarray:
        return A @ xx + B[:, 0] * u

    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    return x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0


def h0_h1(t: float, xlat: np.ndarray, p: VehicleParams) -> tuple[float, float, float, float]:
    X = p.Vx * t
    e1, e1dot, _, _ = xlat
    dX = X - p.Xob
    dY = e1 - p.Yob
    h0 = dX**2 + dY**2 - p.r**2
    h0dot = 2.0 * dX * p.Vx + 2.0 * dY * e1dot
    h1 = h0dot + p.gamma1 * h0
    return h0, h1, h0dot, X


def hocbf_affine_constraint(
    t: float,
    xlat: np.ndarray,
    A2: np.ndarray,
    B2: float,
    p: VehicleParams,
) -> tuple[float, float, float, float, float]:
    """
    Return a, b, h0, h1, X for h2 = a*u + b >= 0.

    h0 = (X-Xob)^2 + (e1-Yob)^2 - r^2
    h1 = h0dot + gamma1*h0
    h2 = h1dot + gamma2*h1 >= 0

    The only learned/unknown vehicle-specific term is
        e1ddot = A2*xlat + B2*u.
    """
    h0, h1, h0dot, X = h0_h1(t, xlat, p)
    e1, e1dot, _, _ = xlat
    dY = e1 - p.Yob

    a = 2.0 * dY * B2
    b = (
        2.0 * p.Vx**2
        + 2.0 * e1dot**2
        + 2.0 * dY * float(A2 @ xlat)
        + p.gamma1 * h0dot
        + p.gamma2 * h1
    )
    return a, b, h0, h1, X


def scalar_qp_projection(
    u_ref: float,
    a: float,
    b: float,
    umin: float,
    umax: float,
) -> tuple[float, bool, tuple[float, float]]:
    """
    Solve min 0.5*(u-u_ref)^2 s.t. umin <= u <= umax, a*u + b >= 0.
    """
    lo, hi = umin, umax
    if abs(a) <= 1e-12:
        feasible = b >= 0.0
        return float(np.clip(u_ref, lo, hi)), not feasible, (lo, hi)

    boundary = -b / a
    if a > 0:
        lo = max(lo, boundary)
    else:
        hi = min(hi, boundary)

    if lo <= hi:
        return float(np.clip(u_ref, lo, hi)), False, (lo, hi)

    candidates = np.array([umin, umax, np.clip(u_ref, umin, umax)], dtype=float)
    residuals = a * candidates + b
    best = candidates[np.argmax(residuals)]
    return float(best), True, (lo, hi)


def exploration_signal(t: float, amplitude: float = 0.10) -> float:
    """Bounded multisine signal used to satisfy the rank condition."""
    return amplitude * (
        np.sin(2.0 * np.pi * 0.5 * t)
        + 0.70 * np.sin(2.0 * np.pi * 1.7 * t + 0.4)
        + 0.50 * np.sin(2.0 * np.pi * 3.1 * t + 1.2)
        + 0.35 * np.sin(2.0 * np.pi * 4.7 * t + 2.0)
    )


def collect_safe_exploration_data(
    p: VehicleParams,
    A: np.ndarray,
    B: np.ndarray,
    K0: np.ndarray,
    dt: float = 0.0005,
    x0: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Algorithm 1 learning phase:
        u = u_safe_nom(x, -K0*x + e).

    In simulation, the nominal safety filter uses the true A[1, :] and B[1].
    These terms are then relearned from the collected input-state data.
    """
    if x0 is None:
        x0 = np.array([-4.2, 0.0, 0.0, 0.0], dtype=float)

    T = p.sample_dt * p.num_intervals
    n_steps = int(round(T / dt)) + 1
    t = np.linspace(0.0, T, n_steps)
    x = np.zeros((n_steps, 4), dtype=float)
    u = np.zeros((n_steps, 1), dtype=float)
    h0 = np.zeros(n_steps, dtype=float)
    infeasible = np.zeros(n_steps, dtype=bool)
    x[0] = x0

    A2_nom = A[1, :].copy()
    B2_nom = float(B[1, 0])
    for k in range(n_steps - 1):
        u_ref = -float((K0 @ x[k]).item()) + exploration_signal(t[k])
        a, b, h0[k], _, _ = hocbf_affine_constraint(t[k], x[k], A2_nom, B2_nom, p)
        u[k, 0], infeasible[k], _ = scalar_qp_projection(u_ref, a, b, p.umin, p.umax)
        x[k + 1] = rk4_step(A, B, x[k], u[k, 0], dt)

    u[-1, 0] = u[-2, 0]
    h0[-1] = hocbf_affine_constraint(t[-1], x[-1], A2_nom, B2_nom, p)[2]
    return {"t": t, "x": x, "u": u, "h0": h0, "infeasible": infeasible}


def build_adp_data_matrices(data: dict[str, Any], p: VehicleParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build Delta_xx, J_xx, J_xu from Eq. (16)."""
    t = data["t"]
    x = data["x"]
    u = data["u"]
    dt = float(t[1] - t[0])
    steps_per = int(round(p.sample_dt / dt))

    Delta_xx = []
    Jxx = []
    Jxu = []
    for j in range(p.num_intervals):
        i0 = j * steps_per
        i1 = (j + 1) * steps_per
        Delta_xx.append(quadratic_feature(x[i1]) - quadratic_feature(x[i0]))
        xx = np.array([np.kron(x[k], x[k]) for k in range(i0, i1 + 1)])
        xu = np.array([np.kron(x[k], u[k]) for k in range(i0, i1 + 1)])
        Jxx.append(trapz_rows(xx, dt))
        Jxu.append(trapz_rows(xu, dt))

    return np.array(Delta_xx), np.array(Jxx), np.array(Jxu)


def adp_policy_iteration(
    Delta_xx: np.ndarray,
    Jxx: np.ndarray,
    Jxu: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    K0: np.ndarray,
    iterations: int = 11,
) -> list[dict[str, Any]]:
    """Data-driven ADP PI, Eq. (17)."""
    n = Q.shape[0]
    m = R.shape[0]
    ns = n * (n + 1) // 2
    K = K0.copy()
    history: list[dict[str, Any]] = []

    for it in range(1, iterations + 1):
        Qk = Q + K.T @ R @ K
        Lambda = np.hstack(
            [
                Delta_xx,
                -2.0 * Jxx @ np.kron(np.eye(n), K.T @ R)
                - 2.0 * Jxu @ np.kron(np.eye(n), R),
            ]
        )
        eta = -Jxx @ Qk.reshape(-1, order="F")
        theta, residuals, _, singular_values = np.linalg.lstsq(Lambda, eta, rcond=None)

        P = smat_from_svec(theta[:ns], n)
        K_next = theta[ns:].reshape((m, n), order="F")
        dP = np.nan if not history else float(np.linalg.norm(P - history[-1]["P"]))
        history.append(
            {
                "iteration": it,
                "P": P,
                "K": K_next,
                "dP": dP,
                "rank": int(np.linalg.matrix_rank(Lambda)),
                "residual_norm": float(np.linalg.norm(Lambda @ theta - eta)),
                "singular_min": float(singular_values[-1]),
            }
        )
        K = K_next

    return history


def learn_e1ddot_row(data: dict[str, Any], p: VehicleParams) -> dict[str, Any]:
    """
    Learn e1ddot = A2*x + B2*u from data.

    This is the vehicle-structure version of the CBF unknown-term learning
    used by the HOCBF transformation in Remark 7.
    """
    t = data["t"]
    x = data["x"]
    u = data["u"]
    dt = float(t[1] - t[0])
    steps_per = int(round(p.sample_dt / dt))

    Gamma = []
    H = []
    for j in range(p.num_intervals):
        i0 = j * steps_per
        i1 = (j + 1) * steps_per
        int_x = trapz_rows(x[i0 : i1 + 1], dt)
        int_u = trapz_rows(u[i0 : i1 + 1], dt)
        Gamma.append(np.r_[int_x, int_u])
        H.append(x[i1, 1] - x[i0, 1])

    Gamma = np.array(Gamma)
    H = np.array(H)
    theta, *_ = np.linalg.lstsq(Gamma, H, rcond=None)
    return {
        "A2": theta[:4],
        "B2": float(theta[4]),
        "rank": int(np.linalg.matrix_rank(Gamma)),
        "residual_norm": float(np.linalg.norm(Gamma @ theta - H)),
    }


def simulate_closed_loop(
    p: VehicleParams,
    A: np.ndarray,
    B: np.ndarray,
    K: np.ndarray,
    use_cbf: bool,
    A2_filter: np.ndarray | None = None,
    B2_filter: float | None = None,
    dt: float = 0.001,
    T: float = 5.0,
    x0: np.ndarray | None = None,
) -> dict[str, Any]:
    if x0 is None:
        x0 = np.array([-4.2, 0.0, 0.0, 0.0], dtype=float)
    if A2_filter is None:
        A2_filter = A[1, :]
    if B2_filter is None:
        B2_filter = float(B[1, 0])

    n_steps = int(round(T / dt)) + 1
    t = np.linspace(0.0, T, n_steps)
    x = np.zeros((n_steps, 4), dtype=float)
    X = np.zeros(n_steps, dtype=float)
    u_ref = np.zeros(n_steps, dtype=float)
    u = np.zeros(n_steps, dtype=float)
    h0 = np.zeros(n_steps, dtype=float)
    h1 = np.zeros(n_steps, dtype=float)
    h2_residual = np.zeros(n_steps, dtype=float)
    infeasible = np.zeros(n_steps, dtype=bool)
    x[0] = x0

    for k in range(n_steps - 1):
        u_ref[k] = -float((K @ x[k]).item())
        a, b, h0[k], h1[k], X[k] = hocbf_affine_constraint(t[k], x[k], A2_filter, B2_filter, p)
        if use_cbf:
            u[k], infeasible[k], _ = scalar_qp_projection(u_ref[k], a, b, p.umin, p.umax)
        else:
            u[k] = float(np.clip(u_ref[k], p.umin, p.umax))
        h2_residual[k] = a * u[k] + b
        x[k + 1] = x[k] + dt * (A @ x[k] + B[:, 0] * u[k])

    u_ref[-1] = -float((K @ x[-1]).item())
    a, b, h0[-1], h1[-1], X[-1] = hocbf_affine_constraint(t[-1], x[-1], A2_filter, B2_filter, p)
    u[-1] = float(np.clip(u_ref[-1], p.umin, p.umax))
    h2_residual[-1] = a * u[-1] + b
    return {
        "t": t,
        "xlat": x,
        "X": X,
        "u_ref": u_ref,
        "u": u,
        "h0": h0,
        "h1": h1,
        "h2_residual": h2_residual,
        "infeasible": infeasible,
    }


def plot_gain_convergence(
    history: list[dict[str, Any]],
    K_paper: np.ndarray,
    outdir: str,
) -> None:
    os.makedirs(outdir, exist_ok=True)
    its = np.array([item["iteration"] for item in history])
    Ks = np.vstack([item["K"] for item in history])

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for i in range(Ks.shape[1]):
        ax.plot(its, Ks[:, i], marker="o", markersize=3, label=f"learned K{i + 1}")
        ax.axhline(K_paper[0, i], linewidth=0.9, linestyle=":", color=f"C{i}")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Feedback gain elements")
    ax.set_xlim(1, max(11, int(its[-1])))
    ax.grid(True)
    ax.legend(ncol=2, fontsize=8)
    ax.set_title("ADP PI gain convergence from input-state data")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig1_adp_pi_gain_convergence.png"), dpi=220)
    plt.close(fig)


def plot_hocbf_gamma_surfaces(p: VehicleParams, gammas: list[float], outdir: str) -> None:
    """3D reproduction of Fig. 2: h0=0 cylinder and h1=0 HOCBF surface."""
    os.makedirs(outdir, exist_ok=True)

    # The paper displays different zoom windows for different gamma1 values.
    windows = {
        1.0: ((14.0, 23.0), (-12.0, 6.0)),
        10.0: ((15.0, 22.5), (-6.5, 0.5)),
        100.0: ((18.0, 23.0), (-5.5, 0.5)),
    }
    zdot_lim = (-5.0, 5.0)

    fig = plt.figure(figsize=(13.5, 4.2))
    legend_handles = [
        Patch(facecolor="#57a5f6", edgecolor="#57a5f6", alpha=0.72, label=r"$h_1(x_{\rm lat})=0$"),
        Patch(facecolor="#d88984", edgecolor="#d88984", alpha=0.55, label=r"$h_0(x_{\rm lat})=0$"),
    ]

    theta = np.linspace(0.0, 2.0 * np.pi, 140)
    zvals = np.linspace(zdot_lim[0], zdot_lim[1], 80)
    TH, ZZ_cyl = np.meshgrid(theta, zvals)
    X_cyl = p.Xob + p.r * np.cos(TH)
    Y_cyl = p.Yob + p.r * np.sin(TH)

    for i, gamma1 in enumerate(gammas, start=1):
        ax = fig.add_subplot(1, len(gammas), i, projection="3d")
        xlim, ylim = windows.get(float(gamma1), ((14.0, 23.0), (-8.0, 3.0)))

        Xv = np.linspace(xlim[0], xlim[1], 180)
        Zv = np.linspace(zdot_lim[0], zdot_lim[1], 140)
        XX, ZZ_h1 = np.meshgrid(Xv, Zv)
        dX = XX - p.Xob

        # h1 = 2*dX*Vx + 2*dY*e1dot + gamma1*(dX^2+dY^2-r^2) = 0.
        # Treat it as a quadratic equation in dY=Y-Yob. This produces two
        # smooth branches of the blue zero-level surface.
        quad_c = 2.0 * p.Vx * dX + gamma1 * (dX**2 - p.r**2)
        disc = ZZ_h1**2 - gamma1 * quad_c
        sqrt_disc = np.full_like(disc, np.nan)
        sqrt_disc[disc >= 0.0] = np.sqrt(disc[disc >= 0.0])
        for sign in (-1.0, 1.0):
            YY_h1 = p.Yob + (-ZZ_h1 + sign * sqrt_disc) / gamma1
            YY_h1[(YY_h1 < ylim[0]) | (YY_h1 > ylim[1])] = np.nan
            ax.plot_surface(
                XX,
                YY_h1,
                ZZ_h1,
                color="#57a5f6",
                alpha=0.72,
                linewidth=0,
                antialiased=True,
                shade=True,
            )
        ax.plot_surface(
            X_cyl,
            Y_cyl,
            ZZ_cyl,
            color="#d88984",
            alpha=0.45,
            linewidth=0,
            antialiased=True,
            shade=True,
        )

        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        ax.set_zlabel(r"$\dot e_1$ [m/s]")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_zlim(*zdot_lim)
        ax.set_zticks([-5, 0, 5])
        ax.view_init(elev=25, azim=-55)
        ax.legend(handles=legend_handles, loc="upper right", framealpha=0.92)
        ax.text2D(0.46, -0.12, rf"$\gamma_1 = {gamma1:g}$", transform=ax.transAxes, ha="center", fontsize=12)

    fig.suptitle("Parameter selection for the HOCBF-based safety constraints")
    fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.95))
    fig.savefig(os.path.join(outdir, "fig2_hocbf_parameter_selection.png"), dpi=220)
    fig.savefig(os.path.join(outdir, "fig2_hocbf_parameter_selection_3d.png"), dpi=220)
    plt.close(fig)


def plot_closed_loop(
    res_no: dict[str, Any],
    res_cbf: dict[str, Any],
    p: VehicleParams,
    outdir: str,
) -> None:
    os.makedirs(outdir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))

    theta = np.linspace(0.0, 2.0 * np.pi, 300)
    ax = axes[0]
    ax.plot(res_no["X"], res_no["xlat"][:, 0], "r-", label="without CBF")
    ax.plot(res_cbf["X"], res_cbf["xlat"][:, 0], "g--", label="with learned HOCBF-CBF")
    ax.plot(p.Xob + p.r * np.cos(theta), p.Yob + p.r * np.sin(theta), "k-", linewidth=1.2)
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_xlim(0.0, 80.0)
    ax.set_ylim(-5.5, 2.0)
    ax.grid(True)
    ax.legend()
    ax.set_title("Closed-loop path")

    ax = axes[1]
    ax.plot(res_no["t"], res_no["u"], "r-", label="without CBF")
    ax.plot(res_cbf["t"], res_cbf["u"], "g--", label="with learned HOCBF-CBF")
    ax.axhline(p.umax, color="k", linewidth=0.8, linestyle=":")
    ax.axhline(p.umin, color="k", linewidth=0.8, linestyle=":")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("u_lat [rad]")
    ax.set_xlim(0.0, 5.0)
    ax.set_ylim(-0.35, 0.35)
    ax.grid(True)
    ax.legend()
    ax.set_title("Steering input")

    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig3_closed_loop_results.png"), dpi=220)
    plt.close(fig)


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    outdir = os.path.join(here, "ssi_2025_0475_figures")

    p = VehicleParams()
    A, B = bicycle_matrices(p)
    K0 = np.array([[5.0, 1.0, 10.0, 1.0]], dtype=float)
    K_paper = np.array([[10.00, 3.10, 30.26, 3.85]], dtype=float)

    data = collect_safe_exploration_data(p, A, B, K0)
    Delta_xx, Jxx, Jxu = build_adp_data_matrices(data, p)
    adp_history = adp_policy_iteration(Delta_xx, Jxx, Jxu, p.Q, p.R, K0, iterations=11)
    learned_cbf = learn_e1ddot_row(data, p)

    K_adp = adp_history[-1]["K"]
    rank_adp = int(np.linalg.matrix_rank(np.hstack([Jxx, Jxu])))
    required_adp_rank = A.shape[0] * (A.shape[0] + 1) // 2 + B.shape[1] * A.shape[0]

    print("=== SSI-2025-0475 ADP-CBF reproduction ===")
    print(f"Exploration samples: {p.num_intervals} intervals x {p.sample_dt:.3f} s = {p.num_intervals * p.sample_dt:.1f} s")
    print(f"ADP rank([Jxx,Jxu]) = {rank_adp} / required {required_adp_rank}")
    print("Initial K0 =", np.round(K0, 4))
    print("Data-driven ADP K after 11 iterations =", np.round(K_adp, 4))
    print("Paper-reported K_lat* used for closed-loop figure =", K_paper)
    if solve_continuous_are is not None:
        P_care = solve_continuous_are(A, B, p.Q, p.R)
        K_care = np.linalg.solve(p.R, B.T @ P_care)
        print("CARE K for the calibrated default vehicle parameters =", np.round(K_care, 4))
    print(f"CBF e1ddot regression rank = {learned_cbf['rank']} / required 5")
    print("Learned A[1,:] =", np.round(learned_cbf["A2"], 4))
    print("True    A[1,:] =", np.round(A[1, :], 4))
    print(f"Learned B[1]   = {learned_cbf['B2']:.4f}")
    print(f"True    B[1]   = {B[1, 0]:.4f}")
    print(f"Min h0 during safe exploration = {np.min(data['h0']):.4f}")

    res_no = simulate_closed_loop(p, A, B, K_paper, use_cbf=False)
    res_cbf = simulate_closed_loop(
        p,
        A,
        B,
        K_paper,
        use_cbf=True,
        A2_filter=learned_cbf["A2"],
        B2_filter=learned_cbf["B2"],
    )

    print(f"Min h0 without CBF = {np.min(res_no['h0']):.4f}")
    print(f"Min h0 with learned HOCBF-CBF = {np.min(res_cbf['h0']):.4f}")
    print(f"QP infeasible samples with learned CBF = {int(np.sum(res_cbf['infeasible']))}")

    plot_gain_convergence(adp_history, K_paper, outdir)
    plot_hocbf_gamma_surfaces(p, [1.0, 10.0, 100.0], outdir)
    plot_closed_loop(res_no, res_cbf, p, outdir)
    print("Saved figures to:", outdir)


if __name__ == "__main__":
    main()
