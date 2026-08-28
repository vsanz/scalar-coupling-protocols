#!/usr/bin/env python3
"""Numerical experiments for scalar coupling protocols.

The script is deliberately self-contained (NumPy/SciPy/Matplotlib only) and
uses fixed seeds.  It produces the figures and a JSON summary of all results.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-scalar-protocols")

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp


ROOT = Path(__file__).resolve().parent
FIGDIR = ROOT / "figures"
DATADIR = ROOT / "data"
FIGDIR.mkdir(parents=True, exist_ok=True)
DATADIR.mkdir(parents=True, exist_ok=True)

SEED = 260305668
TWOPI = 2.0 * np.pi


def wrap(x: NDArray[np.floating]) -> NDArray[np.floating]:
    return (x + np.pi) % TWOPI - np.pi


def order_parameter(theta: NDArray[np.floating], axis: int = -1):
    z = np.mean(np.exp(1j * theta), axis=axis)
    return np.abs(z), np.angle(z)


def connected(a: NDArray[np.floating]) -> bool:
    n = a.shape[0]
    seen = {0}
    stack = [0]
    while stack:
        i = stack.pop()
        for j in np.flatnonzero(a[i]):
            jj = int(j)
            if jj not in seen:
                seen.add(jj)
                stack.append(jj)
    return len(seen) == n


def er_graph(n: int, p: float, rng: np.random.Generator) -> NDArray[np.floating]:
    while True:
        upper = rng.random((n, n)) < p
        upper = np.triu(upper, 1)
        a = (upper + upper.T).astype(float)
        if connected(a):
            return a


def ring_graph(n: int) -> NDArray[np.floating]:
    a = np.zeros((n, n), dtype=float)
    idx = np.arange(n)
    a[idx, (idx + 1) % n] = 1.0
    a[(idx + 1) % n, idx] = 1.0
    return a


def laplacian_eigensystem(a: NDArray[np.floating]):
    lap = np.diag(a.sum(axis=1)) - a
    vals, vecs = np.linalg.eigh(lap)
    return vals, vecs


def kuramoto_force(theta: NDArray[np.floating], a: NDArray[np.floating]):
    """Kuramoto force for one state (N,) or a batch (M,N)."""
    s = np.sin(theta)
    c = np.cos(theta)
    return c * (s @ a.T) - s * (c @ a.T)


def kuramoto_jacobian(theta: NDArray[np.floating], a: NDArray[np.floating]):
    """Jacobian of the Kuramoto vector field for one state."""
    phase_difference = theta[None, :] - theta[:, None]
    jac = a * np.cos(phase_difference)
    jac[np.diag_indices_from(jac)] = -np.sum(jac, axis=1)
    return jac


def savefig(fig: plt.Figure, stem: str):
    fig.savefig(FIGDIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGDIR / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def protocol_functions(t_end: float, exposure: float, amplitude: float = 0.9):
    kbar = exposure / t_end

    def constant(t):
        return kbar + 0.0 * np.asarray(t)

    def front(t):
        return kbar * (1.0 + amplitude * np.cos(np.pi * np.asarray(t) / t_end))

    def back(t):
        return kbar * (1.0 - amplitude * np.cos(np.pi * np.asarray(t) / t_end))

    def s_constant(t):
        return kbar * np.asarray(t)

    def s_front(t):
        t = np.asarray(t)
        return kbar * (t + amplitude * t_end / np.pi * np.sin(np.pi * t / t_end))

    def s_back(t):
        t = np.asarray(t)
        return kbar * (t - amplitude * t_end / np.pi * np.sin(np.pi * t / t_end))

    return {
        "constant": (constant, s_constant),
        "front-loaded": (front, s_front),
        "back-loaded": (back, s_back),
    }


def experiment_clock_equivalence(summary: dict):
    rng = np.random.default_rng(SEED + 1)
    n = 60
    a = er_graph(n, 0.10, rng)
    theta0 = rng.uniform(-np.pi, np.pi, size=n)
    t_end = 12.0
    exposure = 8.0
    protocols = protocol_functions(t_end, exposure)
    t_grid = np.linspace(0.0, t_end, 1201)
    s_grid = np.linspace(0.0, exposure, 1001)
    results = {}

    for name, (kfun, sfun) in protocols.items():
        sol = solve_ivp(
            lambda t, y: float(kfun(t)) * kuramoto_force(y, a),
            (0.0, t_end),
            theta0,
            method="DOP853",
            dense_output=True,
            rtol=2e-11,
            atol=2e-12,
            max_step=0.03,
        )
        theta_t = sol.sol(t_grid).T
        r_t, _ = order_parameter(theta_t)
        ss = sfun(t_grid)
        t_of_s = np.interp(s_grid, ss, t_grid)
        theta_s = sol.sol(t_of_s).T
        r_s, _ = order_parameter(theta_s)
        results[name] = {
            "theta_t": theta_t,
            "r_t": r_t,
            "s_t": ss,
            "theta_s": theta_s,
            "r_s": r_s,
        }

    reference = results["constant"]["theta_s"]
    rms_errors = {}
    for name in protocols:
        delta = wrap(results[name]["theta_s"] - reference)
        rms_errors[name] = float(np.sqrt(np.mean(delta**2)))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75))
    colors = {"constant": "#222222", "front-loaded": "#d95f02", "back-loaded": "#1b9e77"}
    styles = {"constant": "-", "front-loaded": "--", "back-loaded": ":"}
    for name in protocols:
        axes[0].plot(t_grid, results[name]["r_t"], styles[name], color=colors[name], lw=1.8, label=name)
        axes[1].plot(s_grid, results[name]["r_s"], styles[name], color=colors[name], lw=1.8, label=name)
    axes[0].set(xlabel=r"physical time $t$", ylabel=r"coherence $R$")
    axes[1].set(xlabel=r"accumulated exposure $s=\int_0^t K(u)\,du$", ylabel=r"coherence $R$")
    axes[0].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.set_ylim(0, 1.03)
    fig.tight_layout()
    savefig(fig, "fig_clock_equivalence")

    summary["clock_equivalence"] = {
        "N": n,
        "T": t_end,
        "total_exposure": exposure,
        "rms_phase_error_at_matched_exposure": rms_errors,
        "final_R": {name: float(results[name]["r_t"][-1]) for name in protocols},
    }


def experiment_reciprocal_kernel(summary: dict):
    """Validate first-order reciprocal-schedule response to heterogeneity."""
    rng = np.random.default_rng(SEED + 7)
    n = 28
    a = er_graph(n, 0.20, rng)
    theta0 = rng.uniform(-np.pi, np.pi, size=n)
    omega = rng.normal(size=n)
    omega -= np.mean(omega)
    omega /= np.std(omega)
    t_end = 6.0
    exposure = 4.0
    protocols = protocol_functions(t_end, exposure)

    base = solve_ivp(
        lambda s, y: kuramoto_force(y, a),
        (0.0, exposure),
        theta0,
        method="DOP853",
        dense_output=True,
        rtol=3e-12,
        atol=3e-13,
        max_step=0.015,
    )
    theta_base_final = base.y[:, -1]
    s_grid = np.linspace(0.0, exposure, 1001)
    t_grid = np.linspace(0.0, t_end, 6001)
    eps_values = np.array([1e-2, 3e-3, 1e-3, 3e-4])
    kernel_results = {}

    for name, (kfun, sfun) in protocols.items():
        exposure_grid = np.asarray(sfun(t_grid), dtype=float)
        t_of_s = np.interp(s_grid, exposure_grid, t_grid)
        weights = 1.0 / np.asarray(kfun(t_of_s), dtype=float)

        def weight(s):
            return float(np.interp(s, s_grid, weights))

        response = solve_ivp(
            lambda s, psi: (
                kuramoto_jacobian(base.sol(s), a) @ psi + weight(s) * omega
            ),
            (0.0, exposure),
            np.zeros(n),
            method="DOP853",
            rtol=3e-11,
            atol=3e-12,
            max_step=0.01,
        ).y[:, -1]

        gains = []
        relative_errors = []
        for eps in eps_values:
            perturbed = solve_ivp(
                lambda t, y: float(kfun(t)) * kuramoto_force(y, a) + eps * omega,
                (0.0, t_end),
                theta0,
                method="DOP853",
                rtol=3e-11,
                atol=3e-12,
                max_step=0.015,
            ).y[:, -1]
            finite_difference = (perturbed - theta_base_final) / eps
            gains.append(float(np.sqrt(np.mean(finite_difference**2))))
            relative_errors.append(
                float(
                    np.linalg.norm(finite_difference - response)
                    / np.linalg.norm(response)
                )
            )

        kernel_results[name] = {
            "weight": weights,
            "weight_mass": float(np.trapezoid(weights, s_grid)),
            "predicted_gain": float(np.sqrt(np.mean(response**2))),
            "measured_gain": gains,
            "relative_error": relative_errors,
        }

    colors = {
        "constant": "#222222",
        "front-loaded": "#d95f02",
        "back-loaded": "#1b9e77",
    }
    styles = {"constant": "-", "front-loaded": "--", "back-loaded": ":"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for name in protocols:
        axes[0].plot(
            s_grid,
            kernel_results[name]["weight"],
            styles[name],
            color=colors[name],
            lw=1.8,
            label=name,
        )
        axes[1].plot(
            eps_values,
            kernel_results[name]["measured_gain"],
            marker="o",
            ms=3.5,
            lw=1.1,
            color=colors[name],
            label=name,
        )
        axes[1].axhline(
            kernel_results[name]["predicted_gain"],
            color=colors[name],
            ls=styles[name],
            lw=1.0,
            alpha=0.75,
        )
    axes[0].set(
        xlabel=r"autonomous exposure $s$",
        ylabel=r"reciprocal weight $w(s)=1/K(t(s))$",
    )
    axes[1].set(
        xlabel=r"heterogeneity amplitude $\varepsilon$",
        ylabel=r"response gain $\|\delta\theta(T)\|/(\varepsilon\sqrt{N})$",
        xscale="log",
    )
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].text(
        0.04,
        0.06,
        "lines: kernel prediction\nmarkers: nonlinear dynamics",
        transform=axes[1].transAxes,
        fontsize=7.2,
        va="bottom",
    )
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    savefig(fig, "fig_reciprocal_kernel")

    summary["reciprocal_kernel"] = {
        "N": n,
        "T": t_end,
        "total_exposure": exposure,
        "epsilon_values": eps_values.tolist(),
        "protocols": {
            name: {
                "weight_mass": result["weight_mass"],
                "predicted_gain": result["predicted_gain"],
                "measured_gain": result["measured_gain"],
                "relative_error": result["relative_error"],
            }
            for name, result in kernel_results.items()
        },
    }


def integrate_ou_variance(t_grid, lam, dnoise, v0, k_values):
    dt = np.diff(t_grid)
    v = np.empty_like(t_grid)
    v[0] = v0
    for q, h in enumerate(dt):
        # Exact update for a piecewise-constant rate over each small interval.
        rate = lam * 0.5 * (k_values[q] + k_values[q + 1])
        decay = np.exp(-2.0 * rate * h)
        if rate > 1e-14:
            v[q + 1] = decay * v[q] + dnoise * (1.0 - decay) / rate
        else:
            v[q + 1] = v[q] + 2.0 * dnoise * h
    return v


def euler_maruyama_batch(theta0, a, t_grid, k_values, dnoise, rng):
    theta = theta0.copy()
    for q, h in enumerate(np.diff(t_grid)):
        k_mid = 0.5 * (k_values[q] + k_values[q + 1])
        theta += h * k_mid * kuramoto_force(theta, a)
        if dnoise > 0:
            theta += np.sqrt(2.0 * dnoise * h) * rng.normal(size=theta.shape)
    return theta


def euler_maruyama_mode_variance(
    theta0, a, t_grid, k_values, dnoise, mode, rng, record_every=20
):
    """Track an ensemble variance projected on one normalized graph mode."""
    def variance_and_se(values):
        count = len(values)
        centered = values - np.mean(values)
        variance = float(np.sum(centered**2) / (count - 1))
        fourth = float(np.mean(centered**4))
        variance_of_variance = (
            fourth - (count - 3.0) * variance**2 / (count - 1.0)
        ) / count
        return variance, float(np.sqrt(max(variance_of_variance, 0.0)))

    theta = theta0.copy()
    times = [float(t_grid[0])]
    variance0, se0 = variance_and_se(theta @ mode)
    variances = [variance0]
    standard_errors = [se0]
    for q, h in enumerate(np.diff(t_grid)):
        k_mid = 0.5 * (k_values[q] + k_values[q + 1])
        theta += h * k_mid * kuramoto_force(theta, a)
        if dnoise > 0:
            theta += np.sqrt(2.0 * dnoise * h) * rng.normal(size=theta.shape)
        if (q + 1) % record_every == 0 or q + 1 == len(t_grid) - 1:
            times.append(float(t_grid[q + 1]))
            variance, standard_error = variance_and_se(theta @ mode)
            variances.append(variance)
            standard_errors.append(standard_error)
    return np.asarray(times), np.asarray(variances), np.asarray(standard_errors)


def experiment_stochastic_schedule(summary: dict):
    rng_graph = np.random.default_rng(SEED + 2)
    n = 40
    a = er_graph(n, 0.16, rng_graph)
    vals, vecs = laplacian_eigensystem(a)
    lam2 = float(vals[1])
    mode2 = vecs[:, 1]
    t_end = 10.0
    exposure = 7.0
    protocols = protocol_functions(t_end, exposure)
    t_grid = np.linspace(0.0, t_end, 1001)

    # Bounded-control optimizer: delay all exposure and then saturate K_max.
    k_max = 1.4
    switch_time = t_end - exposure / k_max
    terminal_k = np.where(t_grid < switch_time, 0.0, k_max)
    terminal_k[np.argmin(np.abs(t_grid - switch_time))] = 0.5 * k_max
    mode_k_values = {
        name: np.asarray(kfun(t_grid), dtype=float)
        for name, (kfun, _) in protocols.items()
    }
    mode_k_values["terminal optimum"] = terminal_k

    # Panel (a): exact variance equation for the slow linear mode.
    d_ou = 0.02
    v0 = 0.20
    ou = {}
    for name, kvals in mode_k_values.items():
        ou[name] = integrate_ou_variance(t_grid, lam2, d_ou, v0, kvals)

    # Direct nonlinear-network test of the slow-mode covariance formula.
    # A random coefficient along the normalized second eigenvector gives the
    # prescribed initial mode variance while keeping node phases near coherence.
    m_mode = 512
    mode_init_rng = np.random.default_rng(SEED + 20)
    c2_initial = np.sqrt(v0) * mode_init_rng.normal(size=m_mode)
    theta_mode0 = c2_initial[:, None] * mode2[None, :]
    empirical_mode = {}
    for pi, (name, kvals) in enumerate(mode_k_values.items()):
        mode_rng = np.random.default_rng(SEED + 2000 + pi)
        times, variances, standard_errors = euler_maruyama_mode_variance(
            theta_mode0,
            a,
            t_grid,
            kvals,
            d_ou,
            mode2,
            mode_rng,
            record_every=20,
        )
        empirical_mode[name] = {
            "time": times,
            "variance": variances,
            "standard_error": standard_errors,
        }

    # Panel (b): nonlinear network, paired initial states, independent noise.
    m = 128
    init_rng = np.random.default_rng(SEED + 3)
    theta0 = init_rng.uniform(-np.pi, np.pi, size=(m, n))
    d_values = np.array([0.0, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2])
    final_stats = {name: {"mean": [], "sem": []} for name in protocols}
    for di, dnoise in enumerate(d_values):
        for pi, (name, (kfun, _)) in enumerate(protocols.items()):
            kvals = np.asarray(kfun(t_grid), dtype=float)
            run_rng = np.random.default_rng(SEED + 1000 + 31 * di + pi)
            theta_f = euler_maruyama_batch(theta0, a, t_grid, kvals, float(dnoise), run_rng)
            rr, _ = order_parameter(theta_f)
            final_stats[name]["mean"].append(float(np.mean(rr)))
            final_stats[name]["sem"].append(float(np.std(rr, ddof=1) / np.sqrt(m)))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    colors = {
        "constant": "#222222",
        "front-loaded": "#d95f02",
        "back-loaded": "#1b9e77",
        "terminal optimum": "#1f78b4",
    }
    styles = {
        "constant": "-",
        "front-loaded": "--",
        "back-loaded": ":",
        "terminal optimum": "-.",
    }
    for name in mode_k_values:
        axes[0].plot(t_grid, ou[name], styles[name], color=colors[name], lw=1.8, label=name)
        axes[0].errorbar(
            empirical_mode[name]["time"][::2],
            empirical_mode[name]["variance"][::2],
            yerr=empirical_mode[name]["standard_error"][::2],
            fmt="o",
            ms=2.8,
            mfc="white",
            mec=colors[name],
            mew=0.8,
            ecolor=colors[name],
            elinewidth=0.55,
            capsize=1.2,
        )
    for name in protocols:
        axes[1].errorbar(
            d_values,
            final_stats[name]["mean"],
            yerr=final_stats[name]["sem"],
            marker="o",
            ms=3.5,
            lw=1.3,
            capsize=2,
            color=colors[name],
            label=name,
        )
    axes[0].set(xlabel=r"physical time $t$", ylabel=r"slow-mode variance $v_2(t)$")
    axes[1].set(xlabel=r"noise strength $D$", ylabel=r"final coherence $R(T)$", xlim=(-1e-3, 3.2e-2))
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].plot([], [], "o", ms=3, mfc="white", mec="0.35", label="nonlinear ensemble")
    axes[0].legend(frameon=False, fontsize=7.5)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    savefig(fig, "fig_stochastic_schedule")

    summary["stochastic_schedule"] = {
        "N": n,
        "M": m,
        "lambda2": lam2,
        "T": t_end,
        "total_exposure": exposure,
        "K_max": k_max,
        "terminal_switch_time": switch_time,
        "OU_D": d_ou,
        "OU_final_variance": {name: float(ou[name][-1]) for name in mode_k_values},
        "mode_validation_M": m_mode,
        "mode_empirical_final_variance": {
            name: float(empirical_mode[name]["variance"][-1]) for name in mode_k_values
        },
        "mode_empirical_final_standard_error": {
            name: float(empirical_mode[name]["standard_error"][-1]) for name in mode_k_values
        },
        "mode_empirical_final_relative_error": {
            name: float(
                abs(empirical_mode[name]["variance"][-1] - ou[name][-1])
                / ou[name][-1]
            )
            for name in mode_k_values
        },
        "D_values": d_values.tolist(),
        "final_R": final_stats,
    }


def rk4_autonomous(theta, a, ds):
    k1 = kuramoto_force(theta, a)
    k2 = kuramoto_force(theta + 0.5 * ds * k1, a)
    k3 = kuramoto_force(theta + 0.5 * ds * k2, a)
    k4 = kuramoto_force(theta + ds * k3, a)
    return theta + ds * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0


def experiment_spectral_modes(summary: dict):
    rng = np.random.default_rng(SEED + 4)
    graphs = {
        "ER $p=0.08$": er_graph(60, 0.08, rng),
        "ER $p=0.14$": er_graph(60, 0.14, rng),
        "ring": ring_graph(60),
    }
    x_grid = np.linspace(0.0, 4.0, 401)
    curves = {}
    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    colors = ["#7570b3", "#1b9e77", "#d95f02"]
    for color, (name, a) in zip(colors, graphs.items()):
        vals, vecs = laplacian_eigensystem(a)
        lam2 = float(vals[1])
        v2 = vecs[:, 1]
        # A small rms amplitude keeps the evolution in the controlled
        # Laplacian-linearized regime.
        theta = 0.05 * v2 / np.sqrt(np.mean(v2**2))
        projection0 = float(v2 @ theta)
        ds = min(0.01, 0.01 / max(1.0, float(vals[-1]))) * 4.0
        # Integrate and sample by x=lambda_2 s.
        s_targets = x_grid / lam2
        amps = np.empty_like(x_grid)
        amps[0] = 1.0
        s_now = 0.0
        q = 1
        while q < len(s_targets):
            h = min(ds, s_targets[q] - s_now)
            theta = rk4_autonomous(theta, a, h)
            s_now += h
            if abs(s_now - s_targets[q]) < 1e-11:
                amps[q] = abs(float(v2 @ theta) / projection0)
                q += 1
        curves[name] = {"lambda2": lam2, "amplitude": amps.tolist()}
        ax.plot(x_grid, amps, color=color, lw=1.5, label=name)
    ax.plot(x_grid, np.exp(-x_grid), "k--", lw=1.4, label=r"$e^{-\lambda_2 s}$")
    ax.set(xlabel=r"spectral exposure $\lambda_2 s$", ylabel=r"normalized slow-mode amplitude", yscale="log", ylim=(1e-2, 1.1))
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    savefig(fig, "fig_spectral_modes")
    summary["spectral_modes"] = curves


def ring_force(theta):
    return np.sin(np.roll(theta, -1, axis=-1) - theta) + np.sin(np.roll(theta, 1, axis=-1) - theta)


def rk2_ring(theta, ds):
    k1 = ring_force(theta)
    return theta + 0.5 * ds * (k1 + ring_force(theta + ds * k1))


def winding(theta):
    increments = wrap(np.roll(theta, -1, axis=-1) - theta)
    return np.rint(np.sum(increments, axis=-1) / TWOPI).astype(int)


def experiment_ring_topology(summary: dict):
    rng = np.random.default_rng(SEED + 5)
    n = 80
    m = 400
    theta = rng.uniform(-np.pi, np.pi, size=(m, n))
    lam2 = float(2.0 - 2.0 * np.cos(TWOPI / n))
    x_targets = np.array([0.02, 0.05, 0.10, 0.20, 0.40, 0.80, 1.60, 3.20])
    s_targets = x_targets / lam2
    ds = 0.04
    records = []
    s_now = 0.0
    for target in s_targets:
        while s_now < target - 1e-13:
            h = min(ds, target - s_now)
            theta = rk2_ring(theta, h)
            s_now += h
        ww = winding(theta)
        rr, _ = order_parameter(theta)
        cb = np.mean(np.cos(np.roll(theta, -1, axis=-1) - theta), axis=-1)
        records.append({"W": ww.copy(), "R": rr.copy(), "Cb": cb.copy()})

    # Sector probabilities versus matched spectral exposure.
    categories = {
        r"$W=0$": lambda w: w == 0,
        r"$|W|=1$": lambda w: np.abs(w) == 1,
        r"$|W|=2$": lambda w: np.abs(w) == 2,
        r"$|W|\geq3$": lambda w: np.abs(w) >= 3,
    }
    probs = {key: [] for key in categories}
    for rec in records:
        for key, test in categories.items():
            probs[key].append(float(np.mean(test(rec["W"]))))

    final = records[-1]
    absw = np.abs(final["W"])
    unique = np.arange(0, min(5, int(absw.max())) + 1)
    cond_r = []
    cond_c = []
    counts = []
    for q in unique:
        mask = absw == q
        counts.append(int(mask.sum()))
        cond_r.append(float(np.mean(final["R"][mask])) if mask.any() else np.nan)
        cond_c.append(float(np.mean(final["Cb"][mask])) if mask.any() else np.nan)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    colors = ["#222222", "#1b9e77", "#7570b3", "#d95f02"]
    for color, key in zip(colors, categories):
        axes[0].plot(x_targets, probs[key], marker="o", ms=3.5, lw=1.4, color=color, label=key)
    axes[0].set(xlabel=r"spectral exposure $\lambda_2 s$", ylabel="sector probability", xscale="log", ylim=(-0.03, 1.03))
    axes[0].set_xticks([0.02, 0.05, 0.1, 0.5, 1.0, 3.2])
    axes[0].set_xticklabels(["0.02", "0.05", "0.1", "0.5", "1", "3.2"])
    axes[0].legend(frameon=False, fontsize=8)
    width = 0.36
    axes[1].bar(unique - width / 2, cond_r, width, color="#7570b3", label=r"global $R$")
    axes[1].bar(unique + width / 2, cond_c, width, color="#e6ab02", label=r"bond coherence $C_b$")
    for q, count in zip(unique, counts):
        axes[1].text(q, 1.015, str(count), ha="center", va="bottom", fontsize=7)
    axes[1].set(xlabel=r"final winding magnitude $|W|$", ylabel="conditional mean", ylim=(0, 1.13), xticks=unique)
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    savefig(fig, "fig_ring_topology")

    summary["ring_topology"] = {
        "N": n,
        "M": m,
        "lambda2": lam2,
        "x_targets": x_targets.tolist(),
        "s_targets": s_targets.tolist(),
        "sector_probabilities": probs,
        "final_conditional_absW": unique.tolist(),
        "final_counts": counts,
        "final_conditional_R": cond_r,
        "final_conditional_Cb": cond_c,
    }


def experiment_phase_estimability(summary: dict):
    rng = np.random.default_rng(SEED + 6)
    ns = [20, 50, 100, 200]
    concentrations = [0.3, 0.6, 1.0, 2.0, 4.0, 8.0]
    sigma = 0.04
    nconfig = 28
    nobs = 320
    all_points = []
    for n in ns:
        for kap in concentrations:
            for _ in range(nconfig):
                theta = rng.vonmises(0.0, kap, size=n)
                r, psi = order_parameter(theta)
                if r < 0.04:
                    continue
                eps = sigma * rng.normal(size=(nobs, n))
                _, psi_hat = order_parameter(theta[None, :] + eps)
                err = wrap(psi_hat - psi)
                mse = float(np.mean(err**2))
                # If the microscopic template is known up to a rotation, the
                # full-sample circular MLE removes the template before averaging.
                template_err = np.angle(np.mean(np.exp(1j * eps), axis=1))
                template_mse = float(np.mean(template_err**2))
                q2 = float(np.mean(np.cos(theta - psi) ** 2))
                x = float(n * r**2)
                scaled = float(n * r**2 * mse / sigma**2)
                efficiency = float(template_mse / mse)
                efficiency_prediction = float(r**2 / q2)
                all_points.append(
                    (
                        n,
                        x,
                        r,
                        mse,
                        scaled,
                        q2,
                        template_mse,
                        efficiency,
                        efficiency_prediction,
                    )
                )
    arr = np.array(all_points, dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.8))
    palette = {20: "#d95f02", 50: "#1b9e77", 100: "#7570b3", 200: "#1f78b4"}
    for n in ns:
        mask = arr[:, 0] == n
        axes[0].scatter(arr[mask, 1], arr[mask, 3], s=8, alpha=0.35, color=palette[n], label=f"N={n}")
    xx = np.logspace(np.log10(max(0.3, arr[:, 1].min())), np.log10(arr[:, 1].max()), 200)
    axes[0].plot(xx, sigma**2 / xx, "k--", lw=1.3, label=r"$\sigma^2/(NR^2)$")
    axes[0].set(xlabel=r"phase signal-to-noise $NR^2$", ylabel=r"wrapped phase MSE", xscale="log", yscale="log")
    axes[0].legend(frameon=False, fontsize=7, ncol=2)

    axes[1].scatter(arr[:, 5], arr[:, 4], s=9, alpha=0.30, color="#7570b3")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1.2)
    axes[1].set(
        xlabel=r"predicted prefactor $q_2$",
        ylabel=r"measured $NR^2\,\mathrm{MSE}/\sigma^2$",
        xlim=(0, 1.02),
        ylim=(0, 1.2),
    )

    axes[2].scatter(
        arr[:, 2],
        arr[:, 8],
        s=7,
        alpha=0.20,
        color="#e6ab02",
        label=r"prediction $R^2/q_2$",
    )
    bins = np.linspace(0.04, 1.0, 11)
    centers = []
    medians = []
    lower = []
    upper = []
    for low, high in zip(bins[:-1], bins[1:]):
        mask = (arr[:, 2] >= low) & (arr[:, 2] < high)
        if np.sum(mask) < 3:
            continue
        values = arr[mask, 7]
        center = float(np.median(arr[mask, 2]))
        median = float(np.median(values))
        q25, q75 = np.quantile(values, [0.25, 0.75])
        centers.append(center)
        medians.append(median)
        lower.append(median - float(q25))
        upper.append(float(q75) - median)
    axes[2].errorbar(
        centers,
        medians,
        yerr=np.vstack([lower, upper]),
        fmt="o",
        ms=4,
        capsize=2,
        color="#1f78b4",
        label="measured efficiency",
    )
    axes[2].axhline(1.0, color="k", ls="--", lw=1.0, label="Cramér--Rao limit")
    axes[2].set(
        xlabel=r"configuration coherence $R$",
        ylabel=r"efficiency of $\arg\widetilde Z$",
        xlim=(0, 1.02),
        ylim=(0, 1.12),
    )
    axes[2].legend(frameon=False, fontsize=7)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    savefig(fig, "fig_phase_estimability")

    summary["phase_estimability"] = {
        "N_values": ns,
        "concentrations": concentrations,
        "sigma_observation": sigma,
        "configurations_per_point": nconfig,
        "observations_per_configuration": nobs,
        "number_of_configurations": int(arr.shape[0]),
        "median_relative_scaled_error_to_q2": float(np.median(np.abs(arr[:, 4] - arr[:, 5]) / np.maximum(arr[:, 5], 1e-12))),
        "median_template_mse_over_cramer_rao": float(
            np.median(arr[:, 0] * arr[:, 6] / sigma**2)
        ),
        "median_absolute_efficiency_error": float(
            np.median(np.abs(arr[:, 7] - arr[:, 8]))
        ),
    }


def main():
    plt.rcParams.update({
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "figure.dpi": 120,
    })
    summary = {"seed": SEED}
    experiment_clock_equivalence(summary)
    experiment_reciprocal_kernel(summary)
    experiment_stochastic_schedule(summary)
    experiment_spectral_modes(summary)
    experiment_ring_topology(summary)
    experiment_phase_estimability(summary)
    with (DATADIR / "numerical_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
