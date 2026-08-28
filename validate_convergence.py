#!/usr/bin/env python3
"""Independent convergence checks quoted in Appendix A."""

from __future__ import annotations

import json

import numpy as np
from scipy.integrate import solve_ivp

import simulate_revision as sim


def main():
    rng = np.random.default_rng(sim.SEED + 1)
    n = 60
    graph = sim.er_graph(n, 0.10, rng)
    theta0 = rng.uniform(-np.pi, np.pi, n)
    t_end = 12.0
    exposure = 8.0
    kfun = sim.protocol_functions(t_end, exposure)["constant"][0]
    final_r = []
    for max_step in (0.03, 0.015):
        sol = solve_ivp(
            lambda t, y: float(kfun(t)) * sim.kuramoto_force(y, graph),
            (0.0, t_end),
            theta0,
            method="DOP853",
            rtol=2e-11,
            atol=2e-12,
            max_step=max_step,
        )
        r, _ = sim.order_parameter(sol.y[:, -1])
        final_r.append(float(r))

    rng = np.random.default_rng(sim.SEED + 5)
    n = 80
    m = 100
    initial = rng.uniform(-np.pi, np.pi, size=(m, n))
    lam2 = 2.0 - 2.0 * np.cos(2.0 * np.pi / n)
    target = 3.2 / lam2
    ring_results = []
    for ds in (0.04, 0.02):
        theta = initial.copy()
        s_now = 0.0
        while s_now < target - 1e-13:
            h = min(ds, target - s_now)
            theta = sim.rk2_ring(theta, h)
            s_now += h
        w = sim.winding(theta)
        r, _ = sim.order_parameter(theta)
        cb = np.mean(
            np.cos(np.roll(theta, -1, axis=-1) - theta), axis=-1
        )
        ring_results.append((w, r, cb))

    # Coupled-path Euler--Maruyama check for the stochastic slow-mode test.
    rng_graph = np.random.default_rng(sim.SEED + 2)
    n_stochastic = 40
    graph_stochastic = sim.er_graph(n_stochastic, 0.16, rng_graph)
    _, vectors = sim.laplacian_eigensystem(graph_stochastic)
    mode2 = vectors[:, 1]
    m_stochastic = 128
    v0 = 0.20
    dnoise = 0.02
    coefficient_rng = np.random.default_rng(sim.SEED + 20)
    coefficients = np.sqrt(v0) * coefficient_rng.normal(size=m_stochastic)
    initial_stochastic = coefficients[:, None] * mode2[None, :]
    theta_coarse = initial_stochastic.copy()
    theta_fine = initial_stochastic.copy()
    noise_rng = np.random.default_rng(sim.SEED + 3000)
    t_end_stochastic = 10.0
    dt_coarse = 0.01
    dt_fine = 0.005
    kfun = sim.protocol_functions(t_end_stochastic, 7.0)["back-loaded"][0]
    for step in range(int(round(t_end_stochastic / dt_coarse))):
        t0 = step * dt_coarse
        z1 = noise_rng.normal(size=theta_fine.shape)
        z2 = noise_rng.normal(size=theta_fine.shape)
        for substep, z in enumerate((z1, z2)):
            midpoint = t0 + (substep + 0.5) * dt_fine
            theta_fine += (
                dt_fine
                * float(kfun(midpoint))
                * sim.kuramoto_force(theta_fine, graph_stochastic)
                + np.sqrt(2.0 * dnoise * dt_fine) * z
            )
        theta_coarse += (
            dt_coarse
            * float(kfun(t0 + 0.5 * dt_coarse))
            * sim.kuramoto_force(theta_coarse, graph_stochastic)
            + np.sqrt(2.0 * dnoise * dt_fine) * (z1 + z2)
        )
    projected_coarse = theta_coarse @ mode2
    projected_fine = theta_fine @ mode2
    stochastic_variances = [
        float(np.var(projected_coarse, ddof=1)),
        float(np.var(projected_fine, ddof=1)),
    ]

    report = {
        "clock_final_R": final_r,
        "clock_absolute_difference": abs(final_r[0] - final_r[1]),
        "ring_winding_mismatches": int(
            np.sum(ring_results[0][0] != ring_results[1][0])
        ),
        "ring_max_R_difference": float(
            np.max(np.abs(ring_results[0][1] - ring_results[1][1]))
        ),
        "ring_max_Cb_difference": float(
            np.max(np.abs(ring_results[0][2] - ring_results[1][2]))
        ),
        "stochastic_backloaded_final_v2_dt_0.01": stochastic_variances[0],
        "stochastic_backloaded_final_v2_dt_0.005": stochastic_variances[1],
        "stochastic_backloaded_relative_step_difference": float(
            abs(stochastic_variances[0] - stochastic_variances[1])
            / stochastic_variances[1]
        ),
    }
    output = sim.DATADIR / "convergence_summary.json"
    with output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
