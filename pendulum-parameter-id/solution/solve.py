#!/usr/bin/env python3
import json
import math
import os
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.interpolate import UnivariateSpline

G = 9.81
DATA_PATH = "/app/data/pendulum_telemetry.csv"
OUTPUT_PATH = "/app/output/calibrated_parameters.json"
S_FACTOR = 1e-6


def load_data(path: str):
    df = pd.read_csv(path).sort_values("t").reset_index(drop=True)
    return df["t"].to_numpy(), df["theta"].to_numpy(), df["omega"].to_numpy()


def fit_splines(t: np.ndarray, theta: np.ndarray, omega: np.ndarray, s_factor: float = S_FACTOR):
    s = len(t) * s_factor
    spl_theta = UnivariateSpline(t, theta, k=5, s=s)
    spl_omega = UnivariateSpline(t, omega, k=5, s=s)
    return spl_theta, spl_omega


def collocation_grid_search(t_eval: np.ndarray, theta_s: np.ndarray,
                             omega_s: np.ndarray, alpha_s: np.ndarray,
                             wd_lo: float = 1.0, wd_hi: float = 7.0,
                             n_coarse: int = 6000, n_fine: int = 50_000):
    sin_th = np.sin(theta_s)
    abs_om_om = np.abs(omega_s) * omega_s

    def _scan(wd_vals):
        best_wd, best_x, best_res = None, None, np.inf
        for wd in wd_vals:
            Phi = np.column_stack([-abs_om_om, -sin_th, np.cos(wd * t_eval)])
            x, _, _, _ = np.linalg.lstsq(Phi, alpha_s, rcond=None)
            gamma_c, gL_c, A_c = x
            if gL_c <= 0 or gamma_c <= 0 or A_c <= 0:
                continue
            residual = float(np.mean((Phi @ x - alpha_s) ** 2))
            if residual < best_res:
                best_res, best_wd, best_x = residual, wd, x.copy()
        return best_wd, best_x, best_res

    wd_coarse = np.linspace(wd_lo, wd_hi, n_coarse)
    wd1, x1, _ = _scan(wd_coarse)

    wd_fine = np.linspace(max(wd_lo, wd1 - 0.15), min(wd_hi, wd1 + 0.15), n_fine)
    wd2, x2, _ = _scan(wd_fine)

    gamma_f, gL_f, A_f = x2
    L_f = G / gL_f
    return gamma_f, L_f, A_f, wd2


def pendulum_ode(t: float, y, gamma: float, L: float, A: float, omega_d: float):
    theta, omega = y
    d2 = (-gamma * omega * abs(omega)
          - (G / L) * math.sin(theta)
          + A * math.cos(omega_d * t))
    return [omega, d2]


def forecast(params, y_final, t_final: float, n: int = 50, dt: float = 0.02):
    gamma, L, A, omega_d = params
    t_start = t_final + dt
    t_end = t_start + (n - 1) * dt
    t_eval = np.linspace(t_start, t_end, n)
    sol = solve_ivp(
        pendulum_ode, [t_final, t_end], y_final,
        args=(gamma, L, A, omega_d),
        method="RK45", t_eval=t_eval, rtol=1e-10, atol=1e-13,
    )
    if not sol.success:
        raise RuntimeError(f"Forecast integration failed: {sol.message}")
    return sol.y[0].tolist()


def main():
    t, theta, omega = load_data(DATA_PATH)
    spl_t, spl_o = fit_splines(t, theta, omega, s_factor=S_FACTOR)

    t_fine = np.linspace(t[0], t[-1], 4001)
    theta_f = spl_t(t_fine)
    omega_f = spl_o(t_fine)
    alpha_f = spl_o(t_fine, 1)

    trim = 100
    t_i = t_fine[trim:-trim]
    theta_i = theta_f[trim:-trim]
    omega_i = omega_f[trim:-trim]
    alpha_i = alpha_f[trim:-trim]

    gamma, L, A, omega_d = collocation_grid_search(
        t_i, theta_i, omega_i, alpha_i,
        wd_lo=1.0, wd_hi=7.0,
        n_coarse=6000, n_fine=50_000,
    )

    t_max = float(t[-1])
    y_final = [float(spl_t(t_max)), float(spl_o(t_max))]
    params = (gamma, L, A, omega_d)

    fc = forecast(params, y_final, t_max)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    result = {
        "gamma": float(gamma),
        "L": float(L),
        "A": float(A),
        "omega_d": float(omega_d),
        "forecast_theta": [float(v) for v in fc],
    }
    with open(OUTPUT_PATH, "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
