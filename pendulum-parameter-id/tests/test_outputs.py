import json
import math
import os
import pytest
import numpy as np
from scipy.integrate import solve_ivp

GT = {
    "gamma": 0.35,
    "L": 0.85,
    "A": 1.2,
    "omega_d": 4.8,
}
G = 9.81

TOL = {
    "gamma": 0.03,
    "L": 0.01,
    "A": 0.02,
    "omega_d": 0.005,
}

OUTPUT_FILE = "/app/output/calibrated_parameters.json"
DATA_FILE = "/app/data/pendulum_telemetry.csv"

FORECAST_N = 50
FORECAST_DT = 0.02
FORECAST_MAE_LIMIT = 0.025


def _load_output():
    if not os.path.isfile(OUTPUT_FILE):
        return {}
    try:
        with open(OUTPUT_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


def _pendulum_ode(t, y, gamma, L, A, omega_d):
    theta, omega = y
    d2theta = (-gamma * omega * abs(omega)
               - (G / L) * math.sin(theta)
               + A * math.cos(omega_d * t))
    return [omega, d2theta]


def _reference_forecast(t_final, y_final, n=50, dt=0.02):
    gamma = GT["gamma"]
    L = GT["L"]
    A = GT["A"]
    omega_d = GT["omega_d"]
    t_start = t_final + dt
    t_end = t_start + (n - 1) * dt
    t_eval = np.linspace(t_start, t_end, n)
    sol = solve_ivp(
        _pendulum_ode,
        [t_final, t_end],
        y_final,
        args=(gamma, L, A, omega_d),
        method="RK45",
        t_eval=t_eval,
        rtol=1e-10,
        atol=1e-13,
    )
    assert sol.success, f"Reference forecast integration failed: {sol.message}"
    return sol.y[0]


def _get_t_max_and_final_state():
    import pandas as pd
    df = pd.read_csv(DATA_FILE).sort_values("t").reset_index(drop=True)
    t_max = float(df["t"].iloc[-1])

    t_arr = np.linspace(0.0, t_max, 10000)
    sol = solve_ivp(
        _pendulum_ode,
        [0.0, t_max],
        [0.4, 0.0],
        args=(GT["gamma"], GT["L"], GT["A"], GT["omega_d"]),
        method="RK45",
        t_eval=t_arr,
        rtol=1e-10,
        atol=1e-13,
    )
    assert sol.success
    y_final = [float(sol.y[0, -1]), float(sol.y[1, -1])]
    return t_max, y_final


@pytest.fixture(scope="module")
def output_data():
    return _load_output()


def test_output_file_exists():
    """Checks if calibrated_parameters.json exists at the required output location."""
    assert os.path.isfile(OUTPUT_FILE), f"Missing output file: {OUTPUT_FILE}"


def test_output_keys(output_data):
    """Checks if all required parameter and forecast keys exist in the output JSON."""
    required = {"gamma", "L", "A", "omega_d", "forecast_theta"}
    assert set(output_data.keys()) == required, (
        f"Keys must match exactly {required}, got {set(output_data.keys())}"
    )


def test_gamma(output_data):
    """Checks if the calculated gamma is within the 3.0% tolerance of ground truth."""
    assert "gamma" in output_data, "Key 'gamma' missing from output JSON"
    val = float(output_data["gamma"])
    gt = GT["gamma"]
    tol = TOL["gamma"]
    assert abs(val - gt) / gt <= tol, (
        f"gamma={val:.5f} deviates {abs(val-gt)/gt*100:.2f}% from GT={gt} (max {tol*100:.1f}%)"
    )


def test_L(output_data):
    """Checks if the calculated length L is within the 1.0% tolerance of ground truth."""
    assert "L" in output_data, "Key 'L' missing from output JSON"
    val = float(output_data["L"])
    gt = GT["L"]
    tol = TOL["L"]
    assert abs(val - gt) / gt <= tol, (
        f"L={val:.5f} deviates {abs(val-gt)/gt*100:.2f}% from GT={gt} (max {tol*100:.1f}%)"
    )


def test_A(output_data):
    """Checks if the calculated driving amplitude A is within the 2.0% tolerance of ground truth."""
    assert "A" in output_data, "Key 'A' missing from output JSON"
    val = float(output_data["A"])
    gt = GT["A"]
    tol = TOL["A"]
    assert abs(val - gt) / gt <= tol, (
        f"A={val:.5f} deviates {abs(val-gt)/gt*100:.2f}% from GT={gt} (max {tol*100:.1f}%)"
    )


def test_omega_d(output_data):
    """Checks if the calculated driving frequency omega_d is within the 0.5% tolerance of ground truth."""
    assert "omega_d" in output_data, "Key 'omega_d' missing from output JSON"
    val = float(output_data["omega_d"])
    gt = GT["omega_d"]
    tol = TOL["omega_d"]
    assert abs(val - gt) / gt <= tol, (
        f"omega_d={val:.5f} deviates {abs(val-gt)/gt*100:.3f}% from GT={gt} (max {tol*100:.2f}%)"
    )


def test_forecast_length(output_data):
    """Checks if forecast_theta contains exactly 50 predicted angle values."""
    assert "forecast_theta" in output_data, "Key 'forecast_theta' missing from output JSON"
    fc = output_data["forecast_theta"]
    assert len(fc) == FORECAST_N, (
        f"forecast_theta has {len(fc)} elements, expected {FORECAST_N}"
    )


def test_forecast_mae(output_data):
    """Checks if the forecast theta trajectory MAE is within the 0.025 rad error limit."""
    assert "forecast_theta" in output_data, "Key 'forecast_theta' missing from output JSON"
    fc = np.array(output_data["forecast_theta"], dtype=float)
    assert len(fc) == FORECAST_N, "forecast_theta length wrong, skipping MAE check"

    t_max, y_final = _get_t_max_and_final_state()
    ref = _reference_forecast(t_max, y_final, n=FORECAST_N, dt=FORECAST_DT)
    mae = float(np.mean(np.abs(fc - ref)))
    assert mae <= FORECAST_MAE_LIMIT, (
        f"Forecast MAE={mae:.4f} rad exceeds limit of {FORECAST_MAE_LIMIT} rad"
    )
