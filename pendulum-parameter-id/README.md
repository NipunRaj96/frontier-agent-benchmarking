# Task 1: Non-Linear Pendulum Parameter Identification

> **Category**: Scientific Computing & Domain Science  
> **Sub-Category**: Physics & Non-linear Dynamics  
> **Domain**: System Identification, Classical Mechanics, Numerical ODE Integration  
> **Estimated Expert Effort**: ~3.0 Hours  

---

## 📌 Problem Overview

In control systems, robotics, and aerospace engineering, system identification is the process of constructing mathematical models of dynamical systems from measured input-output data. 

This benchmark evaluates an autonomous AI agent's ability to extract the true physical parameters of a **forced, non-linear damped pendulum with quadratic air drag** from noisy, irregularly sampled time-series telemetry, and subsequently forecast future trajectory states.

---

## ⚙️ Mathematical Formulation

The physical system is governed by the second-order non-linear differential equation:

$$\frac{d^2\theta}{dt^2} + \gamma \left|\frac{d\theta}{dt}\right|\frac{d\theta}{dt} + \frac{g}{L}\sin(\theta) = A\cos(\omega_d t)$$

where standard gravitational acceleration is fixed at $g = 9.81\text{ m/s}^2$.

### Unknown Physical Parameters to Identify:
1. **$\gamma$ (`gamma`)**: Quadratic aerodynamic damping coefficient (dimensionless, true $\gamma = 0.35$).
2. **$L$ (`L`)**: Effective pendulum rod length in meters (true $L = 0.85\text{ m}$).
3. **$A$ (`A`)**: Periodic driving force acceleration amplitude in $\text{rad/s}^2$ (true $A = 1.20\text{ rad/s}^2$).
4. **$\omega_d$ (`omega_d`)**: External driving frequency in $\text{rad/s}$ (true $\omega_d = 4.80\text{ rad/s}$).

### Forecast Requirement:
Using the identified ODE parameters, the agent must compute a 50-step forward numerical trajectory forecast of angular displacement $\theta(t)$ starting at $t_{\text{start}} = t_{\text{max}} + 0.02\text{ s}$ evaluated at fixed intervals $\Delta t = 0.02\text{ s}$ ($t_k = t_{\text{start}} + k \times 0.02\text{ s}$ for $k \in [0, 49]$).

---

## 🧠 Why This Task Stumps Frontier LLM Agents

1. **Derivative Noise Amplification**:
   - The telemetry contains Gaussian sensor noise ($\sigma_\theta = 0.002\text{ rad}, \sigma_\omega = 0.003\text{ rad/s}$) and timestamp jitter ($\pm 3\text{ ms}$).
   - Naive finite-difference derivatives $(\theta_{i+1} - \theta_i)/\Delta t$ drastically amplify high-frequency noise, causing parameter estimations (especially damping $\gamma$) to deviate by $>15\%$.
2. **Defeating the FFT Shortcut**:
   - The natural frequency of the pendulum is $\omega_0 = \sqrt{g/L} \approx 3.4\text{ rad/s}$.
   - The true driving frequency is shifted to $\omega_d = 4.8\text{ rad/s}$.
   - Performing a standard Fast Fourier Transform (FFT) peak detection on $\theta(t)$ picks up the decaying natural resonance transient ($\approx 3.35\text{ rad/s}$), producing a $\sim 30\%$ frequency error.
3. **Non-Convex Simulation Traps**:
   - Direct numerical ODE simulation optimization over a 30-second window suffers from severe non-convexity, chaotic phase sensitivity, and local minima traps.

---

## 💡 Solution Architecture (Collocation OLS Grid Search)

The reference solution (`solution/solve.py`) employs a two-tier collocation strategy:
1. **Low-Pass Spline Filtering**:
   - Fit `UnivariateSpline(k=5, s=N * 1e-6)` on measured $\theta(t)$ and $\omega(t)$.
   - Differentiate the smoothed angular velocity $\omega(t)$ spline once to obtain robust angular acceleration $\alpha(t) = d^2\theta/dt^2$.
2. **Linear Collocation Matrix Formulation**:
   - For any fixed candidate $\omega_d$, the ODE is strictly linear in $[\gamma, g/L, A]$:
     $$\alpha(t) = \begin{bmatrix} -|\omega(t)|\omega(t) & -\sin(\theta(t)) & \cos(\omega_d t) \end{bmatrix} \begin{bmatrix} \gamma \\ g/L \\ A \end{bmatrix}$$
   - Solving this via Ordinary Least Squares (OLS) converts a 4D non-linear optimization into a fast 1D grid search over $\omega_d \in [1, 7]\text{ rad/s}$ (coarse pass: 6,000 points; fine refinement: 50,000 points).
3. **Forward RK45 Trajectory Forecasting**:
   - Initialized from the smoothed state $[\theta(t_{\text{max}}), \omega(t_{\text{max}})]$, the fitted ODE is forward-integrated over 50 steps using adaptive Runge-Kutta 4th/5th order (`scipy.integrate.solve_ivp`).

---

## 📂 Directory Structure

```text
pendulum-parameter-id/
├── environment/
│   ├── Dockerfile         # Python 3.13-slim image (NumPy, SciPy, Pandas, Pytest)
│   ├── .dockerignore      # Prevents context leakage
│   └── data/
│       └── pendulum_telemetry.csv  # 1501 rows of noisy 50 Hz time-series data
├── instruction.md         # Pure problem specification provided to the agent
├── solution/
│   ├── solve.sh           # Oracle entrypoint execution script
│   └── solve.py           # Collocation OLS + RK45 solver
├── tests/
│   ├── test.sh            # Verifier entrypoint
│   ├── run_tests.py       # Atomic CTRF and reward.txt harness
│   └── test_outputs.py    # Pytest evaluation assertions
└── task.toml              # Harbor task configuration and resource limits
```

---

## 🎯 Verification & Acceptance Criteria

The verifier (`tests/test_outputs.py`) evaluates `/app/output/calibrated_parameters.json`:

| Metric | Target / Ground Truth | Enforced Tolerance Band |
| :--- | :--- | :--- |
| **Damping ($\gamma$)** | `0.35` | $\pm 3.0\%$ (`0.3395` – `0.3605`) |
| **Length ($L$)** | `0.85 m` | $\pm 1.0\%$ (`0.8415` – `0.8585 m`) |
| **Amplitude ($A$)** | `1.20 rad/s²` | $\pm 2.0\%$ (`1.1760` – `1.2240 rad/s²`) |
| **Frequency ($\omega_d$)** | `4.80 rad/s` | $\pm 0.5\%$ (`4.7760` – `4.8240 rad/s`) |
| **Trajectory Forecast** | 50 points @ 0.02s | **$\text{MAE} \le 0.025\text{ radians}$** against clean ODE |

---

## 🚀 How to Run Locally

### With Harbor CLI:
```bash
# Run the oracle solution
harbor run -p pendulum-parameter-id --agent oracle

# Run a baseline non-action agent
harbor run -p pendulum-parameter-id --agent nop
```
