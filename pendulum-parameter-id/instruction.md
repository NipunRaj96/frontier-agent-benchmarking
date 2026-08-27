Noisy time-series telemetry is located at `/app/data/pendulum_telemetry.csv` with columns `t` (time in seconds), `theta` (angular displacement in radians), and `omega` (angular velocity in rad/s). Non-uniform time sampling, measurement noise, and sensor calibration offsets are present.

System dynamics follow the second-order non-linear driven damped pendulum ordinary differential equation:

$$\frac{d^2\theta}{dt^2} + \gamma \left|\frac{d\theta}{dt}\right|\frac{d\theta}{dt} + \frac{g}{L}\sin(\theta) = A\cos(\omega_d t)$$

with standard gravity $g = 9.81\text{ m/s}^2$. Unknown parameters to determine:

- `gamma`: quadratic damping coefficient $\gamma$ (dimensionless)
- `L`: pendulum length $L$ in metres
- `A`: driving force amplitude $A$ in $\text{rad/s}^2$
- `omega_d`: driving frequency $\omega_d$ in rad/s

ODE parameters are fitted using telemetry from `/app/data/pendulum_telemetry.csv`. Initial conditions for ODE integration are determined from telemetry at $t = 0$.

The identified parameters must satisfy the following precision tolerances relative to true physical values:
- `gamma` ($\gamma$): within $\pm 3\%$
- `L`: within $\pm 1\%$
- `A`: within $\pm 2\%$
- `omega_d` ($\omega_d$): within $\pm 0.5\%$

A 50-step forecast of angular displacement $\theta(t)$ is required starting after dataset completion time $t_{\text{max}}$:

$$t_{\text{start}} = t_{\text{max}} + 0.02$$

Forecast evaluation points are evaluated at fixed time increments $\Delta t = 0.02\text{ s}$:

$$t_k = t_{\text{start}} + k \times 0.02, \quad k \in \{0, 1, \dots, 49\}$$

Future states are calculated by forward numerical integration of the fitted ODE starting from the state at $t_{\text{max}}$. The 50-step forecast array for angular displacement theta(t) must achieve a Mean Absolute Error (MAE) of <= 0.025 radians against the reference trajectory.

Fitted parameters and trajectory predictions must be saved to `/app/output/calibrated_parameters.json` matching the exact schema:

```json
{
  "gamma": <float>,
  "L": <float>,
  "A": <float>,
  "omega_d": <float>,
  "forecast_theta": [<float>, <float>, ..., <float>]
}
```

The key `forecast_theta` requires an array of 50 floating-point numbers ordered by timestamp.
