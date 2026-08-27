# Frontier Agent Benchmarking Suite

> **Rigorous, real-world evaluation benchmarks designed for frontier autonomous AI coding agents (Claude 3.7 Sonnet, Claude 3.5 Sonnet, GPT-4o, OpenAI o1/o3, Gemini 2.0).**

Compatible with the **Terminal-Bench 2 / Harbor** benchmarking framework.

---

## 🎯 Overview & Philosophy

Evaluating frontier language models on real-world engineering requires benchmarks that move beyond basic syntax, isolated unit tests, and memorized algorithmic templates. This repository hosts complex, containerized evaluation environments spanning **Scientific Computing, Physics Modeling, Non-linear Optimization, and Distributed Data Engineering**.

### Core Benchmark Design Principles
1. **Explicit Estimand, Hidden Estimator**: Every task unambiguously defines the required mathematical outputs, physical dynamics, and output schemas without disclosing algorithmic recipes, package shortcuts, or heuristic hints.
2. **Engineered Anti-Shortcut Guards**: Tasks are engineered to defeat superficial heuristics (e.g., shifting driving frequencies away from natural resonance to defeat naive FFT peak-picking; enforcing strict causal temporal boundaries to prevent future data leakage).
3. **Deterministic & Isolated Verification**: Evaluated inside pinned Docker containers using Pytest CTRF reporting, atomic verifier score logging (`reward.txt`, `verifier_result.json`), and strict tolerance brackets calibrated against legitimate numerical variation.

---

## 📋 Task Catalog

| Task Directory | Category & Domain | Primary Technology Stack | Difficulty | Key Competency |
| :--- | :--- | :--- | :--- | :--- |
| [**`pendulum-parameter-id`**](./pendulum-parameter-id) | **Scientific Computing & Physics** | Python 3.13, SciPy (`solve_ivp`, `UnivariateSpline`), NumPy, Pandas | Expert (3.0h) | Non-linear parameter identification with quadratic air drag under sensor jitter & forward trajectory forecasting. |
| [**`point-in-time-entity-resolution`**](./point-in-time-entity-resolution) | **Data Engineering & Analytics** | Python 3.13, DuckDB, Polars, PyArrow, Parquet | Lead Engineer (4.0h) | Multi-source schema drift reconciliation, causal point-in-time identity graph resolution, and dense daily rolling feature engineering. |

---

## 🔬 Task Highlights & Deep-Dives

### 1. [`pendulum-parameter-id`](./pendulum-parameter-id) (Physics & Scientific Computing)
* **Problem**: Extract four physical parameters ($\gamma, L, A, \omega_d$) of a non-linear driven-damped pendulum from noisy, jittered 50 Hz sensor telemetry:
  $$\frac{d^2\theta}{dt^2} + \gamma \left|\frac{d\theta}{dt}\right|\frac{d\theta}{dt} + \frac{g}{L}\sin(\theta) = A\cos(\omega_d t)$$
* **Core Challenges**:
  * Naive finite-difference derivatives amplify sensor noise by >15%, leading to optimization divergence.
  * Natural frequency resonance ($\omega_0 \approx 3.4\text{ rad/s}$) obscures the true driving frequency ($\omega_d = 4.8\text{ rad/s}$), rendering simple FFT frequency extraction ineffective.
  * Solved via two-pass spline collocation design matrices and forward Runge-Kutta (RK45) trajectory integration.
* **Tolerances**: $\gamma \pm 3\%$, $L \pm 1\%$, $A \pm 2\%$, $\omega_d \pm 0.5\%$, and Forecast MAE $\le 0.025\text{ rad}$.
* 📖 *Read the full technical specification in [`pendulum-parameter-id/README.md`](./pendulum-parameter-id/README.md).*

### 2. [`point-in-time-entity-resolution`](./point-in-time-entity-resolution) (Data Engineering & Analytics)
* **Problem**: Ingest 18 months of raw, asynchronous, multi-source event streams, reconcile structural schema evolution, resolve causal identity links, and build a production-grade analytical Parquet feature store.
* **Core Challenges**:
  * Resolving anonymous sessions to authenticated accounts strictly *as-of* the event timestamp (preventing retroactive target leakage).
  * Reconciling schema drift across multiple log versions without dropping unmapped nested payload structures.
  * Constructing a zero-gap dense daily feature grid with 7-day active and 30-day rolling monetary window aggregations.
* **Tolerances**: Strict schema matching, primary key uniqueness, and float accumulation tolerance $\le 10^{-4}$.
* 📖 *Read the full technical specification in [`point-in-time-entity-resolution/README.md`](./point-in-time-entity-resolution/README.md).*

---

## 🏗️ Harbor Task Architecture

Each benchmark task is self-contained and structured according to standard Harbor specifications:

```text
task-directory/
├── README.md              # Deep-dive problem statement & technical breakdown
├── environment/
│   ├── Dockerfile         # Pinned base image & pre-installed dependencies
│   ├── .dockerignore      # Build context boundary protection
│   └── data/              # Input datasets and raw telemetry
├── instruction.md         # Direct, neutral specification provided to the agent
├── solution/
│   ├── solve.sh           # Oracle entrypoint
│   └── solve.py           # Validated reference solution pipeline
├── tests/
│   ├── test.sh            # Verifier execution harness
│   ├── run_tests.py       # Atomic score and CTRF logging wrapper (where applicable)
│   └── test_outputs.py    # Pytest evaluation assertions
└── task.toml              # Metadata, timeouts, resource limits & rubric scoring
```

---

## 🚀 Running Local Evaluations

### Prerequisites
- [Docker](https://www.docker.com/) installed and running
- [Harbor](https://github.com/laude-institute/harbor) CLI installed (`uv tool install harbor`)

### Execute Oracle Validation (Reference Solution)
```bash
# Test the pendulum parameter identification task
harbor run -p pendulum-parameter-id --agent oracle

# Test the point-in-time entity resolution task
harbor run -p point-in-time-entity-resolution --agent oracle

# Test baseline agent (ensuring reward is 0.0 when nothing is executed)
harbor run -p pendulum-parameter-id --agent nop
harbor run -p point-in-time-entity-resolution --agent nop
```

### Run Custom Agent Evaluations
```bash
harbor run -p pendulum-parameter-id --agent claude-code:anthropic/claude-3-7-sonnet
```

---

## 📄 License & Attribution
Designed and maintained by [Nipun Raj](https://github.com/NipunRaj96). Benchmark environments and tasks are provided for autonomous AI research, model evaluation, and safety testing.
