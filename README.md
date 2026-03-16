# 1D Euler Equations — Sod Shock Tube CFD Benchmark

**Course:** MEEN 698 — CFD for Engineering & Biological Applications  
**Institution:** Texas A&M University, J. Mike Walker '66 Department of Mechanical Engineering  
**Author:** Harshavardhan Ramachandran  

---

## Problem Description

This project implements and benchmarks four finite-volume schemes of increasing formal order for the **1D compressible Euler equations**, applied to the classical Sod shock tube problem. All schemes are verified against an exact Riemann solution.

### Governing Equations

The 1D Euler equations in conservative form:

$$\frac{\partial \mathbf{Q}}{\partial t} + \frac{\partial \mathbf{F}(\mathbf{Q})}{\partial x} = 0$$

where **Q** = [ρ, ρu, E]ᵀ and **F** = [ρu, ρu² + p, u(E + p)]ᵀ

Closed by the ideal-gas equation of state: p = (γ − 1)(E − ½ρu²), γ = 1.4

### Sod Shock Tube Setup

| | ρ | u | p | E |
|---|---|---|---|---|
| **Left state** (x < 0.5) | 1.0 | 0.0 | 1.0 | 2.5 |
| **Right state** (x > 0.5) | 0.125 | 0.0 | 0.1 | 0.25 |

- **Domain:** x ∈ [0, 1], discontinuity at x₀ = 0.5
- **Final time:** T = 0.1644
- **Boundary conditions:** Fixed ghost-cell states equal to initial left/right states
- **Time stepping:** Adaptive CFL condition — Δt = CFL · Δx / max(|u| + a)

The solution develops three wave structures: a left-moving **rarefaction fan**, a **contact discontinuity**, and a right-moving **shock**.

---

## Schemes Implemented

### Scheme A — Godunov + Lax-Friedrichs (1st order)
Piecewise-constant reconstruction with global Lax-Friedrichs flux:

$$F^{LF}(Q_L, Q_R) = \frac{1}{2}(F(Q_L) + F(Q_R)) - \frac{1}{2}\alpha(Q_R - Q_L)$$

Forward Euler time integration. Most diffusive — smears discontinuities but never oscillates.

### Scheme B — Lax-Wendroff (2nd order)
Two-step predictor-corrector scheme. Forms half-time interface states, then evaluates physical flux at those states. Formally 2nd order in smooth regions but produces **dispersive oscillations** near shocks and contact discontinuities.

### Scheme C — MUSCL-TVD + SSPRK2 (2nd order)
Piecewise-linear reconstruction with **Minmod limiter** (component-wise on conserved variables), ensuring Total Variation Diminishing (TVD) property — no spurious oscillations. Advanced with 2-stage strong-stability-preserving Runge-Kutta (SSPRK2).

### Scheme D — ENO3 + SSPRK3 (3rd order)
Third-order ENO reconstruction using Newton divided differences to adaptively select the smoothest stencil at each interface. Paired with **SSPRK3** time integration. Best accuracy across all tested schemes.

---

## Simulation Matrix

| Scheme | Flux | Time integrator | Ghost cells |
|--------|------|----------------|-------------|
| Godunov (1st) | Lax-Friedrichs | Forward Euler | 2 |
| Lax-Wendroff (2nd) | Physical flux | Predictor-corrector | 2 |
| MUSCL-TVD (2nd) | Lax-Friedrichs | SSPRK2 | 2 |
| ENO3 (3rd) | Lax-Friedrichs | SSPRK3 | 3 |

Grids tested: N = 100, 200, 400, 800  
CFL values tested: 0.2, 0.4, 0.6, 0.8

---

## Key Results

### Baseline Grid (N = 100, CFL = 0.5) vs. Exact Riemann Solution

| Scheme | L1(ρ) | L1(u) | L1(p) |
|--------|--------|--------|--------|
| Godunov | 2.52 × 10⁻² | 4.90 × 10⁻² | 2.55 × 10⁻² |
| Lax-Wendroff | 1.12 × 10⁻² | 2.30 × 10⁻² | 9.95 × 10⁻³ |
| MUSCL-TVD | 1.11 × 10⁻² | 1.98 × 10⁻² | 9.20 × 10⁻³ |
| **ENO3-SSP-RK3** | **7.14 × 10⁻³** | **1.22 × 10⁻²** | **5.56 × 10⁻³** |

**ENO3 achieves 3.5× lower density error than Godunov** on the baseline grid.

### Mesh Refinement Study (fixed CFL = 0.5)
All schemes converge monotonically with grid refinement. Refining from N = 100 to N = 800:
- Godunov density MAE: 2.52 × 10⁻² → 8.05 × 10⁻³ (factor of ~3.1×)
- ENO3 density MAE: 7.14 × 10⁻³ → 1.40 × 10⁻³ (factor of ~5.1×)

### CFL Sensitivity Study (fixed N = 100)
- **Godunov:** Mildly sensitive — small monotone improvement as CFL increases
- **Lax-Wendroff:** Substantial improvement from CFL 0.2 → 0.8
- **MUSCL:** Nearly flat CFL 0.2–0.6, degrades at CFL 0.8
- **ENO3:** Best performance at intermediate CFL (0.4–0.6), worsens at CFL 0.8

Recommended CFL for higher-order schemes: **0.4–0.6**

### Qualitative Behavior
- Godunov: most diffusive near contact discontinuity and shock
- Lax-Wendroff: sharp but visible dispersive oscillations in all profiles
- MUSCL: no oscillations, slightly more smeared than ENO3
- ENO3: tightest match to exact solution with minimal oscillation

---

## Exact Riemann Solver

`exact_riemann.py` implements a standalone exact Riemann solver using Newton iteration on the pressure function:

$$F(p) = f_L(p) + f_R(p) + (u_R - u_L) = 0$$

where each side contribution switches between shock and rarefaction relations. Converges to relative tolerance 10⁻¹⁰. Used as the ground-truth reference for all error calculations.

---

## Output Figures

Running `solvers.py` produces the following in `outputs_project2/`:

| File | Description |
|------|-------------|
| `rho_overlay.png` | Density profiles — all schemes vs. exact (N=100) |
| `u_overlay.png` | Velocity profiles — all schemes vs. exact (N=100) |
| `p_overlay.png` | Pressure profiles — all schemes vs. exact (N=100) |
| `error_vs_dx_rho.png` | Density MAE vs. Δx (mesh refinement study) |
| `error_vs_cfl_rho.png` | Density MAE vs. CFL (time-step sensitivity) |

LaTeX-formatted error tables also saved as `tab_mesh_refine.tex` and `tab_dt_study.tex`.

---

## Repository Structure

```
sod-shock-tube-cfd/
├── exact_riemann.py   # Standalone exact Riemann solver (Newton iteration)
├── solvers.py         # All four FV schemes, studies, and plotting
├── requirements.txt
└── README.md
```

---

## How to Run

### Google Colab (recommended)
```python
# Install dependencies
!pip install numpy matplotlib

# Upload both .py files, then:
!python solvers.py
# Outputs saved to outputs_project2/

# To run the exact solver standalone:
!python exact_riemann.py
```

### Local
```bash
pip install -r requirements.txt
python solvers.py
```

---

## Dependencies

```
numpy
matplotlib
```

No external CFD libraries required — all schemes implemented from scratch in pure NumPy.

---

## Reference

Toro, E. F. (2009). *Riemann Solvers and Numerical Methods for Fluid Dynamics* (3rd ed.). Springer. — ENO reconstruction, SSPRK time integrators, exact Riemann solution methodology.

---
s
## Author

**Harshavardhan Ramachandran**  
MS Mechanical Engineering, Texas A&M University  
📧 [harshavardhan.r@tamu.edu](mailto:harshavardhan.r@tamu.edu) | [GitHub](https://github.com/diablo7-9006) | [LinkedIn](https://www.linkedin.com/in/harshavardhan--r/) | [Portfolio](https://harshavardhanr-portfolio.netlify.app/)
