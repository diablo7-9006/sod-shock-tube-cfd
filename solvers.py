import os
import numpy as np
import matplotlib.pyplot as plt
import time

def a(rho, p, g):
    return np.sqrt(g * p / rho)

def f_side(p, rho, p0, g):
    ak = a(rho, p0, g)
    if p > p0:  # shock
        A = 2.0 / ((g + 1.0) * rho)
        B = (g - 1.0) / (g + 1.0) * p0
        s = np.sqrt(A / (p + B))
        f  = (p - p0) * s
        df = s * (1.0 - 0.5 * (p - p0) / (p + B))
    else:       # rarefaction
        gm1 = g - 1.0
        pr  = p / p0
        f   = 2.0 * ak / gm1 * (pr ** (gm1 / (2.0 * g)) - 1.0)
        df  = (1.0 / (rho * ak)) * pr ** (-(g + 1.0) / (2.0 * g))
    return f, df

def star_state(rL, uL, pL, rR, uR, pR, g):
    aL, aR = a(rL, pL, g), a(rR, pR, g)
    p_pv = 0.5 * (pL + pR) - 0.125 * (uR - uL) * (rL + rR) * (aL + aR)
    p = max(p_pv, 1e-12)

    for _ in range(50):
        fL, dfL = f_side(p, rL, pL, g)
        fR, dfR = f_side(p, rR, pR, g)
        F  = fL + fR + (uR - uL)
        dF = dfL + dfR
        p2 = max(p - F / dF, 1e-12)
        if abs(p2 - p) / (p2 + 1e-14) < 1e-10:
            p = p2
            break
        p = p2

    # u*
    fL, _ = f_side(p, rL, pL, g)
    fR, _ = f_side(p, rR, pR, g)
    u = 0.5 * (uL + uR) + 0.5 * (fR - fL)

    # star densities
    if p > pL:  # left shock
        rLs = rL * ((p / pL + (g - 1) / (g + 1)) / ((g - 1) / (g + 1) * p / pL + 1.0))
    else:       # left rarefaction
        rLs = rL * (p / pL) ** (1.0 / g)

    if p > pR:  # right shock
        rRs = rR * ((p / pR + (g - 1) / (g + 1)) / ((g - 1) / (g + 1) * p / pR + 1.0))
    else:       # right rarefaction
        rRs = rR * (p / pR) ** (1.0 / g)

    return p, u, rLs, rRs

def exact_sod(x, t, g=1.4, x0=0.5):
    if t <= 0:
        raise ValueError("t must be > 0")
    x = np.asarray(x)
    xi = (x - x0) / t

    # Sod IC
    rL, uL, pL = 1.0,   0.0, 1.0
    rR, uR, pR = 0.125, 0.0, 0.1

    ps, us, rLs, rRs = star_state(rL, uL, pL, rR, uR, pR, g)
    aL, aR = a(rL, pL, g), a(rR, pR, g)

    rho = np.empty_like(x, dtype=float)
    u   = np.empty_like(x, dtype=float)
    p   = np.empty_like(x, dtype=float)

    # Left wave speed(s)
    if ps > pL:  # left shock
        sL = uL - aL * np.sqrt((g + 1) / (2 * g) * ps / pL + (g - 1) / (2 * g))
        left_shock = True
    else:        # left rarefaction
        shL = uL - aL
        aLs = aL * (ps / pL) ** ((g - 1) / (2 * g))
        stL = us - aLs
        left_shock = False

    # Right wave speed(s)
    if ps > pR:  # right shock
        sR = uR + aR * np.sqrt((g + 1) / (2 * g) * ps / pR + (g - 1) / (2 * g))
        right_shock = True
    else:        # right rarefaction
        shR = uR + aR
        aRs = aR * (ps / pR) ** ((g - 1) / (2 * g))
        stR = us + aRs
        right_shock = False

    for i, s in enumerate(xi):
        if s <= us:  # left of contact
            if left_shock:
                if s <= sL:
                    rho[i], u[i], p[i] = rL, uL, pL
                else:
                    rho[i], u[i], p[i] = rLs, us, ps
            else:
                if s <= shL:
                    rho[i], u[i], p[i] = rL, uL, pL
                elif s <= stL:
                    ufan = 2 / (g + 1) * (aL + 0.5 * (g - 1) * uL + s)
                    afan = 2 / (g + 1) * (aL + 0.5 * (g - 1) * (uL - s))
                    rfan = rL * (afan / aL) ** (2 / (g - 1))
                    pfan = pL * (afan / aL) ** (2 * g / (g - 1))
                    rho[i], u[i], p[i] = rfan, ufan, pfan
                else:
                    rho[i], u[i], p[i] = rLs, us, ps
        else:        # right of contact
            if right_shock:
                if s >= sR:
                    rho[i], u[i], p[i] = rR, uR, pR
                else:
                    rho[i], u[i], p[i] = rRs, us, ps
            else:
                if s >= shR:
                    rho[i], u[i], p[i] = rR, uR, pR
                elif s >= stR:
                    ufan = 2 / (g + 1) * (-aR + 0.5 * (g - 1) * uR + s)
                    afan = 2 / (g + 1) * (-aR + 0.5 * (g - 1) * (s - uR))
                    rfan = rR * (afan / aR) ** (2 / (g - 1))
                    pfan = pR * (afan / aR) ** (2 * g / (g - 1))
                    rho[i], u[i], p[i] = rfan, ufan, pfan
                else:
                    rho[i], u[i], p[i] = rRs, us, ps

    return rho, u, p

def prim_to_cons(rho, u, p, gamma):
    E = p / (gamma - 1.0) + 0.5 * rho * u * u
    return np.array([rho, rho * u, E], dtype=float)

def cons_to_prim(Q, gamma):
    rho = max(Q[0], 1e-14)
    u   = Q[1] / rho
    E   = Q[2]
    p   = (gamma - 1.0) * (E - 0.5 * rho * u * u)
    p   = max(p, 1e-14)
    c   = np.sqrt(gamma * p / rho)
    return rho, u, p, c

def euler_flux(Q, gamma):
    rho, u, p, _ = cons_to_prim(Q, gamma)
    return np.array([rho * u, rho * u * u + p, (Q[2] + p) * u], dtype=float)

def max_wave_speed(Q, gamma, ng):
    i0 = ng
    i1 = Q.shape[0] - ng - 1
    amax = 0.0
    for i in range(i0, i1 + 1):
        _, u, _, c = cons_to_prim(Q[i], gamma)
        amax = max(amax, abs(u) + c)
    return max(amax, 1e-14)

def compute_dt(Q, dx, CFL, gamma, ng):
    return CFL * dx / max_wave_speed(Q, gamma, ng)

def apply_bc(Q, QL, QR, ng):
    Q[:ng, :]  = QL
    Q[-ng:, :] = QR

def num_flux_rusanov(QL, QR, gamma):
    FL = euler_flux(QL, gamma)
    FR = euler_flux(QR, gamma)
    _, uL, _, cL = cons_to_prim(QL, gamma)
    _, uR, _, cR = cons_to_prim(QR, gamma)
    amax = max(abs(uL) + cL, abs(uR) + cR)
    return 0.5 * (FL + FR) - 0.5 * amax * (QR - QL)

def num_flux_LF_global(QL, QR, gamma, alpha):
    FL = euler_flux(QL, gamma)
    FR = euler_flux(QR, gamma)
    return 0.5 * (FL + FR) - 0.5 * alpha * (QR - QL)

def step_godunov_LF(Q, dx, dt, gamma, QL, QR, ng=2):
    Qn = Q.copy()
    apply_bc(Qn, QL, QR, ng)
    N = Qn.shape[0]

    alpha = max_wave_speed(Qn, gamma, ng)

    F = np.zeros((N - 1, 3))
    for k in range(N - 1):
        F[k] = num_flux_LF_global(Qn[k], Qn[k + 1], gamma, alpha)

    Qnew = Qn.copy()
    i0, i1 = ng, N - ng - 1
    for i in range(i0, i1 + 1):
        Qnew[i] = Qn[i] - (dt / dx) * (F[i] - F[i - 1])

    return Qnew


def step_lax_wendroff(Q, dx, dt, gamma, QL, QR, ng=2):
    Qn = Q.copy()
    apply_bc(Qn, QL, QR, ng)
    N = Qn.shape[0]

    F = np.zeros((N, 3))
    for i in range(N):
        F[i] = euler_flux(Qn[i], gamma)

    Q_half = np.zeros((N - 1, 3))
    for i in range(N - 1):
        Q_half[i] = 0.5 * (Qn[i] + Qn[i + 1]) - 0.5 * (dt / dx) * (F[i + 1] - F[i])

    F_half = np.zeros((N - 1, 3))
    for i in range(N - 1):
        F_half[i] = euler_flux(Q_half[i], gamma)

    Qnew = Qn.copy()
    i0, i1 = ng, N - ng - 1
    for i in range(i0, i1 + 1):
        Qnew[i] = Qn[i] - (dt / dx) * (F_half[i] - F_half[i - 1])

    return Qnew

def minmod(a, b):
    return 0.5 * (np.sign(a) + np.sign(b)) * np.minimum(np.abs(a), np.abs(b))


def L_muscl_LF(Q, dx, gamma, QL, QR, ng=2):
    Qn = Q.copy()
    apply_bc(Qn, QL, QR, ng)
    N = Qn.shape[0]
    RHS = np.zeros_like(Qn)

    alpha = max_wave_speed(Qn, gamma, ng)

    S = np.zeros_like(Qn)
    i0, i1 = ng, N - ng - 1
    for i in range(i0, i1 + 1):
        d_minus = (Qn[i]     - Qn[i - 1]) / dx
        d_plus  = (Qn[i + 1] - Qn[i])     / dx
        S[i] = minmod(d_minus, d_plus)

    QL_face = np.zeros((N - 1, 3))
    QR_face = np.zeros((N - 1, 3))
    for i in range(N - 1):
        QL_face[i] = Qn[i]     + 0.5 * S[i]     * dx
        QR_face[i] = Qn[i + 1] - 0.5 * S[i + 1] * dx

    F = np.zeros((N - 1, 3))
    for i in range(N - 1):
        F[i] = num_flux_LF_global(QL_face[i], QR_face[i], gamma, alpha)

    for i in range(i0, i1 + 1):
        RHS[i] = -(F[i] - F[i - 1]) / dx

    return RHS

def step_muscl_TVD_RK2(Q, dx, dt, gamma, QL, QR, ng=2):
    Q0 = Q.copy()
    k1 = L_muscl_LF(Q0, dx, gamma, QL, QR, ng)
    Q1 = Q0 + dt * k1
    k2 = L_muscl_LF(Q1, dx, gamma, QL, QR, ng)
    return 0.5 * Q0 + 0.5 * (Q1 + dt * k2)


def eno3_fv_left_local(u_m2, u_m1, u_0, u_p1, u_p2):
    p0 = (1/3)*u_m2 - (7/6)*u_m1 + (11/6)*u_0
    p1 = -(1/6)*u_m1 + (5/6)*u_0 + (1/3)*u_p1
    p2 = (1/3)*u_0 + (5/6)*u_p1 - (1/6)*u_p2

    dd2_0 = (u_m2 - 2.0*u_m1 + u_0)
    dd2_1 = (u_m1 - 2.0*u_0  + u_p1)
    dd2_2 = (u_0  - 2.0*u_p1 + u_p2)
    a0 = abs(dd2_0)
    a1 = abs(dd2_1)
    a2 = abs(dd2_2)

    if a0 <= a1 and a0 <= a2:
        return p0
    elif a1 <= a2:
        return p1
    else:
        return p2

def eno3_fv_right_local(u_m1, u_0, u_p1, u_p2, u_p3):
    return eno3_fv_left_local(u_p3, u_p2, u_p1, u_0, u_m1)

def reconstruct_component_eno3_fv(Q, k):
    N = Q.shape[0]
    if (k - 2 < 0) or (k + 3 >= N):
        return Q[k].copy(), Q[k + 1].copy()

    QL = np.zeros(3)
    QR = np.zeros(3)
    for m in range(3):
        u_m2 = Q[k - 2, m]
        u_m1 = Q[k - 1, m]
        u_0  = Q[k,     m]
        u_p1 = Q[k + 1, m]
        u_p2 = Q[k + 2, m]
        u_p3 = Q[k + 3, m]
        QL[m] = eno3_fv_left_local(u_m2, u_m1, u_0,  u_p1, u_p2)
        QR[m] = eno3_fv_right_local(u_m1, u_0,  u_p1, u_p2, u_p3)
    return QL, QR


def L_ENO3_FV_COMP(Q, dx, gamma, QL_bc, QR_bc, ng=3):
    Qn = Q.copy()
    apply_bc(Qn, QL_bc, QR_bc, ng)
    N = Qn.shape[0]

    alpha = max_wave_speed(Qn, gamma, ng)

    F = np.zeros((N - 1, 3))
    for k in range(N - 1):
        QLk, QRk = reconstruct_component_eno3_fv(Qn, k)
        F[k] = num_flux_LF_global(QLk, QRk, gamma, alpha)

    RHS = np.zeros_like(Qn)
    i0, i1 = ng, N - ng - 1
    for i in range(i0, i1 + 1):
        RHS[i] = -(F[i] - F[i - 1]) / dx

    return RHS


def step_SSPRK3_ENO3(Q, dx, dt, gamma, QL_bc, QR_bc, ng=3):
    Q0 = Q.copy()
    L0 = L_ENO3_FV_COMP(Q0, dx, gamma, QL_bc, QR_bc, ng); Q1 = Q0 + dt * L0
    L1 = L_ENO3_FV_COMP(Q1, dx, gamma, QL_bc, QR_bc, ng); Q2 = 0.75 * Q0 + 0.25 * (Q1 + dt * L1)
    L2 = L_ENO3_FV_COMP(Q2, dx, gamma, QL_bc, QR_bc, ng); return (1/3) * Q0 + (2/3) * (Q2 + dt * L2)

def init_sod(N, xL, xR, gamma, x0=0.5, ng=2):
    dx = (xR - xL) / N
    x = xL + (np.arange(N) + 0.5) * dx  # cell centers

    left  = (1.0,   0.0, 1.0)
    right = (0.125, 0.0, 0.1)
    QL = prim_to_cons(*left,  gamma)
    QR = prim_to_cons(*right, gamma)

    Q = np.zeros((N + 2 * ng, 3))
    for j, xc in enumerate(x):
        i = j + ng
        Q[i] = QL if xc < x0 else QR

    apply_bc(Q, QL, QR, ng)
    return Q, x, dx, QL, QR

def extract_primitives(Q, gamma, ng):
    Qint = Q[ng:-ng]
    N = Qint.shape[0]
    rho = np.zeros(N); u = np.zeros(N); p = np.zeros(N)
    for i in range(N):
        rho[i], u[i], p[i], _ = cons_to_prim(Qint[i], gamma)
    return rho, u, p

def run_case(scheme, N, CFL, Tfinal, gamma=1.4, xL=0.0, xR=1.0, x0=0.5):
    scheme = scheme.lower()

    if scheme == "godunov":
        ng = 2
        stepper = lambda Q, dx, dt, QL, QR: step_godunov_LF(Q, dx, dt, gamma, QL, QR, ng)
    elif scheme in ("lw", "lax-wendroff"):
        ng = 2
        stepper = lambda Q, dx, dt, QL, QR: step_lax_wendroff(Q, dx, dt, gamma, QL, QR, ng)
    elif scheme in ("muscl-rk2", "muscl", "muscl-tvd"):
        ng = 2
        stepper = lambda Q, dx, dt, QL, QR: step_muscl_TVD_RK2(Q, dx, dt, gamma, QL, QR, ng)
    elif scheme in ("eno3-rk3", "eno3"):
        ng = 3
        stepper = lambda Q, dx, dt, QL, QR: step_SSPRK3_ENO3(Q, dx, dt, gamma, QL, QR, ng)
    else:
        raise ValueError(f"Unknown scheme: {scheme}")

    Q, x, dx, QL, QR = init_sod(N, xL, xR, gamma, x0=x0, ng=ng)

    t = 0.0
    while t < Tfinal - 1e-15:
        dt = compute_dt(Q, dx, CFL, gamma, ng)
        if t + dt > Tfinal:
            dt = Tfinal - t
        Q = stepper(Q, dx, dt, QL, QR)
        t += dt

    rho, u, p = extract_primitives(Q, gamma, ng)
    return x, rho, u, p

def compute_L1(num, ex):
    return float(np.mean(np.abs(np.asarray(num) - np.asarray(ex))))

def compute_errors(rho, u, p, rho_e, u_e, p_e):
    return {"L1_rho": compute_L1(rho, rho_e),
            "L1_u":   compute_L1(u,   u_e),
            "L1_p":   compute_L1(p,   p_e)}

def study_mesh(schemes, N_list, CFL_fixed, Tfinal, gamma=1.4, x0=0.5):
    rows = []
    for scheme in schemes:
        for N in N_list:
            x, rho, u, p = run_case(scheme, N, CFL_fixed, Tfinal, gamma=gamma, x0=x0)
            rho_e, u_e, p_e = exact_sod(x, Tfinal, g=gamma, x0=x0)
            err = compute_errors(rho, u, p, rho_e, u_e, p_e)
            rows.append({"scheme": scheme, "N": N, "dx": 1.0 / N, "CFL": CFL_fixed, **err})
    return rows

def study_cfl(schemes, CFL_list, N_fixed, Tfinal, gamma=1.4, x0=0.5):
    rows = []
    for scheme in schemes:
        for CFL in CFL_list:
            x, rho, u, p = run_case(scheme, N_fixed, CFL, Tfinal, gamma=gamma, x0=x0)
            rho_e, u_e, p_e = exact_sod(x, Tfinal, g=gamma, x0=x0)
            err = compute_errors(rho, u, p, rho_e, u_e, p_e)
            rows.append({"scheme": scheme, "N": N_fixed, "dx": 1.0 / N_fixed, "CFL": CFL, **err})
    return rows

def _style_axis(ax):
    ax.minorticks_on()
    ax.grid(True, which="major", linewidth=0.6)
    ax.grid(True, which="minor", linewidth=0.3, alpha=0.6)
    ax.set_xlim(0.0, 1.0)

def _scheme_style(scheme):
    s = scheme.lower()
    if s == "godunov":
        return dict(linestyle="--", marker="o", markersize=4, markevery=12, linewidth=1.6, alpha=0.95)
    if s in ("lw", "lax-wendroff"):
        return dict(linestyle="-.", marker="s", markersize=4, markevery=12, linewidth=1.6, alpha=0.95)
    if s in ("muscl-rk2", "muscl", "muscl-tvd"):
        return dict(linestyle="-", marker="^", markersize=4, markevery=12, linewidth=1.8, alpha=0.95)
    if s in ("eno3-rk3", "eno3"):
        return dict(linestyle=":", marker="D", markersize=4, markevery=12, linewidth=2.0, alpha=0.95)
    return dict(linestyle="-", marker=None, linewidth=1.6, alpha=0.95)

def plot_baseline_overlays(outdir, schemes, N, CFL, Tfinal, gamma=1.4, x0=0.5):
    os.makedirs(outdir, exist_ok=True)

    x = None
    results = {}
    for scheme in schemes:
        x, rho, u, p = run_case(scheme, N, CFL, Tfinal, gamma=gamma, x0=x0)
        results[scheme] = (rho, u, p)

    rho_e, u_e, p_e = exact_sod(x, Tfinal, g=gamma, x0=x0)

    for var_name, exact_arr, idx in [("rho", rho_e, 0), ("u", u_e, 1), ("p", p_e, 2)]:
        fig, ax = plt.subplots(figsize=(8.6, 4.7))

        ax.plot(x, exact_arr, color="k", linewidth=2.6, label="Exact", zorder=5)

        for scheme in schemes:
            st = _scheme_style(scheme)
            ax.plot(x, results[scheme][idx], label=scheme, zorder=3, **st)

        ax.set_xlabel(r"$x$")
        ax.set_ylabel(rf"${var_name}$")
        ax.set_title(f"Sod at t={Tfinal:.4f} | N={N}, CFL={CFL}")
        _style_axis(ax)

        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9, frameon=True)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"{var_name}_overlay.png"), dpi=220, bbox_inches="tight")
        plt.close(fig)


def write_latex_table(rows, filename, caption, label):

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(rf"\caption{{{caption}}}")
    lines.append(rf"\label{{{label}}}")
    lines.append(r"\small")
    lines.append(r"\setlength{\tabcolsep}{6pt}")
    lines.append(r"\renewcommand{\arraystretch}{1.15}")
    lines.append(r"\begin{tabular}{lrrccc}")
    lines.append(r"\hline")
    lines.append(r"Scheme & $N$ & CFL & $L_1(\rho)$ & $L_1(u)$ & $L_1(p)$ \\")
    lines.append(r"\hline")
    for r in rows:
        lines.append(
            f"{r['scheme']} & {int(r['N'])} & {r['CFL']:.2f} & "
            f"{r['L1_rho']:.6e} & {r['L1_u']:.6e} & {r['L1_p']:.6e} \\\\"
        )
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

def plot_error_vs_dx(outdir, rows, schemes, field="L1_rho"):
    os.makedirs(outdir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    for scheme in schemes:
        data = [r for r in rows if r["scheme"] == scheme]
        data = sorted(data, key=lambda d: d["dx"])
        dx = np.array([d["dx"] for d in data])
        err = np.array([d[field] for d in data])
        ax.loglog(dx, err, marker="o", label=scheme)

    ax.set_xlabel(r"$\Delta x$")
    ax.set_ylabel(field.replace("_", r"\_"))
    ax.set_title(f"{field} vs dx (mesh refinement)")
    ax.grid(True, which="both", linewidth=0.5)
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "error_vs_dx_rho.png"), dpi=200)
    plt.close(fig)

def plot_error_vs_cfl(outdir, rows, schemes, field="L1_rho"):
    os.makedirs(outdir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for scheme in schemes:
        data = [r for r in rows if r["scheme"] == scheme]
        data = sorted(data, key=lambda d: d["CFL"])
        cfl = np.array([d["CFL"] for d in data])
        err = np.array([d[field] for d in data])
        ax.plot(cfl, err, marker="o", label=scheme)

    ax.set_xlabel("CFL")
    ax.set_ylabel(field.replace("_", r"\_"))
    ax.set_title(f"{field} vs CFL (dt study)")
    ax.minorticks_on()
    ax.grid(True, which="major", linewidth=0.6)
    ax.grid(True, which="minor", linewidth=0.3, alpha=0.6)
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "error_vs_cfl_rho.png"), dpi=200)
    plt.close(fig)

def main():
    gamma  = 1.4
    x0     = 0.5
    Tfinal = 0.1644
    N0     = 100
    CFL0   = 0.50
    schemes = ["godunov", "lw", "muscl-rk2", "eno3-rk3"]

    outdir = "outputs_project2"
    os.makedirs(outdir, exist_ok=True)

    plot_baseline_overlays(outdir, schemes, N0, CFL0, Tfinal, gamma=gamma, x0=x0)

    N_list = [100, 200, 400,800]
    mesh_rows = study_mesh(schemes, N_list, CFL0, Tfinal, gamma=gamma, x0=x0)

    write_latex_table(
        mesh_rows,
        os.path.join(outdir, "tab_mesh_refine.tex"),
        caption=f"Mesh refinement at fixed CFL={CFL0} and t={Tfinal}. Errors computed against exact Riemann solution at cell centers.",
        label="tab:mesh_refine"
    )

    plot_error_vs_dx(outdir, mesh_rows, schemes, field="L1_rho")

    CFL_list = [0.2,0.4,0.6,0.8]
    cfl_rows = study_cfl(schemes, CFL_list, N0, Tfinal, gamma=gamma, x0=x0)

    write_latex_table(
        cfl_rows,
        os.path.join(outdir, "tab_dt_study.tex"),
        caption=f"Time-step/CFL study at fixed N={N0} and t={Tfinal}. Errors computed against exact Riemann solution at cell centers.",
        label="tab:dt_study"
    )

    plot_error_vs_cfl(outdir, cfl_rows, schemes, field="L1_rho")

if __name__ == "__main__":
    main()