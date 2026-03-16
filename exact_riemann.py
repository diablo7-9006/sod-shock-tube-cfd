import numpy as np
import matplotlib.pyplot as plt

def a(rho, p, g):
    return np.sqrt(g*p/rho)

def f_side(p, rho, p0, g):
    ak = a(rho, p0, g)
    if p > p0:  # shock
        A = 2/((g+1)*rho)
        B = (g-1)/(g+1)*p0
        s = np.sqrt(A/(p+B))
        f  = (p-p0)*s
        df = s*(1 - 0.5*(p-p0)/(p+B))
    else:       # rarefaction
        gm1 = g-1
        pr  = p/p0
        f  = (2*ak/gm1)*(pr**(gm1/(2*g)) - 1)
        df = (ak/(g*p0))*pr**(-(g+1)/(2*g))
    return f, df

def star_state(rL,uL,pL, rR,uR,pR, g, tol=1e-10, itmax=80):
    p = max(0.5*(pL+pR), 1e-12)
    for _ in range(itmax):
        fL,dL = f_side(p, rL, pL, g)
        fR,dR = f_side(p, rR, pR, g)
        F  = fL + fR + (uR - uL)
        dF = dL + dR
        p2 = max(p - F/dF, 1e-12)
        if abs(p2-p)/(p2+p+1e-14) < tol:
            p = p2; break
        p = p2

    fL,_ = f_side(p, rL, pL, g)
    fR,_ = f_side(p, rR, pR, g)
    u = 0.5*(uL+uR + fR - fL)

    q = (g-1)/(g+1)
    rLs = rL*(p/pL)**(1/g) if p<=pL else rL*((p/pL)+q)/(q*(p/pL)+1)
    rRs = rR*(p/pR)**(1/g) if p<=pR else rR*((p/pR)+q)/(q*(p/pR)+1)
    return p, u, rLs, rRs

def exact_sod(x, t, g=1.4, x0=0.5):
    if t <= 0:
        raise ValueError("t must be > 0")
    x  = np.asarray(x)
    xi = (x-x0)/t

    # Sod IC
    rL,uL,pL = 1.0,   0.0, 1.0
    rR,uR,pR = 0.125, 0.0, 0.1

    ps, us, rLs, rRs = star_state(rL,uL,pL, rR,uR,pR, g)
    aL, aR = a(rL,pL,g), a(rR,pR,g)
    aLs    = a(rLs, ps, g)

    # wave speeds: left fan, contact, right shock
    SHL = uL - aL
    STL = us - aLs
    SC  = us
    pr  = ps/pR
    SR  = uR + aR*np.sqrt(0.5*(g+1)/g*pr + 0.5*(g-1)/g)

    rho = np.empty_like(xi); u = np.empty_like(xi); p = np.empty_like(xi)
    gm1, gp1 = g-1, g+1

    # Region 1
    m = xi < SHL
    rho[m], u[m], p[m] = rL, uL, pL

    # Region 2 (fan)
    m = (xi >= SHL) & (xi <= STL)
    if np.any(m):
        xx = xi[m]
        ufan = (2*aL + gm1*uL + 2*xx)/gp1
        afan = (2*aL + gm1*uL - gm1*xx)/gp1
        rho[m] = rL*(afan/aL)**(2/gm1)
        p[m]   = pL*(afan/aL)**(2*g/gm1)
        u[m]   = ufan

    # Region 3 (left star)
    m = (xi > STL) & (xi <= SC)
    rho[m], u[m], p[m] = rLs, us, ps

    # Region 4 (right star)
    m = (xi > SC) & (xi < SR)
    rho[m], u[m], p[m] = rRs, us, ps

    # Region 5 (right state)
    m = xi >= SR
    rho[m], u[m], p[m] = rR, uR, pR

    return rho, u, p

if __name__ == "__main__":
    g, x0, t = 1.4, 0.5, 0.1644
    x = np.linspace(0, 1, 500)
    rho, u, p = exact_sod(x, t, g=g, x0=x0)

    fig, ax = plt.subplots(3, 1, figsize=(6, 8), sharex=True)

    xt = np.arange(0.0, 1.05, 0.1)
    for a in ax:
        a.set_xticks(xt)
        a.set_xlabel(r"$x$")
    ax[0].tick_params(axis="x", labelbottom=True)
    ax[1].tick_params(axis="x", labelbottom=True)


    ax[0].plot(x, rho)
    ax[0].set_ylabel(r"$\rho$")
    ax[0].set_xlabel(r"$x$")
    ax[0].set_yticks(np.arange(0.0, 1.05, 0.05))
    ax[0].grid(True, which="both", linewidth=0.4)
    ax[0].set_title(f"Sod exact at t = {t}")

    ax[1].plot(x, u)
    ax[1].set_ylabel(r"$u$")
    ax[1].set_xlabel(r"$x$")
    ax[1].set_yticks(np.arange(0.0, 1.05, 0.05))
    ax[1].grid(True, which="both", linewidth=0.4)

    ax[2].plot(x, p)
    ax[2].set_ylabel(r"$p$")
    ax[2].set_xlabel(r"$x$")
    ax[2].set_yticks(np.arange(0.0, 1.05, 0.05))
    ax[2].grid(True, which="both", linewidth=0.4)

    plt.tight_layout()
    plt.show()