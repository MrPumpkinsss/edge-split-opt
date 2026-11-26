"""Decomposition methods: Lagrangian dual ascent and ADMM.

Both methods split the problem into the per-device part (objective + local constraints) and
the two coupling constraints (uplink budget, cloud time share).  They never form the coupled
Newton system: every step consists of N independent three-variable subproblems plus a
scalar / projection step, which is the structure a distributed deployment would use (each
device solves its own problem; the base station and the cloud only exchange prices).

Coordinates and constraint signs follow :mod:`edgeopt.core`; the Lagrangian is

    L(x; lam, mu) = F(x) + lam (sum beta - 1) + mu (sum r - rho),      lam, mu >= 0.
"""
import numpy as np

from .core import feasible_start, newton_local

BARRIER_TERMS_PER_DEVICE = 5  # typical number of local barrier terms; starts the continuation
REL_TOL = 1e-7  # certified error of an inner solve, relative to the per-device objective (tighter weights
# make the local Newton systems too ill-conditioned for double precision)


def inner_t(core, x, lin=None, quad=None, rel=REL_TOL):
    """Barrier weight at which the barrier error (number of local barrier terms) / t of every
    device is at most ``rel`` times the magnitude of its objective at ``x``."""
    G = core.objective_terms(core.eval(x), lin, quad)[0]
    return core.loc_active.sum(1) / (rel * np.maximum(np.abs(G), 1e-12))


def inner_minimize(core, x, lin=None, quad=None, cold=False, iters_cold=40, iters_warm=12):
    """Solve the N separable local problems  min G_i + (1/t_i) sum_k -log g_ik.

    Every device ends at a weight for which its certified error ``info['err']`` is at most REL_TOL
    times its own objective, so ``G_i - info['err']`` is a valid lower bound on ``min G_i``.
    ``cold`` starts from an unrelated point with continuation on the barrier weight (it starts
    where barrier and objective have comparable size, as in the primal barrier method); otherwise
    the previous minimiser is warm-started at its final weight for a few Newton steps, with a cold
    solve as the fallback when that does not converge.
    """
    x = x.copy()
    if not cold:
        t = inner_t(core, x, lin, quad)
        x, _, info = newton_local(core, x, t, lin=lin, quad=quad, max_iter=iters_warm)
        if (info["converged"] & (t >= inner_t(core, x, lin, quad))).all():
            return x, info
    x = feasible_start(core)
    t = BARRIER_TERMS_PER_DEVICE / np.maximum(np.abs(core.objective_terms(core.eval(x), lin, quad)[0]), 1e-9)
    for _ in range(16):  # raise the weight (at most 100x per stage) until every error is small enough
        x, _, info = newton_local(core, x, t, lin=lin, quad=quad, max_iter=iters_cold)
        need = inner_t(core, x, lin, quad)
        if (info["converged"] & (t >= need)).all():
            return x, info
        t = np.where(info["converged"], np.maximum(t, np.minimum(need, 100.0 * t)), t)
    return x, info


def dual_function(core, x, lam, mu, cold=False):
    """q(lam, mu) = min_x L(x; lam, mu) over the local constraints, reported as the valid lower
    bound "inner values minus their certified errors".

    Returns (q, minimiser x, evaluation at the minimiser)."""
    x, info = inner_minimize(core, x, lin=(lam, mu), cold=cold)
    if not np.isfinite(info["err"]).all():
        raise RuntimeError("dual function: an inner problem did not converge")
    q = float((info["G"] - info["err"]).sum() - lam)
    if core.use_cloud:
        q -= mu * core.rho
    return q, x, info["ev"]


def _require_convex(core, what):
    if not core.convex:
        raise ValueError(f"{what} needs a convex problem: no cloud cap, or Core(fixed_sigma=True)")


def dual_ascent(core, iters, x0=None, scale=0.1, lam0=None, mu0=None):
    """Projected subgradient ascent on the dual,  (lam, mu) <- [(lam, mu) + step * (violations)]_+.

    The two step sizes are ``scale`` times a Newton step on the dual (the reciprocal of a
    secant estimate of the dual curvature); ``scale`` well below one keeps the iteration from
    overshooting.  Returns the dual values (valid lower bounds), the primal objective of the
    inner minimisers and their coupling violations, and the same quantities for the running
    average of the primal iterates (the point one would deploy).
    """
    _require_convex(core, "dual ascent")
    x = feasible_start(core) if x0 is None else x0.copy()
    f0 = max(abs(core.eval(x)["F"]), 1e-9)
    lam_floor = 1e-6 * f0  # lam = 0 makes the inner problem unbounded (beta -> infinity)
    lam = f0 if lam0 is None else max(lam0, lam_floor)
    mu = (1e-2 * f0 if mu0 is None else max(mu0, 1e-12 * f0)) if core.use_cloud else 0.0
    f0 = max(abs(core.eval(x)["F"]), 1e-9)
    q, x, ev = dual_function(core, x, lam, mu, cold=True)
    cap = 10.0 * f0  # where the dual is flat the secant curvature vanishes; fall back to this step
    _, x2, ev2 = dual_function(core, x, 2.0 * lam, mu)
    step_lam = scale * min(1.0 / max(-(ev2["beta"].sum() - ev["beta"].sum()) / lam, 1e-300), cap)
    step_mu = 0.0
    if core.use_cloud:
        _, _, ev3 = dual_function(core, x2, lam, 2.0 * mu)
        step_mu = scale * min(1.0 / max(-(ev3["r"].sum() - core.eval(x2)["r"].sum()) / mu, 1e-300), cap)
    out = dict(q=[], F=[], viol_b=[], viol_r=[], F_bar=[], violb_bar=[], violr_bar=[], lam=[], mu=[])
    x_bar = np.zeros_like(x)
    for k in range(1, iters + 1):
        if k > 1:
            q, x, ev = dual_function(core, x, lam, mu)
        vb = float(ev["beta"].sum() - 1.0)
        vr = float(ev["r"].sum() - core.rho) if core.use_cloud else 0.0
        x_bar += (x - x_bar) / k
        ev_bar = core.eval(x_bar)
        out["q"].append(q)
        out["F"].append(ev["F"])
        out["viol_b"].append(max(vb, 0.0))
        out["viol_r"].append(max(vr, 0.0))
        out["F_bar"].append(ev_bar["F"])
        out["violb_bar"].append(max(float(ev_bar["beta"].sum() - 1.0), 0.0))
        out["violr_bar"].append(max(float(ev_bar["r"].sum() - core.rho), 0.0) if core.use_cloud else 0.0)
        out["lam"].append(lam)
        out["mu"].append(mu)
        lam = max(lam_floor, lam + step_lam * vb)
        if core.use_cloud:
            mu = max(0.0, mu + step_mu * vr)
    return {key: np.asarray(val) for key, val in out.items()} | dict(x=x, x_bar=x_bar, lam_final=lam, mu_final=mu,
                                                                    step_lam=step_lam, step_mu=step_mu)


def exact_dual(core, x0=None, lam0=None, mu0=None, maxfev=400):
    """Maximise the concave dual with Nelder-Mead (the inner minimisation is exact)."""
    from scipy.optimize import minimize
    _require_convex(core, "the exact dual")
    x = feasible_start(core) if x0 is None else x0.copy()
    f0 = max(abs(core.eval(x)["F"]), 1e-9)
    state = dict(x=x, n=0)

    def neg_q(z):
        lam = abs(float(z[0]))
        mu = abs(float(z[1])) if core.use_cloud else 0.0
        q, state["x"], _ = dual_function(core, state["x"], lam, mu, cold=(state["n"] == 0))
        state["n"] += 1
        return -q

    z0 = np.array([lam0 if lam0 is not None else f0] + ([mu0 if mu0 is not None else 1e-2 * f0]
                                                          if core.use_cloud else []))
    z0 = np.maximum(z0, 1e-6 * f0)
    K = len(z0)
    simplex = [z0] + [z0 * (1.0 + 0.2 * np.eye(K)[j]) for j in range(K)]
    res = minimize(neg_q, z0, method="Nelder-Mead", bounds=[(0.0, 1e3 * f0)] * K,
                   options=dict(xatol=1e-9 * f0, fatol=1e-10 * f0, maxiter=maxfev, maxfev=maxfev,
                                initial_simplex=np.stack(simplex)))
    lam = abs(float(res.x[0]))
    mu = abs(float(res.x[1])) if core.use_cloud else 0.0
    q, x, ev = dual_function(core, state["x"], lam, mu)
    return dict(q=q, lam=lam, mu=mu, x=x, ev=ev, nfev=int(res.nfev))


# ---------------------------------------------------------------------- ADMM
def project_capped_simplex(y, cap):
    """Euclidean projection onto {z >= 0, sum z <= cap}."""
    z = np.maximum(y, 0.0)
    if z.sum() <= cap:
        return z
    lo, hi = 0.0, z.max()
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if np.maximum(y - mid, 0.0).sum() > cap:
            lo = mid
        else:
            hi = mid
    return np.maximum(y - 0.5 * (lo + hi), 0.0)


def natural_penalty(core, x0=None):
    """Typical curvature of F with respect to the bandwidth shares; ADMM's penalty is a multiple."""
    x = feasible_start(core) if x0 is None else x0
    ev = core.eval(x)
    # d2 (w D / b) / d beta^2 = 2 w D / (B beta^3)  (F is linear in the transmission-time coordinate)
    return float(np.median(2.0 * core.p["w"] * core.p["D"] / (core.B * ev["beta"] ** 3)))


def admm(core, iters, rho_scale, x0=None, newton_iters=8, balance=False, check_every=25, mu=10.0, tau=2.0):
    """Consensus ADMM with scaled dual variables u (uplink) and, with a cloud cap, v (cloud share).

        x-update   each device:  min F_i + rho/2 (beta_i - z_b + u_i)^2 [+ rho/2 (r_i - z_r + v_i)^2]
                   s.t. its local constraints                    (warm-started Newton steps)
        z-update   z_b = proj(beta + u),  z_r = proj(r + v)      (capped-simplex projections)
        dual update u <- u + beta - z_b,  v <- v + r - z_r

    ``rho_scale`` multiplies the natural curvature scale of F.  With ``balance`` the penalty
    is adapted every ``check_every`` iterations so that primal and dual residuals stay within
    a factor ``mu`` of each other (He, Yang & Wang, 2000; Boyd et al., 2011, Sec. 3.4).
    """
    _require_convex(core, "ADMM")
    x = feasible_start(core) if x0 is None else x0.copy()
    rho_natural = natural_penalty(core, x)
    rho_a = rho_scale * rho_natural
    ev = core.eval(x)
    zb = ev["beta"].copy()
    zr = np.minimum(ev["r"], core.rho) if core.use_cloud else None
    u, v = np.zeros(core.N), np.zeros(core.N)
    out = dict(F=[], res_primal=[], res_dual=[], viol_b=[], viol_r=[], rho=[])
    for k in range(iters):
        quad = (rho_a, zb - u, zr - v if zr is not None else None)
        if k == 0:
            x, info = inner_minimize(core, x, quad=quad, cold=True)
        else:
            x, _, info = newton_local(core, x, inner_t(core, x, quad=quad), quad=quad, max_iter=newton_iters)
        ev = core.eval(x)
        zb_new = project_capped_simplex(ev["beta"] + u, 1.0)
        if core.use_cloud:
            zr_new = project_capped_simplex(ev["r"] + v, core.rho)
            v = v + ev["r"] - zr_new
            res_r, move_r = float(np.sum((ev["r"] - zr_new) ** 2)), float(np.sum((zr_new - zr) ** 2))
        else:
            zr_new, res_r, move_r = None, 0.0, 0.0
        u = u + ev["beta"] - zb_new
        move = np.sqrt(np.sum((zb_new - zb) ** 2) + move_r)
        res_p = float(np.sqrt(np.sum((ev["beta"] - zb_new) ** 2) + res_r))
        res_d = float(rho_a * move)
        out["F"].append(ev["F"])
        out["res_primal"].append(res_p)
        out["res_dual"].append(res_d)
        out["viol_b"].append(max(float(ev["beta"].sum() - 1.0), 0.0))
        out["viol_r"].append(max(float(ev["r"].sum() - core.rho), 0.0) if core.use_cloud else 0.0)
        out["rho"].append(rho_a)
        zb, zr = zb_new, zr_new
        if balance and (k + 1) % check_every == 0 and k + 1 < iters:
            lo, hi = 1e-3 * rho_natural, 1e3 * rho_natural  # keep the penalty in a sane range
            if res_p > mu * res_d and rho_a < hi:
                rho_a, u, v = tau * rho_a, u / tau, v / tau
            elif res_d > mu * res_p and rho_a > lo:
                rho_a, u, v = rho_a / tau, u * tau, v * tau
    return {key: np.asarray(val) for key, val in out.items()} | dict(x=x, zb=zb, zr=zr, rho_a=rho_a)
