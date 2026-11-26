"""Continuous form of the problem and the Newton / barrier machinery.

Scaled coordinates per device:  ``x[i] = (sigma_i, omega_i, pi_i)`` with

    s_i = S_i * sigma_i,       collaborative split point (S_i <= L - 1)
    u_i = U * omega_i,         transmission time of one chunk, u_i = D_i / b_i (U = 1 s)
    p_i = U * pi_i,            pipeline period (epigraph variable, only for n_i >= 2)

Transmission *time* rather than bandwidth is the coordinate because every term of the
objective is then a time: the gradient components have comparable magnitudes, which is what
first-order methods need (Newton's method is invariant to this choice).  ``S_i`` is the largest
collaborative split point (``min(smax_i, L - 1)``); the local-only option ``s_i = L`` is handled
outside this module.  All constraints are written as ``g >= 0``:

    coupling    g1 = 1 - sum(beta),  beta_i = b_i / B = kappa_i / omega_i    uplink budget
                g2 = rho - sum(r_i),  r_i = C_i / p_i                        cloud time share
    per device  g3 = p - E,  g4 = p - C - u     period epigraph (n_i >= 2 only)
                g5 = omega_max - omega            b_i >= b_min
                g6 = omega - omega_min            b_i <= B - (N - 1) b_min, implied by g1 and g5 while
                                                  every device uploads (``implied_cap``): harmless in the
                                                  primal problem, tighter Lagrangian relaxation, and it
                                                  keeps omega > 0
                g7 = 1 - sigma,  g8 = sigma

Single-chunk requests have no pipeline: their latency is ``E + C + u``, their period variable is
eliminated (``p_i = E_i + C_i + u_i`` exactly) and their cloud share is ``C_i / (E_i + C_i + u_i)``.

Convexity.  Every function above is linear or convex in x for fixed split points, so ($P_s$) is
convex.  Without the cloud cap the problem is also convex in the split points (the relaxation used
for rounding).  The cloud share is not jointly convex in (split point, period) (its 2x2 Hessian
block has negative determinant), so with a cap the problem is convex only once the split points
are fixed -- which is how the integer layer uses it.  :attr:`Core.convex` reports which case a
Core is in; the dual and ADMM solvers refuse the non-convex case, the primal solvers return a KKT
point without a certificate.

:func:`barrier_method` is a primal log-barrier interior-point solver (damped Newton with
backtracking) that works on any subset of free coordinates; :func:`newton_local` solves the
separable per-device subproblems in a single batched sweep (used by the dual methods and ADMM).
"""
import functools

import numpy as np

from .problem import Instance


def _zeros_expected(func):
    """An evaluation may contain switched-off rows (a device that runs locally has no period and
    uploads nothing), and those divide by zero.  The callers discard such rows, so NumPy's
    warnings are silenced; the numbers are the same."""
    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        with np.errstate(divide="ignore", invalid="ignore"):
            return func(*args, **kwargs)
    return wrapped


PERIOD_E, PERIOD_X, OMEGA_MAX, OMEGA_MIN, SIG_MAX, SIG_MIN = range(6)


class Core:
    """Objective, constraints and barrier of the continuous problem in scaled coordinates."""

    def __init__(self, inst, fixed_sigma=False, implied_cap=True):
        self.inst = inst
        self.N, self.L = inst.N, inst.L
        self.S = np.minimum(inst.smax, inst.L - 1).astype(float)  # collaborative split range
        self.B, self.U = inst.B, inst.t_ref
        self.rho = inst.rho
        self.use_cloud = bool(np.isfinite(inst.rho))
        self.one_chunk = (inst.n == 1)  # single-chunk requests: no period variable
        self.kappa = inst.D / (inst.B * self.U)  # beta = kappa / omega
        # b >= b_min  <=>  omega <= omega_max;  without a minimum bandwidth (b_min = 0) the bound is infinite
        with np.errstate(divide="ignore"):
            self.omega_max = inst.D / (inst.b_min * self.U)
        self.beta_min = inst.b_min / inst.B
        # largest share one device can take: 1 - (N - 1) beta_min if every device of this core uploads
        # (implied by the budget and the minimum share), otherwise 1.  Keeping it as a local constraint
        # does not change the primal problem but tightens the Lagrangian relaxation.  It must be dropped
        # (implied_cap=False) when the other devices may run locally and upload nothing.
        self.beta_max = 1.0 - (self.N - 1) * self.beta_min if implied_cap else 1.0
        self.omega_min = self.kappa / self.beta_max
        if self.N * self.beta_min >= 1.0:
            raise ValueError("infeasible: N * b_min exceeds the uplink budget B")
        self.fixed_sigma = fixed_sigma
        self.s_int = None  # pinned split points, see :meth:`pin`
        self.loc_active = np.ones((self.N, 6), dtype=bool)
        rows = np.flatnonzero(self.one_chunk)
        self.loc_active[rows[:, None], [PERIOD_E, PERIOD_X]] = False
        if inst.b_min <= 0.0:
            self.loc_active[:, OMEGA_MAX] = False  # no minimum bandwidth: the bound is vacuous
        if fixed_sigma:
            self.loc_active[:, [SIG_MAX, SIG_MIN]] = False
        self.free = np.ones((self.N, 3), dtype=bool)
        self.free[self.one_chunk, 2] = False
        if fixed_sigma:
            self.free[:, 0] = False
        self.p = dict(e=inst.e.copy(), c=inst.c.copy(), eps=inst.eps.copy(), gam=inst.gam.copy(),
                      D=inst.D.copy(), n=inst.n.copy(), w=inst.w.copy())

    @property
    def K(self):
        return 2 if self.use_cloud else 1

    @property
    def m(self):
        """Number of barrier terms.  On the central path the suboptimality is at most ``m / t``."""
        return int(self.loc_active.sum()) + self.K

    @property
    def convex(self):
        """True when the continuous problem is convex (no cloud cap, or split points fixed)."""
        return (not self.use_cloud) or self.fixed_sigma

    def pin(self, s_int):
        """Pin the split points of a ``fixed_sigma=True`` core (collaborative points 0..S_i)."""
        if not self.fixed_sigma:
            raise ValueError("pin() needs Core(fixed_sigma=True)")
        s_int = np.asarray(s_int, dtype=float)
        if (s_int < 0).any() or (s_int > self.S + 1e-12).any():
            raise ValueError("split point outside the collaborative range")
        self.s_int = s_int
        return self

    def perturbed(self, sigma, rng):
        """Multiplicative log-normal noise on the layer costs (noisy latency model)."""
        p = dict(self.p)
        if sigma > 0:
            p["e"] = p["e"] * np.exp(sigma * rng.standard_normal(self.N))
            p["c"] = p["c"] * np.exp(sigma * rng.standard_normal(self.N))
        return p

    # ------------------------------------------------------------------ evaluation
    @_zeros_expected
    def eval(self, x, par=None):
        """Objective, every slack, and analytic first and second derivatives (per device)."""
        p = self.p if par is None else par
        e, c, eps, gam, D, n, w = (p[k] for k in ("e", "c", "eps", "gam", "D", "n", "w"))
        N, S, L, U, one = self.N, self.S, self.L, self.U, self.one_chunk
        sig, om, pi = x[:, 0], x[:, 1], x[:, 2]
        Ssig = S * sig
        E = e * Ssig + eps
        C = c * (L - Ssig) + gam
        u = U * om
        beta = self.kappa / om  # uplink share b / B
        beta_w, beta_ww = -beta / om, 2 * beta / om ** 2  # d beta / d omega, d2 beta / d omega2
        X = C + u
        Tp = np.where(one, E + X, U * pi)  # the period of a single-chunk request is E + C + u
        P = np.maximum(E, X)

        # cloud share r and its derivatives w.r.t. (sigma, omega, pi)
        r_s, r_w, r_p = -c * S / Tp, np.zeros(N), -C / Tp ** 2
        Hr = np.zeros((N, 3, 3))
        Hr[:, 0, 2] = Hr[:, 2, 0] = c * S / Tp ** 2
        Hr[:, 2, 2] = 2 * C / Tp ** 3
        if one.any():  # r = C / Xn with Xn = E + C + u;  C_s = Cs and X_s = Xs are constants
            Xn, Cs, Xs, Xw = E + X, -c * S, (e - c) * S, U
            Nm = Cs * Xn - C * Xs  # = Xn^2 * d r / d sigma
            r_s[one] = Nm[one] / Xn[one] ** 2
            r_w[one] = -C[one] * Xw / Xn[one] ** 2
            Hr[one, 0, 0] = -2 * Nm[one] * Xs[one] / Xn[one] ** 3
            Hr[one, 0, 1] = Hr[one, 1, 0] = (Cs[one] - 2 * r_s[one] * Xn[one]) * Xw / Xn[one] ** 2
            Hr[one, 1, 1] = 2 * C[one] * Xw ** 2 / Xn[one] ** 3
        r = C / Tp
        grad_r = np.stack([r_s, r_w, r_p], 1)

        Fi = w * (E + C + u + (n - 1) * Tp)
        gFi = np.stack([w * (e - c) * S, w * U, w * (n - 1) * U], 1)
        HFi = np.zeros((N, 3, 3))  # the objective is linear in (sigma, omega, pi)
        gl = np.stack([Tp - E, Tp - X, self.omega_max - om, om - self.omega_min, 1 - sig, sig], 1)
        Gl = np.zeros((N, 6, 3))
        Gl[:, PERIOD_E, 0], Gl[:, PERIOD_E, 2] = -e * S, U
        Gl[:, PERIOD_X, 0], Gl[:, PERIOD_X, 1], Gl[:, PERIOD_X, 2] = c * S, -U, U
        Gl[:, OMEGA_MAX, 1] = -1
        Gl[:, OMEGA_MIN, 1] = 1
        Gl[:, SIG_MAX, 0] = -1
        Gl[:, SIG_MIN, 0] = 1
        Hl = np.zeros((N, 6, 3, 3))  # local constraints are linear
        gc = [np.array([1.0 - beta.sum()])]
        Gc = [np.stack([np.zeros(N), -beta_w, np.zeros(N)], 1)]  # d g1 / d omega = -d beta / d omega
        Hc = [np.zeros((N, 3, 3))]
        Hc[0][:, 1, 1] = -beta_ww
        if self.use_cloud:
            gc.append(np.array([self.rho - r.sum()]))
            Gc.append(-grad_r)
            Hc.append(-Hr)
        return dict(E=E, C=C, u=u, beta=beta, beta_w=beta_w, beta_ww=beta_ww, r=r, grad_r=grad_r, Hr=Hr, Fi=Fi,
                    F=float(Fi.sum()), gFi=gFi, HFi=HFi, gl=gl, Gl=Gl, Hl=Hl, gc=np.concatenate(gc),
                    Gc=np.stack(Gc), Hc=np.stack(Hc), Tlat=E + C + u + (n - 1) * P, P=P, Tp=Tp)

    def objective_terms(self, ev, lin=None, quad=None):
        """Per-device objective  G_i = F_i + lam*beta_i + mu*r_i + rho_a/2[(beta-zb)^2 + (r-zr)^2].

        Returns (values (N,), gradients (N,3), Hessians (N,3,3)).
        """
        G, g, H = ev["Fi"].copy(), ev["gFi"].copy(), ev["HFi"].copy()
        if lin is not None:
            lam, mu = lin
            if lam != 0.0:
                G = G + lam * ev["beta"]
                g[:, 1] += lam * ev["beta_w"]
                H[:, 1, 1] += lam * ev["beta_ww"]
            if mu != 0.0 and self.use_cloud:
                G = G + mu * ev["r"]
                g += mu * ev["grad_r"]
                H += mu * ev["Hr"]
        if quad is not None:
            rho_a, zb, zr = quad
            db = ev["beta"] - zb
            G += 0.5 * rho_a * db ** 2
            g[:, 1] += rho_a * db * ev["beta_w"]
            H[:, 1, 1] += rho_a * (ev["beta_w"] ** 2 + db * ev["beta_ww"])
            if zr is not None:  # consensus on the cloud share (only meaningful with a cloud cap)
                dr = ev["r"] - zr
                G += 0.5 * rho_a * dr ** 2
                g += rho_a * dr[:, None] * ev["grad_r"]
                H += rho_a * (np.einsum("ni,nj->nij", ev["grad_r"], ev["grad_r"]) + dr[:, None, None] * ev["Hr"])
        return G, g, H

    # ------------------------------------------------------------------ barrier pieces
    def _inv(self, gl):
        act = self.loc_active
        safe = np.where(act, gl, 1.0)
        bad = (safe <= 0) & act
        return act, safe, bad

    def local_phi(self, ev):
        """Per-device barrier value, +inf where a local constraint is violated."""
        act, safe, bad = self._inv(ev["gl"])
        phi = -np.where(act, np.log(np.where(bad, 1.0, safe)), 0.0).sum(1)
        return np.where(bad.any(1), np.inf, phi)

    def local_barrier_grad_hess(self, ev):
        """Per-device gradient (N,3) and Hessian (N,3,3) of -sum_k log g_ik."""
        act, safe, _ = self._inv(ev["gl"])
        inv = act / safe
        Gl, Hl = ev["Gl"], ev["Hl"]
        g = -(Gl * inv[..., None]).sum(1)
        H = np.einsum("nki,nkj,nk->nij", Gl, Gl, inv ** 2) - np.einsum("nkij,nk->nij", Hl, inv)
        return g, H

    def coupling_phi(self, ev):
        gc = ev["gc"]
        return float(-np.log(gc).sum()) if (gc > 0).all() else np.inf

    def coupling_grad_hess(self, ev):
        """Pieces of the coupling barrier -sum_j log g_j:

        g      (K,N,3)    gradients -grad g_j / g_j
        Hcurv  (K,N,3,3)  -grad^2 g_j / g_j   (sits on the per-device diagonal blocks)
        Gs     (K,N,3)    grad g_j / g_j; the rank-one term Gs_j Gs_j^T supplies the outer
                          products grad g_j grad g_j^T / g_j^2 between every pair of devices.
        """
        inv = 1.0 / ev["gc"]
        G, Hc = ev["Gc"], ev["Hc"]
        g = -(G * inv[:, None, None])
        Hcurv = -Hc * inv[:, None, None, None]
        return g, Hcurv, G * inv[:, None, None]

    def phi_total(self, ev):
        return float(self.local_phi(ev).sum()) + self.coupling_phi(ev)

    def feasible(self, ev, strict=True):
        loc = ev["gl"][self.loc_active]
        ok_loc = (loc > 0).all() if strict else (loc >= 0).all()
        return bool(ok_loc and ((ev["gc"] > 0).all() if strict else (ev["gc"] >= 0).all()))

    def violations(self, ev):
        """(uplink overshoot, cloud overshoot) of the coupling constraints, >= 0 when violated."""
        return max(0.0, -ev["gc"][0]), (max(0.0, -ev["gc"][1]) if self.use_cloud else 0.0)

    # ------------------------------------------------------------------ helpers
    def to_phys(self, x):
        return dict(s=self.S * x[:, 0], b=self.B * self.kappa / x[:, 1], p=self.U * x[:, 2])


# ---------------------------------------------------------------------- Newton / barrier solvers
def _solve(H, rhs):
    """Solve H y = rhs for a dense (3N,3N) or batched (N,3,3) SPD system.

    The coordinates have very different natural scales, so the system is equilibrated with a
    symmetric diagonal scaling before the factorisation; without it the Newton direction loses
    accuracy at large barrier weights.
    """
    batched = H.ndim == 3
    diag = np.einsum("...ii->...i", H)
    diag = np.maximum(diag, 1e-300 * np.abs(diag).max(axis=-1, keepdims=True) + 1e-300)
    d = 1.0 / np.sqrt(diag)
    if batched:
        Hs = H * d[:, :, None] * d[:, None, :]
        ys = _factor_solve(Hs, rhs * d[..., None])
        return d[..., None] * ys
    Hs = H * d[:, None] * d[None, :]
    return d * _factor_solve(Hs, rhs * d)


def _factor_solve(Hs, rhs):
    try:
        return np.linalg.solve(Hs, rhs)
    except np.linalg.LinAlgError:
        n = Hs.shape[-1]
        if Hs.ndim == 3:
            ridge = 1e-12 * np.trace(Hs, axis1=-2, axis2=-1)[:, None, None]
            return np.linalg.solve(Hs + ridge * np.eye(n)[None], rhs)
        return np.linalg.solve(Hs + 1e-12 * np.trace(Hs) * np.eye(n), rhs)


def dense_system(core, ev, t):
    """Gradient (N,3) and dense Hessian (3N,3N) of  t*F + phi."""
    gphi, Hphi = core.local_barrier_grad_hess(ev)
    gc_, Hcd, Gs = core.coupling_grad_hess(ev)
    grad = t * ev["gFi"] + gphi + gc_.sum(0)
    Hbd = t * ev["HFi"] + Hphi + Hcd.sum(0)
    N = core.N
    H = np.zeros((3 * N, 3 * N))
    idx = np.arange(N)
    for a in range(3):
        for b in range(3):
            H[3 * idx + a, 3 * idx + b] = Hbd[:, a, b]
    for j in range(core.K):
        v = Gs[j].ravel()
        H += np.outer(v, v)
    return grad, H


def newton_full(core, x, t, par=None, tol=1e-11, max_iter=200):
    """Damped Newton (backtracking Armijo, feasibility preserving) for min t*F + phi on the
    free coordinates.  Returns (x, iterations, newton_decrement^2, converged)."""
    free_idx = np.flatnonzero(core.free.ravel())
    ev = core.eval(x, par)
    Phi = t * ev["F"] + core.phi_total(ev)
    scale, it, lam2 = 1.0 + t * abs(ev["F"]), 0, np.inf
    for it in range(1, max_iter + 1):
        grad, H = dense_system(core, ev, t)
        g = grad.ravel()[free_idx]
        d = _solve(H[np.ix_(free_idx, free_idx)], -g)
        lam2 = float(-g @ d)
        if not (lam2 > 2 * tol * scale):
            return x, it - 1, lam2, np.isfinite(lam2) and lam2 >= -1e-8 * scale
        delta = np.zeros(core.N * 3)
        delta[free_idx] = d
        delta = delta.reshape(core.N, 3)
        step, ok = 1.0, False
        while step >= 1e-16:
            xn = x + step * delta
            evn = core.eval(xn, par)
            if core.feasible(evn):
                Phin = t * evn["F"] + core.phi_total(evn)
                if np.isfinite(Phin) and Phin <= Phi + 1e-4 * step * (-lam2):
                    ok = True
                    break
            step *= 0.5
        if not ok:
            return x, it, lam2, False  # line search failed
        x, ev, Phi = xn, evn, Phin
    return x, max_iter, lam2, False  # iteration limit reached


def feasible_start(core, s_int=None):
    """Strictly feasible point: the given split points (or half of the allowed layers), an even
    bandwidth split, and periods with slack; periods of pipelined devices are stretched if
    needed to respect the cloud cap."""
    N = core.N
    x = np.zeros((N, 3))
    if s_int is None and core.s_int is not None:
        s_int = core.s_int
    x[:, 0] = 0.5 if s_int is None else np.asarray(s_int, float) / core.S
    beta0 = min(max(0.5 / N, 1.5 * core.beta_min), 0.5 * (core.beta_min + core.beta_max))
    x[:, 1] = core.kappa / beta0
    ev = core.eval(x)
    one = core.one_chunk
    lo = np.maximum(ev["E"], ev["C"] + ev["u"])
    x[:, 2] = np.where(one, lo / core.U, 1.5 * lo / core.U + 1e-9)
    ev = core.eval(x)
    if core.use_cloud:
        r1, r2 = ev["r"][one].sum(), ev["r"][~one].sum()
        if r1 + r2 >= 0.5 * core.rho:
            if r1 >= 0.5 * core.rho:
                raise ValueError("no strictly feasible period for the single-chunk devices")
            x[~one, 2] *= 1.5 * r2 / (0.5 * core.rho - r1)
    if not core.feasible(core.eval(x)):
        raise ValueError("could not build a strictly feasible starting point")
    return x


def barrier_method(core, x0=None, t0=None, mu=20.0, rel_gap=1e-10, max_outer=80, s_int=None):
    """Primal log-barrier method with damped Newton steps.

    ``s_int`` (optional) pins the split points and solves the convex (bandwidth, period)
    subproblem; otherwise the split points are free (the continuous relaxation).
    Returns a dict with the solution, objective, gap bound ``m / t`` (valid because the
    final Newton solve is verified to have converged), coupling multipliers ``1 / (t g)``,
    Newton iteration counts and the central path.  Raises ``RuntimeError`` if the final
    Newton solve does not converge, so that a certified answer is never silent garbage.
    """
    if s_int is None and core.fixed_sigma and core.s_int is not None:
        s_int = core.s_int
    if s_int is not None and not core.fixed_sigma:
        raise ValueError("pin split points with a Core(fixed_sigma=True)")
    x = feasible_start(core, s_int) if x0 is None else x0.copy()
    if s_int is not None and not core.feasible(core.eval(x)):
        x = feasible_start(core, s_int)
    m = core.m
    # start where the barrier and the objective have comparable size (Boyd & Vandenberghe, Sec. 11.2)
    t = m / max(abs(core.eval(x)["F"]), 1e-9) if t0 is None else t0
    path, total = [], 0
    for _ in range(max_outer):
        x, nit, lam2, ok = newton_full(core, x, t)
        ev = core.eval(x)
        gap = m / t
        path.append(dict(t=t, F=ev["F"], gap=gap, newton=nit, lam2=lam2, duals=1.0 / (t * ev["gc"])))
        total += nit
        if not ok:
            raise RuntimeError(f"barrier method: Newton solve did not converge (t={t:.3e}, "
                               f"lambda^2={lam2:.3e}); the problem may be infeasible or too ill-conditioned")
        if gap <= rel_gap * max(abs(ev["F"]), 1e-12):
            break
        t *= mu
    else:
        raise RuntimeError("barrier method: reached the outer iteration limit")
    # multipliers from the first stage whose gap bound is already 1e-7 relative: at the final
    # stage the active slacks are ~1e-12 and 1/(t g) loses digits
    mid = next((st for st in path if st["gap"] <= 1e-7 * abs(st["F"])), path[-1])
    duals = np.concatenate([mid["duals"], np.zeros(1)])[:2]  # (uplink price, cloud price; 0 if no cap)
    phys = core.to_phys(x)
    return dict(x=x, F=ev["F"], gap=gap, t=t, path=path, duals=duals, newton=total, ev=ev,
                s=phys["s"], b=phys["b"], p=phys["p"], T=ev["Tlat"])


def newton_local(core, x, t, lin=None, quad=None, par=None, tol=1e-9, max_iter=80):
    """Batched damped Newton for the N separable per-device problems

        min_i  t_i * G_i(x_i) - sum_k log g_ik          (G_i from :meth:`Core.objective_terms`)

    ``t`` is a scalar or one value per device.  ``tol`` is relative to t_i |G_i|: a device is
    converged once its squared Newton decrement is below 2 tol (1 + t_i |G_i|), which makes the
    remaining decrease of its objective a fraction ``tol`` of the objective.
    Returns (x, iterations used, info dict with the per-device objective values, squared Newton
    decrements, convergence flags, the barrier weight used and ``err``, an upper bound on
    ``G_i - min G_i`` at a converged device: (number of local barrier terms + lam_i^2 / 2) / t_i,
    the barrier error plus the quadratic estimate of the remaining decrease.  ``err`` is ``inf``
    where the device did not converge."""
    N = core.N
    t = np.broadcast_to(np.asarray(t, dtype=float), (N,)).copy()
    m_loc = core.loc_active.sum(1)
    ev = core.eval(x, par)
    Phi = t * core.objective_terms(ev, lin, quad)[0] + core.local_phi(ev)
    it, lam2 = 0, np.full(N, np.inf)
    for it in range(max_iter + 1):
        G, g, H = core.objective_terms(ev, lin, quad)
        gphi, Hphi = core.local_barrier_grad_hess(ev)
        grad = t[:, None] * g + gphi
        # restrict the Newton system to the free coordinates (split points or periods may be pinned)
        fr, off = core.free.astype(float), (~core.free).astype(float)
        Hs = (t[:, None, None] * H + Hphi) * fr[:, :, None] * fr[:, None, :] + np.eye(3)[None] * off[:, :, None]
        grad_f = grad * fr
        d = _solve(Hs, -grad_f[..., None])[..., 0]
        lam2 = -(grad_f * d).sum(1)
        active = np.isfinite(Phi) & (lam2 > 2 * tol * (1.0 + t * np.abs(G)))
        if not active.any() or it == max_iter:
            break
        step, ok = np.ones(N), np.zeros(N, dtype=bool)
        while (step[active] >= 1e-16).any():
            xn = x + step[:, None] * d
            evn = core.eval(xn, par)
            Gn = core.objective_terms(evn, lin, quad)[0]
            Phin = t * Gn + core.local_phi(evn)
            ok = np.isfinite(Phin) & (Phin <= Phi + 1e-4 * step * np.maximum(-lam2, 0.0))
            if (ok | ~active).all():
                break
            step = np.where(ok | ~active, step, 0.5 * step)
        moved = ok & active
        if not moved.any():
            break
        x = np.where(moved[:, None], xn, x)
        ev = core.eval(x, par)
        Phi = t * core.objective_terms(ev, lin, quad)[0] + core.local_phi(ev)
    G = core.objective_terms(ev, lin, quad)[0]
    scale = 1.0 + t * np.abs(G)
    converged = np.isfinite(Phi) & np.isfinite(lam2) & (lam2 <= 2 * tol * scale) & (lam2 >= -1e-6 * scale)
    err = (m_loc + 0.5 * np.maximum(lam2, 0.0)) / t
    return x, it, dict(G=G, lam2=lam2, ev=ev, converged=converged, t=t, err=np.where(converged, err, np.inf))
