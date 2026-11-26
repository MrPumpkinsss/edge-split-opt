"""Integer split points: exact enumeration with Lagrangian pruning, and heuristics.

Split points are integers, so the problem is a mixed-integer program whose continuous part
(bandwidth shares and periods) is convex for every fixed vector of split points.  Everything
here builds on that:

* :func:`solve_fixed`        convex subproblem for fixed split points (barrier method)
* :class:`Lagrangian`        table Lam[i, s] = min over (b_i, p_i) of the device Lagrangian
                             F_i + lam b_i / B + mu r_i, for every device and split point,
                             which gives a valid lower bound for any (lam, mu) >= 0
* :func:`round_and_refine`   relax, round, then steepest local search with exact re-solves
* :func:`exhaustive`         exact search: visit split vectors in increasing lower-bound order
                             and stop once the bound passes the best feasible value
* :func:`alternate`          block-coordinate scheme: continuous solve, then each device's
                             Lagrangian best response, until the split vector stops changing

The local-only option ``s_i = L`` (nothing uploaded, nothing offloaded) is a candidate for
every device whose memory allows the whole model.
"""
import itertools

import numpy as np

from .core import Core, barrier_method, feasible_start
from .decomposition import inner_minimize
from .problem import Instance


class Infeasible(Exception):
    pass


def subset(inst, mask):
    """The instance restricted to the devices in ``mask`` (same uplink and cloud)."""
    return Instance(L=inst.L, E=inst.E[mask], C=inst.C[mask], D=inst.D[mask], n=inst.n[mask], w=inst.w[mask],
                    B=inst.B, rho=inst.rho, smax=inst.smax[mask], b_min=inst.b_min, t_ref=inst.t_ref)


def local_costs(inst):
    """Latency of every device running the whole model on the edge: n_i * E_i(L)."""
    return inst.n * inst.E[:, inst.L]


def solve_fixed(inst, s_int, x0=None, core=None, rel_gap=1e-9):
    """Convex subproblem for fixed integer split points.

    ``s_int[i] = L`` means device ``i`` runs the whole model locally: it uses no uplink and no
    cloud time and adds its fixed local latency.  The collaborative part (0 <= s < L) is solved
    with the barrier method.  Raises :class:`Infeasible` if the collaborative part is infeasible.
    """
    s_int = np.asarray(s_int, dtype=int)
    loc = s_int >= inst.L
    fixed = float(np.sum(inst.w[loc] * local_costs(inst)[loc]))
    if loc.all():
        x = np.zeros((inst.N, 3))
        x[:, 0] = 1.0
        return dict(F=fixed, gap=0.0, duals=np.zeros(2), x=x, b=np.zeros(inst.N), p=np.zeros(inst.N),
                    s_int=s_int, s=np.full(inst.N, float(inst.L)), T=local_costs(inst), newton=0), None
    res, core = _solve_collab(inst, s_int, x0=x0, core=core, rel_gap=rel_gap, mask=~loc)
    res["F"] += fixed
    res["s_int"] = s_int
    res["s"] = s_int.astype(float)
    return res, core


def _solve_collab(inst, s_int, x0, core, rel_gap, mask):
    sub = inst if mask.all() else subset(inst, mask)
    core = Core(sub, fixed_sigma=True).pin(s_int[mask]) if core is None else core
    try:
        res = barrier_method(core, x0=x0, s_int=s_int[mask], rel_gap=rel_gap)
    except (RuntimeError, ValueError) as e:
        raise Infeasible(str(e)) from e
    if not mask.all():  # scatter the collaborative solution back over all devices
        for key in ("b", "p", "s", "T"):
            full = np.zeros(inst.N)
            full[mask] = res[key]
            res[key] = full
        x = np.zeros((inst.N, 3))
        x[mask] = res["x"]
        x[~mask, 0] = 1.0
        res["x"] = x
    return res, core


def deploy_cost(inst, s_int, res):
    """Objective of a solution under the measured latency tables, and the cloud load."""
    s_int = np.asarray(s_int, dtype=int)
    with np.errstate(divide="ignore", invalid="ignore"):
        T, _, _ = inst.latency(s_int, res["b"])
        load = inst.cloud_load(s_int, res["b"])
    return float(np.sum(inst.w * T)), load, T


class Lagrangian:
    """Per-device, per-split-point Lagrangian costs  Lam[i, s]  at prices (lam, mu).

    ``lam`` is the price of uplink share (in units of the objective per unit of B) and ``mu``
    the price of cloud time share, matching the scaled coordinates of :mod:`edgeopt.core`:
    the Lagrangian is F + lam (sum beta - 1) + mu (sum r - rho).
    """

    def __init__(self, inst):
        self.inst = inst
        L = inst.L
        self.idx_i = np.array([i for i in range(inst.N) for _ in range(int(min(inst.smax[i], L - 1)) + 1)])
        self.idx_s = np.array([s for i in range(inst.N) for s in range(int(min(inst.smax[i], L - 1)) + 1)])
        ext = Instance(L=L, E=inst.E[self.idx_i], C=inst.C[self.idx_i], D=inst.D[self.idx_i],
                       n=inst.n[self.idx_i], w=inst.w[self.idx_i], B=inst.B, rho=inst.rho,
                       smax=inst.smax[self.idx_i], b_min=1e-9 * inst.B)
        # no implied cap on the share: the other devices may choose the local option and upload nothing
        self.core = Core(ext, fixed_sigma=True, implied_cap=False).pin(self.idx_s)
        self.x = feasible_start(self.core)
        self.local = inst.smax >= L
        self.local_cost = inst.w * inst.n * inst.E[:, L]
        self.n_solves = 0

    def table(self, lam, mu):
        """(Lam, Lower), both (N, L+1) and +inf where a split point is not allowed.

        ``Lam[i, s]`` is the device Lagrangian at split point ``s`` (accurate, used to rank
        candidate moves); ``Lower[i, s]`` subtracts the certified error of the inner solve, so it
        never exceeds the true minimum and sums to a valid lower bound (see :meth:`bound`)."""
        self.x, info = inner_minimize(self.core, self.x, lin=(lam, mu), cold=(self.n_solves == 0))
        self.n_solves += 1
        if not np.isfinite(info["err"]).all():
            raise RuntimeError("Lagrangian table: an inner problem did not converge")
        Lam = np.full((self.inst.N, self.inst.L + 1), np.inf)
        Lower = np.full((self.inst.N, self.inst.L + 1), np.inf)
        Lam[self.idx_i, self.idx_s] = info["G"]
        Lower[self.idx_i, self.idx_s] = info["G"] - info["err"]
        Lam[self.local, self.inst.L] = Lower[self.local, self.inst.L] = self.local_cost[self.local]
        return Lam, Lower

    def bound(self, lam, mu):
        """Certified lower bound on the optimal integer objective, the attaining split vector and
        the lower table."""
        _, Lower = self.table(lam, mu)
        s = np.argmin(Lower, axis=1)
        return float(Lower[np.arange(self.inst.N), s].sum() - lam - self._mu_rho(mu)), s, Lower

    def _mu_rho(self, mu):
        return mu * self.inst.rho if np.isfinite(self.inst.rho) else 0.0

    def best_bound(self, lam0, mu0, maxfev=300):
        """Best Lagrangian lower bound (maximised over the prices with Nelder-Mead)."""
        from scipy.optimize import minimize
        f0 = max(abs(np.sum(self.local_cost)), 1e-9)
        z0 = np.maximum(np.array([lam0, mu0]), 1e-6 * f0)
        state = dict(best=(-np.inf, None, None))

        def neg(z):
            lam = max(abs(float(z[0])), 1e-12 * f0)  # lam = 0 makes the inner problems unbounded
            mu = abs(float(z[1])) if np.isfinite(self.inst.rho) else 0.0
            val, s, _ = self.bound(lam, mu)
            if val > state["best"][0]:
                state["best"] = (val, lam, mu)
            return -val

        simplex = [z0] + [z0 * (1.0 + 0.2 * np.eye(2)[j]) for j in range(2)]
        minimize(neg, z0, method="Nelder-Mead", bounds=[(0.0, 1e4 * f0)] * 2,
                 options=dict(xatol=1e-8 * f0, fatol=1e-10 * f0, maxiter=maxfev, maxfev=maxfev,
                              initial_simplex=np.stack(simplex)))
        val, lam, mu = state["best"]
        return dict(bound=val, lam=lam, mu=mu, s=self.bound(lam, mu)[1], n_solves=self.n_solves)


def relaxation(inst, core=None):
    """Continuous relaxation (split points free).  Convex only without a cloud cap; with a cap
    the barrier method returns a KKT point that is still a useful starting guess."""
    core = Core(inst) if core is None else core
    res = barrier_method(core)
    return res, core


def round_and_refine(inst, start=None, max_tries=8, rel=None, verbose=False):
    """Round the relaxation, then steepest local search over single-device moves.

    Candidate moves are ranked by their predicted change in the Lagrangian at the current
    prices (a table lookup), then confirmed by an exact solve of the continuous subproblem.
    The search stops after ``max_tries`` consecutive non-improving candidates.  Returns the
    best solution found, the number of exact solves and the certificate from the relaxation.
    """
    cache, n_solves = {}, [0]

    def evaluate(s):
        key = tuple(int(v) for v in s)
        if key in cache:
            return cache[key]
        n_solves[0] += 1
        try:
            res, _ = solve_fixed(inst, np.array(key))
            val = (res["F"], res)
        except Infeasible:
            val = (np.inf, None)
        cache[key] = val
        return val

    if start is None:
        rel_res, _ = relaxation(inst)
        S = np.minimum(inst.smax, inst.L - 1)
        start = np.clip(np.rint(rel_res["s"]), 0, S).astype(int)
        relax_lb, relax_gap = rel_res["F"] - rel_res["gap"], rel_res["gap"]
    else:
        relax_lb, relax_gap = None, None
    # the incumbent is the best of the rounded relaxation and the two corners (all offloaded,
    # all local): the local search only changes one device at a time, so without this it can
    # miss a corner that is better than the rounded relaxation
    corners = [np.asarray(start, dtype=int), np.zeros(inst.N, int), np.full(inst.N, int(min(inst.smax.min(), inst.L)), int)]
    s, f_cur, res_cur = None, np.inf, None
    for cand in corners:
        f_c, r_c = evaluate(cand)
        if f_c < f_cur:
            s, f_cur, res_cur = np.array(cand, dtype=int), f_c, r_c
    s = s.copy()
    lam, mu = (float(res_cur["duals"][0]), float(res_cur["duals"][1])) if res_cur is not None else (0.0, 0.0)
    lag = Lagrangian(inst)
    fails, moves = 0, 0
    while fails < max_tries and res_cur is not None:
        Lam, _ = lag.table(lam, mu)  # accurate values: they only rank the candidate moves
        cur = Lam[np.arange(inst.N), s]
        delta = Lam - cur[:, None]  # predicted change of the Lagrangian for moving device i to s'
        allowed = np.isfinite(Lam)
        allowed[np.arange(inst.N), s] = False
        delta = np.where(allowed, delta, np.inf)
        order = np.argsort(delta, axis=None)  # most promising first
        improved = False
        for flat in order[: max_tries * 4]:
            i, s_new = divmod(int(flat), inst.L + 1)
            if not np.isfinite(delta[i, s_new]) or delta[i, s_new] > (rel if rel is not None else 0.0):
                break
            cand = s.copy()
            cand[i] = s_new
            f_new, res_new = evaluate(cand)
            if f_new < f_cur - 1e-9 * max(abs(f_cur), 1e-12):
                s, f_cur, res_cur = cand, f_new, res_new
                lam, mu = float(res_cur["duals"][0]), float(res_cur["duals"][1])
                improved, moves = True, moves + 1
                fails = 0
                if verbose:
                    print(f"  move {moves}: device {i} -> {s_new}, F = {f_cur:.6f}")
                break
            fails += 1
            if fails >= max_tries:
                break
        if not improved:
            break
    return dict(s=s, F=f_cur, res=res_cur, solves=n_solves[0] + lag.n_solves, moves=moves,
                relax_lb=relax_lb, relax_gap=relax_gap, start=np.asarray(start, int))


def exhaustive(inst, lam=None, mu=None, max_solves=20000):
    """Exact minimisation over all split vectors, visiting them in increasing lower-bound order.

    Returns the optimum, the best lower bound seen (so ``optimum - bound`` is certified when
    ``complete`` is True), and the number of exact solves performed.
    """
    lag = Lagrangian(inst)
    if lam is None:
        best = lag.best_bound(lam0=0.1 * abs(np.sum(lag.local_cost)), mu0=1e-3 * abs(np.sum(lag.local_cost)))
        lam, mu = best["lam"], best["mu"]
    _, _, Lower = lag.bound(lam, mu)  # certified lower table: pruning with it is exact
    ranges = [range(inst.L + 1) for _ in range(inst.N)]
    combos = np.array(list(itertools.product(*ranges)), dtype=int)
    lb = Lower[np.arange(inst.N)[None, :], combos].sum(1) - lam - lag._mu_rho(mu)
    order = np.argsort(lb, kind="stable")
    best_f, best_s, n, complete = np.inf, None, 0, False
    tried = set()
    for k in order:
        if lb[k] >= best_f - 1e-12 * max(abs(best_f), 1e-12) and np.isfinite(best_f):
            complete = True
            break
        s = combos[k]
        if not np.isfinite(lb[k]):
            continue
        n += 1
        if n > max_solves:
            break
        try:
            res, _ = solve_fixed(inst, s)
        except Infeasible:
            continue
        if res["F"] < best_f:
            best_f, best_s, tried = res["F"], s.copy(), res
    # certified lower bound: every unvisited vector has this bound or more, and every visited
    # one is accounted for by the incumbent
    unseen = lb[order[n:]]
    bound = float(min(best_f, unseen.min())) if len(unseen) else float(best_f)
    return dict(s=best_s, F=float(best_f), res=tried, bound=bound, visited=n, total=len(order),
                lb_all=lb, solves=n, complete=complete, lam=lam, mu=mu, table_solves=lag.n_solves)


def alternate(inst, s0=None, max_rounds=12, verbose=False):
    """Block-coordinate scheme: continuous solve -> per-device Lagrangian best response -> repeat."""
    lag = Lagrangian(inst)
    if s0 is None:
        rel_res, _ = relaxation(inst)
        s = np.clip(np.rint(rel_res["s"]), 0, np.minimum(inst.smax, inst.L - 1)).astype(int)
    else:
        s = np.asarray(s0, dtype=int).copy()
    history = []
    for rnd in range(max_rounds):
        res, _ = solve_fixed(inst, s)
        history.append((s.copy(), res["F"]))
        Lam, _ = lag.table(float(res["duals"][0]), float(res["duals"][1]))
        s_new = np.argmin(Lam, axis=1)
        if verbose:
            print(f"  round {rnd}: F={res['F']:.6f}, s={s}, next={s_new}")
        if np.array_equal(s_new, s):
            break
        s = s_new
    best = min(history, key=lambda h: h[1])
    return dict(s=best[0], F=best[1], rounds=len(history), history=history, solves=len(history) + lag.n_solves)
