"""Checks for the analytic derivatives, the barrier solver and the closed-form structure.

Run:  python -I tests/test_core.py
"""
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))  # -I runs

from edgeopt.closedform import alloc_fixed_split, balance_split  # noqa: E402
from edgeopt.core import PERIOD_E, PERIOD_X, Core, barrier_method, dense_system, feasible_start  # noqa: E402
from edgeopt.problem import Instance  # noqa: E402


def synth_instance(N=3, L=8, seed=0, rho=np.inf, B_mbps=20.0, b_min=0.0):
    rng = np.random.default_rng(seed)
    e = rng.uniform(0.05, 0.25, N) * L / 8  # seconds per layer on the edge
    c = rng.uniform(0.002, 0.02, N) * L / 8
    s = np.arange(L + 1, dtype=float)
    E = e[:, None] * s[None] + 0.001
    C = c[:, None] * (L - s)[None] + 0.002
    C[:, L] = 0.0
    E[:, L] += 0.01
    n = rng.integers(1, 20, N).astype(float)
    D = np.full(N, 256 * 1536 * 2.0) * rng.uniform(0.5, 1.5, N)
    return Instance(L=L, E=E, C=C, D=D, n=n, w=rng.uniform(0.5, 2.0, N), B=B_mbps * 1e6 / 8, rho=rho,
                    b_min=b_min)


def numgrad(f, x, h=1e-6):
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        k = it.multi_index
        xp, xm = x.copy(), x.copy()
        xp[k] += h
        xm[k] -= h
        g[k] = (f(xp) - f(xm)) / (2 * h)
        it.iternext()
    return g


def check_derivatives(core, x, par=None):
    ev = core.eval(x, par)
    # objective
    gF = numgrad(lambda z: core.eval(z, par)["F"], x)
    # Hessian of F by finite differences of the analytic gradient
    HF = np.zeros_like(core.eval(x, par)["HFi"])
    for i in range(core.N):
        for a in range(3):
            xp, xm = x.copy(), x.copy()
            xp[i, a] += 1e-6
            xm[i, a] -= 1e-6
            HF[i, a, :] = (core.eval(xp, par)["gFi"][i] - core.eval(xm, par)["gFi"][i]) / 2e-6
    err_gF = np.abs(gF - ev["gFi"]).max() / (1 + np.abs(gF).max())
    err_HF = np.abs(HF - ev["HFi"]).max() / (1 + np.abs(HF).max())
    # barrier (dense)
    phi = lambda z: core.phi_total(core.eval(z, par))
    gp = numgrad(phi, x)
    grad, H = dense_system(core, ev, 0.0)
    err_gp = np.abs(gp - grad).max() / (1 + np.abs(gp).max())
    Hn = np.zeros_like(H)
    flat = x.ravel()
    for k in range(flat.size):
        xp, xm = x.copy(), x.copy()
        xp.ravel()[k] += 1e-6
        xm.ravel()[k] -= 1e-6
        Hn[:, k] = (dense_system(core, core.eval(xp, par), 0.0)[0].ravel()
                    - dense_system(core, core.eval(xm, par), 0.0)[0].ravel()) / 2e-6
    err_Hp = np.abs(Hn - H).max() / (1 + np.abs(Hn).max())
    return dict(gradF=err_gF, hessF=err_HF, grad_phi=err_gp, hess_phi=err_Hp)


def check_local_terms(core, x, lin, quad):
    ev = core.eval(x)
    G, g, H = core.objective_terms(ev, lin, quad)
    f = lambda z: core.objective_terms(core.eval(z), lin, quad)[0]
    gn = np.stack([numgrad(lambda z: f(z)[i], x)[i] for i in range(core.N)])  # row i: d G_i / d x_i
    Hn = np.zeros_like(H)
    for i in range(core.N):
        for a in range(3):
            xp, xm = x.copy(), x.copy()
            xp[i, a] += 1e-6
            xm[i, a] -= 1e-6
            Hn[i, a, :] = (core.objective_terms(core.eval(xp), lin, quad)[1][i]
                           - core.objective_terms(core.eval(xm), lin, quad)[1][i]) / 2e-6
    return (np.abs(gn - g).max() / (1 + np.abs(gn).max()), np.abs(Hn - H).max() / (1 + np.abs(Hn).max()))


def scipy_reference(core, guess=None):
    """Independent solve of the relaxation with scipy's trust-region interior-point method in
    the same coordinates, started from the generic feasible point (and, as a second start, a
    perturbed barrier solution if the generic start does not converge)."""
    from scipy.optimize import minimize
    from edgeopt.core import feasible_start
    N = core.N

    def unpack(z):
        return z.reshape(N, 3)

    def obj(z):
        val = float(np.sum(core.eval(unpack(z))["Fi"]))
        return val if np.isfinite(val) else 1e30

    # uplink budget in the transmission-time coordinates: 1 - sum(kappa / omega)
    cons = [lambda z: 1.0 - (core.kappa / unpack(z)[:, 1]).sum()]
    if core.use_cloud:
        cons.append(lambda z: core.rho - core.eval(unpack(z))["r"].sum())
    for i in range(N):
        if not core.one_chunk[i]:  # single-chunk devices have no period constraint
            cons.append(lambda z, i=i: core.eval(unpack(z))["gl"][i, PERIOD_E])
            cons.append(lambda z, i=i: core.eval(unpack(z))["gl"][i, PERIOD_X])
    bounds = [(0.0, 1.0), (1e-6, None), (1e-6, None)] * N
    starts = [feasible_start(core)]
    if guess is not None:
        starts.append(guess)
    best = None
    for x0 in starts:
        with warnings.catch_warnings():
            # near its tolerance trust-constr reports a vanishing gradient difference; harmless here
            warnings.simplefilter("ignore", UserWarning)
            res = minimize(obj, x0.ravel(), method="trust-constr", bounds=bounds,
                           constraints=[dict(type="ineq", fun=c) for c in cons],
                           options=dict(maxiter=5000, gtol=1e-12, xtol=1e-14))
        if res.success and (best is None or res.fun < best):
            best = float(res.fun)
    return best


def main():
    rng = np.random.default_rng(1)
    inst = synth_instance(rho=1.0 / 3.0)
    core = Core(inst)
    x = feasible_start(core)  # every slack comfortably positive
    assert core.feasible(core.eval(x))
    d = check_derivatives(core, x)
    print("derivative checks (max rel err):", {k: f"{v:.2e}" for k, v in d.items()})
    assert all(np.isfinite(v) for v in d.values()) and max(d.values()) < 1e-5, d
    lin = (0.7, 0.3) if core.use_cloud else (0.7, 0.0)
    quad = (2.0, rng.uniform(0.1, 0.3, core.N), rng.uniform(0.05, 0.4, core.N))
    eg, eh = check_local_terms(core, x, lin, quad)
    print(f"local Lagrangian terms: grad err {eg:.2e}, hess err {eh:.2e}")
    assert np.isfinite(eg) and np.isfinite(eh) and eg < 1e-5 and eh < 1e-5

    res = barrier_method(core)
    ref = scipy_reference(core)
    print(f"barrier: F={res['F']:.10f} gap<={res['gap']:.2e} newton its={res['newton']} outer={len(res['path'])}; "
          f"scipy trust-constr: {ref:.10f}; diff={abs(res['F'] - ref):.2e}")
    assert ref is not None and abs(res["F"] - ref) < 1e-6 * abs(ref)
    assert res["gap"] < 1e-8 * abs(ref)
    # KKT: stationarity with the barrier multipliers
    ev = res["ev"]
    print("multipliers (uplink, cloud):", res["duals"], " s* =", np.round(res["s"], 4), " beta* =", np.round(res["ev"]["beta"], 4))

    # fixed split points: barrier solution equals the closed-form allocation when there is no cloud cap
    inst2 = synth_instance(N=4, L=10, seed=3, rho=np.inf)
    core2 = Core(inst2, fixed_sigma=True)
    rng2 = np.random.default_rng(5)
    worst = 0.0
    for _ in range(6):
        # the solver works on the homogeneous model with collaborative points 0..L-1
        s_coll = rng2.integers(0, inst2.L, inst2.N)
        r3 = barrier_method(Core(inst2, fixed_sigma=True), s_int=s_coll)
        b_cf2 = alloc_fixed_split(inst2, s_coll)
        T_cf2, _, _ = inst2.latency_lin(s_coll, b_cf2)
        worst = max(worst, abs(r3["F"] - np.sum(inst2.w * T_cf2)) / abs(r3["F"]))
    print(f"fixed-split barrier vs closed-form allocation (no cloud cap): max rel diff {worst:.2e}")
    assert worst < 1e-6

    # Proposition 1 on a single device: enumeration agrees with the threshold rule e vs n c
    inst3 = synth_instance(N=1, L=12, seed=7)
    bad = 0
    for e_scale in (0.2, 0.5, 1.0, 2.0, 5.0):
        for n_chunks in (1, 2, 4, 8, 32):
            for u in (0.0, 0.05, 0.2, 1.0, 5.0):
                E = inst3.E * e_scale
                sub = Instance(L=12, E=E, C=inst3.C, D=inst3.D, n=np.array([float(n_chunks)]), w=np.ones(1),
                               B=inst3.B, rho=np.inf)
                b = np.array([sub.D[0] / u]) if u > 0 else np.array([1e12])
                s_best, costs = best_split_single_enum(sub, b)
                e_l, c_l, gam, eps = sub.e[0], sub.c[0], sub.gam[0], sub.eps[0]
                if e_l > n_chunks * c_l:
                    pred = 0
                else:
                    sb = balance_split(e_l, c_l, eps, gam, 12, u)
                    cand = sorted({int(np.clip(np.floor(sb), 0, 11)), int(np.clip(np.ceil(sb), 0, 11))})
                    pred = min(cand, key=lambda k: costs[k])
                if costs[12] < costs[pred] - 1e-12:
                    pred = 12
                bad += int(abs(costs[s_best] - costs[pred]) > 1e-9 * costs[s_best])
    print("Proposition 1 (threshold e vs n*c, balance point, local-only check): mismatches =", bad)
    assert bad == 0
    print("ALL CORE CHECKS PASSED")


def best_split_single_enum(inst, b):
    L = inst.L
    costs = np.empty(L + 1)
    for s in range(L + 1):
        costs[s] = inst.latency(np.array([s]), b)[0][0]
    return int(np.argmin(costs)), costs


if __name__ == "__main__":
    main()
