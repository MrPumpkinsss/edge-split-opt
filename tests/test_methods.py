"""Checks for the first-order, dual and ADMM methods against the barrier solution.

Two convex testbeds are used (see the module docstring of edgeopt.core):
  A. split points fixed, cloud cap binding  -> two coupling constraints
  B. split points free, no cloud cap        -> the convex relaxation used for rounding
and the non-convex combination (free split points + cloud cap) must be rejected by the
dual / ADMM solvers.

Run:  python -I tests/test_methods.py
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))  # -I runs
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from edgeopt.core import Core, barrier_method, feasible_start, newton_full  # noqa: E402
from edgeopt.decomposition import admm, dual_ascent, exact_dual  # noqa: E402
from edgeopt.first_order import phi_t, run_first_order  # noqa: E402
from test_core import synth_instance  # noqa: E402


def smoothing_target(core, s_int, rel=1e-4):
    """Walk the central path to a stage whose gap bound is at most ``rel`` (the barrier method
    stops there by itself) and return that barrier weight and the smoothed objective there."""
    mid = barrier_method(core, s_int=s_int, rel_gap=rel)
    t = mid["t"]
    Phi, ev = phi_t(core, mid["x"], t)
    assert mid["gap"] <= rel * abs(mid["F"]) and abs(t * mid["F"] + core.phi_total(core.eval(mid["x"])) - Phi) < 1e-9
    return t, Phi, mid["gap"]


def check_first_order(core, ref, iters, label, s_int=None):
    """Every first-order method must stay strictly feasible and never drop below the minimum of
    the smoothed problem (a negative gap would mean a bug in the target or the iterates)."""
    t, Phi_star, floor = smoothing_target(core, s_int, rel=1e-2)
    x0 = feasible_start(core)
    print(f"  [{label}] smoothing: t={t:.3e}, gap bound at the central point={floor:.2e} (F = {ref['F']:.4f})")
    for method, lr in (("gd", 1e-4), ("gd-ls", 1.0), ("gd-bb", 1.0), ("nag", 3e-4), ("sgd-m", 1e-4), ("hb", 3e-4),
                       ("adagrad", 1.0), ("rmsprop", 1e-2), ("adam", 1e-2)):
        t0 = time.perf_counter()
        h = run_first_order(core, x0, t, method, iters, lr)
        gap = h["Phi"][-1] - Phi_star
        print(f"  [{label}] {method:8s} lr={lr:<6g}: relative Phi_t gap after {iters} its = {gap / Phi_star:+.2e}  "
              f"F - F* = {h['F'][-1] - ref['F']:+.2e}  ({time.perf_counter() - t0:.1f}s)")
        assert np.isfinite(h["Phi"]).all() and (h["Phi"] >= Phi_star - 1e-9 * abs(Phi_star)).all(), method


def main():
    rng = np.random.default_rng(3)
    base = synth_instance(N=4, L=10, seed=11, rho=np.inf)
    s_int = rng.integers(0, base.L, base.N)

    # ---------------- A. fixed split points with a binding cloud cap
    core0 = Core(base, fixed_sigma=True)
    r0 = barrier_method(core0, s_int=s_int)
    s_coll = np.minimum(s_int, base.L - 1)
    load0 = base.cloud_load(s_coll, r0["b"], linear=True)
    d = base.to_dict()
    d["rho"] = 0.85 * load0
    instA = type(base).from_dict(d)
    coreA = Core(instA, fixed_sigma=True).pin(s_int)
    assert coreA.convex
    refA = barrier_method(coreA, s_int=s_int)
    print(f"A. fixed splits {s_int}, cloud cap {instA.rho:.4f} (load without cap {load0:.4f}):")
    print(f"   barrier: F*={refA['F']:.9f} gap={refA['gap']:.1e} newton={refA['newton']} "
          f"multipliers={refA['duals']} load={instA.cloud_load(s_coll, refA['b'], linear=True):.6f}")
    assert refA["duals"][1] > 0, "the cloud cap should be binding"
    du = exact_dual(coreA, lam0=refA["duals"][0], mu0=refA["duals"][1])
    print(f"   exact dual: q*={du['q']:.9f} (q* - F* = {du['q'] - refA['F']:+.2e}) lam={du['lam']:.4f} mu={du['mu']:.4f} "
          f"[barrier estimate lam={refA['duals'][0]:.4f} mu={refA['duals'][1]:.4f}] nfev={du['nfev']}")
    assert -1e-5 * refA["F"] < du["q"] <= refA["F"]  # valid (a lower bound) and tight
    da = dual_ascent(coreA, 400)
    print(f"   dual ascent (400 it): best q={da['q'].max():.6f} (F* - q = {refA['F'] - da['q'].max():.2e}); "
          f"F(x_k)={da['F'][-1]:.6f} viol=({da['viol_b'][-1]:.1e},{da['viol_r'][-1]:.1e}); "
          f"F(x_bar)={da['F_bar'][-1]:.6f} viol_bar=({da['violb_bar'][-1]:.1e},{da['violr_bar'][-1]:.1e})")
    # q subtracts the certified error of the inner solves, so it never exceeds F*
    assert refA["F"] - 1e-4 * refA["F"] < da["q"].max() <= refA["F"]
    best = np.inf
    for rho_scale in (0.3, 1.0, 3.0):  # ADMM is correct but slow here: 4000 iterations reach ~0.3 %
        ad = admm(coreA, 4000, rho_scale)
        err = abs(ad["F"][-1] - refA["F"]) + 1e3 * (ad["viol_b"][-1] + ad["viol_r"][-1])
        best = min(best, err)
        print(f"   ADMM rho_scale={rho_scale:4.1f} (rho_a={ad['rho_a']:.3g}): F(x)={ad['F'][-1]:.6f} "
              f"res_p={ad['res_primal'][-1]:.1e} viol=({ad['viol_b'][-1]:.1e},{ad['viol_r'][-1]:.1e})")
    assert best < 0.02 * abs(refA["F"]), best
    check_first_order(coreA, refA, 2000, "A", s_int=s_int)

    # ---------------- B. free split points, no cloud cap (convex relaxation)
    coreB = Core(base)
    assert coreB.convex
    refB = barrier_method(coreB)
    print(f"B. free splits, no cap: barrier F*={refB['F']:.9f} s*={np.round(refB['s'], 3)}")
    check_first_order(coreB, refB, 2000, "B")

    # ---------------- the non-convex combination is rejected by the dual solvers
    d["rho"] = 0.85 * load0
    coreC = Core(type(base).from_dict(d))
    assert not coreC.convex
    for fn in (lambda: dual_ascent(coreC, 5), lambda: exact_dual(coreC), lambda: admm(coreC, 5, 1.0)):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError("non-convex problem was not rejected")
    print("C. free splits + cloud cap (non-convex): rejected by the dual / ADMM solvers")
    print("ALL METHOD CHECKS PASSED")


if __name__ == "__main__":
    main()
