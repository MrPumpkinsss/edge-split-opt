"""Checks for the integer layer: exact search vs. heuristics vs. Lagrangian bounds.

Run:  python -I tests/test_integer.py
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))  # -I runs
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from edgeopt.integer import Lagrangian, alternate, deploy_cost, exhaustive, round_and_refine, solve_fixed  # noqa: E402
from test_core import synth_instance  # noqa: E402


def main():
    rng = np.random.default_rng(0)
    bad = 0
    for trial in range(8):
        N, L = int(rng.integers(1, 4)), int(rng.integers(4, 7))
        rho = np.inf if trial % 2 == 0 else float(rng.uniform(0.3, 1.0))
        inst = synth_instance(N=N, L=L, seed=int(rng.integers(1 << 30)), rho=rho,
                              B_mbps=float(rng.uniform(3.0, 40.0)))
        t0 = time.perf_counter()
        ex = exhaustive(inst)
        t_ex = time.perf_counter() - t0
        lag = Lagrangian(inst)
        bb = lag.best_bound(lam0=ex["lam"], mu0=ex["mu"])
        t0 = time.perf_counter()
        rr = round_and_refine(inst)
        t_rr = time.perf_counter() - t0
        al = alternate(inst)
        # consistency: the exhaustive optimum must be reproduced by solve_fixed
        again, _ = solve_fixed(inst, ex["s"])
        ok = abs(again["F"] - ex["F"]) < 1e-8 * abs(ex["F"])
        # the Lagrangian inner solves are accurate to ~1e-6 relative, so allow that on the bound
        ok &= bb["bound"] <= ex["F"] + 1e-4 * abs(ex["F"]) and rr["F"] >= ex["F"] - 1e-8 * abs(ex["F"])
        ok &= al["F"] >= ex["F"] - 1e-8 * abs(ex["F"]) and ex["complete"]
        bad += int(not ok)
        print(f"trial {trial}: N={N} L={L} rho={rho if np.isfinite(rho) else np.inf:.2f} | exhaustive F={ex['F']:.6f} "
              f"visited {ex['visited']}/{ex['total']} in {t_ex:.2f}s | Lagrange bound {bb['bound']:.6f} "
              f"(gap {ex['F'] - bb['bound']:.1e}) | round-refine {rr['F']:.6f} ({rr['solves']} solves, {t_rr:.2f}s) | "
              f"alternate {al['F']:.6f} | {'ok' if ok else 'MISMATCH'}")
    assert bad == 0
    print("ALL INTEGER CHECKS PASSED")


if __name__ == "__main__":
    main()
