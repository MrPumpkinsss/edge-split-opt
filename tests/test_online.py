"""Checks for the closed-form allocation, the online policies and the offline dynamic programme.

Run:  python -I tests/test_online.py
"""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))  # -I runs
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from edgeopt.closedform import alloc_fixed_split, all_split_vectors, epoch_cost  # noqa: E402
from edgeopt.core import Core, barrier_method  # noqa: E402
from edgeopt.online import offline_optimum, simulate  # noqa: E402
from test_core import synth_instance  # noqa: E402


def main():
    rng = np.random.default_rng(1)
    # ---- closed-form allocation against the barrier solver, and the batched epoch cost
    worst = 0.0
    for _ in range(6):
        inst = synth_instance(N=5, L=6, seed=int(rng.integers(1 << 30)), rho=np.inf, B_mbps=float(rng.uniform(3, 40)))
        s = rng.integers(0, inst.L, inst.N)
        ref = barrier_method(Core(inst, fixed_sigma=True).pin(s), s_int=s)
        b = alloc_fixed_split(inst, s)
        worst = max(worst, abs(float(np.sum(inst.w * inst.latency_lin(s, b)[0])) - ref["F"]) / abs(ref["F"]))
        # batched: two copies of the same problem must give the same cost
        S = np.stack([s, s])
        c = epoch_cost(inst, S, inst.B)[0]
        assert abs(c[0] - ref["F"]) < 1e-9 * abs(ref["F"]) and c[0] == c[1]
    print(f"closed-form allocation vs barrier: max rel diff {worst:.2e}")
    assert worst < 1e-8

    # ---- offline DP against brute force on a tiny trace
    inst = synth_instance(N=1, L=3, seed=4, rho=np.inf)
    S = all_split_vectors(1, 3)  # 4 states: 0, 1, 2 collaborative and 3 = local
    T = 4
    B = np.array([5.0, 30.0, 8.0, 20.0]) * 1e6 / 8
    costs = np.stack([epoch_cost(inst, S, b)[0] for b in B])
    for kappa in (0.0, 0.3, 2.0):
        dp = offline_optimum(costs, S, kappa)
        best = np.inf
        for path in itertools.product(range(4), repeat=T):
            val = sum(costs[t, path[t]] for t in range(T)) + kappa * sum(abs(S[path[t]][0] - S[path[t - 1]][0])
                                                                        for t in range(1, T))
            best = min(best, val)
        assert abs(dp["cost"] - best) < 1e-9 * max(abs(best), 1e-9), (kappa, dp["cost"], best)
        # every policy is bounded below by the offline optimum
        n_mat = np.tile(inst.n, (T, 1))
        for policy in ("static", "myopic", "hysteresis", "lookahead"):
            out = simulate(inst, B, n_mat, S, kappa, policy, calib=2)
            assert out["total"] >= dp["cost"] - 1e-9 * max(abs(dp["cost"]), 1e-9), (policy, kappa, out["total"], dp["cost"])
        zero = simulate(inst, B, n_mat, S, 0.0, "myopic")
        assert abs(zero["total"] - offline_optimum(costs, S, 0.0)["cost"]) < 1e-9 * max(abs(zero["total"]), 1e-9)
    print("offline DP = brute force; all online policies >= offline optimum; myopic with kappa=0 is offline-optimal")
    print("ALL ONLINE CHECKS PASSED")


if __name__ == "__main__":
    main()
