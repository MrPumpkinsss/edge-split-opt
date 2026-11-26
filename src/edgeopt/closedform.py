"""Vectorised closed-form uplink allocation and the per-epoch cost used by the online algorithms."""

import numpy as np


def balance_split(e, c, eps, gam, L, u):
    """Split point that equalises the edge and cloud stages: E(s) = C(s) + u."""
    return (c * L + gam + u - eps) / (e + c)


def alloc_batched(E, C, D, n, w, B, iters=200):
    """Optimal uplink shares for fixed split points and no cloud cap, for a batch of problems.

    E, C, D, n, w: (M, N) arrays (cumulative edge / cloud time, payload, chunks, weight).
    B: (M,) uplink budget of each problem (or a scalar).  Returns b: (M, N).

    With ``lam`` the uplink price, each device's demand is (Sec. 3.2 of the report)

        cloud-bound   (C + D/b >= E):   b = sqrt(w n D / lam)
        edge-bound    (C + D/b <  E):   b = sqrt(w D / lam)
        at the kink   b_bal = D / (E - C) when the price falls between the two slopes,

    and a fully local device (D = 0) asks for nothing.  Demands decrease in ``lam``, so the
    price is found by bisection so that sum(b) = B.  ``E <= C`` devices are cloud-bound for
    every share (they have no kink).
    """
    E, C, D, n, w = (np.asarray(a, dtype=float) for a in (E, C, D, n, w))
    B = np.broadcast_to(np.asarray(B, dtype=float), E.shape[:1])
    edge_faster = E > C
    b_bal = np.where(edge_faster, D / np.where(edge_faster, E - C, 1.0), 0.0)

    def demand(lam):
        b_cb = np.sqrt(w * n * D / lam[..., None])
        b_eb = np.sqrt(w * D / lam[..., None])
        return np.where(edge_faster, np.where(b_cb <= b_bal, b_cb, np.maximum(b_bal, b_eb)), b_cb)

    lo, hi = np.full(E.shape[0], 1e-24), np.full(E.shape[0], 1e24)
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        over = demand(mid).sum(1) > B
        lo, hi = np.where(over, mid, lo), np.where(over, hi, mid)
    return demand(np.sqrt(lo * hi))


def alloc_fixed_split(inst, s, B=None):
    """Optimal uplink shares for one instance with fixed integer split points and no cloud cap."""
    s = np.asarray(s)
    E, C = inst.E[np.arange(inst.N), s], inst.C[np.arange(inst.N), s]
    D = np.where(s < inst.L, inst.D, 0.0)
    return alloc_batched(E[None], C[None], D[None], inst.n[None], inst.w[None],
                         np.asarray(inst.B if B is None else B, float)[None])[0]


def epoch_cost(inst, S, B):
    """Weighted latency of the batch of requests ``inst`` for each split vector in ``S`` (M, N)
    at uplink capacity ``B`` (scalar or (M,)), with the bandwidth re-allocated optimally.

    Returns (cost (M,), b (M, N), T (M, N))."""
    S = np.atleast_2d(np.asarray(S))
    ar = np.broadcast_to(np.arange(inst.N), S.shape)
    E, C = inst.E[ar, S], inst.C[ar, S]
    D = np.where(S < inst.L, np.broadcast_to(inst.D, S.shape), 0.0)
    n, w = np.broadcast_to(inst.n, S.shape), np.broadcast_to(inst.w, S.shape)
    b = alloc_batched(E, C, D, n, w, B)
    X = np.where(S < inst.L, C + np.divide(D, b, out=np.zeros_like(D), where=b > 0), 0.0)
    P = np.maximum(E, X)
    T = E + X + (n - 1) * P
    return (w * T).sum(1), b, T


def all_split_vectors(N, L, allowed=None):
    """(M, N) array of all split vectors with entries 0..L (optionally restricted per device)."""
    ranges = [range(L + 1) if allowed is None else list(allowed[i]) for i in range(N)]
    grids = np.meshgrid(*ranges, indexing="ij")
    return np.stack([g.ravel() for g in grids], 1)
