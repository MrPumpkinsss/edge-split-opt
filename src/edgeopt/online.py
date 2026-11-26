"""Online split selection under a time-varying uplink.

Epochs t = 1..T.  In epoch ``t`` the shared uplink has capacity ``B_t`` (bytes/s) and every
device has a new request of ``n_{i,t}`` chunks.  Bandwidth is re-allocated at no cost (in
closed form), so the only stateful decision is the split vector ``s_t``: moving one layer
between the edge and the cloud costs ``kappa`` seconds (weight / KV-cache migration), giving

    min  sum_t [ sum_i w_i T_i(s_{i,t}, b_t ; B_t) + kappa * || s_t - s_{t-1} ||_1 ].

Policies (all see B_t and the workload of the current epoch, none sees the future):

    static      split chosen once on a calibration prefix (mean capacity, mean workload)
    myopic      per-epoch optimum, switching cost ignored
    hysteresis  switch only if the one-step gain exceeds ``theta`` times the switching cost
    lookahead   dynamic programming over an ``H``-epoch forecast.  The forecast assumes the
                log-capacity follows an AR(1) process whose lag-1 autocorrelation is ``ac1``
                and whose level is the calibration-prefix mean; the workload repeats.

:func:`offline_optimum` is the dynamic programme with full knowledge of the future, a lower
bound for every online policy.
"""
import numpy as np

from .closedform import all_split_vectors, epoch_cost
from .problem import Instance


def with_chunks(inst, n):
    """Copy of ``inst`` whose devices have chunk counts ``n`` (same profile, weights, uplink)."""
    d = inst.to_dict()
    d["n"] = np.asarray(n, dtype=float).tolist()
    return Instance.from_dict(d)


def transition_matrix(S, kappa):
    """(M, M) switching costs kappa * ||S[a] - S[b]||_1 from state a to state b."""
    return kappa * np.abs(S[:, None, :] - S[None, :, :]).sum(2)


def offline_optimum(costs, S, kappa, s_init=None):
    """Dynamic programme over the full trace.  ``costs``: (T, M) per-epoch latency of each split
    vector in ``S`` (M, N).  With ``s_init`` the first decision also pays for leaving that state.
    Returns the optimal total cost and the sequence of split vectors."""
    costs = np.atleast_2d(costs)
    T, M = costs.shape
    trans = transition_matrix(S, kappa)
    V = costs[0].copy()
    if s_init is not None:
        V = V + trans[_state_index(S, s_init), :]
    back = np.zeros((T, M), dtype=int)
    for t in range(1, T):
        tot = trans + V[:, None]  # tot[a, b] = V_{t-1}(a) + switch(a -> b)
        back[t] = tot.argmin(0)
        V = costs[t] + tot[back[t], np.arange(M)]
    s = np.empty(T, dtype=int)
    s[-1] = int(V.argmin())
    for t in range(T - 1, 0, -1):
        s[t - 1] = back[t, s[t]]
    moved = float(np.abs(np.diff(S[s], axis=0)).sum()) if T > 1 else 0.0
    return dict(cost=float(V.min()), states=s, splits=S[s], switching=float(kappa * moved), layers_moved=moved)


def _state_index(S, s_init):
    hit = np.flatnonzero((S == np.asarray(s_init)).all(1))
    if not len(hit):
        raise ValueError("state not in S")
    return int(hit[0])


def ar1_forecast(log_cap, ac1, mean_log, H):
    """Log-capacity forecast for the next H epochs: the deviation from the mean decays as ac1^h."""
    return mean_log + (ac1 ** np.arange(1, H + 1)) * (log_cap - mean_log)


def simulate(inst, B, n_mat, S, kappa, policy, theta=2.0, H=8, calib=100, ac1=0.9):
    """Run one policy on a trace and return per-epoch latency, switching cost and splits.

    ``inst`` describes the devices (profile, payload, weights); ``B``: (T,) uplink capacity in
    bytes/s; ``n_mat``: (T, N) chunk counts; ``S``: (M, N) admissible split vectors.
    """
    inst, B, n_mat, S = inst, np.asarray(B, float), np.atleast_2d(n_mat), np.atleast_2d(S)
    T = len(B)
    assert n_mat.shape[0] == T, "one workload row per epoch"
    cost_cache = {}

    def costs(t, cap=None):
        """Per-state latency of epoch t at capacity ``cap`` (default: the trace's own value)."""
        cap = B[t] if cap is None else cap
        key = (t, float(cap))
        if key not in cost_cache:
            cost_cache[key] = epoch_cost(with_chunks(inst, n_mat[t]), S, cap)[0]
        return cost_cache[key]

    if policy == "static":
        # one split for the whole trace, minimising the average cost over the calibration prefix
        # (so that it is robust to the fades seen there rather than tuned to the mean capacity)
        first = min(calib, T)
        ref = np.mean([costs(t, None) for t in range(first)], axis=0)
        idx = np.full(T, int(np.argmin(ref)))
    elif policy == "myopic":
        idx = np.array([int(np.argmin(costs(t, None))) for t in range(T)])
    elif policy == "hysteresis":
        idx = np.empty(T, dtype=int)
        cur = int(np.argmin(costs(0, None)))
        for t in range(T):
            c = costs(t, None)
            best = int(np.argmin(c))
            switch = kappa * np.abs(S[best] - S[cur]).sum()
            if best != cur and c[cur] - c[best] > theta * switch:
                cur = best
            idx[t] = cur
    elif policy == "lookahead":
        idx = np.empty(T, dtype=int)
        cur = int(np.argmin(costs(0, None)))
        log_b = np.log(np.maximum(B, 1e-300))
        mean_log = float(np.mean(log_b[:min(calib, T)]))
        trans = transition_matrix(S, kappa)
        horizon = min(H, T)
        for t in range(T):
            fc = np.exp(ar1_forecast(log_b[t], ac1, mean_log, horizon))
            inst_t = with_chunks(inst, n_mat[t])
            roll = np.stack([costs(t, None)] + [epoch_cost(inst_t, S, cap)[0] for cap in fc[1:]])  # (horizon, M)
            V = roll[-1]
            for h in range(horizon - 2, -1, -1):
                V = roll[h] + (trans + V[:, None]).min(0)
            cur = int(np.argmin(roll[0] + trans[_state_index(S, S[cur]), :]))
            idx[t] = cur
    else:
        raise ValueError(policy)
    lat = np.array([costs(t, None)[idx[t]] for t in range(T)])
    traj = S[idx]
    moved = float(np.abs(np.diff(traj, axis=0)).sum()) if T > 1 else 0.0
    return dict(latency=float(lat.sum()), switching=float(kappa * moved), total=float(lat.sum() + kappa * moved),
                layers_moved=moved, splits=traj, lat=lat)
