"""Problem definition for joint split-point and bandwidth optimization.

An instance describes ``N`` edge devices that stream a prompt to one cloud through a
shared uplink.  Device ``i`` keeps the first ``s_i`` of ``L`` transformer layers locally
and ships the remaining work to the cloud; consecutive prompt chunks (``m`` tokens each)
are pipelined across the edge and cloud stages.

Latency of one request on device ``i`` (see Sec. 3 of the report)::

    X_i = C_i(s_i) + D_i / b_i                       cloud stage (compute + transmission)
    P_i = max(E_i(s_i), X_i)                         steady-state pipeline period
    T_i = E_i(s_i) + X_i + (n_i - 1) P_i             pipeline fill + n_i - 1 periods

with ``E_i(s)`` / ``C_i(s)`` the measured time of the first ``s`` / remaining layers
for one chunk, ``D_i`` the hidden-state payload per chunk, ``b_i`` the uplink share and
``n_i`` the number of chunks.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Instance:
    L: int
    E: np.ndarray  # (N, L+1) cumulative edge time of layers 0..s-1 for one chunk, seconds
    C: np.ndarray  # (N, L+1) cumulative cloud time of layers s..L-1 (+ head if s < L), seconds
    D: np.ndarray  # (N,) hidden-state payload per chunk, bytes
    n: np.ndarray  # (N,) chunks per request
    w: np.ndarray  # (N,) request weights
    B: float  # shared uplink budget, bytes / s
    rho: float  # cloud time-share cap (use np.inf to disable)
    smax: np.ndarray = None  # (N,) max layers that fit on the edge; defaults to L
    b_min: float = 1e3  # minimum bandwidth share, bytes / s
    t_ref: float = 1.0  # time unit used by the solvers, seconds
    e: np.ndarray = field(default=None, init=False)  # linear edge model slope, s / layer
    c: np.ndarray = field(default=None, init=False)  # linear cloud model slope, s / layer
    eps: np.ndarray = field(default=None, init=False)  # edge constant (embedding), s
    gam: np.ndarray = field(default=None, init=False)  # cloud constant (LM head), s

    def __post_init__(self):
        f = lambda a: np.asarray(a, dtype=float)
        self.E, self.C, self.D, self.n, self.w = f(self.E), f(self.C), f(self.D), f(self.n), f(self.w)
        self.B, self.rho, self.b_min, self.t_ref = float(self.B), float(self.rho), float(self.b_min), float(self.t_ref)
        self.smax = np.full(self.N, self.L, dtype=float) if self.smax is None else f(self.smax)
        if self.e is None:
            self.fit_linear_model()

    @property
    def N(self):
        return self.E.shape[0]

    def fit_linear_model(self):
        """Homogeneous-layer model E(s) = e s + eps, C(s) = c (L - s) + gam.

        The line is anchored at both ends of the collaborative range: it passes through the
        measured (s = 0) and (s = L - 1) points, so it is exact where most devices end up and
        only averages the layer-to-layer spread in between.  ``s = L`` (the local-only option,
        where the head runs on the edge) is not part of the model.
        """
        eps, eL = self.E[:, 0], self.E[:, self.L - 1]
        self.e, self.eps = (eL - eps) / (self.L - 1), eps
        gam0, c0 = self.C[:, self.L - 1], self.C[:, 0]
        self.c = (c0 - gam0) / (self.L - 1)
        self.gam = gam0 - self.c

    def latency(self, s, b):
        """(T, P, X) per device for integer split points ``s`` and bandwidth ``b``."""
        s = np.asarray(s).astype(int)
        E, C = self.E[np.arange(self.N), s], self.C[np.arange(self.N), s]
        with np.errstate(divide="ignore"):  # np.where evaluates both branches; a local device has b = 0
            X = np.where(s < self.L, C + self.D / b, 0.0)  # s = L: nothing leaves the device
        P = np.maximum(E, X)
        return E + X + (self.n - 1) * P, P, X

    def latency_lin(self, s, b):
        """Same as :meth:`latency` under the homogeneous-layer model (continuous ``s``).

        Only defined for collaborative split points ``s <= L - 1``; the local-only option
        ``s = L`` (no upload) is a separate discrete candidate handled by :meth:`latency`.
        """
        s = np.asarray(s, dtype=float)
        E = self.e * s + self.eps
        C = self.c * (self.L - s) + self.gam
        X = C + self.D / b
        P = np.maximum(E, X)
        return E + X + (self.n - 1) * P, P, X

    def local_cost(self):
        """Latency of running the whole model on the edge: n_i * E_i(L) (needs smax_i = L)."""
        return self.n * self.E[:, self.L]

    def objective(self, s, b, linear=False):
        T, _, _ = self.latency_lin(s, b) if linear else self.latency(s, b)
        return float(np.sum(self.w * T))

    def cloud_load(self, s, b, linear=False):
        """Sum of the cloud time shares (must stay below ``rho``).

        A pipelined request (``n_i >= 2``) occupies the cloud for ``C_i`` seconds every period
        ``P_i``.  A single-chunk request has no steady state: it occupies the cloud for ``C_i``
        seconds during its whole latency ``E_i + C_i + D_i / b_i``, which is the share the solver
        uses (:mod:`edgeopt.core`).
        """
        T, P, _ = self.latency_lin(s, b) if linear else self.latency(s, b)
        s = np.asarray(s)
        C = (self.c * (self.L - s) + self.gam) if linear else self.C[np.arange(self.N), np.asarray(s, int)]
        return float(np.sum(C / np.where(self.n <= 1, T, P)))

    def to_dict(self):
        return dict(L=self.L, E=self.E.tolist(), C=self.C.tolist(), D=self.D.tolist(), n=self.n.tolist(),
                    w=self.w.tolist(), B=self.B, rho=self.rho, smax=self.smax.tolist(), b_min=self.b_min,
                    t_ref=self.t_ref)

    @classmethod
    def from_dict(cls, d):
        return cls(**{**d, "rho": float(d["rho"])})

    def describe(self):
        return (f"N={self.N} L={self.L} B={self.B/1.25e5:.1f}Mbps rho={self.rho:g} "
                f"n in [{self.n.min():.0f},{self.n.max():.0f}] "
                f"e={np.median(self.e)*1e3:.1f}ms/layer c={np.median(self.c)*1e3:.2f}ms/layer")


def make_instance(profile, n_chunks, B_mbps, rho=np.inf, w=None, smax=None, chunk_tokens=None, **kw):
    """Build an instance from a measured latency profile.

    ``profile`` maps 'edge' / 'cloud' to dicts with per-layer medians (seconds) and embed /
    head medians, as written by ``measure/measure_layers.py``; the payload uses the profile's
    own chunk size unless ``chunk_tokens`` is given.
    """
    n_chunks = np.asarray(n_chunks, dtype=float)
    N, L = len(n_chunks), len(profile["edge"]["layers"])
    chunk_tokens = int(profile.get("tokens", 256)) if chunk_tokens is None else chunk_tokens
    # E[s] = embedding + layers < s on the edge, s = 0..L (L + 1 entries)
    t_e = np.array([profile["edge"]["embed"]["median"]] + [l["median"] for l in profile["edge"]["layers"]])
    assert len(t_e) == L + 1
    E = np.cumsum(t_e)
    # C[s] = layers >= s + LM head on the cloud for s < L; C[L] = 0 (nothing is offloaded)
    t_c = np.array([l["median"] for l in profile["cloud"]["layers"]] + [profile["cloud"]["head"]["median"]])
    C = np.concatenate([np.cumsum(t_c[::-1])[::-1][:L], [0.0]])
    E[L] += profile["edge"]["head"]["median"]  # s = L: the LM head runs on the edge
    assert E.shape == (L + 1,) and C.shape == (L + 1,)
    E, C = np.tile(E, (N, 1)), np.tile(C, (N, 1))
    hidden = profile["hidden_size"]
    D = np.full(N, chunk_tokens * hidden * profile.get("bytes_per_element", 2), dtype=float)
    return Instance(L=L, E=E, C=C, D=D, n=n_chunks, w=np.ones(N) if w is None else np.asarray(w, float),
                    B=B_mbps * 1e6 / 8, rho=rho, smax=None if smax is None else np.asarray(smax, float), **kw)


def rescale_cloud(inst, factor):
    """Return a copy whose cloud stage is ``factor`` times slower (emulates a cloud whose GPU is
    time-shared among ``factor`` request streams)."""
    d = inst.to_dict()
    d["C"] = (inst.C * float(factor)).tolist()
    return Instance.from_dict(d)


def rescale_edge(inst, factor, subset=None):
    """Return a copy whose edge stage is ``factor`` times slower (emulates a weaker device).

    ``factor`` may be a scalar or a per-device vector.
    """
    d = inst.to_dict()
    f = np.full(inst.N, float(factor)) if np.isscalar(factor) else np.asarray(factor, float)
    d["E"] = (inst.E * f[:, None]).tolist()
    d["w"], d["n"], d["D"], d["smax"] = inst.w.tolist(), inst.n.tolist(), inst.D.tolist(), inst.smax.tolist()
    return Instance.from_dict(d)
