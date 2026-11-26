"""Shared helpers for the experiment scripts: measured profiles, real-data instances, saving."""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))  # experiments run with python -I

from edgeopt.data import chunk_counts, load_5g_traces, load_context_lengths  # noqa: E402
from edgeopt.problem import Instance, make_instance, rescale_cloud, rescale_edge  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
DEFAULT_PROFILE = "m512_P0"


def load_measurement(path=None):
    path = path or os.path.join(RESULTS, "latency_profiles.json")
    r = json.load(open(path))
    for key, prof in r["profiles"].items():
        prof["hidden_size"] = r["meta"]["hidden_size"]
    return r


def profile_of(r, key=DEFAULT_PROFILE):
    return r["profiles"][key]


def chunks(key="conv", chunk_tokens=512, min_len=1):
    """Chunk counts n_i = ceil(context tokens / chunk size) of the Azure trace requests."""
    n = chunk_counts(load_context_lengths(ROOT, key), chunk_tokens)
    return n[n >= min_len]


def real_instance(prof, n_chunks, B_mbps, cloud_streams=1.0, cap=np.inf, edge_scale=1.0, w=None, seed=0):
    """Instance built from a measured latency profile.

    ``cloud_streams`` > 1 slows the cloud stage by that factor (a GPU time-shared among that many
    streams); ``cap`` is the cloud time-share cap (np.inf disables it).
    """
    inst = make_instance(prof, np.asarray(n_chunks, float), B_mbps, rho=np.inf, w=w)
    if cloud_streams != 1.0:
        inst = rescale_cloud(inst, cloud_streams)
    if edge_scale != 1.0:
        inst = rescale_edge(inst, edge_scale)
    if np.isfinite(cap):
        d = inst.to_dict()
        d["rho"] = float(cap)
        inst = Instance.from_dict(d)
    return inst


def sample_chunks(rng, n_pool, N):
    return rng.choice(n_pool, size=N).astype(float)


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def save(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    json.dump(jsonable(obj), open(path, "w"), indent=1)
    print(f"wrote {path}  ({time.strftime('%H:%M:%S')})", flush=True)


class Timer:
    """Lap timer: t = Timer().reset(); ... ; t.lap()."""

    def __init__(self):
        self._last = time.perf_counter()

    def reset(self):
        self._last = time.perf_counter()
        return self

    def lap(self):
        now = time.perf_counter()
        out = now - self._last
        self._last = now
        return out
