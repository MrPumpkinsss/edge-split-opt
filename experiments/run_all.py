"""Run the experiments and write results/<name>.json.

    python -I experiments/run_all.py e2 e4 e5 e6 e7        (or a subset)

e2  structure of the single-device problem: model vs. prototype, phase diagram
e4  algorithm comparison on the convex subproblem and on the relaxation
e5  integer split points: exact search vs. heuristics vs. Lagrangian bounds
e6  what the optimiser decides on real workloads; gain over baseline policies
e7  online split selection under a time-varying uplink (5G traces)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # experiments run with python -I
from common import (DEFAULT_PROFILE, RESULTS, ROOT, Timer, chunks, load_measurement, profile_of,  # noqa: E402
                    real_instance, sample_chunks, save)

from edgeopt.closedform import all_split_vectors, balance_split, epoch_cost  # noqa: E402
from edgeopt.core import Core, barrier_method, feasible_start, newton_full  # noqa: E402
from edgeopt.data import load_5g_traces, rescale_trace, trace_stats  # noqa: E402
from edgeopt.decomposition import admm, dual_ascent, exact_dual  # noqa: E402
from edgeopt.first_order import phi_t, run_first_order  # noqa: E402
from edgeopt.integer import Lagrangian, alternate, deploy_cost, exhaustive, round_and_refine, solve_fixed  # noqa: E402
from edgeopt.online import offline_optimum, simulate, with_chunks  # noqa: E402

FO_GRID = dict(gd=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2], **{"gd-ls": [1.0], "gd-bb": [1.0]},
               sgd_m=[1e-4, 3e-4, 1e-3, 3e-3], hb=[3e-4, 1e-3, 3e-3, 1e-2], nag=[1e-4, 3e-4, 1e-3, 3e-3],
               adagrad=[0.1, 0.3, 1.0, 3.0], rmsprop=[3e-3, 1e-2, 3e-2, 0.1], adam=[3e-3, 1e-2, 3e-2, 0.1])
FO_GRID["sgd-m"] = FO_GRID.pop("sgd_m")  # the dict literal cannot hold a hyphenated keyword
FO_GRID["gd-beta"] = FO_GRID["gd"]  # plain GD, but taken in bandwidth-share coordinates
FO_PRECOND = {"gd-beta": "bandwidth"}  # chain-rule scaling of the gradient, see first_order.run_first_order
FO_NAMES = {"gd": "GD", "gd-ls": "GD+backtracking", "gd-bb": "GD+Barzilai-Borwein", "sgd-m": "SGD-momentum",
            "hb": "heavy ball", "nag": "Nesterov", "adagrad": "Adagrad", "rmsprop": "RMSprop", "adam": "Adam",
            "gd-beta": "GD (bandwidth coordinates)"}


# ---------------------------------------------------------------------------------------------- e2
def e2_structure():
    r = load_measurement()
    prof256, prof = profile_of(r, "m256_P0"), profile_of(r)
    L = len(prof["edge"]["layers"])
    out = dict(L=L)
    # (a) latency model against the pipelined prototype
    rows = []
    for fname, streams in (("pipeline", 1.0),):
        for row in r.get(fname, []):
            rows.append((row, streams))
    cc = os.path.join(RESULTS, "pipeline_cloud_contention.json")
    if os.path.exists(cc):
        rc = json.load(open(cc))
        for row in rc.get("pipeline", []):
            rows.append((row, float(row.get("cloud_share", 1.0))))
    proto = []
    for row, streams in rows:
        inst = real_instance(prof256, [float(row["n"])], row["mbps"], cloud_streams=streams)
        s, B = int(row["s"]), inst.B
        T, P, X = inst.latency([s], [B])
        E, C = inst.E[0, s], inst.C[0, s]
        seq = float(row["n"] * (E + X[0])) if s < L else float(row["n"] * E)
        measured = row["total"]["median"]
        if s == L and any(p["s"] == L and p["mbps"] == row["mbps"] and p["mode"] == "seq" for p in proto):
            continue  # fully local: keep the sequential measurement only
        proto.append(dict(s=s, mbps=row["mbps"], n=row["n"], mode=row["mode"], streams=streams,
                          measured=measured, model=float(T[0]) if row["mode"] == "pipe" else seq,
                          model_pipe=float(T[0]), model_seq=seq,
                          timeline=row.get("timeline") if (row["mode"] == "pipe" and s in (0, 19) and
                                                           row["mbps"] == 20) else None))
    out["prototype"] = proto
    err = np.array([p["model"] / p["measured"] - 1 for p in proto])
    out["model_error"] = dict(mean=float(err.mean()), median=float(np.median(err)), max_abs=float(np.abs(err).max()),
                              n=len(err))
    out["per_layer"] = dict(edge=[l["median"] for l in prof["edge"]["layers"]],
                            cloud=[l["median"] for l in prof["cloud"]["layers"]],
                            edge256=[l["median"] for l in prof256["edge"]["layers"]],
                            cloud256=[l["median"] for l in prof256["cloud"]["layers"]],
                            edge1024=[l["median"] for l in r["profiles"]["m1024_P0"]["edge"]["layers"]],
                            cloud1024=[l["median"] for l in r["profiles"]["m1024_P0"]["cloud"]["layers"]])
    # (b) phase diagram of the optimal split of a single device
    fs = np.logspace(0, 2, 41)
    ns = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    diag = {}
    for streams in (1.0, 16.0):
        s_star = np.zeros((len(fs), len(ns)))
        gain = np.zeros_like(s_star)
        for a, f in enumerate(fs):
            inst = real_instance(prof, [8.0], 20.0, cloud_streams=streams, edge_scale=f)
            for b, n in enumerate(ns):
                one = real_instance(prof, [float(n)], 20.0, cloud_streams=streams, edge_scale=f)
                cost = np.array([one.latency([s], [one.B])[0][0] for s in range(L + 1)])
                s_star[a, b] = int(np.argmin(cost))
                gain[a, b] = (min(cost[0], cost[L]) - cost.min()) / min(cost[0], cost[L])
        diag[str(int(streams))] = dict(s_star=s_star, gain=gain)
    out["phase"] = dict(edge_scale=fs, chunks=ns, **diag)
    # the threshold e = n c of Proposition 1, in the coordinates of the diagram
    inst1 = real_instance(prof, [8.0], 20.0, cloud_streams=16.0)
    out["phase"]["e_over_c"] = float(inst1.e[0] / inst1.c[0])
    # (c) latency profiles T(s) for a few edge speeds
    prof_rows = []
    for f in (1.0, 3.0, 10.0, 30.0):
        inst = real_instance(prof, [8.0], 20.0, cloud_streams=16.0, edge_scale=f)
        cost = np.array([inst.latency([s], [inst.B])[0][0] for s in range(L + 1)])
        prof_rows.append(dict(edge_scale=f, cost=cost, e=float(inst.e[0]), c=float(inst.c[0]),
                              balance=balance_split(inst.e[0], inst.c[0], inst.eps[0], inst.gam[0], L,
                                                    inst.D[0] / inst.B)))
    out["profiles"] = prof_rows
    # (d) closed-form bandwidth allocation (Proposition 2) against the solver, on an instance whose
    #     latency tables are exactly the homogeneous-layer model (so both use the same numbers)
    from edgeopt.problem import Instance
    rng = np.random.default_rng(0)
    n_pool = chunks()
    checks = []
    for k in range(6):
        n = sample_chunks(rng, n_pool, 6)
        base = real_instance(prof, n, float(rng.uniform(5, 60)))
        S_ = np.minimum(base.smax, L).astype(int)
        lin = Instance(L=L, E=base.e[:, None] * np.arange(L + 1)[None] + base.eps[:, None],
                       C=base.c[:, None] * (L - np.arange(L + 1))[None] + base.gam[:, None],
                       D=base.D, n=base.n, w=base.w, B=base.B, rho=np.inf)
        lin.C[:, L] = 0.0
        lin.E[:, L] = base.e * L + base.eps + prof["edge"]["head"]["median"]
        s = rng.integers(0, L, 6)
        ref = barrier_method(Core(lin, fixed_sigma=True).pin(s), s_int=s)
        b_cf = epoch_cost(lin, s[None], lin.B)[1][0]
        exact = float(np.sum(lin.w * lin.latency_lin(s, ref["b"])[0]))
        cf = float(np.sum(lin.w * lin.latency(s, np.maximum(b_cf, 1e-9))[0]))
        checks.append(dict(rel_diff=abs(cf - exact) / exact, max_share_diff=float(np.abs(b_cf - ref["b"]).max() / lin.B),
                           lam_barrier=float(ref["duals"][0])))
    out["allocation_check"] = checks
    # quality of the homogeneous-layer fit to the measured cumulative tables
    inst1 = real_instance(prof, [8.0], 20.0)
    ss = np.arange(L)
    E_tab, C_tab = inst1.E[0, ss], inst1.C[0, ss]
    E_lin, C_lin = inst1.e[0] * ss + inst1.eps[0], inst1.c[0] * (L - ss) + inst1.gam[0]
    out["linear_fit"] = dict(E_rel_rmse=float(np.sqrt(np.mean((E_lin / E_tab - 1) ** 2))),
                             C_rel_rmse=float(np.sqrt(np.mean((C_lin / np.maximum(C_tab, 1e-12) - 1) ** 2))),
                             C_rel_rmse_s_ge_4=float(np.sqrt(np.mean((C_lin[4:] / C_tab[4:] - 1) ** 2))),
                             e=float(inst1.e[0]), c=float(inst1.c[0]), eps=float(inst1.eps[0]), gam=float(inst1.gam[0]),
                             payload_bytes=float(inst1.D[0]), tokens=int(prof["tokens"]), hidden=prof["hidden_size"])
    save("e2_structure.json", out)


# ---------------------------------------------------------------------------------------------- e4
def _first_to(hist, ref_F, tol, key="F", viol=None):
    """First recorded iteration at which |F - F*| / F* <= tol (and the violation is small)."""
    rel = np.abs(hist[key] - ref_F) / abs(ref_F)
    ok = rel <= tol
    if viol is not None:
        ok &= viol <= 1e-3
    idx = np.flatnonzero(ok)
    return int(idx[0]) if len(idx) else -1


def _setting(prof, n, B_mbps, fixed, cap):
    if fixed:
        rng = np.random.default_rng(7)
        inst = real_instance(prof, n, B_mbps, cap=np.inf)
        s = rng.integers(0, len(prof["edge"]["layers"]), len(n))
        r0 = solve_fixed(inst, s)[0]
        load = inst.cloud_load(s, r0["b"], linear=True)
        inst = real_instance(prof, n, B_mbps, cap=0.8 * load)
        core = Core(inst, fixed_sigma=True).pin(s)
        return inst, core, s, r0
    inst = real_instance(prof, n, B_mbps)
    return inst, Core(inst), None, None


def e4_algorithms(iters=4000):
    r = load_measurement()
    prof = profile_of(r)
    rng = np.random.default_rng(11)
    n = sample_chunks(rng, chunks(), 8)
    out = dict(N=8, n=n, B_mbps=20.0, settings={})
    for label, fixed in (("fixed", True), ("relax", False)):
        inst, core, s, r0 = _setting(prof, n, 20.0, fixed, None)
        ref = barrier_method(core, s_int=s)
        F_star = ref["F"]
        setting = dict(fixed=fixed, s=s, F_star=F_star, newton_ipm=ref["newton"], gap_cert=ref["gap"],
                       cloud_cap=float(inst.rho), load=float(inst.cloud_load(np.minimum(s, inst.L - 1), ref["b"], linear=True))
                       if fixed else None, multipliers=ref["duals"],
                       s_relaxed=None if fixed else ref["s"], levels={})
        # the barrier method's own trajectory: objective gap vs cumulative Newton iterations
        setting["ipm_path"] = dict(newton=np.cumsum([st["newton"] for st in ref["path"]]),
                                   F=np.array([st["F"] for st in ref["path"]]), gap=np.array([st["gap"] for st in ref["path"]]))
        du = exact_dual(core, lam0=ref["duals"][0], mu0=max(ref["duals"][1], 1e-9 * F_star))
        setting["exact_dual"] = dict(q=du["q"], lam=du["lam"], mu=du["mu"])
        print(f"  [{label}] F*={F_star:.4f}, ipm newton its={ref['newton']}, exact dual q={du['q']:.6f} "
              f"(nfev {du['nfev']}), cap={inst.rho:.3f}, multipliers={ref['duals']}", flush=True)
        x0 = feasible_start(core)
        for rel in (1e-2, 1e-4):
            mid = barrier_method(core, s_int=s, rel_gap=rel)
            t = mid["t"]
            Phi_star, ev_t = phi_t(core, mid["x"], t)
            level = dict(t=t, Phi_star=Phi_star, F_central=ev_t["F"], floor_F=core.m / t, methods={})

            def record(name, display, F, Phi=None, viol=None, extra=None, lr=None):
                F = np.asarray(F)
                rec = dict(display=display, lr=lr, F=F, iters_to={str(tol): _first_to(dict(F=F), F_star, tol, viol=viol)
                                                                   for tol in (1e-2, 1e-3, 1e-4, 1e-6)},
                           final_rel=float(abs(F[-1] - F_star) / F_star))
                if Phi is not None:
                    rec["Phi_rel"] = (np.asarray(Phi) - Phi_star) / Phi_star
                if viol is not None:
                    rec["viol"] = np.asarray(viol)
                if extra:
                    rec.update(extra)
                level["methods"][name] = rec

            # Newton on the same smoothed problem from the same start (one step per call)
            x, Fs, Phis = x0.copy(), [], []
            for _ in range(60):
                x, _, _, _ = newton_full(core, x, t, max_iter=1)
                P, ev = phi_t(core, x, t)
                Fs.append(ev["F"])
                Phis.append(P)
            record("newton", "Newton", Fs, Phis)
            # first-order methods with a learning-rate grid
            grid = {}
            for method, lrs in FO_GRID.items():
                best = None
                for lr in lrs:
                    h = run_first_order(core, x0, t, "gd" if method == "gd-beta" else method, iters, lr, record_every=10,
                                        precond=FO_PRECOND.get(method))
                    viol = None
                    rec_F, rec_P = h["F"], h["Phi"]
                    score = rec_P[-1] - Phi_star
                    grid.setdefault(method, []).append(dict(lr=lr, final_rel_Phi=float(score / Phi_star),
                                                            final_rel_F=float(abs(rec_F[-1] - F_star) / F_star)))
                    if best is None or score < best[0]:
                        best = (score, lr, rec_F, rec_P, h["time"])
                _, lr, rec_F, rec_P, tt = best
                record(method, FO_NAMES[method], rec_F, rec_P, None, dict(time=tt), lr=lr)
            level["grid"] = grid
            print(f"  [{label}] smoothing {rel:g}: first-order grid done ({time.strftime('%H:%M:%S')})", flush=True)
            if rel == 1e-2:
                # decomposition methods (measured against the true optimum)
                best_da = None
                for scale in (0.05, 0.1, 0.2):
                    da = dual_ascent(core, 400, scale=scale)
                    score = abs(da["F"][-1] - F_star) / F_star + da["viol_b"][-1] + da["viol_r"][-1]
                    if best_da is None or score < best_da[0]:
                        best_da = (score, scale, da)
                _, scale, da = best_da
                record("dual", "dual ascent", da["F"], None, da["viol_b"] + da["viol_r"],
                       dict(q=da["q"], lam=da["lam"], mu=da["mu"], step_scale=scale), lr=scale)
                print(f"  [{label}] dual ascent done ({time.strftime('%H:%M:%S')})", flush=True)
                best_ad = None
                for rs in (0.1, 0.3, 1.0, 3.0):
                    ad = admm(core, iters, rs)
                    score = abs(ad["F"][-1] - F_star) / F_star + ad["viol_b"][-1] + ad["viol_r"][-1]
                    if best_ad is None or score < best_ad[0]:
                        best_ad = (score, rs, ad)
                _, rs, ad = best_ad
                record("admm", "ADMM", ad["F"][::10], None, (ad["viol_b"] + ad["viol_r"])[::10],
                       dict(res_primal=ad["res_primal"][::10], res_dual=ad["res_dual"][::10], rho_scale=rs), lr=rs)
                print(f"  [{label}] ADMM done ({time.strftime('%H:%M:%S')})", flush=True)
            setting["levels"][str(rel)] = level
        # measurement noise: log-normal noise on the layer costs at every gradient evaluation.
        # Only the two best step sizes of the deterministic grid are retried, with three seeds, and
        # only in the fixed-split setting (the relaxation is reported without noise).
        noise = {}
        if fixed:
            t = setting["levels"]["0.01"]["t"]  # moderate smoothing
            grid = setting["levels"]["0.01"]["grid"]
            for method in ("gd", "sgd-m", "hb", "nag", "adam", "rmsprop"):
                lrs = [g["lr"] for g in sorted(grid[method], key=lambda g: g["final_rel_Phi"])[:2]]
                best = None
                for lr in lrs:
                    runs = [run_first_order(core, x0, t, method, iters, lr, noise=0.3, seed=sd, record_every=10)
                            for sd in range(3)]
                    score = np.median([np.abs(h["F"][-1] - F_star).item() for h in runs])
                    if best is None or score < best[0]:
                        best = (score, lr, runs)
                _, lr, runs = best
                F = np.stack([h["F"] for h in runs])
                noise[method] = dict(display=FO_NAMES[method], lr=lr, median=np.median(F, 0), q1=np.percentile(F, 25, 0),
                                     q3=np.percentile(F, 75, 0), mean=F.mean(0))
        setting["noise"] = dict(sigma=0.3, F_star=F_star, runs=noise)
        print(f"  [{label}] noise runs done ({time.strftime('%H:%M:%S')})", flush=True)
        out["settings"][label] = setting
        print(f"  [{label}] F*={F_star:.4f}, ipm newton its={ref['newton']}, cap={inst.rho:.3f}, multipliers={ref['duals']}")
    save("e4_algorithms.json", out)


# ---------------------------------------------------------------------------------------------- e5
def e5_integer(k_instances=8):
    r = load_measurement()
    prof = profile_of(r)
    L = len(prof["edge"]["layers"])
    n_pool = chunks()
    out = dict(L=L, exact=[], scaling=[])
    rng = np.random.default_rng(5)
    for N in (2, 3):
        for k in range(k_instances):
            n = np.minimum(sample_chunks(rng, n_pool, N), 40)
            B = float(rng.uniform(5.0, 60.0))
            streams = float(rng.choice([1.0, 4.0]))
            cap = float(rng.choice([0.5, 1.0, 2.0]))
            inst = real_instance(prof, n, B, cloud_streams=streams, cap=cap)
            tm = Timer().reset()
            ex = exhaustive(inst)
            t_ex = tm.lap()
            rr = round_and_refine(inst)
            t_rr = tm.lap()
            al = alternate(inst)
            t_al = tm.lap()
            lag = Lagrangian(inst)
            bb = lag.best_bound(lam0=ex["lam"], mu0=ex["mu"])
            row = dict(N=N, k=k, n=n, B_mbps=B, streams=streams, cap=cap,
                       exact_F=ex["F"], exact_s=ex["s"], visited=ex["visited"], total=ex["total"],
                       exact_solves=ex["solves"], exact_time=t_ex, complete=bool(ex["complete"]),
                       rr_F=rr["F"], rr_s=rr["s"], rr_solves=rr["solves"], rr_moves=rr["moves"], rr_time=t_rr,
                       rr_relax_lb=rr["relax_lb"], rr_relax_gap=rr["relax_gap"],
                       al_F=al["F"], al_s=al["s"], al_rounds=al["rounds"], al_time=t_al,
                       lag_bound=bb["bound"], lag_solves=bb["n_solves"])
            out["exact"].append(row)
            print(f"  N={N} k={k}: exact {ex['F']:.3f} ({ex['visited']}/{ex['total']} visited) | rr {rr['F']:.3f} "
                  f"({rr['solves']} solves) | alt {al['F']:.3f} | Lagrange {bb['bound']:.3f}")
    # scaling with the number of devices (no exact reference available)
    for N in (8, 16, 32, 64):
        n = np.minimum(sample_chunks(rng, n_pool, N), 40)
        inst = real_instance(prof, n, 20.0, cloud_streams=4.0, cap=max(2.0, 0.25 * N))
        tm = Timer().reset()
        rr = round_and_refine(inst)
        t_rr = tm.lap()
        lag = Lagrangian(inst)
        bb = lag.best_bound(lam0=rr["res"]["duals"][0], mu0=rr["res"]["duals"][1])
        out["scaling"].append(dict(N=N, rr_F=rr["F"], rr_time=t_rr, rr_solves=rr["solves"], moves=rr["moves"],
                                   lag_bound=bb["bound"], gap_rel=(rr["F"] - bb["bound"]) / rr["F"],
                                   relax_lb=rr["relax_lb"], relax_gap_rel=(rr["F"] - rr["relax_lb"]) / rr["F"],
                                   s=rr["s"]))
        print(f"  N={N}: round-refine F={rr['F']:.2f} in {t_rr:.1f}s ({rr['solves']} solves), "
              f"Lagrange gap {(rr['F'] - bb['bound']) / rr['F']:.2e}, relaxation gap {(rr['F'] - rr['relax_lb']) / rr['F']:.2e}")
    save("e5_integer.json", out)


# ---------------------------------------------------------------------------------------------- e6
WORKLOADS = (("conv, 256-token chunks", "conv", "m256_P0"), ("code, 256-token chunks", "code", "m256_P0"),
             ("conv, 512-token chunks", "conv", "m512_P0"))


def e6_decisions(N=12):
    """What the optimiser decides on real workloads, and how much the joint decision is worth
    over fixed policies.  The cloud is either dedicated or time-shared among ``streams`` request
    streams (each stream sees a ``streams``-fold slowdown and the cloud serves at most ``streams``
    of them: cap = streams)."""
    r = load_measurement()
    rng = np.random.default_rng(3)
    out = dict(N=N, rows=[])
    for wname, kind, pkey in WORKLOADS:
        prof = profile_of(r, pkey)
        L = len(prof["edge"]["layers"])
        n = np.minimum(sample_chunks(rng, chunks(kind), N), 64)
        for B in (5.0, 20.0, 80.0):
            for streams in (1.0, 4.0, 16.0):
                cap = np.inf if streams == 1.0 else streams
                inst = real_instance(prof, n, B, cloud_streams=streams, cap=cap)
                rr = round_and_refine(inst)
                lag = Lagrangian(inst)
                bb = lag.best_bound(lam0=rr["res"]["duals"][0], mu0=max(rr["res"]["duals"][1], 1e-9))
                s, b = rr["s"], rr["res"]["b"]
                collab = s < L
                T = inst.latency(s, b)[0]
                off = solve_fixed(inst, np.zeros(N, int))[0]
                T_off = inst.latency(np.zeros(N, int), off["b"])[0]
                half_s = np.full(N, L // 2)
                T_half = inst.latency(half_s, solve_fixed(inst, half_s)[0]["b"])[0]
                T_local = inst.local_cost()
                b_eq = np.zeros(N)
                b_eq[collab] = inst.B / max(collab.sum(), 1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    T_eq = inst.latency(s, b_eq)[0]
                # one common split for every device (a single model partition), best choice
                common = min((solve_fixed(inst, np.full(N, int(sc)))[0]["F"], int(sc)) for sc in range(L))
                T_common = inst.latency(np.full(N, common[1]), solve_fixed(inst, np.full(N, common[1]))[0]["b"])[0]
                # no pipelining: every chunk goes through edge, link and cloud one after another
                E, C = inst.E[np.arange(N), s], inst.C[np.arange(N), s]
                X = np.where(collab, C + np.divide(inst.D, b, out=np.zeros(N), where=b > 0), 0.0)
                T_seq = np.where(collab, n * (E + X), n * E)
                w = inst.w
                mean = lambda v: float(np.sum(w * v) / w.sum())
                row = dict(workload=wname, kind=kind, profile=pkey, B_mbps=B, streams=streams, cap=float(cap), n=n,
                           n_collab=int(collab.sum()), s=s, shares=b / inst.B, T=T,
                           joint=mean(T), offload=mean(T_off), half=mean(T_half), local=mean(T_local),
                           equal_bw=mean(T_eq), sequential=mean(T_seq), common_split=common[1], common=mean(T_common),
                           offload_F=off["F"], joint_F=rr["F"], lag_bound=bb["bound"],
                           gap_rel=(rr["F"] - bb["bound"]) / rr["F"], load=float(inst.cloud_load(s, b)),
                           e=float(np.median(inst.e)), c=float(np.median(inst.c)), moves=rr["moves"], solves=rr["solves"])
                out["rows"].append(row)
                best_fixed = min(row["offload"], row["half"], row["local"], row["common"])
                print(f"  {wname:24s} B={B:4.0f} streams={streams:4.0f}: joint {row['joint']:7.2f}s | local {row['local']:7.2f} "
                      f"| offload {row['offload']:7.2f} | half {row['half']:7.2f} | common {row['common']:7.2f} "
                      f"| equal-bw {row['equal_bw']:7.2f} | seq {row['sequential']:7.2f} | collab {row['n_collab']:2d}/{N} "
                      f"| gain vs best fixed {100 * (best_fixed - row['joint']) / best_fixed:5.1f}% | Lagrange gap {row['gap_rel']:.0e}")
    save("e6_decisions.json", out)


# ---------------------------------------------------------------------------------------------- e7
def e7_online(T=600, mean_mbps=20.0, pkey="m256_P0", kind="conv"):
    r = load_measurement()
    prof = profile_of(r, pkey)
    L = len(prof["edge"]["layers"])
    traces = load_5g_traces(ROOT, min_samples=T + 100)
    rng = np.random.default_rng(9)
    n_pool = chunks(kind)
    out = dict(T=T, mean_mbps=mean_mbps, profile=pkey, workload=kind, traces=[], results=[])
    for tr in traces:
        st = trace_stats(tr["mbps"])
        out["traces"].append(dict(name=tr["name"], scenario=tr["scenario"], n_samples=len(tr["mbps"]), modes=tr["modes"], **st))
    # three sessions: lowest, median and highest lag-1 autocorrelation of the log-throughput
    order = sorted(out["traces"], key=lambda d: d["lag1_log_ac"])
    picks = [order[0]["name"], order[len(order) // 2]["name"], order[-1]["name"]]
    out["picks"] = picks
    for N in (1, 2):
        S = all_split_vectors(N, L)
        for name in picks:
            tr = next(t for t in traces if t["name"] == name)
            B = rescale_trace(tr["mbps"], mean_mbps)[:T] * 1e6 / 8
            n_mat = np.minimum(sample_chunks(rng, n_pool, (T, N)), 64)
            inst = real_instance(prof, n_mat[0], mean_mbps)
            tm = Timer().reset()
            costs = np.stack([epoch_cost(with_chunks(inst, n_mat[t]), S, B[t])[0] for t in range(T)])
            t_costs = tm.lap()
            log_b = np.log(B)
            ac1 = float(np.corrcoef(log_b[1:], log_b[:-1])[0, 1])
            for kappa in (0.02, 0.1, 0.5):
                dp = offline_optimum(costs, S, kappa)
                row = dict(N=N, trace=name, kappa=kappa, B=B, offline=dp["cost"],
                           offline_latency=float(dp["cost"] - dp["switching"]),
                           offline_switching=dp["switching"], offline_moved=dp["layers_moved"], ac1=ac1,
                           offline_splits=dp["splits"][:, 0], policies={})
                for policy, kw in (("static", {}), ("myopic", {}), ("hysteresis", dict(theta=0.5)),
                                   ("hysteresis", dict(theta=2.0)), ("lookahead", dict(H=8, ac1=ac1))):
                    res = simulate(inst, B, n_mat, S, kappa, policy, calib=100, **kw)
                    key = policy + (f" (theta={kw['theta']:g})" if "theta" in kw else "")
                    row["policies"][key] = dict(latency=res["latency"], switching=res["switching"],
                                                total=res["total"], moved=res["layers_moved"],
                                                regret=(res["total"] - dp["cost"]) / dp["cost"],
                                                splits=res["splits"][:, 0])
                out["results"].append(row)
                pol = row["policies"]
                print(f"  N={N} {name[:14]} kappa={kappa}: offline {dp['cost']:.1f} ({dp['layers_moved']:.0f} layers) | " +
                      " ".join(f"{k} {v['regret']:+.3f}({v['moved']:.0f})" for k, v in pol.items()) +
                      f"  [costs {t_costs:.1f}s]")
    save("e7_online.json", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("experiments", nargs="+")
    args = ap.parse_args()
    todo = {"e2": e2_structure, "e4": e4_algorithms, "e5": e5_integer, "e6": e6_decisions, "e7": e7_online}
    for name in args.experiments:
        print(f"=== {name} ({time.strftime('%H:%M:%S')}) ===", flush=True)
        todo[name]()
