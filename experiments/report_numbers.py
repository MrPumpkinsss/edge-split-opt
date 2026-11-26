"""Print the key numbers quoted in the report, read from results/*.json.

    python -I experiments/report_numbers.py [e2 e4 e5 e6 e7]      (default: all)

Used to cross-check the text, Table 1 and Figures 1-5 of the report against the saved experiments (the
optional integer and online tables use the same numbers).
Iteration counts follow the recording scheme documented in make_tables.tab_algorithms: the
first-order methods store the start and then every 10th iterate, Newton's method, dual ascent
and ADMM store every update after the update.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def load(name):
    with open(os.path.join(RES, name)) as fh:
        return json.load(fh)


def e2():
    d = load("e2_structure.json")
    pl = d["per_layer"]
    print("== e2: latency model against the prototype")
    for tag, n in (("256", "256"), ("", "512"), ("1024", "1024")):
        e, c = 1e3 * np.mean(pl["edge" + tag]), 1e3 * np.mean(pl["cloud" + tag])
        print(f"   {n} tokens: edge {e:.1f} ms, cloud {c:.2f} ms per layer (edge/cloud = {e / c:.1f})")
    me = d["model_error"]
    print(f"   model error over {me['n']} runs: mean {100 * me['mean']:+.2f}%, median {100 * me['median']:+.2f}%, "
          f"max |error| {100 * me['max_abs']:.1f}%")
    lf = d["linear_fit"]
    print(f"   homogeneous-layer fit: rel. RMSE {100 * lf['E_rel_rmse']:.2f}% (edge), {100 * lf['C_rel_rmse']:.2f}% (cloud)")
    proto = d["prototype"]
    worst = max(proto, key=lambda p: abs(p["model"] - p["measured"]) / p["measured"])
    print(f"   largest error: s={worst['s']}, {worst['mbps']:.0f} Mbit/s, {worst['mode']}, cloud shared by "
          f"{worst['streams']:.0f}: measured {worst['measured']:.2f} s, model {worst['model']:.2f} s")
    gains = []
    for p in proto:
        if p["mode"] == "pipe" and p["s"] < 28:
            seq = [q["measured"] for q in proto if q["mode"] == "seq" and q["s"] == p["s"] and q["mbps"] == p["mbps"]
                   and q["streams"] == p["streams"]]
            if seq:
                gains.append((seq[0] / p["measured"], p))
    g, p = max(gains, key=lambda t: t[0])
    print(f"   pipelining gain (measured): up to x{g:.2f} at s={p['s']}, {p['mbps']:.0f} Mbit/s, cloud shared by "
          f"{p['streams']:.0f}")
    ph = d["phase"]["16"]
    fs, ns, gain = np.array(d["phase"]["edge_scale"]), np.array(d["phase"]["chunks"]), np.array(ph["gain"]) * 100
    i, j = np.unravel_index(gain.argmax(), gain.shape)
    print(f"   phase diagram (cloud shared by 16): largest saving {gain[i, j]:.1f}% at edge slowdown {fs[i]:.2f}, "
          f"{ns[j]} chunks")


def e4():
    d = load("e4_algorithms.json")
    for name, S in d["settings"].items():
        F = S["F_star"]
        print(f"== e4 [{name}]: N={d['n']}, F*={F:.4f}, barrier {S['newton_ipm']} Newton iterations, certified gap "
              f"{S['gap_cert']:.1e}, cloud cap {S['cloud_cap']}, multipliers {np.round(S['multipliers'], 4)}, "
              f"exact dual agrees to {abs(F - S['exact_dual']['q']) / F:.1e}")
        for lv_name, lv in S["levels"].items():
            print(f"   -- barrier level {lv_name} (t={lv['t']:.3g}): smoothed optimum within "
                  f"{abs(lv['F_central'] - F) / F:.1e} of F*")
            for k, m in lv["methods"].items():
                it = m["iters_to"]
                step, off = (1, 1) if k in ("newton", "dual") else ((10, 1) if k == "admm" else (10, 0))
                its = ", ".join(f"{tol}: {it[tol] * step + off if it[tol] >= 0 else 'not reached'}" for tol in ("0.01", "0.001"))
                print(f"      {k:8s} step={m.get('lr')!s:7s} iterations to {its};  final gap {100 * m['final_rel']:.1f}%")
            if lv_name == "0.01":
                print("   -- step-size grid, final distance of F to F* after 4000 iterations (the measure of Fig. 3c):")
                for k, runs in lv["grid"].items():
                    print(f"      {k:8s}", "  ".join(f"{g['lr']:g}: {100 * g['final_rel_F']:.3g}%" for g in runs))
                print("   -- step-size grid, final gap of the smoothed objective:")
                for k, runs in lv["grid"].items():
                    print(f"      {k:8s}", "  ".join(f"{g['lr']:g}: {100 * g['final_rel_Phi']:.2f}%" for g in runs))
        noise = S.get("noise")
        if noise:
            print("   -- noise (sigma 0.3): final gap, median over three seeds")
            for k, r in noise["runs"].items():
                print(f"      {k:8s} {100 * abs(r['median'][-1] - F) / F:.1f}%")


def e5():
    d = load("e5_integer.json")
    print(f"== e5: integer layer, L={d['L']}")
    rows = d["exact"]
    print(f"   {len(rows)} instances, {min(min(r['n']) for r in rows):.0f} to {max(max(r['n']) for r in rows):.0f} chunks, "
          f"{min(r['B_mbps'] for r in rows):.0f} to {max(r['B_mbps'] for r in rows):.0f} Mbit/s, all exact searches "
          f"complete: {all(r['complete'] for r in rows)}")
    print(f"   exact search time: {min(r['exact_time'] for r in rows):.2f} to {max(r['exact_time'] for r in rows):.2f} s")
    for N in (2, 3):
        rs = [r for r in rows if r["N"] == N]
        rr = np.array([(r["rr_F"] - r["exact_F"]) / r["exact_F"] for r in rs])
        al = np.array([(r["al_F"] - r["exact_F"]) / r["exact_F"] for r in rs])
        lg = np.array([(r["exact_F"] - r["lag_bound"]) / r["exact_F"] for r in rs])
        vis = [r["visited"] for r in rs]
        print(f"   N={N}: {rs[0]['total']:,} split vectors; exact search visits {min(vis)} to {max(vis)} "
              f"(single solve in {sum(v == 1 for v in vis)}/{len(rs)}); round-and-refine optimal in "
              f"{int((rr < 1e-6).sum())}/{len(rs)} (worst {100 * rr.max():.2f}%, {min(r['rr_solves'] for r in rs)} to "
              f"{max(r['rr_solves'] for r in rs)} solves); alternating optimal in {int((al < 1e-6).sum())}/{len(rs)} "
              f"(worst {100 * al.max():.1f}%); Lagrangian bound below the optimum by {100 * lg.min():.2f} to "
              f"{100 * lg.max():.2f}%")
    for s in d["scaling"]:
        print(f"   N={s['N']}: round-and-refine {s['rr_time']:.2f} s, {s['rr_solves']} solves, certified within "
              f"{s['gap_rel']:.1e}")


def e6():
    d = load("e6_decisions.json")
    print(f"== e6: joint optimum against fixed policies, N={d['N']} devices")
    gains = {}
    for r in d["rows"]:
        best = min(r[k] for k in ("offload", "half", "local", "common"))
        gains.setdefault(r["B_mbps"], []).append(100 * (best - r["joint"]) / best)
        if r["B_mbps"] < 80:
            continue
        rel = {k: 100 * (r[k] / r["joint"] - 1) for k in ("offload", "half", "local", "common", "sequential")}
        collab = [(int(n), int(s)) for n, s in zip(r["n"], r["s"]) if s < 28]
        print(f"   {r['workload']:22s} cloud shared by {r['streams']:2.0f}: joint optimum {100 * (best - r['joint']) / best:4.1f}% "
              f"faster than the best fixed policy; above the joint optimum: " + ", ".join(f"{k} {v:.0f}%" for k, v in rel.items())
              + f"; collaborating devices (chunks, layers on the edge): {collab}")
    for B, g in sorted(gains.items()):
        print(f"   {B:.0f} Mbit/s: joint optimum {min(g):.1f} to {max(g):.1f}% faster than the best fixed policy")
    print(f"   equal uplink shares cost at most {max(100 * (r['equal_bw'] / r['joint'] - 1) for r in d['rows']):.2f}%; "
          f"no pipelining up to {max(100 * (r['sequential'] / r['joint'] - 1) for r in d['rows']):.1f}%; "
          f"at 5 Mbit/s offload/local = {min(r['offload'] / r['local'] for r in d['rows'] if r['B_mbps'] == 5):.1f} to "
          f"{max(r['offload'] / r['local'] for r in d['rows'] if r['B_mbps'] == 5):.1f}")


def e7():
    d = load("e7_online.json")
    res = d["results"]
    kappas = sorted({r["kappa"] for r in res})
    policies = ("static", "myopic", "hysteresis (theta=0.5)", "hysteresis (theta=2)", "lookahead")
    print(f"== e7: online policies, {d['T']} epochs, mean uplink {d['mean_mbps']:.0f} Mbit/s, traces {d['picks']}")
    for N in sorted({r["N"] for r in res}):
        for pol in policies:
            reg = [np.mean([100 * r["policies"][pol]["regret"] for r in res if r["N"] == N and r["kappa"] == k])
                   for k in kappas]
            print(f"   N={N} {pol:24s} cost above the offline optimum (%): " + "  ".join(f"{v:6.1f}" for v in reg))


if __name__ == "__main__":
    for name in (sys.argv[1:] or ["e2", "e4", "e5", "e6", "e7"]):
        try:
            globals()[name]()
        except FileNotFoundError as e:
            print(name, "missing", e.filename)
