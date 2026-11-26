"""First-order methods on the barrier-smoothed problem  Phi_t(x) = t * F(x) + phi(x).

All methods start from the same strictly feasible point, work in the scaled coordinates of
:mod:`edgeopt.core` (only the free coordinates move), and keep every iterate strictly inside
the feasible set with a fraction-to-the-boundary rule: a slack may shrink by at most a factor
1 / (1 - theta) per step.  Methods:

    gd       gradient descent, fixed step
    gd-ls    gradient descent with backtracking line search (Armijo), as in the lecture notes;
             the initial trial step is twice the previous accepted step
    gd-bb    gradient descent whose initial trial step is the Barzilai-Borwein step, then Armijo
    sgd-m    momentum  v <- mom v + g,  x <- x - lr v        (PyTorch-style)
    hb       heavy ball  x <- x - lr g + mom (x - x_prev)
    nag      Nesterov accelerated gradient, fixed step, gradient-based adaptive restart
    adagrad, rmsprop, adam

Optional ``noise`` resamples the layer costs with multiplicative log-normal noise before
every gradient evaluation, which emulates a latency model estimated from noisy measurements.

``precond="bandwidth"`` multiplies the gradient of the transmission-time coordinate by
(omega / beta)^2, which is exactly the chain rule for taking the bandwidth share beta as the
coordinate instead; it reproduces plain gradient descent in bandwidth coordinates and is only
used to show how much the choice of coordinates matters (adaptive methods are unaffected).
"""
import time

import numpy as np


def phi_t(core, x, t, par=None):
    ev = core.eval(x, par)
    if not core.feasible(ev):
        return np.inf, ev
    return t * ev["F"] + core.phi_total(ev), ev


def grad_phi_t(core, x, t, par=None):
    ev = core.eval(x, par)
    gphi, _ = core.local_barrier_grad_hess(ev)
    gc_, _, _ = core.coupling_grad_hess(ev)
    return (t * ev["gFi"] + gphi + gc_.sum(0)) * core.free, ev


def _precond_scale(core, x, precond):
    """Diagonal scaling applied to the gradient (identity by default)."""
    if precond is None:
        return 1.0
    if precond == "bandwidth":
        beta = core.kappa / x[:, 1]
        sc = np.ones((core.N, 3))
        sc[:, 1] = (x[:, 1] / beta) ** 2
        return sc
    raise ValueError(precond)


def _fraction_to_boundary(core, x, ev_old, d, theta):
    """Largest step in {1, 1/2, 1/4, ...} keeping every active slack >= (1 - theta) times its
    old value.  Returns (step, evaluation at x + step d); step is 0 if nothing fits."""
    step = 1.0
    act = core.loc_active
    for _ in range(80):
        ev = core.eval(x + step * d)
        ok = ((ev["gl"][act] >= (1 - theta) * ev_old["gl"][act]).all()
              and (ev["gc"] >= (1 - theta) * ev_old["gc"]).all())
        if ok:
            return step, ev
        step *= 0.5
    return 0.0, ev_old


def run_first_order(core, x0, t, method, iters, lr, mom=0.9, beta2=0.999, eps=1e-12, noise=0.0, seed=0,
                    theta=0.95, armijo=(1e-4, 0.5), record_every=1, precond=None):
    """Run one first-order method on min Phi_t.  Returns the trajectory dict.

    history keys: F (objective of the iterate), Phi (smoothed objective), step (accepted step
    length along the direction; for the line-search methods the step before the gradient),
    time (seconds).
    """
    rng = np.random.default_rng(seed)
    x = x0.copy()
    x_prev, vel, m, v, g2 = x.copy(), np.zeros_like(x), np.zeros_like(x), np.zeros_like(x), np.zeros_like(x)
    x_bb, g_bb = x.copy(), None
    h_prev, hk = 1.0, 1.0
    hist = dict(F=[], Phi=[], step=[], time=[])
    t_start = time.perf_counter()
    Phi, ev = phi_t(core, x, t)

    def grad(xx):
        g_, ev_ = grad_phi_t(core, xx, t, par)
        return g_ * _precond_scale(core, xx, precond), ev_

    def record(used):
        hist["F"].append(ev["F"])
        hist["Phi"].append(Phi)
        hist["step"].append(used)
        hist["time"].append(time.perf_counter() - t_start)

    record(0.0)
    for k in range(1, iters + 1):
        par = core.perturbed(noise, rng) if noise > 0 else None
        used = lr
        if method == "nag":
            y = x + (hk - 1.0) / hk * (x - x_prev)
            if not core.feasible(core.eval(y)):  # the extrapolation point left the domain: restart
                hk, y = 1.0, x
            g, ev_y = grad(y)
            if k > 2 and float(np.sum(g * (x - x_prev))) > 0:  # O'Donoghue & Candes (2015) restart
                hk, y = 1.0, x
                g, ev_y = grad(y)
            step, ev_new = _fraction_to_boundary(core, y, ev_y, -lr * g, theta)
            xn = y - step * lr * g
            Phin, _ = phi_t(core, xn, t)
            used = step * lr
            hk = (1.0 + np.sqrt(1.0 + 4.0 * hk * hk)) / 2.0
            x_prev, x, ev, Phi = x, xn, ev_new, Phin
        else:
            g, ev = grad(x)
            if method in ("gd", "gd-ls", "gd-bb"):
                d = -g
            elif method == "sgd-m":
                vel = mom * vel + g
                d = -vel
            elif method == "hb":
                d = -g + (mom / lr) * (x - x_prev)
            elif method == "adagrad":
                g2 += g * g
                d = -g / np.sqrt(g2 + eps)
            elif method == "rmsprop":
                v = beta2 * v + (1 - beta2) * g * g
                d = -g / np.sqrt(v + eps)
            elif method == "adam":
                m = mom * m + (1 - mom) * g
                v = beta2 * v + (1 - beta2) * g * g
                d = -(m / (1 - mom ** k)) / (np.sqrt(v / (1 - beta2 ** k)) + eps)
            else:
                raise ValueError(method)
            if method in ("gd-ls", "gd-bb"):
                slope = -float(np.sum(g * g))
                if method == "gd-bb" and g_bb is not None:
                    s_, y_ = x - x_bb, g - g_bb
                    sy = float(np.sum(s_ * y_))
                    h = float(np.sum(s_ * s_)) / sy if sy > 0 else 2.0 * h_prev
                    h = float(np.clip(h, 1e-3 * h_prev, 1e3 * h_prev))
                else:
                    h = min(1.0, 2.0 * h_prev)
                step, _ = _fraction_to_boundary(core, x, ev, -g, theta)
                h = min(h, step)
                xn, Phin = x, Phi
                for _ in range(60):  # a stalled search stops after 60 halvings
                    xn = x - h * g
                    Phin, evn = phi_t(core, xn, t)
                    if Phin <= Phi + armijo[0] * h * slope:
                        break
                    h *= armijo[1]
                else:
                    xn, Phin = x, Phi
                used = h
                x_bb, g_bb = x.copy(), g.copy()
                h_prev = max(h, 1e-300)
                ev_new = core.eval(xn)
            else:
                step, ev_new = _fraction_to_boundary(core, x, ev, lr * d, theta)
                xn = x + step * lr * d
                Phin, _ = phi_t(core, xn, t)
                used = step * lr
                if step == 0.0:
                    xn, ev_new, Phin = x, ev, Phi
            if method == "hb":
                x_prev = x
            x, ev, Phi = xn, ev_new, Phin
        if k % record_every == 0:
            record(used)
    return {key: np.asarray(val) for key, val in hist.items()} | dict(x=x, method=method, lr=lr, iters=iters,
                                                                      noise=noise)
