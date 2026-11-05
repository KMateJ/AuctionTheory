"""
Costly information about one's OWN value in the two-stage elimination first-price auction
(direction A; see docs/own_value_model.md).

Primitives: estimate theta ~ U[0,1]; true value omega = theta (1 +/- sigma) with equal
probability; a survivor may learn the sign at cost c between the rounds. Mechanism and
notation follow src/two_stage.py (top k advance, band of width delta around the round-1
bid, first price in round 2). delta=None switches the band off; alpha=1 (k = n) with
delta=None and the cost paid by everybody is the one-shot static benchmark.

Strategy profile on a theta grid:
    beta1   round-1 bid
    mu      acquisition probability of a survivor (in [0,1])
    b2U     round-2 bid of an uninformed survivor
    b2P     round-2 bid of an informed survivor after a HIGH shock (omega = theta(1+sigma))
    b2M     round-2 bid of an informed survivor after a LOW shock  (omega = theta(1-sigma))

Status: the opponent field W is a Monte Carlo integral over rival estimates (common random
numbers, acquisition and shock randomness integrated out analytically); best responses are
NUMERICAL; the iteration output is a FIXED-POINT APPROXIMATION with an epsilon certificate;
the c -> infinity limit is validated against the EXACT Proposition 1 of two_stage.py.
"""

from __future__ import annotations

import numpy as np

from .two_stage import (
    survivors_count,
    one_shot_bid,
    _smooth,
    _monotone,
    _inverse_strategy,
)


# ----------------------------------------------------------------------------------------
# Opponent field
# ----------------------------------------------------------------------------------------


def _interp(v_grid, f, x):
    return np.interp(x, v_grid, f)


def opponent_field(
    theta_sorted: np.ndarray,
    v_grid: np.ndarray,
    prof: dict,
    k: int,
    bid_grid: np.ndarray,
    chunk: int = 20_000,
) -> np.ndarray:
    """
    W[i, j] = P( focal survives with round-1 bid bid_grid[i]  and  every surviving rival's
                 round-2 bid is below bid_grid[j] ),
    integrated over the pre-drawn rival estimate profiles `theta_sorted` (shape (S, n-1),
    sorted descending along axis 1) and analytically over rivals' acquisition and shocks.
    """
    S, m = theta_sorted.shape
    G = len(bid_grid)
    acc = np.zeros((G + 1, G))
    ar = np.arange(G)[None, :]
    for start in range(0, S, chunk):
        T = theta_sorted[start:start + chunk]
        s = T.shape[0]
        if k <= m:
            r_k = _interp(v_grid, prof["beta1"], T[:, k - 1])
            s_idx = np.searchsorted(bid_grid, r_k, side="right")  # survive iff i >= s_idx
        else:
            s_idx = np.zeros(s, dtype=int)
        prod = np.ones((s, G))
        for l in range(min(k - 1, m)):
            t = T[:, l]
            mu = _interp(v_grid, prof["mu"], t)[:, None]
            iU = np.searchsorted(bid_grid, _interp(v_grid, prof["b2U"], t), side="right")[:, None]
            iP = np.searchsorted(bid_grid, _interp(v_grid, prof["b2P"], t), side="right")[:, None]
            iM = np.searchsorted(bid_grid, _interp(v_grid, prof["b2M"], t), side="right")[:, None]
            pi = (1 - mu) * (ar >= iU) + mu * 0.5 * ((ar >= iP) + (ar >= iM))
            prod *= pi
        np.add.at(acc, s_idx, prod)
    W = np.cumsum(acc, axis=0)[:G] / S
    return W


def _pi_matrix(t_grid, v_grid, prof, bid_grid):
    """pi[t, j] = P(a rival with estimate t bids below bid_grid[j] in round 2)."""
    ar = np.arange(len(bid_grid))[None, :]
    mu = _interp(v_grid, prof["mu"], t_grid)[:, None]
    iU = np.searchsorted(bid_grid, _interp(v_grid, prof["b2U"], t_grid), side="right")[:, None]
    iP = np.searchsorted(bid_grid, _interp(v_grid, prof["b2P"], t_grid), side="right")[:, None]
    iM = np.searchsorted(bid_grid, _interp(v_grid, prof["b2M"], t_grid), side="right")[:, None]
    return (1 - mu) * (ar >= iU) + mu * 0.5 * ((ar >= iP) + (ar >= iM))


def opponent_field_exact(v_grid, prof, k: int, m: int, bid_grid, t_grid_size: int = 2001):
    """
    Deterministic quadrature version of `opponent_field` for the two cases used as
    baselines:
      k > m  (nobody eliminated, one-shot benchmark): W(b2) = ( E_t pi(b2, t) )^m;
      k == 2 (one surviving rival):  W(b1, b2) = int pi(b2, t) m min(t, x1)^(m-1) dt,
             x1 = beta1^{-1}(b1), because P(Theta_(1) in dt, Theta_(2) < x1) = m min(t,x1)^(m-1) dt.
    Rival estimates are integrated on a fine grid (trapezoid), so the only approximations
    are the grids; no Monte Carlo noise enters the best response.
    """
    t_grid = np.linspace(0.0, 1.0, t_grid_size)
    w_t = np.full(t_grid_size, t_grid[1] - t_grid[0]); w_t[0] *= 0.5; w_t[-1] *= 0.5
    pi = _pi_matrix(t_grid, v_grid, prof, bid_grid)  # (T, G)
    G = len(bid_grid)
    if k > m:
        Ebar = w_t @ pi
        return np.broadcast_to(Ebar ** m, (G, G)).copy()
    if k == 2:
        x1 = _inverse_strategy(bid_grid, v_grid, prof["beta1"])  # (G,)
        Gmat = m * np.minimum(t_grid[None, :], x1[:, None]) ** (m - 1)  # (G, T)
        return Gmat @ (pi * w_t[:, None])
    raise ValueError("exact field implemented for k == 2 or k == n only")


# ----------------------------------------------------------------------------------------
# Best response
# ----------------------------------------------------------------------------------------


def _band_mask(bid_grid, delta):
    if delta is None:
        return np.ones((len(bid_grid), len(bid_grid)), dtype=bool)
    b1 = bid_grid[:, None]
    b2 = bid_grid[None, :]
    return (b2 >= (1 - delta) * b1 - 1e-12) & (b2 <= (1 + delta) * b1 + 1e-12)


def best_response(
    v_grid: np.ndarray,
    bid_grid: np.ndarray,
    W: np.ndarray,
    mask: np.ndarray,
    sigma: float,
    cost: float,
    cost_on_survival: bool = True,
    tie_tol: float = 1e-9,
) -> dict:
    """
    NUMERICAL BR. For each estimate theta choose (b1, buy, b2 bids) to maximise
    max{ U_unf(theta, b1), U_inf(theta, b1) } as defined in docs/own_value_model.md §4.
    Ties across b1 are broken towards the LOWEST round-1 bid (within tie_tol); ties between
    buying and not buying towards not buying.
    """
    G = len(bid_grid)
    neg = -np.inf
    surv = W[:, -1]  # P(survive | b1) = W(b1, max bid)
    out = {key: np.empty(len(v_grid)) for key in ["beta1", "mu", "b2U", "b2P", "b2M", "value", "value_unf", "value_inf", "voi"]}
    rows = np.arange(G)
    for t, th in enumerate(v_grid):
        best = {}
        for key, val in (("U", th), ("P", th * (1 + sigma)), ("M", th * (1 - sigma))):
            pay = np.where(mask, (val - bid_grid)[None, :] * W, neg)
            j = np.argmax(pay, axis=1)
            best[key] = (pay[rows, j], j)
        u_unf = best["U"][0]
        u_inf = 0.5 * (best["P"][0] + best["M"][0]) - cost * (surv if cost_on_survival else 1.0)
        buy_better = u_inf > u_unf + 1e-12
        u1 = np.where(buy_better, u_inf, u_unf)
        umax = float(np.max(u1))
        i = int(np.where(u1 >= umax - tie_tol)[0][0])
        out["beta1"][t] = bid_grid[i]
        out["mu"][t] = 1.0 if buy_better[i] else 0.0
        out["b2U"][t] = bid_grid[best["U"][1][i]]
        out["b2P"][t] = bid_grid[best["P"][1][i]]
        out["b2M"][t] = bid_grid[best["M"][1][i]]
        out["value"][t] = u1[i]
        out["value_unf"][t] = u_unf[i]
        out["value_inf"][t] = u_inf[i]
        # gross value of learning the sign, per survivor, at the chosen round-1 bid
        gross = 0.5 * (best["P"][0][i] + best["M"][0][i]) - u_unf[i]
        out["voi"][t] = gross / surv[i] if surv[i] > 1e-12 else 0.0
    return out


def profile_payoff(v_grid, bid_grid, W, prof, sigma, cost, delta, cost_on_survival=True):
    """Interim payoff of following the (band-clipped) profile against the field W."""
    step = bid_grid[1] - bid_grid[0]
    b1 = np.asarray(prof["beta1"])
    def clip(b):
        if delta is None:
            return np.asarray(b)
        return np.clip(np.asarray(b), (1 - delta) * b1, (1 + delta) * b1)
    i = np.clip(np.rint(b1 / step).astype(int), 0, len(bid_grid) - 1)
    def pay(val, b):
        j = np.clip(np.rint(clip(b) / step).astype(int), 0, len(bid_grid) - 1)
        return (val - bid_grid[j]) * W[i, j]
    surv = W[i, -1]
    u_unf = pay(v_grid, prof["b2U"])
    u_inf = 0.5 * (pay(v_grid * (1 + sigma), prof["b2P"]) + pay(v_grid * (1 - sigma), prof["b2M"])) - cost * (surv if cost_on_survival else 1.0)
    mu = np.asarray(prof["mu"])
    return (1 - mu) * u_unf + mu * u_inf


# ----------------------------------------------------------------------------------------
# Strategy iteration
# ----------------------------------------------------------------------------------------


def initial_profile(v_grid, n, delta, sigma, init="neutral"):
    c = (n - 1) / n
    b2 = c * v_grid
    if init == "neutral":
        b1 = b2 / (1 + delta) if delta is not None else b2.copy()
    elif init == "one_shot":
        b1 = b2.copy()
    elif init == "mid":
        b1 = b2 / np.sqrt((1 + delta) * (1 - delta)) if delta is not None else b2.copy()
    else:
        raise ValueError("init must be 'neutral', 'one_shot' or 'mid'")
    prof = {"beta1": b1, "mu": np.zeros_like(v_grid), "b2U": b2.copy(), "b2P": b2.copy(), "b2M": b2.copy()}
    if delta is not None:
        prof["b2P"] = np.clip(c * v_grid * (1 + sigma), (1 - delta) * b1, (1 + delta) * b1)
        prof["b2M"] = np.clip(c * v_grid * (1 - sigma), (1 - delta) * b1, (1 + delta) * b1)
    else:
        prof["b2P"] = c * v_grid * (1 + sigma)
        prof["b2M"] = c * v_grid * (1 - sigma)
    return prof


def _regularise(prof, delta, window):
    out = {}
    for key in ["beta1", "b2U", "b2P", "b2M"]:
        out[key] = np.clip(_monotone(_smooth(prof[key], window)), 0.0, 1.0)
    out["mu"] = np.clip(_smooth(prof["mu"], window), 0.0, 1.0)
    return out


def solve_own_value_equilibrium(
    n: int,
    alpha: float = 0.5,
    delta: float | None = 0.10,
    sigma: float = 0.25,
    cost: float = 0.01,
    cost_on_survival: bool = True,
    v_grid_size: int = 101,
    bid_grid_size: int = 401,
    n_sims: int = 100_000,
    max_iter: int = 150,
    damping: float = 0.15,
    smooth_window: int = 9,
    eps_tol: float = 3e-4,
    seed: int = 123,
    init: str = "neutral",
    method: str = "auto",
    verbose: bool = False,
) -> dict:
    """
    FIXED POINT. Regularised damped best-response iteration on the five-component profile
    with an epsilon-equilibrium stopping rule (see docs/own_value_model.md §5).

    method: "exact" integrates the opponent field by quadrature (available for k == 2 and
    for the one-shot benchmark k == n), "mc" uses `n_sims` common-random-number rival
    profiles; "auto" picks exact when available.
    """
    k = survivors_count(n, alpha)
    m = n - 1
    if method == "auto":
        method = "exact" if (k == 2 or k > m) else "mc"
    theta_sorted = None
    if method == "mc":
        rng = np.random.default_rng(seed)
        theta_sorted = -np.sort(-rng.uniform(0.0, 1.0, size=(n_sims, m)), axis=1)
    v_grid = np.linspace(0.0, 1.0, v_grid_size)
    bid_grid = np.linspace(0.0, 1.0, bid_grid_size)
    mask = _band_mask(bid_grid, delta)
    prof = initial_profile(v_grid, n, delta, sigma, init)

    history = []
    converged = False
    br = None
    def field(pr):
        if method == "exact":
            return opponent_field_exact(v_grid, pr, k, m, bid_grid)
        return opponent_field(theta_sorted, v_grid, pr, k, bid_grid)

    for it in range(max_iter):
        W = field(prof)
        br = best_response(v_grid, bid_grid, W, mask, sigma, cost, cost_on_survival)
        eps = max(0.0, float(np.max(br["value"] - profile_payoff(v_grid, bid_grid, W, prof, sigma, cost, delta, cost_on_survival))))
        gap = max(float(np.max(np.abs(br[key] - prof[key]))) for key in ["beta1", "b2U", "b2P", "b2M", "mu"])
        history.append({"iter": it, "epsilon": eps, "br_gap": gap, "acq_share": float(np.trapezoid(prof["mu"], v_grid))})
        if verbose:
            print(f"iter {it:3d}  epsilon = {eps:.2e}  BR gap = {gap:.4f}  acquisition share of types = {history[-1]['acq_share']:.3f}")
        if eps <= eps_tol:
            converged = True
            break
        new = {key: (1 - damping) * prof[key] + damping * br[key] for key in prof}
        prof = _regularise(new, delta, smooth_window)

    W = field(prof)
    br = best_response(v_grid, bid_grid, W, mask, sigma, cost, cost_on_survival)
    payoff = profile_payoff(v_grid, bid_grid, W, prof, sigma, cost, delta, cost_on_survival)
    epsilon = max(0.0, float(np.max(br["value"] - payoff)))
    if delta is not None:
        for key in ["b2U", "b2P", "b2M"]:
            prof[key] = np.clip(prof[key], (1 - delta) * prof["beta1"], (1 + delta) * prof["beta1"])
    return {
        "n": n, "alpha": alpha, "delta": delta, "sigma": sigma, "cost": cost, "k": k,
        "cost_on_survival": cost_on_survival,
        "v_grid": v_grid, "bid_grid": bid_grid, "profile": prof, "best_response": br,
        "payoff": payoff, "epsilon": epsilon, "converged": converged, "iterations": len(history),
        "history": history, "voi_per_survivor": br["voi"],
        "method": method,
        "settings": {"v_grid_size": v_grid_size, "bid_grid_size": bid_grid_size, "n_sims": n_sims,
                     "damping": damping, "smooth_window": smooth_window, "eps_tol": eps_tol, "seed": seed, "init": init},
    }


# ----------------------------------------------------------------------------------------
# Simulation of outcomes
# ----------------------------------------------------------------------------------------


def simulate_own_value(res: dict, n_auctions: int = 200_000, seed: int = 7) -> dict:
    """
    Simulate the mechanism under the solved profile with common random numbers, and report
    revenue, bidder surplus, welfare, efficiency and acquisition with standard errors. Also
    reports the exact no-acquisition values: revenue (n-1)/(n+1), welfare n/(n+1).
    """
    n, k, delta, sigma, cost = res["n"], res["k"], res["delta"], res["sigma"], res["cost"]
    v_grid, prof = res["v_grid"], res["profile"]
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0.0, 1.0, size=(n_auctions, n))
    sign = rng.integers(0, 2, size=(n_auctions, n)) * 2 - 1
    u = rng.uniform(0.0, 1.0, size=(n_auctions, n))
    omega = theta * (1 + sigma * sign)

    b1 = _interp(v_grid, prof["beta1"], theta)
    order = np.argsort(-b1, axis=1)
    rows = np.arange(n_auctions)[:, None]
    surv_idx = order[:, :k]
    s_theta = theta[rows, surv_idx]
    s_omega = omega[rows, surv_idx]
    s_sign = sign[rows, surv_idx]
    s_u = u[rows, surv_idx]
    s_b1 = b1[rows, surv_idx]
    buy = s_u < _interp(v_grid, prof["mu"], s_theta)
    b2 = np.where(buy, np.where(s_sign > 0, _interp(v_grid, prof["b2P"], s_theta), _interp(v_grid, prof["b2M"], s_theta)),
                  _interp(v_grid, prof["b2U"], s_theta))
    if delta is not None:
        b2 = np.clip(b2, (1 - delta) * s_b1, (1 + delta) * s_b1)
    w = np.argmax(b2, axis=1)
    ar = np.arange(n_auctions)
    win_bid = b2[ar, w]
    win_omega = s_omega[ar, w]
    win_theta = s_theta[ar, w]
    n_buy = buy.sum(axis=1)
    max_omega = omega.max(axis=1)
    max_theta = theta.max(axis=1)

    def stat(x):
        x = np.asarray(x, dtype=float)
        return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))

    out = {"n": n, "k": k, "delta": delta, "sigma": sigma, "cost": cost, "n_auctions": n_auctions}
    for name, x in [("revenue", win_bid), ("info_cost", cost * n_buy),
                    ("bidder_surplus", win_omega - win_bid - cost * n_buy),
                    ("welfare", win_omega - cost * n_buy), ("winner_value", win_omega),
                    ("efficiency_omega", win_omega >= max_omega - 1e-12),
                    ("efficiency_theta", win_theta >= max_theta - 1e-12),
                    ("buyers_per_auction", n_buy)]:
        out[name], out[name + "_se"] = stat(x)
    out["acquisition_share_of_bidders"] = out["buyers_per_auction"] / n
    out["acquisition_share_of_survivors"] = out["buyers_per_auction"] / k
    out["info_revenue_if_sold_at_cost"] = out["info_cost"]
    out["no_acq_revenue_exact"] = (n - 1) / (n + 1)
    out["no_acq_welfare_exact"] = n / (n + 1)
    return out


# ========================================================================================
# PART 2 — robust solution methods
#
# Pure best-response iteration in a first-price auction "chases atoms": the best reply to
# a field whose top bids coincide is to bid one grid cell above them, which re-creates the
# atom. The functions below avoid this in two ways:
#   (a) one-shot benchmark: the bidding equilibrium is EXACT in closed form for any
#       acquisition rule mu (symmetric first-price auction in "effective values"), so only
#       the one-dimensional acquisition rule needs a fixed point;
#   (b) two-stage mechanism: round-2 bids and the acquisition decision are SMOOTHED
#       (logit / quantal-response best responses with temperature tau). The smoothed map
#       is continuous, its damped iteration converges, and the pure-deviation epsilon of
#       the resulting profile is reported honestly (it tends to zero as tau -> 0).
# ========================================================================================


# ---------------------------------------------------------------- (a) one-shot closed form


def effective_value_cdf(x, theta_grid, mu, sigma):
    """
    CDF of a rival's EFFECTIVE value X: X = theta if uninformed, theta(1 +/- sigma) with
    probability 1/2 each if informed (probability mu(theta)); theta ~ U[0,1].
    """
    x = np.asarray(x, dtype=float)
    dth = theta_grid[1] - theta_grid[0]
    w = np.full_like(theta_grid, dth); w[0] *= 0.5; w[-1] *= 0.5
    cU = np.concatenate([[0.0], np.cumsum((1 - mu) * w)])  # integral_0^y (1-mu)
    cI = np.concatenate([[0.0], np.cumsum(mu * w)])        # integral_0^y mu
    grid = np.concatenate([[0.0], theta_grid + dth / 2])  # cumulative up to upper edge of cell
    grid[-1] = 1.0
    def C(c, y):
        return np.interp(np.clip(y, 0.0, 1.0), grid, c)
    return C(cU, x) + 0.5 * C(cI, x / (1 + sigma)) + 0.5 * C(cI, x / (1 - sigma))


def one_shot_closed_form(n: int, sigma: float = 0.25, cost: float = 0.01, theta_grid_size: int = 2001,
                         x_grid_size: int = 4001, max_iter: int = 600, damping: float = 0.15,
                         tau: float = 2e-4, tol: float = 1e-6) -> dict:
    """
    EXACT bidding / FIXED-POINT acquisition for the one-shot first-price auction in which
    every bidder may learn their shock at cost c before bidding.

    Given mu, rivals' effective values are i.i.d. with CDF F (effective_value_cdf), and the
    unique symmetric increasing equilibrium bid of a bidder with effective value x is
        beta(x) = x - int_0^x F(y)^m dy / F(x)^m,   Pi(x) = int_0^x F(y)^m dy   (m = n-1),
    which an uninformed bidder uses at x = theta (payoff is linear in omega). The gross
    value of learning the shock is V(theta) = [Pi(theta(1+sigma)) + Pi(theta(1-sigma))]/2
    - Pi(theta); a bidder buys iff V >= c. The acquisition rule is iterated to a fixed
    point with a logistic smoothing of width tau (reported as a mixed strategy at the
    threshold) and damping.
    """
    m = n - 1
    th = np.linspace(0.0, 1.0, theta_grid_size)
    xg = np.linspace(0.0, 1.0 + sigma, x_grid_size)
    dx = xg[1] - xg[0]
    mu = np.zeros_like(th)
    hist = []
    for it in range(max_iter):
        F = effective_value_cdf(xg, th, mu, sigma)
        Fm = F ** m
        Pi = np.concatenate([[0.0], np.cumsum(0.5 * (Fm[1:] + Fm[:-1]) * dx)])
        V = 0.5 * (np.interp(th * (1 + sigma), xg, Pi) + np.interp(th * (1 - sigma), xg, Pi)) - np.interp(th, xg, Pi)
        mu_new = 1.0 / (1.0 + np.exp(-np.clip((V - cost) / tau, -60, 60)))
        d = float(np.max(np.abs(mu_new - mu)))
        hist.append(d)
        mu = (1 - damping) * mu + damping * mu_new
        if d < tol:
            break
    F = effective_value_cdf(xg, th, mu, sigma)
    Fm = F ** m
    Pi = np.concatenate([[0.0], np.cumsum(0.5 * (Fm[1:] + Fm[:-1]) * dx)])
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = np.where(Fm > 0, xg - Pi / Fm, 0.0)
    V = 0.5 * (np.interp(th * (1 + sigma), xg, Pi) + np.interp(th * (1 - sigma), xg, Pi)) - np.interp(th, xg, Pi)
    # outcomes: winner = highest effective value among n (X_(1) ~ F^n); E[omega_winner] = E[X_(1)]
    Fn = F ** n
    dFn = np.diff(Fn)
    xm = 0.5 * (xg[1:] + xg[:-1])
    revenue = float(np.sum(np.interp(xm, xg, beta) * dFn))
    winner_value = float(np.sum(xm * dFn))
    acq = float(np.trapezoid(mu, th))
    return {"n": n, "sigma": sigma, "cost": cost, "theta_grid": th, "mu": mu, "voi": V, "x_grid": xg,
            "beta": beta, "F": F, "Pi": Pi, "iterations": it + 1, "converged": hist[-1] < tol, "history": hist,
            "acquisition_share": acq, "buyers_per_auction": n * acq, "info_cost": n * acq * cost,
            "revenue": revenue, "winner_value": winner_value, "welfare": winner_value - n * acq * cost,
            "bidder_surplus": winner_value - revenue - n * acq * cost,
            "no_acq_revenue_exact": (n - 1) / (n + 1), "no_acq_welfare_exact": n / (n + 1)}


# ---------------------------------------------------------------- (b) smoothed best response


def _softmax_rows(logits):
    mx = np.max(logits, axis=1, keepdims=True)
    z = np.exp(np.where(np.isfinite(logits), logits - mx, -np.inf))
    return z / np.sum(z, axis=1, keepdims=True)


def soft_best_response(v_grid, bid_grid, W, mask, sigma, cost, tau, cost_on_survival=True, tie_tol=1e-9):
    """
    Logit (quantal-response) best response with temperature tau for the round-2 bid of
    each role (uninformed U, informed-high P, informed-low M) and for the acquisition
    decision; the round-1 bid is the pure maximiser of the resulting expected payoff
    (lowest within tie_tol). Also returns the PURE best-response value, which is what the
    epsilon certificate compares the profile against.
    """
    G = len(bid_grid)
    neg = -np.inf
    surv = W[:, -1]
    T = len(v_grid)
    out = {"beta1": np.empty(T), "mu": np.empty(T), "QU": np.zeros((T, G)), "QP": np.zeros((T, G)), "QM": np.zeros((T, G)),
           "value": np.empty(T), "pure_value": np.empty(T), "voi": np.empty(T)}
    rows = np.arange(G)
    for t, th in enumerate(v_grid):
        E, Q, PURE = {}, {}, {}
        for key, val in (("U", th), ("P", th * (1 + sigma)), ("M", th * (1 - sigma))):
            pay = np.where(mask, (val - bid_grid)[None, :] * W, neg)
            q = _softmax_rows(pay / tau)
            E[key] = np.sum(np.where(np.isfinite(pay), q * pay, 0.0), axis=1)
            Q[key] = q
            PURE[key] = np.max(pay, axis=1)
        c_term = cost * (surv if cost_on_survival else 1.0)
        u_unf = E["U"]
        u_inf = 0.5 * (E["P"] + E["M"]) - c_term
        mu_b1 = 1.0 / (1.0 + np.exp(-np.clip((u_inf - u_unf) / tau, -60, 60)))
        u1 = (1 - mu_b1) * u_unf + mu_b1 * u_inf
        umax = float(np.max(u1))
        i = int(np.where(u1 >= umax - tie_tol)[0][0])
        out["beta1"][t] = bid_grid[i]
        out["mu"][t] = mu_b1[i]
        out["QU"][t] = Q["U"][i]; out["QP"][t] = Q["P"][i]; out["QM"][t] = Q["M"][i]
        out["value"][t] = u1[i]
        pure_unf = PURE["U"]; pure_inf = 0.5 * (PURE["P"] + PURE["M"]) - c_term
        out["pure_value"][t] = float(np.max(np.maximum(pure_unf, pure_inf)))
        gross = 0.5 * (PURE["P"][i] + PURE["M"][i]) - pure_unf[i]
        out["voi"][t] = gross / surv[i] if surv[i] > 1e-12 else 0.0
    return out


def _cdf_strict(Q):
    """P(bid < bid_grid[j]) for each row of a bid distribution Q."""
    c = np.cumsum(Q, axis=1)
    return np.concatenate([np.zeros((Q.shape[0], 1)), c[:, :-1]], axis=1)


def _interp_rows(t_grid, v_grid, M):
    """Linear interpolation of the rows of M (defined on v_grid) at t_grid."""
    idx = np.clip(np.searchsorted(v_grid, t_grid, side="right") - 1, 0, len(v_grid) - 2)
    w = (t_grid - v_grid[idx]) / (v_grid[idx + 1] - v_grid[idx])
    return (1 - w)[:, None] * M[idx] + w[:, None] * M[idx + 1]


def _quantile_rows(Q, bid_grid, levels):
    """Quantiles of each row's bid distribution at the given probability levels."""
    C = np.cumsum(Q, axis=1)
    idx = np.array([np.searchsorted(C[r], levels, side="left") for r in range(Q.shape[0])])
    return bid_grid[np.clip(idx, 0, len(bid_grid) - 1)]


def _pi_from_quantiles(qmat, bid_grid):
    """
    pi[t, j] = P(bid < bid_grid[j]) for a distribution represented by its quantiles
    qmat[t, :] (equal-mass levels). A quantile q contributes to every j with bid_grid[j] > q.
    """
    Tg, L = qmat.shape
    G = len(bid_grid)
    idx = np.searchsorted(bid_grid, qmat, side="right")  # first j with bid_grid[j] > q
    counts = np.zeros((Tg, G + 1))
    np.add.at(counts, (np.repeat(np.arange(Tg), L), idx.ravel()), 1.0)
    return np.cumsum(counts, axis=1)[:, :G] / L


def opponent_field_mixed(v_grid, prof, k, m, bid_grid, t_grid_size=801, n_levels=64):
    """
    Quadrature opponent field (k == 2 or k == n) for a profile with mixed round-2 bids.

    Rival bid distributions are carried across estimates by interpolating their QUANTILE
    functions (horizontal interpolation), not their CDFs: interpolating CDFs of near-point-
    mass distributions between estimate grid points smears each rival's bid over a whole
    grid cell and biases the win probability by up to 0.015 at the top; interpolating
    quantiles reproduces the closed-form field of two_stage.py to quadrature accuracy for
    pure profiles.
    """
    t_grid = np.linspace(0.0, 1.0, t_grid_size)
    w_t = np.full(t_grid_size, t_grid[1] - t_grid[0]); w_t[0] *= 0.5; w_t[-1] *= 0.5
    levels = (np.arange(n_levels) + 0.5) / n_levels
    mu = np.interp(t_grid, v_grid, prof["mu"])[:, None]
    pis = {}
    for key in ("QU", "QP", "QM"):
        qv = _quantile_rows(prof[key], bid_grid, levels)          # (T, L) on the estimate grid
        qt = _interp_rows(t_grid, v_grid, qv)                     # (Tg, L) interpolated in the estimate
        pis[key] = _pi_from_quantiles(qt, bid_grid)               # (Tg, G)
    pi = (1 - mu) * pis["QU"] + mu * 0.5 * (pis["QP"] + pis["QM"])
    G = len(bid_grid)
    if k > m:
        return np.broadcast_to((w_t @ pi) ** m, (G, G)).copy()
    if k == 2:
        x1 = _inverse_strategy(bid_grid, v_grid, prof["beta1"])
        Gmat = m * np.minimum(t_grid[None, :], x1[:, None]) ** (m - 1)
        return Gmat @ (pi * w_t[:, None])
    raise ValueError("mixed quadrature field implemented for k == 2 or k == n only")


def profile_payoff_mixed(v_grid, bid_grid, W, prof, sigma, cost, cost_on_survival=True):
    """Expected interim payoff of following the mixed profile against W."""
    step = bid_grid[1] - bid_grid[0]
    i = np.clip(np.rint(prof["beta1"] / step).astype(int), 0, len(bid_grid) - 1)
    Wrow = W[i]  # (T, G)
    def pay(val, Q):
        return np.sum(Q * (val[:, None] - bid_grid[None, :]) * Wrow, axis=1)
    surv = W[i, -1]
    u_unf = pay(v_grid, prof["QU"])
    u_inf = 0.5 * (pay(v_grid * (1 + sigma), prof["QP"]) + pay(v_grid * (1 - sigma), prof["QM"])) - cost * (surv if cost_on_survival else 1.0)
    return (1 - prof["mu"]) * u_unf + prof["mu"] * u_inf


def _project_band(Q, beta1, bid_grid, delta):
    """Zero out-of-band mass of each row (band around beta1) and renormalise."""
    if delta is None:
        return Q
    lo = (1 - delta) * beta1[:, None]; hi = (1 + delta) * beta1[:, None]
    ok = (bid_grid[None, :] >= lo - 1e-12) & (bid_grid[None, :] <= hi + 1e-12)
    Q2 = np.where(ok, Q, 0.0)
    tot = Q2.sum(axis=1, keepdims=True)
    empty = tot[:, 0] <= 0
    if empty.any():
        j = np.clip(np.rint(beta1[empty] / (bid_grid[1] - bid_grid[0])).astype(int), 0, len(bid_grid) - 1)
        Q2[empty] = 0.0
        Q2[np.where(empty)[0], j] = 1.0
        tot = Q2.sum(axis=1, keepdims=True)
    return Q2 / tot


def _pure_to_mixed(prof, bid_grid):
    step = bid_grid[1] - bid_grid[0]
    G = len(bid_grid)
    out = {"beta1": prof["beta1"].copy(), "mu": prof["mu"].copy()}
    for key, src in (("QU", "b2U"), ("QP", "b2P"), ("QM", "b2M")):
        j = np.clip(np.rint(prof[src] / step).astype(int), 0, G - 1)
        Q = np.zeros((len(j), G)); Q[np.arange(len(j)), j] = 1.0
        out[key] = Q
    return out


def mixed_profile_means(prof, bid_grid):
    """Mean round-2 bid of each role, for plotting."""
    return {key: prof[key] @ bid_grid for key in ("QU", "QP", "QM")}


def solve_own_value_qre(
    n: int,
    alpha: float = 0.5,
    delta: float | None = 0.10,
    sigma: float = 0.25,
    cost: float = 0.01,
    cost_on_survival: bool = True,
    tau: float = 2e-3,
    tau_final: float | None = None,
    v_grid_size: int = 101,
    bid_grid_size: int = 401,
    max_iter: int = 200,
    damping: float = 0.3,
    smooth_window: int = 5,
    tol: float = 2e-4,
    seed: int = 123,
    init: str = "neutral",
    verbose: bool = False,
) -> dict:
    """
    FIXED POINT of the smoothed (logit, temperature tau) best-response map, with damping
    and a light smoothing of the round-1 bid and acquisition rule across estimates. If
    `tau_final` < tau is given, the temperature is annealed geometrically from tau to
    tau_final over the iterations. Stopping: sup-norm change of (beta1, mu, mean round-2
    bids) below tol. Reports `epsilon`: the largest gain any estimate type could obtain by a
    PURE deviation from the final mixed profile (the certificate; it is bounded below by the
    smoothing itself, roughly tau * log(#bids) ~ 0.01 at tau = 2e-3).
    """
    k = survivors_count(n, alpha)
    m = n - 1
    if not (k == 2 or k > m):
        raise ValueError("solve_own_value_qre: exact field available for k == 2 or k == n only")
    v_grid = np.linspace(0.0, 1.0, v_grid_size)
    bid_grid = np.linspace(0.0, 1.0, bid_grid_size)
    mask = _band_mask(bid_grid, delta)
    prof = _pure_to_mixed(initial_profile(v_grid, n, delta, sigma, init), bid_grid)
    taus = np.geomspace(tau, tau_final, max_iter) if (tau_final is not None and tau_final < tau) else np.full(max_iter, tau)
    history = []
    converged = False
    for it in range(max_iter):
        W = opponent_field_mixed(v_grid, prof, k, m, bid_grid)
        br = soft_best_response(v_grid, bid_grid, W, mask, sigma, cost, taus[it], cost_on_survival)
        eps = max(0.0, float(np.max(br["pure_value"] - profile_payoff_mixed(v_grid, bid_grid, W, prof, sigma, cost, cost_on_survival))))
        means_old = mixed_profile_means(prof, bid_grid)
        means_br = mixed_profile_means(br, bid_grid)
        gap = max(float(np.max(np.abs(br["beta1"] - prof["beta1"]))), float(np.max(np.abs(br["mu"] - prof["mu"]))),
                  max(float(np.max(np.abs(means_br[key] - means_old[key]))) for key in means_old))
        history.append({"iter": it, "tau": float(taus[it]), "epsilon": eps, "gap": gap, "acq_share": float(np.trapezoid(prof["mu"], v_grid))})
        if verbose and (it % 10 == 0):
            print(f"iter {it:3d} tau={taus[it]:.1e} eps={eps:.2e} gap={gap:.4f} acq={history[-1]['acq_share']:.3f}")
        new = {}
        new["beta1"] = np.clip(_monotone(_smooth((1 - damping) * prof["beta1"] + damping * br["beta1"], smooth_window)), 0, 1)
        new["mu"] = np.clip(_smooth((1 - damping) * prof["mu"] + damping * br["mu"], smooth_window), 0, 1)
        for key in ("QU", "QP", "QM"):
            new[key] = _project_band((1 - damping) * prof[key] + damping * br[key], new["beta1"], bid_grid, delta)
        prof = new
        if gap < tol and it > 5 and (tau_final is None or it >= max_iter - 1 or taus[it] <= tau_final * 1.0001):
            converged = True
            break
    W = opponent_field_mixed(v_grid, prof, k, m, bid_grid)
    br = soft_best_response(v_grid, bid_grid, W, mask, sigma, cost, taus[min(it, max_iter - 1)], cost_on_survival)
    payoff = profile_payoff_mixed(v_grid, bid_grid, W, prof, sigma, cost, cost_on_survival)
    epsilon = max(0.0, float(np.max(br["pure_value"] - payoff)))
    means = mixed_profile_means(prof, bid_grid)
    return {"n": n, "alpha": alpha, "delta": delta, "sigma": sigma, "cost": cost, "k": k, "cost_on_survival": cost_on_survival,
            "v_grid": v_grid, "bid_grid": bid_grid, "profile": prof, "mean_bids": means, "payoff": payoff,
            "voi_per_survivor": br["voi"], "epsilon": epsilon, "converged": converged, "iterations": len(history),
            "history": history, "tau": float(taus[min(it, max_iter - 1)]),
            "settings": {"tau": tau, "tau_final": tau_final, "damping": damping, "smooth_window": smooth_window, "tol": tol, "init": init}}


def simulate_own_value_mixed(res: dict, n_auctions: int = 200_000, seed: int = 7) -> dict:
    """Simulation of outcomes under a mixed profile (round-2 bids drawn from Q rows); same outputs as simulate_own_value."""
    n, k, delta, sigma, cost = res["n"], res["k"], res["delta"], res["sigma"], res["cost"]
    v_grid, bid_grid, prof = res["v_grid"], res["bid_grid"], res["profile"]
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0.0, 1.0, size=(n_auctions, n))
    sign = rng.integers(0, 2, size=(n_auctions, n)) * 2 - 1
    u_buy = rng.uniform(0.0, 1.0, size=(n_auctions, n))
    u_bid = rng.uniform(0.0, 1.0, size=(n_auctions, n))
    omega = theta * (1 + sigma * sign)
    b1 = np.interp(theta, v_grid, prof["beta1"])
    order = np.argsort(-b1, axis=1)
    rows = np.arange(n_auctions)[:, None]
    si = order[:, :k]
    s_theta, s_omega, s_sign, s_ub, s_ubid, s_b1 = theta[rows, si], omega[rows, si], sign[rows, si], u_buy[rows, si], u_bid[rows, si], b1[rows, si]
    buy = s_ub < np.interp(s_theta, v_grid, prof["mu"])
    # draw round-2 bids: nearest theta grid row, inverse CDF
    ti = np.clip(np.rint(s_theta * (len(v_grid) - 1)).astype(int), 0, len(v_grid) - 1)
    def draw(Q):
        C = np.cumsum(Q, axis=1)
        j = np.array([np.searchsorted(C[r], uu, side="left") for r, uu in zip(ti.ravel(), s_ubid.ravel())]).reshape(ti.shape)
        return bid_grid[np.clip(j, 0, len(bid_grid) - 1)]
    bU, bP, bM = draw(prof["QU"]), draw(prof["QP"]), draw(prof["QM"])
    b2 = np.where(buy, np.where(s_sign > 0, bP, bM), bU)
    if delta is not None:
        b2 = np.clip(b2, (1 - delta) * s_b1, (1 + delta) * s_b1)
    w = np.argmax(b2, axis=1)
    ar = np.arange(n_auctions)
    win_bid, win_omega, win_theta = b2[ar, w], s_omega[ar, w], s_theta[ar, w]
    n_buy = buy.sum(axis=1)
    def stat(x):
        x = np.asarray(x, dtype=float); return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
    out = {"n": n, "k": k, "delta": delta, "sigma": sigma, "cost": cost, "n_auctions": n_auctions}
    for name, x in [("revenue", win_bid), ("info_cost", cost * n_buy), ("bidder_surplus", win_omega - win_bid - cost * n_buy),
                    ("welfare", win_omega - cost * n_buy), ("winner_value", win_omega),
                    ("efficiency_omega", win_omega >= omega.max(axis=1) - 1e-12),
                    ("efficiency_theta", win_theta >= theta.max(axis=1) - 1e-12), ("buyers_per_auction", n_buy)]:
        out[name], out[name + "_se"] = stat(x)
    out["acquisition_share_of_bidders"] = out["buyers_per_auction"] / n
    out["acquisition_share_of_survivors"] = out["buyers_per_auction"] / k
    out["no_acq_revenue_exact"] = (n - 1) / (n + 1)
    out["no_acq_welfare_exact"] = n / (n + 1)
    return out


# ---------------------------------------------------------------- (c) dual averaging


def solve_own_value_da(
    n: int,
    alpha: float = 0.5,
    delta: float | None = 0.10,
    sigma: float = 0.25,
    cost: float = 0.01,
    cost_on_survival: bool = True,
    eta: float = 300.0,
    gamma: float = 1.0,
    v_grid_size: int = 101,
    bid_grid_size: int = 401,
    max_iter: int = 300,
    eps_tol: float = 1e-3,
    min_iter: int = 40,
    init: str = "neutral",
    beta1_window: int = 5,
    mu_window: int = 5,
    beta1_rule: str = "damped_br",
    beta1_damping: float = 0.2,
    b1_stride: int = 4,
    verbose: bool = False,
) -> dict:
    """
    FIXED POINT by DISCOUNTED DUAL AVERAGING (in the family used for discretised auction
    games by Bichler, Fichtl and Oberlechner 2023). Every action of every type accumulates
    the payoff it would have earned against the fields met so far, discounted by `gamma`
    per round (memory window 1/(1-gamma)); the mixed strategy is the softmax of eta times
    the accumulated payoff. The averaging removes the period-2 oscillation of best-response
    dynamics (acquisition decisions are strategic substitutes; first-price bids chase
    atoms). With gamma = 1 (default) the softmax temperature is 1/(eta t): 3e-3 in the first
    round at eta = 300, falling to 1e-5 by round 300, so early strategies are only mildly
    spread and sharpen over time. Discounting (gamma < 1) was tried and rejected: a short
    memory brings the atom-chasing of best-response dynamics back. Too small an eta (30)
    was also rejected: the strongly smeared early strategies drive the state away from the
    equilibrium and the long memory keeps it there. The residual numerical bias is measured
    in notebook 10 at a prohibitive information cost, where the exact outcome is known.

    Components: round-2 bid distributions Q_U, Q_P, Q_M per estimate (dual averaging over
    the bid grid, inside the band around the current round-1 bid); acquisition probability
    mu (dual averaging over {buy, not}); round-1 bid beta1 = pure maximiser of the
    time-averaged payoff (fictitious play), monotone-projected.

    The acquisition probability is lightly smoothed across neighbouring estimates
    (mu_window) and set to zero for estimate types whose payoff is identically zero
    (otherwise the softmax over an all-zero payoff would report 1/2).

    Round-1 bid (beta1_rule): "damped_br" (default) moves beta1 a fraction beta1_damping
    towards the pure best response to the CURRENT field (lowest round-1 bid within
    tolerance), then smooths and monotone-projects; "fictitious" uses the maximiser of the
    time-averaged round-1 payoff. Time-averaging was found to lock in early round-1
    escalation (the band then pins round-2 bids above the equilibrium even when nobody
    acquires information), while the damped best response returns to Proposition 1 when
    the cost is prohibitive.

    Round-1 bids are chosen on a COARSER grid (every b1_stride-th bid-grid point). Reason:
    the round-1 optimum sits at the edge of a survival plateau whose position is tied to the
    rounding of the round-2 bid; on a common fine grid that rounding makes the best reply
    sit one cell above the symmetric strategy every iteration, and round-1 bids creep up
    until the band binds (observed even with a prohibitive information cost, where the exact
    equilibrium is known). A coarser round-1 grid makes the plateau edge sticky and removes
    the artefact; the certificate is still computed on the full grid.

    Round 1 without a band (delta=None): the round-1 bid is payoff-irrelevant except
    through the ranking, so any strictly increasing beta1 is part of an equilibrium and
    best-response dynamics would escalate it to the bid cap; beta1 is therefore FIXED at
    the identity and not updated. With a band, beta1 is smoothed across estimates
    (window beta1_window) after the monotone projection to prevent round-1 atoms.

    Stopping: the epsilon certificate (largest gain from a PURE deviation by any estimate
    type against the current field) falls below eps_tol after at least min_iter rounds.
    """
    k = survivors_count(n, alpha)
    m = n - 1
    if not (k == 2 or k > m):
        raise ValueError("exact field available for k == 2 or k == n only")
    v_grid = np.linspace(0.0, 1.0, v_grid_size)
    bid_grid = np.linspace(0.0, 1.0, bid_grid_size)
    G, T = len(bid_grid), len(v_grid)
    mask = _band_mask(bid_grid, delta)
    step = bid_grid[1] - bid_grid[0]
    prof = _pure_to_mixed(initial_profile(v_grid, n, delta, sigma, init), bid_grid)
    if delta is None:
        prof["beta1"] = v_grid.copy()
    neg = -np.inf
    eps_by_type = np.zeros(T)

    cumA = {key: np.zeros((T, G)) for key in ("QU", "QP", "QM")}   # cumulative payoff per bid
    cumMu = np.zeros(T)                                            # cumulative (buy - not buy)
    cumU1 = np.zeros((T, G))                                       # cumulative round-1 payoff per b1
    vals = {"QU": v_grid, "QP": v_grid * (1 + sigma), "QM": v_grid * (1 - sigma)}
    history = []
    converged = False
    for it in range(1, max_iter + 1):
        W = opponent_field_mixed(v_grid, prof, k, m, bid_grid)
        surv = W[:, -1]
        c_term = cost * (surv if cost_on_survival else np.ones(G))
        i1 = np.clip(np.rint(prof["beta1"] / step).astype(int), 0, G - 1)
        # pure continuation values for every (type, b1): max over b2 in band
        pure = {key: np.empty((T, G)) for key in ("QU", "QP", "QM")}
        Wm = np.where(mask, W, 0.0)
        for lo in range(0, T, 8):  # chunks of types keep the (types, b1, b2) tensor small
            hi = min(T, lo + 8)
            for key in ("QU", "QP", "QM"):
                pay = (vals[key][lo:hi, None, None] - bid_grid[None, None, :]) * Wm[None, :, :]
                pay = np.where(mask[None, :, :], pay, neg)
                pure[key][lo:hi] = pay.max(axis=2)
        u_unf_pure = pure["QU"]
        u_inf_pure = 0.5 * (pure["QP"] + pure["QM"]) - c_term[None, :]
        best_pure = np.maximum(u_unf_pure, u_inf_pure)                                   # (T, G1)
        pure_value = best_pure.max(axis=1)
        # payoff of the current mixed profile (for epsilon)
        Wrow = W[i1]                                                                     # (T, G)
        exp_pay = {key: np.sum(prof[key] * (vals[key][:, None] - bid_grid[None, :]) * Wrow, axis=1) for key in ("QU", "QP", "QM")}
        u_unf = exp_pay["QU"]
        u_inf = 0.5 * (exp_pay["QP"] + exp_pay["QM"]) - c_term[i1]
        cur_value = (1 - prof["mu"]) * u_unf + prof["mu"] * u_inf
        eps_by_type = np.maximum(pure_value - cur_value, 0.0)
        eps = float(np.max(eps_by_type))
        acq = float(np.trapezoid(prof["mu"], v_grid))
        history.append({"iter": it, "epsilon": eps, "acq_share": acq})
        if verbose and (it % 20 == 0 or it == 1):
            print(f"iter {it:3d} eps={eps:.2e} acq={acq:.3f} b1(1)={prof['beta1'][-1]:.3f} meanU(1)={prof['QU'][-1] @ bid_grid:.3f} meanP(1)={prof['QP'][-1] @ bid_grid:.3f} meanM(1)={prof['QM'][-1] @ bid_grid:.3f}")
        if eps <= eps_tol and it >= min_iter:
            converged = True
            break
        # --- dual-averaging updates
        if delta is None:
            beta1 = prof["beta1"]
        elif beta1_rule == "fictitious":
            cumU1 += best_pure
            avgU1 = cumU1 / it
            umax = avgU1.max(axis=1, keepdims=True)
            first_ok = np.argmax(avgU1 >= umax - 1e-9, axis=1)                           # lowest b1 within tolerance
            beta1 = np.clip(_monotone(_smooth(bid_grid[first_ok], beta1_window)), 0.0, 1.0)
        else:
            coarse = np.where((np.arange(G) % b1_stride) == 0, 0.0, -np.inf)[None, :]
            bp = best_pure + coarse
            umax = bp.max(axis=1, keepdims=True)
            first_ok = np.argmax(bp >= umax - 1e-9, axis=1)                              # pure BR on the coarse grid, lowest within tolerance
            target = bid_grid[first_ok]
            beta1 = (1 - beta1_damping) * prof["beta1"] + beta1_damping * target
            beta1 = np.clip(_monotone(_smooth(beta1, beta1_window)), 0.0, 1.0)
        i1 = np.clip(np.rint(beta1 / step).astype(int), 0, G - 1)
        for key in ("QU", "QP", "QM"):
            pay_row = (vals[key][:, None] - bid_grid[None, :]) * W[i1]                   # payoff of each b2 at the new b1
            pay_row = np.where(mask[i1], pay_row, neg)
            cumA[key] = gamma * cumA[key] + np.where(np.isfinite(pay_row), pay_row, 0.0)
            logits = np.where(mask[i1], eta * cumA[key], neg)
            prof[key] = _softmax_rows(logits)
        cumMu = gamma * cumMu + (u_inf - u_unf)
        mu_raw = 1.0 / (1.0 + np.exp(-np.clip(eta * cumMu, -60, 60)))
        mu_raw[pure_value <= 1e-9] = 0.0          # types that never win have nothing to learn
        prof["mu"] = np.clip(_smooth(mu_raw, mu_window), 0.0, 1.0) if mu_window > 1 else mu_raw
        prof["beta1"] = beta1
    W = opponent_field_mixed(v_grid, prof, k, m, bid_grid)
    means = mixed_profile_means(prof, bid_grid)
    # per-survivor gross value of information at the final profile (pure continuation)
    i1 = np.clip(np.rint(prof["beta1"] / step).astype(int), 0, G - 1)
    voi = np.empty(T)
    for t in range(T):
        row = W[i1[t]]
        def mx(val):
            pay = np.where(mask[i1[t]], (val - bid_grid) * row, neg); return float(pay.max())
        gross = 0.5 * (mx(v_grid[t] * (1 + sigma)) + mx(v_grid[t] * (1 - sigma))) - mx(v_grid[t])
        voi[t] = gross / row[-1] if row[-1] > 1e-12 else 0.0
    return {"n": n, "alpha": alpha, "delta": delta, "sigma": sigma, "cost": cost, "k": k, "cost_on_survival": cost_on_survival,
            "v_grid": v_grid, "bid_grid": bid_grid, "profile": prof, "mean_bids": means, "voi_per_survivor": voi,
            "epsilon": history[-1]["epsilon"], "epsilon_by_type": eps_by_type, "converged": converged,
            "iterations": len(history), "history": history,
            "settings": {"eta": eta, "gamma": gamma, "eps_tol": eps_tol, "init": init, "v_grid_size": v_grid_size,
                         "bid_grid_size": bid_grid_size, "beta1_window": beta1_window, "b1_stride": b1_stride}}


def pure_mean_profile(res: dict) -> dict:
    """The pure profile in which every role bids the mean of its mixed round-2 distribution."""
    bg = res["bid_grid"]; step = bg[1] - bg[0]
    prof = res["profile"]
    out = {"beta1": prof["beta1"].copy(), "mu": prof["mu"].copy()}
    for key in ("QU", "QP", "QM"):
        mean = prof[key] @ bg
        j = np.clip(np.rint(mean / step).astype(int), 0, len(bg) - 1)
        Q = np.zeros_like(prof[key]); Q[np.arange(len(j)), j] = 1.0
        out[key] = Q
    return out


def certificate(res: dict, prof: dict | None = None) -> dict:
    """
    Epsilon certificate of a (possibly pure) profile against its own exact opponent field:
    the largest gain any estimate type obtains from a pure (b1, buy, b2) deviation.
    """
    n, k, delta, sigma, cost = res["n"], res["k"], res["delta"], res["sigma"], res["cost"]
    m = n - 1
    v_grid, bid_grid = res["v_grid"], res["bid_grid"]
    prof = res["profile"] if prof is None else prof
    mask = _band_mask(bid_grid, delta)
    W = opponent_field_mixed(v_grid, prof, k, m, bid_grid)
    G, T = len(bid_grid), len(v_grid)
    step = bid_grid[1] - bid_grid[0]
    surv = W[:, -1]
    c_term = cost * (surv if res["cost_on_survival"] else np.ones(G))
    vals = {"QU": v_grid, "QP": v_grid * (1 + sigma), "QM": v_grid * (1 - sigma)}
    Wm = np.where(mask, W, 0.0)
    pure = {key: np.empty((T, G)) for key in vals}
    for lo in range(0, T, 8):
        hi = min(T, lo + 8)
        for key in vals:
            pay = (vals[key][lo:hi, None, None] - bid_grid[None, None, :]) * Wm[None, :, :]
            pure[key][lo:hi] = np.where(mask[None, :, :], pay, -np.inf).max(axis=2)
    best = np.maximum(pure["QU"], 0.5 * (pure["QP"] + pure["QM"]) - c_term[None, :]).max(axis=1)
    i1 = np.clip(np.rint(prof["beta1"] / step).astype(int), 0, G - 1)
    Wrow = W[i1]
    ex = {key: np.sum(prof[key] * (vals[key][:, None] - bid_grid[None, :]) * Wrow, axis=1) for key in vals}
    cur = (1 - prof["mu"]) * ex["QU"] + prof["mu"] * (0.5 * (ex["QP"] + ex["QM"]) - c_term[i1])
    eps_t = np.maximum(best - cur, 0.0)
    return {"epsilon": float(eps_t.max()), "epsilon_by_type": eps_t, "worst_type": float(v_grid[int(np.argmax(eps_t))])}


def simulate_own_value_pure_means(res: dict, n_auctions: int = 200_000, seed: int = 7) -> dict:
    """Outcome simulation under the pure mean-bid profile (see pure_mean_profile)."""
    import copy
    r = copy.copy(res)
    r["profile"] = pure_mean_profile(res)
    return simulate_own_value_mixed(r, n_auctions=n_auctions, seed=seed)
