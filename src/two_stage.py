"""
Two-stage elimination first-price auction with a bid-revision band.

Mechanism (see docs/two_stage_model.md for the full specification and the status of each
result):

  Round 1  All n bidders submit sealed bids b1. The k = ceil(alpha * n) highest round-1
           bids advance ("top alpha share advance" is common knowledge). Nothing is paid.
  Round 2  Each survivor MUST submit a second sealed bid b2 inside the revision band
               (1 - delta) * b1  <=  b2  <=  (1 + delta) * b1.
           The highest b2 wins and pays b2 (first price). Eliminated bidders and the
           round-2 losers pay nothing.
  Feedback Survivors learn only that they survived (baseline). Round-1 bids are not
           revealed.

Values are i.i.d. Uniform[0,1], bidders are risk neutral, strategies are symmetric.

Status labels used throughout (project standard):
  EXACT        closed-form statement, proved in docs/two_stage_model.md
  NUMERICAL BR argmax against a fixed, simulated opponent field
  FIXED POINT  output of the strategy iteration at a stated tolerance
  EXPLORATORY  comparative static or unilateral-deviation measurement without an
               equilibrium-consistency claim
"""

from __future__ import annotations

import math

import numpy as np


# ----------------------------------------------------------------------------------------
# Mechanism parameters and exact benchmarks
# ----------------------------------------------------------------------------------------


def survivors_count(n: int, alpha: float) -> int:
    """Number of bidders advancing to round 2: k = ceil(alpha * n), clipped to [1, n]."""
    if n < 2:
        raise ValueError("n must be at least 2")
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")
    k = int(math.ceil(alpha * n - 1e-12))
    return max(1, min(n, k))


def one_shot_bid(v, n: int):
    """EXACT: symmetric equilibrium bid of the one-shot first-price auction, (n-1)/n * v."""
    return (n - 1) / n * v


def one_shot_expected_revenue(n: int) -> float:
    """EXACT: E[(n-1)/n * V_(1)] = (n-1)/(n+1) for Uniform[0,1] values."""
    return (n - 1) / (n + 1)


def neutral_equilibrium(v_grid, n: int, delta: float, selection: str = "min") -> dict:
    """
    EXACT (Proposition 1 in docs/two_stage_model.md): in every symmetric, strictly
    increasing equilibrium of the two-stage mechanism with survival-only feedback the
    round-2 bid is the one-shot bid

        beta2(v) = (n-1)/n * v,

    and the round-1 bid is pinned down only up to the band,

        (n-1)/n * v / (1 + delta)  <=  beta1(v)  <=  (n-1)/n * v / (1 - delta).

    `selection` picks a member of that continuum:
      "min"  lowest admissible round-1 bid (selected by the lexicographic refinement
             "prefer lower round-1 bids among payoff-equivalent ones"; this is what the
             numerical solver converges to),
      "max"  highest admissible round-1 bid (requires delta < 1),
      "mid"  geometric midpoint.
    """
    v_grid = np.asarray(v_grid, dtype=float)
    beta2 = one_shot_bid(v_grid, n)
    lo = beta2 / (1.0 + delta)
    if delta >= 1.0:
        hi = np.full_like(beta2, np.inf)
    else:
        hi = beta2 / (1.0 - delta)
    if selection == "min":
        beta1 = lo
    elif selection == "max":
        if delta >= 1.0:
            raise ValueError("selection='max' requires delta < 1")
        beta1 = hi
    elif selection == "mid":
        if delta >= 1.0:
            raise ValueError("selection='mid' requires delta < 1")
        beta1 = np.sqrt(lo * hi)
    else:
        raise ValueError("selection must be 'min', 'max' or 'mid'")
    return {"v_grid": v_grid, "beta1": beta1, "beta2": beta2, "beta1_lo": lo, "beta1_hi": hi}


# ----------------------------------------------------------------------------------------
# Opponent field under given symmetric strategies
# ----------------------------------------------------------------------------------------


def _interp_strategy(v_grid, beta, values):
    return np.interp(values, v_grid, beta)


def rival_field(rival_values, v_grid, beta1, beta2, k: int):
    """
    For each simulated rival profile (rows of `rival_values`, shape (S, n-1)) return

      R_k : the k-th highest rival round-1 bid. A focal bidder survives iff b1 > R_k.
            If k > n-1 every bidder survives and R_k = -inf.
      M2  : the highest round-2 bid among the rivals that survive together with the focal
            bidder, i.e. among the top (k-1) rivals by round-1 bid. If k == 1 there is no
            rival in round 2 and M2 = -inf.

    Conditional on the focal bidder surviving, the set of surviving rivals does not depend
    on the focal bidder's own round-1 bid. This is what makes a joint empirical CDF of
    (R_k, M2) sufficient for evaluating every round-1 / round-2 deviation.
    """
    S, m = rival_values.shape
    b1 = _interp_strategy(v_grid, beta1, rival_values)
    b2 = _interp_strategy(v_grid, beta2, rival_values)
    order = np.argsort(-b1, axis=1)  # descending round-1 bids
    b1_sorted = np.take_along_axis(b1, order, axis=1)
    b2_sorted = np.take_along_axis(b2, order, axis=1)

    if k <= m:
        R_k = b1_sorted[:, k - 1]
    else:
        R_k = np.full(S, -np.inf)

    if k >= 2:
        M2 = np.max(b2_sorted[:, : k - 1], axis=1)
    else:
        M2 = np.full(S, -np.inf)
    return R_k, M2


def joint_win_cdf_mc(R_k, M2, bid_grid):
    """
    Monte Carlo estimate of W[i, j] = P(R_k < bid_grid[i] and M2 < bid_grid[j]) from a
    sample of the rival field. Used only as a cross-check of `joint_win_cdf_exact`.
    """
    G = len(bid_grid)
    i_idx = np.clip(np.searchsorted(bid_grid, R_k, side="left"), 0, G)
    j_idx = np.clip(np.searchsorted(bid_grid, M2, side="left"), 0, G)
    counts = np.zeros((G + 1, G + 1))
    np.add.at(counts, (i_idx, j_idx), 1.0)
    cum = np.cumsum(np.cumsum(counts, axis=0), axis=1)
    return cum[:G, :G] / len(R_k)


def _inverse_strategy(bid_grid, v_grid, beta):
    """
    Lower generalised inverse of a non-decreasing strategy on the value grid:

        x(b) = P(beta(V) < b) for V ~ Uniform[0,1]  =  inf{ v : beta(v) >= b },

    with linear interpolation between grid points where beta is strictly increasing. On a
    flat segment of beta (an atom of the bid distribution) x(b) is the LOWER end of the
    segment, because a rival bidding exactly b is not strictly below b. Using the upper end
    would credit a bidder at b with beating the whole atom, which creates spurious
    discontinuities in the best response.
    """
    beta = np.asarray(beta, dtype=float)
    v_grid = np.asarray(v_grid, dtype=float)
    idx = np.searchsorted(beta, bid_grid, side="left")  # first grid index with beta >= b
    x = np.empty(len(bid_grid))
    inside = (idx > 0) & (idx < len(beta))
    x[idx == 0] = 0.0
    x[idx >= len(beta)] = 1.0
    i = idx[inside]
    b = bid_grid[inside]
    lo_b, hi_b = beta[i - 1], beta[i]
    lo_v, hi_v = v_grid[i - 1], v_grid[i]
    frac = np.where(hi_b > lo_b, (b - lo_b) / np.where(hi_b > lo_b, hi_b - lo_b, 1.0), 1.0)
    x[inside] = lo_v + frac * (hi_v - lo_v)
    return np.clip(x, 0.0, 1.0)


def _win_prob_formula(x1, x2, k: int, m: int):
    """
    P( X_(k) < x1 and X_(1) < x2 ) for the order statistics of m i.i.d. Uniform[0,1]
    rival values (broadcasts over array inputs). See joint_win_cdf_exact.
    """
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    if k > m:
        return np.broadcast_to(x2**m, np.broadcast(x1, x2).shape).copy()
    if k == 1:
        return np.broadcast_to(x1**m, np.broadcast(x1, x2).shape).copy()
    gap = np.clip(x2 - x1, 0.0, None)
    W = np.zeros(np.broadcast(x1, x2).shape)
    for j in range(k):
        W += math.comb(m, j) * gap**j * x1 ** (m - j)
    return np.where(x2 <= x1, np.broadcast_to(x2**m, W.shape), W)


def joint_win_cdf_exact(v_grid, beta1, beta2, k: int, m: int, bid_grid):
    """
    EXACT given symmetric non-decreasing strategies (no Monte Carlo):

        W[i, j] = P( R_k < b1_i  and  M2 < b2_j )
                = P( X_(k) < x1_i  and  X_(1) < x2_j ),

    where X_(1) >= X_(2) >= ... are the order statistics of the m = n-1 i.i.d. Uniform[0,1]
    rival values, x1 = beta1^{-1}(b1), x2 = beta2^{-1}(b2) (lower generalised inverses).
    For x2 > x1 at most k-1 rival values may fall in (x1, x2) and none above x2:

        W = sum_{j=0}^{k-1} C(m, j) (x2 - x1)^j x1^(m-j),      and  W = x2^m  if x2 <= x1.

    Special cases: k > m (everyone survives) gives W = x2^m; k == 1 (no round-2 rival)
    gives W = x1^m.
    """
    x1 = _inverse_strategy(bid_grid, v_grid, beta1)[:, None]
    x2 = _inverse_strategy(bid_grid, v_grid, beta2)[None, :]
    return _win_prob_formula(x1, x2, k, m)


def band_mask(bid_grid, delta: float):
    """mask[i, j] = True iff bid_grid[j] is inside the revision band around bid_grid[i]."""
    b1 = bid_grid[:, None]
    b2 = bid_grid[None, :]
    tol = 1e-12
    return (b2 >= (1.0 - delta) * b1 - tol) & (b2 <= (1.0 + delta) * b1 + tol)


# ----------------------------------------------------------------------------------------
# Best response and strategy iteration
# ----------------------------------------------------------------------------------------


def best_response_on_grid(v_grid, bid_grid, W, mask, tie_tol: float = 1e-4) -> dict:
    """
    NUMERICAL BR. For each value v on `v_grid` maximise over (b1, b2) with b2 in band(b1):

        U(v, b1, b2) = (v - b2) * W(b1, b2).

    Round-1 bids are payoff-relevant only through survival and the band, so the argmax
    over b1 is typically a plateau. Refinement: among round-1 bids whose value is within
    `tie_tol` of the maximum, take the LOWEST (lexicographic preference for lower
    non-binding bids). The round-2 bid is the argmax inside the band at that b1.
    """
    G = len(bid_grid)
    neg = -np.inf
    br1 = np.empty(len(v_grid))
    br2 = np.empty(len(v_grid))
    val = np.empty(len(v_grid))
    for t, v in enumerate(v_grid):
        pay = (v - bid_grid)[None, :] * W  # rows b1, columns b2
        pay = np.where(mask, pay, neg)
        best_b2_idx = np.argmax(pay, axis=1)
        u1 = pay[np.arange(G), best_b2_idx]
        umax = float(np.max(u1))
        admissible = np.where(u1 >= umax - tie_tol)[0]
        i = int(admissible[0])
        br1[t] = bid_grid[i]
        br2[t] = bid_grid[best_b2_idx[i]]
        val[t] = u1[i]
    return {"beta1": br1, "beta2": br2, "value": val}


def interim_payoff_of_strategy(v_grid, beta1, beta2, bid_grid, W, delta=None, k=None, m=None):
    """
    Interim payoff of a bidder who follows the symmetric strategy (beta1, beta2) while
    all rivals do the same.

    If `delta`, `k`, `m` are given the payoff is computed EXACTLY: the round-2 bid is first
    clipped into the band around the round-1 bid (which is what the mechanism enforces, so
    an infeasible conjecture is evaluated at what it would actually earn), and the win
    probability is P(X_(k) < x1, X_(1) < x2) with x1, x2 the lower generalised inverses of
    beta1, beta2 at the bidder's own bids (equal to v for strictly increasing strategies;
    the lower end of a flat segment on an atom, which is the conservative tie treatment).
    Otherwise the payoff is read off the grid matrix W at the nearest grid points.
    """
    beta1 = np.asarray(beta1, dtype=float)
    beta2 = np.asarray(beta2, dtype=float)
    if delta is not None:
        b2 = np.clip(beta2, (1 - delta) * beta1, (1 + delta) * beta1)
        x1 = _inverse_strategy(beta1, v_grid, beta1)
        x2 = _inverse_strategy(b2, v_grid, beta2)
        return (v_grid - b2) * _win_prob_formula(x1, x2, k, m)
    step = bid_grid[1] - bid_grid[0]
    i = np.clip(np.rint(beta1 / step).astype(int), 0, len(bid_grid) - 1)
    j = np.clip(np.rint(beta2 / step).astype(int), 0, len(bid_grid) - 1)
    return (v_grid - bid_grid[j]) * W[i, j]


def _monotone(x):
    return np.maximum.accumulate(x)


def _smooth(x, window: int):
    """
    Centred moving average with linear-extrapolation padding at both ends. A linear filter
    with non-negative weights preserves linear inequalities such as the revision band and
    maps linear functions to themselves (so the exact linear equilibria are fixed points).
    """
    if window <= 1:
        return np.asarray(x, dtype=float)
    x = np.asarray(x, dtype=float)
    h = window // 2
    left = x[0] - (np.arange(h, 0, -1)) * (x[1] - x[0])
    right = x[-1] + (np.arange(1, h + 1)) * (x[-1] - x[-2])
    xp = np.concatenate([left, x, right])
    ker = np.ones(2 * h + 1) / (2 * h + 1)
    return np.convolve(xp, ker, mode="valid")


def _regularise(beta1, beta2, delta, window):
    """Smooth, enforce monotonicity and the [0, 1] range."""
    b1 = np.clip(_monotone(_smooth(beta1, window)), 0.0, 1.0)
    b2 = np.clip(_monotone(_smooth(beta2, window)), 0.0, 1.0)
    # No band repair here: the rival profile is only a conjecture used to build W, and the
    # best response always satisfies the band, so any fixed point is band-feasible.
    return b1, b2


def solve_two_stage_equilibrium(
    n: int,
    alpha: float = 0.5,
    delta: float = 0.10,
    v_grid_size: int = 101,
    bid_grid_size: int = 401,
    n_sims: int = 200_000,
    max_iter: int = 60,
    damping: float = 0.25,
    tol: float = 1e-3,
    eps_tol: float = 1e-4,
    tie_tol: float = 1e-9,
    smooth_window: int = 7,
    seed: int = 123,
    init: str = "one_shot",
    method: str = "exact",
    verbose: bool = False,
) -> dict:
    """
    FIXED POINT. Damped best-response iteration on (beta1, beta2). After each damped
    update the strategies are regularised: a centred moving average of `smooth_window`
    grid points (linear functions are left unchanged, so the exact equilibria are fixed
    points of the regularised map), a monotonicity projection, and re-imposition of the
    band. The smoothing is needed because the raw best-response map of a first-price
    auction amplifies grid-scale perturbations (the argmax of a flat objective jumps
    between grid cells), which otherwise destroys convergence even from a start close to
    the equilibrium. Sensitivity to `smooth_window` is reported in notebook 8.

    method="exact" (default): the opponent field is integrated in closed form from the
    order statistics of rival values (`joint_win_cdf_exact`), so the only approximations
    are the value grid, the bid grid and the stopping tolerance. The iteration is then a
    deterministic map and the plateau structure of the round-1 objective is represented
    exactly. method="mc": the field is simulated once with common random numbers
    (`n_sims` rival profiles) and reused in every iteration; kept as a cross-check only,
    because Monte Carlo noise on the flat objective makes best-response iteration
    oscillate.

    Convergence: the iteration stops when the current strategies are an `eps_tol`-
    equilibrium, i.e. the largest interim gain from any (b1, b2) deviation on the grid is
    at most `eps_tol`. (A sup-norm criterion on the strategies is NOT used: near-flat
    strategies can be grid-level fixed points of the best-response map while being far
    from equilibrium, because a bid one cell above an atom beats the whole atom.) The
    returned `epsilon` is the largest interim gain from any unilateral
    (b1, b2) deviation at the final strategies, an epsilon-equilibrium certificate.
    """
    k = survivors_count(n, alpha)
    m = n - 1
    if method not in ("exact", "mc"):
        raise ValueError("method must be 'exact' or 'mc'")
    rival_values = None
    if method == "mc":
        rng = np.random.default_rng(seed)
        rival_values = rng.uniform(0.0, 1.0, size=(n_sims, m))

    v_grid = np.linspace(0.0, 1.0, v_grid_size)
    bid_grid = np.linspace(0.0, 1.0, bid_grid_size)
    grid_step = float(bid_grid[1] - bid_grid[0])
    mask = band_mask(bid_grid, delta)

    def field_cdf(b1, b2):
        if method == "exact":
            return joint_win_cdf_exact(v_grid, b1, b2, k, m, bid_grid)
        R_k, M2 = rival_field(rival_values, v_grid, b1, b2, k)
        return joint_win_cdf_mc(R_k, M2, bid_grid)

    if init == "one_shot":
        beta1 = np.array(one_shot_bid(v_grid, n), dtype=float)
        beta2 = np.array(one_shot_bid(v_grid, n), dtype=float)
    elif init == "truthful":
        beta1 = v_grid.copy()
        beta2 = v_grid.copy()
    elif init in ("neutral", "neutral_min"):
        eq = neutral_equilibrium(v_grid, n, delta, selection="min")
        beta1, beta2 = eq["beta1"].copy(), eq["beta2"].copy()
    elif init == "neutral_max":
        eq = neutral_equilibrium(v_grid, n, delta, selection="max")
        beta1, beta2 = eq["beta1"].copy(), eq["beta2"].copy()
    elif init == "low":
        # round-1 bid below the admissible interval, round-2 bid at the one-shot bid
        beta1 = 0.5 * np.array(one_shot_bid(v_grid, n), dtype=float)
        beta2 = np.array(one_shot_bid(v_grid, n), dtype=float)
    else:
        raise ValueError("init must be one of 'one_shot', 'truthful', 'neutral_min', 'neutral_max', 'low'")

    history = []
    converged = False
    for it in range(max_iter):
        W = field_cdf(beta1, beta2)
        br = best_response_on_grid(v_grid, bid_grid, W, mask, tie_tol=tie_tol)

        # distance of the undamped best response from the current strategy, and the
        # epsilon-equilibrium gap (largest interim gain from deviating to the BR)
        g1 = float(np.max(np.abs(br["beta1"] - beta1)))
        g2 = float(np.max(np.abs(br["beta2"] - beta2)))
        pay_now = (interim_payoff_of_strategy(v_grid, beta1, beta2, bid_grid, W, delta, k, m)
                   if method == "exact" else interim_payoff_of_strategy(v_grid, beta1, beta2, bid_grid, W))
        eps_k = max(0.0, float(np.max(br["value"] - pay_now)))
        new1, new2 = _regularise(
            (1 - damping) * beta1 + damping * br["beta1"],
            (1 - damping) * beta2 + damping * br["beta2"],
            delta,
            smooth_window,
        )
        d1 = float(np.max(np.abs(new1 - beta1)))
        d2 = float(np.max(np.abs(new2 - beta2)))
        history.append({"iter": it, "d_beta1": d1, "d_beta2": d2, "br_gap1": g1, "br_gap2": g2, "epsilon": eps_k})
        if verbose:
            print(f"iter {it:3d}  sup|d beta1| = {d1:.5f}  sup|d beta2| = {d2:.5f}  BR gap = {max(g1, g2):.5f}  epsilon = {eps_k:.2e}")
        if eps_k <= eps_tol:
            # the CURRENT strategies are an eps_tol-equilibrium; keep them (do not apply
            # the last damped step)
            converged = True
            break
        beta1, beta2 = new1, new2

    # epsilon-equilibrium certificate at the final strategies
    W = field_cdf(beta1, beta2)
    br = best_response_on_grid(v_grid, bid_grid, W, mask, tie_tol=0.0)
    payoff_eq = (interim_payoff_of_strategy(v_grid, beta1, beta2, bid_grid, W, delta, k, m)
                 if method == "exact" else interim_payoff_of_strategy(v_grid, beta1, beta2, bid_grid, W))
    epsilon = max(0.0, float(np.max(br["value"] - payoff_eq)))
    # report band-feasible strategies (the mechanism clips)
    beta2 = np.clip(beta2, (1 - delta) * beta1, (1 + delta) * beta1)

    return {
        "n": n,
        "alpha": alpha,
        "delta": delta,
        "k": k,
        "v_grid": v_grid,
        "bid_grid": bid_grid,
        "beta1": beta1,
        "beta2": beta2,
        "payoff": payoff_eq,
        "epsilon": epsilon,
        "converged": converged,
        "iterations": len(history),
        "history": history,
        "settings": {
            "v_grid_size": v_grid_size,
            "bid_grid_size": bid_grid_size,
            "n_sims": n_sims,
            "damping": damping,
            "tol": tol,
            "eps_tol": eps_tol,
            "tie_tol": tie_tol,
            "smooth_window": smooth_window,
            "seed": seed,
            "init": init,
            "method": method,
        },
    }


# ----------------------------------------------------------------------------------------
# Simulation of the full mechanism under given strategies
# ----------------------------------------------------------------------------------------


def simulate_two_stage(
    n: int,
    alpha: float,
    delta: float,
    v_grid,
    beta1,
    beta2,
    n_auctions: int = 200_000,
    seed: int = 7,
) -> dict:
    """
    Simulate the full two-stage mechanism when all bidders follow (beta1, beta2), and the
    one-shot first-price benchmark on the SAME value draws (common random numbers).

    Reports auctioneer revenue, bidder surplus, welfare (winner's value) and allocative
    efficiency (share of auctions won by the highest-value bidder) with standard errors.
    """
    k = survivors_count(n, alpha)
    rng = np.random.default_rng(seed)
    values = rng.uniform(0.0, 1.0, size=(n_auctions, n))

    b1 = _interp_strategy(v_grid, beta1, values)
    b2 = _interp_strategy(v_grid, beta2, values)
    b2 = np.clip(b2, (1 - delta) * b1, (1 + delta) * b1)  # enforce the band

    order = np.argsort(-b1, axis=1)
    surv_idx = order[:, :k]
    rows = np.arange(n_auctions)[:, None]
    surv_b2 = b2[rows, surv_idx]
    surv_v = values[rows, surv_idx]
    w_local = np.argmax(surv_b2, axis=1)
    win_bid = surv_b2[np.arange(n_auctions), w_local]
    win_val = surv_v[np.arange(n_auctions), w_local]
    max_val = np.max(values, axis=1)
    efficient = win_val >= max_val - 1e-12

    bo = one_shot_bid(values, n)
    wo = np.argmax(bo, axis=1)
    win_bid_o = bo[np.arange(n_auctions), wo]
    win_val_o = values[np.arange(n_auctions), wo]

    def stat(x):
        x = np.asarray(x, dtype=float)
        return float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(len(x)))

    rev, rev_se = stat(win_bid)
    cs, cs_se = stat(win_val - win_bid)
    w, w_se = stat(win_val)
    eff, eff_se = stat(efficient)
    rev_o, rev_o_se = stat(win_bid_o)
    cs_o, cs_o_se = stat(win_val_o - win_bid_o)
    drev, drev_se = stat(win_bid - win_bid_o)

    return {
        "n": n,
        "alpha": alpha,
        "delta": delta,
        "k": k,
        "n_auctions": n_auctions,
        "revenue": rev,
        "revenue_se": rev_se,
        "bidder_surplus": cs,
        "bidder_surplus_se": cs_se,
        "welfare": w,
        "welfare_se": w_se,
        "efficiency": eff,
        "efficiency_se": eff_se,
        "one_shot_revenue": rev_o,
        "one_shot_revenue_se": rev_o_se,
        "one_shot_bidder_surplus": cs_o,
        "one_shot_bidder_surplus_se": cs_o_se,
        "revenue_diff_vs_one_shot": drev,
        "revenue_diff_vs_one_shot_se": drev_se,
        "one_shot_revenue_exact": one_shot_expected_revenue(n),
    }


# ----------------------------------------------------------------------------------------
# EXPLORATORY: value of between-round information under the revision band
# ----------------------------------------------------------------------------------------


def information_bank(n: int, alpha: float, q: float, bank_size: int = 400_000, seed: int = 11) -> dict:
    """
    Pre-simulated rival profiles for the between-round information problem, with rivals
    at the neutral equilibrium: the q-th percentile signal, the k-th highest rival value
    (survival threshold: a focal bidder with value v survives iff this is below v) and
    the highest rival round-2 bid among the rivals that survive with the focal bidder.
    """
    k = survivors_count(n, alpha)
    rng = np.random.default_rng(seed)
    rivals = rng.uniform(0.0, 1.0, size=(bank_size, n - 1))
    signals = np.percentile(rivals, q, axis=1)
    rs = np.sort(rivals, axis=1)[:, ::-1]
    kth = rs[:, k - 1] if k <= n - 1 else np.full(bank_size, -np.inf)
    M2 = (n - 1) / n * rs[:, 0] if k >= 2 else np.full(bank_size, -np.inf)
    return {"n": n, "alpha": alpha, "q": q, "k": k, "bank_size": bank_size,
            "signals": signals, "kth": kth, "M2": M2}


def band_position_value(
    bank: dict,
    delta: float,
    positions,
    v_grid=None,
    bid_grid_size: int = 801,
    n_signal_bins: int = 40,
    include_free: bool = True,
) -> dict:
    """
    EXPLORATORY (unilateral deviation, rivals at the neutral equilibrium, no congestion).

    Value of the between-round signal for a focal bidder as a function of own value v and
    of the ROUND-1 POSITION c: the bidder bids c*v in round 1, so the round-2 band is
    [(1-delta) c v, (1+delta) c v]. Admissible positions are c in
    [c_min, c_max] = [(n-1)/n/(1+delta), (n-1)/n/(1-delta)] (Proposition 1), which keep
    the uninformed round-2 bid (n-1)/n v inside the band.

    Returns voi[position, v] = E[1{survive} * (max_{b2 in band} E[(v-b2) 1{b2 > M2} | s]
    - (v - beta2(v)) 1{beta2(v) > M2})], the ex-ante expected gain per auction, plus the
    unconstrained ("free", no band) reference if requested. Signal conditioning uses
    equal-mass bins; the win curve inside a bin is empirical and computed once per (v, bin)
    and then sliced for every position, so adding positions is cheap.
    """
    n, k, S = bank["n"], bank["k"], bank["bank_size"]
    beta2_coef = (n - 1) / n
    if v_grid is None:
        v_grid = np.linspace(0.0, 1.0, 51)
    v_grid = np.asarray(v_grid, dtype=float)
    positions = np.asarray(positions, dtype=float)
    bid_grid = np.linspace(0.0, 1.0, bid_grid_size)
    signals, kth, M2 = bank["signals"], bank["kth"], bank["M2"]

    edges = np.quantile(signals, np.linspace(0, 1, n_signal_bins + 1))
    bins = np.clip(np.searchsorted(edges, signals, side="right") - 1, 0, n_signal_bins - 1)
    bin_members = [np.where(bins == b)[0] for b in range(n_signal_bins)]

    P = len(positions)
    voi = np.zeros((P, len(v_grid)))
    voi_free = np.zeros(len(v_grid))
    pay_unf = np.zeros(len(v_grid))
    for t, v in enumerate(v_grid):
        survive = kth < v
        b2u = beta2_coef * v
        pay_unf[t] = np.mean(survive * (v - b2u) * (b2u > M2))
        lo = (1 - delta) * positions * v
        hi = (1 + delta) * positions * v
        lo_idx = np.searchsorted(bid_grid, lo - 1e-12, side="left")
        hi_idx = np.searchsorted(bid_grid, hi + 1e-12, side="right")
        hi_idx = np.maximum(hi_idx, lo_idx + 1)
        inf_total = np.zeros(P)
        free_total = 0.0
        for members in bin_members:
            if len(members) == 0:
                continue
            m_surv = members[survive[members]]
            if len(m_surv) == 0:
                continue
            m2 = np.sort(M2[m_surv])
            win = np.searchsorted(m2, bid_grid, side="left") / len(m2)
            curve = (v - bid_grid) * win
            w = len(m_surv)
            free_total += curve.max() * w
            for pi in range(P):
                inf_total[pi] += curve[lo_idx[pi]:hi_idx[pi]].max() * w
        voi[:, t] = inf_total / S - pay_unf[t]
        voi_free[t] = free_total / S - pay_unf[t]
    out = {"n": n, "alpha": bank["alpha"], "delta": delta, "q": bank["q"], "k": k,
           "v_grid": v_grid, "positions": positions, "voi": voi, "uninformed_payoff": pay_unf,
           "avg_voi": np.trapezoid(voi, v_grid, axis=1)}
    if include_free:
        out["voi_free"] = voi_free
        out["avg_voi_free"] = float(np.trapezoid(voi_free, v_grid))
    return out


def admissible_positions(n: int, delta: float, m: int = 9):
    """m round-1 positions spanning the admissible interval [c_min, c_max] (c_max capped at 1/(1-delta) scale)."""
    c_min = (n - 1) / n / (1 + delta)
    c_max = (n - 1) / n / (1 - delta) if delta < 1 else 2 * c_min
    return np.linspace(c_min, c_max, m)


def optimal_band_position(bank: dict, delta: float, n_positions: int = 9, **kw) -> dict:
    """
    For each own value v, the round-1 position that maximises the value of the signal,
    c*(v) = argmax_c voi(c, v), and the resulting V*(v) = max_c voi(c, v). Also returns the
    values at the two ends of the admissible interval for comparison.
    """
    n = bank["n"]
    pos = admissible_positions(n, delta, n_positions)
    res = band_position_value(bank, delta, pos, **kw)
    best = np.argmax(res["voi"], axis=0)
    res["c_star"] = pos[best]
    res["c_star_relative"] = (pos[best] - pos[0]) / (pos[-1] - pos[0])  # 0 = shade-down only, 1 = bid-up only
    res["voi_star"] = res["voi"][best, np.arange(len(res["v_grid"]))]
    res["avg_voi_star"] = float(np.trapezoid(res["voi_star"], res["v_grid"]))
    res["voi_min_position"] = res["voi"][0]
    res["voi_max_position"] = res["voi"][-1]
    return res


def band_constrained_information_value(
    n: int,
    alpha: float,
    delta: float,
    q: float,
    selection: str = "min",
    v_grid=None,
    bid_grid_size: int = 801,
    bank_size: int = 400_000,
    n_signal_bins: int = 40,
    seed: int = 11,
) -> dict:
    """
    Backward-compatible wrapper around `band_position_value` for a named round-1
    selection: "min" (shade-down only), "mid", "max" (bid-up only) or "free" (no band).
    """
    bank = information_bank(n, alpha, q, bank_size=bank_size, seed=seed)
    eq = neutral_equilibrium(np.array([1.0]), n, delta, selection="min" if selection == "free" else selection)
    c = float(eq["beta1"][0])
    res = band_position_value(bank, delta, [c], v_grid=v_grid, bid_grid_size=bid_grid_size,
                              n_signal_bins=n_signal_bins, include_free=True)
    voi = res["voi_free"] if selection == "free" else res["voi"][0]
    return {"n": n, "alpha": alpha, "delta": delta, "q": q, "k": bank["k"], "selection": selection,
            "v_grid": res["v_grid"], "voi": voi, "uninformed_payoff": res["uninformed_payoff"],
            "avg_voi": float(np.trapezoid(voi, res["v_grid"]))}


# ----------------------------------------------------------------------------------------
# EXPLORATORY: type-dependent demand and posted-price revenue for the between-round signal
# ----------------------------------------------------------------------------------------


def survivor_probability(v, n: int, k: int):
    """P(a bidder with value v is among the k highest of n) = P(at most k-1 of n-1 rivals exceed v)."""
    v = np.asarray(v, dtype=float)
    m = n - 1
    if k > m:
        return np.ones_like(v)
    out = np.zeros_like(v)
    for j in range(k):
        out += math.comb(m, j) * (1 - v) ** j * v ** (m - j)
    return out


def information_demand_and_revenue(v_grid, voi_v, n: int, k: int, prices) -> dict:
    """
    EXPLORATORY (single-buyer values, no congestion). At posted price p a type buys iff
    voi_v(v) >= p; only survivors are offered the product. Returns, per price:
      buy_share_of_types    P_v(voi(v) >= p)                        (types, ex ante)
      buyers_per_auction    E[# survivors with voi(v) >= p]          (exact: integrate the
                                                                       survival probability)
      buy_share_of_survivors buyers_per_auction / k
      revenue_per_auction   p * buyers_per_auction
    plus the revenue-maximising price.
    """
    v_grid = np.asarray(v_grid, dtype=float)
    voi_v = np.asarray(voi_v, dtype=float)
    prices = np.asarray(prices, dtype=float)
    ps = survivor_probability(v_grid, n, k) * n  # density of "a survivor has value v" times k
    rows = []
    for p in prices:
        buy = (voi_v >= p).astype(float)
        share_types = float(np.trapezoid(buy, v_grid))
        buyers = float(np.trapezoid(buy * ps, v_grid))  # expected number of survivors buying
        rows.append((share_types, buyers))
    share_types = np.array([r[0] for r in rows])
    buyers = np.array([r[1] for r in rows])
    revenue = prices * buyers
    i = int(np.argmax(revenue))
    return {"prices": prices, "buy_share_of_types": share_types, "buyers_per_auction": buyers,
            "buy_share_of_survivors": buyers / k, "revenue_per_auction": revenue,
            "optimal_price": float(prices[i]), "optimal_revenue_per_auction": float(revenue[i]),
            "optimal_buyers_per_auction": float(buyers[i]), "max_voi": float(np.max(voi_v))}
