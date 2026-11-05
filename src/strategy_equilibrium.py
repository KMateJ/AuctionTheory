"""
Endogenous-strategy building blocks for the information-in-auctions model.

This module upgrades the frozen-policy participation model in `equilibrium.py` one step
at a time. The first step provided here is a single best-response iteration for an
UNINFORMED bidder against the rival-bid distribution induced by the current policies at a
conjectured informed share `mu`.

Explicit status of each object (per the project's methodological standard):
- `simulate_rival_bid_field`  : a NUMERICAL estimate of the induced rival-bid distribution
                                under FROZEN policies (uninformed = benchmark, informed =
                                best-response-to-benchmark). Not yet a fixed point.
- `uninformed_best_response`  : a NUMERICAL BEST RESPONSE to that induced distribution.
- At `mu = 0` the best response reproduces the benchmark bid b(v) = (n-1)/n * v, which is
  an EXACT symmetric-equilibrium identity and serves as the validation target.

Approximation used for mu > 0 (stated explicitly): the induced rival-bid distribution is
taken as the marginal distribution of a single opponent's bid, with the focal bidder's own
value integrated out. Opponents' signals are computed from the full value vector (so the
focal bidder's presence in opponents' signal pools is captured in expectation), but the
best response does not condition on the focal bidder's specific value when shaping the
opponent field. This is a mean-field first step, to be tightened in a later iteration.
"""

import numpy as np

from .info_value import (
    generate_conditional_bank,
    optimal_bid_given_signal,
)


def simulate_rival_bid_field(
    n: int,
    q: float,
    mu: float,
    bank: dict,
    n_samples: int = 40_000,
    bandwidth: float = 0.02,
    min_points: int = 1500,
    seed: int = 123,
) -> np.ndarray:
    """
    Draw the distribution of the maximum opponent bid faced by one focal bidder, when each
    opponent is independently informed with probability `mu` under the current frozen
    policies.

    Returns a sorted array of realized max-opponent bids (length n_samples), suitable for
    empirical win-probability lookups.
    """
    if n < 2:
        raise ValueError("n must be at least 2")
    if not (0.0 <= mu <= 1.0):
        raise ValueError("mu must be in [0,1]")

    rng = np.random.default_rng(seed)
    alpha = (n - 1) / n
    bid_grid = np.linspace(0.0, 1.0, 401)

    max_opponent_bid = np.empty(n_samples)

    for t in range(n_samples):
        values = rng.uniform(0.0, 1.0, size=n)  # index 0 is the focal bidder
        informed = rng.uniform(0.0, 1.0, size=n) < mu

        opp_bids = np.empty(n - 1)
        for j in range(1, n):
            vj = float(values[j])
            if informed[j]:
                sj = float(np.percentile(np.delete(values, j), q))
                opt = optimal_bid_given_signal(
                    v=vj,
                    signal_value=sj,
                    bank=bank,
                    bid_grid=bid_grid,
                    bandwidth=bandwidth,
                    min_points=min_points,
                )
                opp_bids[j - 1] = opt["optimal_bid"]
            else:
                opp_bids[j - 1] = alpha * vj

        max_opponent_bid[t] = float(np.max(opp_bids))

    max_opponent_bid.sort()
    return max_opponent_bid


def uninformed_best_response(
    v: float,
    max_opponent_bid_sample: np.ndarray,
    bid_grid: np.ndarray = None,
) -> dict:
    """
    Best response of an UNINFORMED bidder with value `v` against the empirical distribution
    of the maximum opponent bid.

    Win probability at bid b is the empirical CDF P(max opponent bid <= b); expected profit
    is (v - b) * P(win). Returns the maximizing bid on `bid_grid`.
    """
    if bid_grid is None:
        bid_grid = np.linspace(0.0, 1.0, 801)

    sample = np.asarray(max_opponent_bid_sample)
    win_prob = np.searchsorted(sample, bid_grid, side="right") / len(sample)

    profits = (v - bid_grid) * win_prob
    idx = int(np.argmax(profits))

    return {
        "best_response_bid": float(bid_grid[idx]),
        "expected_profit": float(profits[idx]),
        "win_prob": float(win_prob[idx]),
    }


def uninformed_best_response_curve(
    n: int,
    q: float,
    mu: float,
    v_grid: np.ndarray,
    n_samples: int = 40_000,
    bank_size: int = 80_000,
    bandwidth: float = 0.02,
    min_points: int = 1500,
    seed: int = 123,
) -> dict:
    """
    Uninformed best-response bid b_U(v; mu) over a grid of values, together with the
    benchmark bid for comparison.
    """
    bank = generate_conditional_bank(n=n, q=q, n_samples=bank_size, seed=seed + 1)

    sample = simulate_rival_bid_field(
        n=n,
        q=q,
        mu=mu,
        bank=bank,
        n_samples=n_samples,
        bandwidth=bandwidth,
        min_points=min_points,
        seed=seed + 2,
    )

    v_grid = np.asarray(v_grid, dtype=float)
    alpha = (n - 1) / n
    br_bids = np.empty(len(v_grid))
    for i, v in enumerate(v_grid):
        res = uninformed_best_response(float(v), sample)
        br_bids[i] = res["best_response_bid"]

    return {
        "n": n,
        "q": q,
        "mu": mu,
        "v_grid": v_grid,
        "benchmark_bid": alpha * v_grid,
        "uninformed_br_bid": br_bids,
    }
