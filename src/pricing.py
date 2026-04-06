import numpy as np

from .info_value import (
    generate_conditional_bank,
    optimal_bid_given_signal,
    rival_signal,
    uninformed_bid,
    realized_profit,
)


def estimate_conditional_voi(
    v: float,
    n: int,
    q: float,
    bank: dict = None,
    n_draws: int = 4000,
    bank_size: int = 200_000,
    bandwidth: float = 0.02,
    min_points: int = 2000,
    seed: int = 123,
) -> dict:
    """
    Estimate the value of information conditional on the bidder's own value v.

    Timing:
    1) bidder knows v
    2) bidder decides whether to buy information
    3) if buys, observes signal s and bids optimally conditional on s
    4) if not, uses uninformed benchmark bid

    Returns:
        avg_voi_given_v = E[pi_informed - pi_uninformed | v]
    """
    if not (0.0 <= v <= 1.0):
        raise ValueError("v must be in [0,1]")
    if n < 2:
        raise ValueError("n must be at least 2")

    if bank is None:
        bank = generate_conditional_bank(
            n=n,
            q=q,
            n_samples=bank_size,
            seed=seed + 1,
        )

    rng = np.random.default_rng(seed)
    bid_grid = np.linspace(0.0, 1.0, 401)

    profit_diff = []
    informed_profits = []
    uninformed_profits = []
    informed_bids = []
    uninformed_bids = []
    signals = []

    b_uninformed = uninformed_bid(v, n)

    for _ in range(n_draws):
        rivals = rng.uniform(0.0, 1.0, size=n - 1)
        s = rival_signal(rivals, q)
        max_rival_value = float(np.max(rivals))

        opt = optimal_bid_given_signal(
            v=v,
            signal_value=s,
            bank=bank,
            bid_grid=bid_grid,
            bandwidth=bandwidth,
            min_points=min_points,
        )
        b_informed = opt["optimal_bid"]

        pi_uninformed = realized_profit(v, b_uninformed, max_rival_value, n)
        pi_informed = realized_profit(v, b_informed, max_rival_value, n)

        uninformed_profits.append(pi_uninformed)
        informed_profits.append(pi_informed)
        informed_bids.append(b_informed)
        uninformed_bids.append(b_uninformed)
        profit_diff.append(pi_informed - pi_uninformed)
        signals.append(s)

    informed_profits = np.array(informed_profits)
    uninformed_profits = np.array(uninformed_profits)
    informed_bids = np.array(informed_bids)
    uninformed_bids = np.array(uninformed_bids)
    profit_diff = np.array(profit_diff)
    signals = np.array(signals)

    return {
        "v": float(v),
        "n": n,
        "q": q,
        "n_draws": n_draws,
        "avg_informed_profit": float(np.mean(informed_profits)),
        "avg_uninformed_profit": float(np.mean(uninformed_profits)),
        "avg_voi_given_v": float(np.mean(profit_diff)),
        "std_voi_given_v": float(np.std(profit_diff)),
        "profit_diff": profit_diff,
        "informed_profits": informed_profits,
        "uninformed_profits": uninformed_profits,
        "informed_bids": informed_bids,
        "uninformed_bids": uninformed_bids,
        "signals": signals,
    }


def estimate_voi_curve(
    n: int,
    q: float,
    v_grid: np.ndarray = None,
    n_draws_per_v: int = 3000,
    bank_size: int = 200_000,
    bandwidth: float = 0.02,
    min_points: int = 2000,
    seed: int = 123,
) -> dict:
    """
    Estimate VoI(v) on a grid of bidder values.
    """
    if v_grid is None:
        v_grid = np.linspace(0.05, 0.95, 19)

    v_grid = np.asarray(v_grid, dtype=float)

    bank = generate_conditional_bank(
        n=n,
        q=q,
        n_samples=bank_size,
        seed=seed + 1,
    )

    avg_voi_by_v = []
    std_voi_by_v = []

    for i, v in enumerate(v_grid):
        res = estimate_conditional_voi(
            v=float(v),
            n=n,
            q=q,
            bank=bank,
            n_draws=n_draws_per_v,
            bandwidth=bandwidth,
            min_points=min_points,
            seed=seed + 1000 * (i + 1),
        )
        avg_voi_by_v.append(res["avg_voi_given_v"])
        std_voi_by_v.append(res["std_voi_given_v"])

    return {
        "n": n,
        "q": q,
        "v_grid": v_grid,
        "avg_voi_by_v": np.array(avg_voi_by_v),
        "std_voi_by_v": np.array(std_voi_by_v),
    }


def posted_price_revenue_curve(
    v_grid: np.ndarray,
    avg_voi_by_v: np.ndarray,
    price_grid: np.ndarray = None,
) -> dict:
    """
    Given VoI(v), construct a posted-price demand and revenue curve.

    Assumption:
    - bidder value v is Uniform[0,1]
    - bidder knows v before deciding whether to buy
    - bidder buys iff VoI(v) >= p

    Revenue here is expected revenue per eligible bidder.
    """
    v_grid = np.asarray(v_grid, dtype=float)
    avg_voi_by_v = np.asarray(avg_voi_by_v, dtype=float)

    if price_grid is None:
        vmax = float(np.max(avg_voi_by_v))
        upper = max(1.2 * vmax, 1e-4)
        price_grid = np.linspace(0.0, upper, 121)

    demand = np.array([
        np.mean(avg_voi_by_v >= p)
        for p in price_grid
    ])

    revenue = price_grid * demand
    idx = int(np.argmax(revenue))

    return {
        "price_grid": price_grid,
        "demand": demand,
        "revenue": revenue,
        "optimal_price": float(price_grid[idx]),
        "optimal_revenue": float(revenue[idx]),
        "optimal_demand": float(demand[idx]),
    }


def solve_posted_price_problem(
    n: int,
    q: float,
    v_grid: np.ndarray = None,
    n_draws_per_v: int = 3000,
    bank_size: int = 200_000,
    bandwidth: float = 0.02,
    min_points: int = 2000,
    seed: int = 123,
) -> dict:
    """
    Full helper:
    1) estimate VoI(v)
    2) compute posted-price demand and revenue curve
    """
    voi_curve = estimate_voi_curve(
        n=n,
        q=q,
        v_grid=v_grid,
        n_draws_per_v=n_draws_per_v,
        bank_size=bank_size,
        bandwidth=bandwidth,
        min_points=min_points,
        seed=seed,
    )

    pricing = posted_price_revenue_curve(
        v_grid=voi_curve["v_grid"],
        avg_voi_by_v=voi_curve["avg_voi_by_v"],
    )

    return {
        "n": n,
        "q": q,
        **voi_curve,
        **pricing,
    }