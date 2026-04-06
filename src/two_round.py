import numpy as np

from .info_value import (
    generate_conditional_bank,
    optimal_bid_given_signal,
    uninformed_bid,
)


def interpolate_voi(v: float, v_grid: np.ndarray, avg_voi_by_v: np.ndarray) -> float:
    """
    Interpolate the estimated conditional value of information VoI(v).
    """
    return float(np.interp(v, v_grid, avg_voi_by_v))


def round1_bid_signal_from_rivals(rival_values: np.ndarray, n: int, q: float) -> float:
    """
    q-th percentile of rival first-round bids.

    In the benchmark model, first-round bids are:
        b(v) = alpha * v, alpha = (n-1)/n
    """
    alpha = (n - 1) / n
    rival_round1_bids = alpha * rival_values
    return float(np.percentile(rival_round1_bids, q))


def simulate_one_two_round_auction(
    n: int,
    q: float,
    price: float,
    v_grid: np.ndarray,
    avg_voi_by_v: np.ndarray,
    bank: dict,
    bandwidth: float = 0.02,
    min_points: int = 2000,
    seed: int = 123,
) -> dict:
    """
    Simulate one two-round auction with one potentially informed bidder.

    Timing:
    1) bidder observes own value v
    2) all bidders submit round-1 benchmark bids
    3) designated bidder decides whether to buy information at posted price
    4) if buys, bidder sees q-th percentile of rival round-1 bids
    5) bidder can revise bid in round 2; rivals keep their round-1 bids
    6) final allocation uses the round-2 bid of the designated bidder and the
       unchanged rival bids

    The designated bidder buys iff estimated VoI(v) >= price.
    """
    if n < 2:
        raise ValueError("n must be at least 2")

    rng = np.random.default_rng(seed)

    alpha = (n - 1) / n

    v = float(rng.uniform(0.0, 1.0))
    rivals = rng.uniform(0.0, 1.0, size=n - 1)

    # round-1 bids
    baseline_bid = uninformed_bid(v, n)
    rival_round1_bids = alpha * rivals
    max_rival_bid = float(np.max(rival_round1_bids))

    # baseline one-round benchmark outcome
    baseline_win = baseline_bid > max_rival_bid
    baseline_profit = (v - baseline_bid) if baseline_win else 0.0

    # purchase decision based on conditional VoI(v)
    voi_v = interpolate_voi(v, v_grid, avg_voi_by_v)
    buy = bool(voi_v >= price)

    if buy:
        signal_bid = round1_bid_signal_from_rivals(rivals, n, q)

        # convert bid-signal back to equivalent value-signal
        signal_value = signal_bid / alpha

        opt = optimal_bid_given_signal(
            v=v,
            signal_value=signal_value,
            bank=bank,
            bid_grid=np.linspace(0.0, 1.0, 401),
            bandwidth=bandwidth,
            min_points=min_points,
        )
        final_bid = opt["optimal_bid"]
    else:
        signal_bid = np.nan
        signal_value = np.nan
        final_bid = baseline_bid

    final_win = final_bid > max_rival_bid
    final_gross_profit = (v - final_bid) if final_win else 0.0
    seller_revenue = price if buy else 0.0
    final_net_profit = final_gross_profit - seller_revenue

    return {
        "n": n,
        "q": q,
        "price": price,
        "v": v,
        "buy": buy,
        "voi_v": voi_v,
        "signal_bid": signal_bid,
        "signal_value": signal_value,
        "baseline_bid": baseline_bid,
        "final_bid": final_bid,
        "max_rival_bid": max_rival_bid,
        "baseline_profit": baseline_profit,
        "final_gross_profit": final_gross_profit,
        "final_net_profit": final_net_profit,
        "seller_revenue": seller_revenue,
        "baseline_win": baseline_win,
        "final_win": final_win,
    }


def simulate_many_two_round_auctions(
    n: int,
    q: float,
    price: float,
    v_grid: np.ndarray,
    avg_voi_by_v: np.ndarray,
    n_auctions: int = 5000,
    bank_size: int = 200_000,
    bandwidth: float = 0.02,
    min_points: int = 2000,
    seed: int = 123,
) -> dict:
    """
    Simulate many two-round auctions for a fixed information product q and price.
    """
    bank = generate_conditional_bank(
        n=n,
        q=q,
        n_samples=bank_size,
        seed=seed + 1,
    )

    rows = []
    for t in range(n_auctions):
        row = simulate_one_two_round_auction(
            n=n,
            q=q,
            price=price,
            v_grid=v_grid,
            avg_voi_by_v=avg_voi_by_v,
            bank=bank,
            bandwidth=bandwidth,
            min_points=min_points,
            seed=seed + 1000 + t,
        )
        rows.append(row)

    buy = np.array([r["buy"] for r in rows], dtype=float)
    baseline_profit = np.array([r["baseline_profit"] for r in rows], dtype=float)
    final_gross_profit = np.array([r["final_gross_profit"] for r in rows], dtype=float)
    final_net_profit = np.array([r["final_net_profit"] for r in rows], dtype=float)
    seller_revenue = np.array([r["seller_revenue"] for r in rows], dtype=float)
    baseline_bid = np.array([r["baseline_bid"] for r in rows], dtype=float)
    final_bid = np.array([r["final_bid"] for r in rows], dtype=float)
    values = np.array([r["v"] for r in rows], dtype=float)
    voi_v = np.array([r["voi_v"] for r in rows], dtype=float)

    return {
        "n": n,
        "q": q,
        "price": price,
        "n_auctions": n_auctions,
        "purchase_rate": float(np.mean(buy)),
        "avg_baseline_profit": float(np.mean(baseline_profit)),
        "avg_final_gross_profit": float(np.mean(final_gross_profit)),
        "avg_final_net_profit": float(np.mean(final_net_profit)),
        "avg_seller_revenue": float(np.mean(seller_revenue)),
        "avg_buyer_net_gain_vs_baseline": float(np.mean(final_net_profit - baseline_profit)),
        "values": values,
        "voi_v": voi_v,
        "buy": buy,
        "baseline_bid": baseline_bid,
        "final_bid": final_bid,
        "baseline_profit": baseline_profit,
        "final_gross_profit": final_gross_profit,
        "final_net_profit": final_net_profit,
        "seller_revenue": seller_revenue,
        "rows": rows,
    }


def simulate_price_grid_two_round(
    n: int,
    q: float,
    v_grid: np.ndarray,
    avg_voi_by_v: np.ndarray,
    price_grid: np.ndarray,
    n_auctions: int = 4000,
    bank_size: int = 200_000,
    bandwidth: float = 0.02,
    min_points: int = 2000,
    seed: int = 123,
) -> dict:
    """
    Evaluate the two-round mechanism on a grid of information prices.
    """
    purchase_rates = []
    seller_revenues = []
    buyer_net_gains = []

    for i, p in enumerate(price_grid):
        res = simulate_many_two_round_auctions(
            n=n,
            q=q,
            price=float(p),
            v_grid=v_grid,
            avg_voi_by_v=avg_voi_by_v,
            n_auctions=n_auctions,
            bank_size=bank_size,
            bandwidth=bandwidth,
            min_points=min_points,
            seed=seed + 5000 * (i + 1),
        )
        purchase_rates.append(res["purchase_rate"])
        seller_revenues.append(res["avg_seller_revenue"])
        buyer_net_gains.append(res["avg_buyer_net_gain_vs_baseline"])

    purchase_rates = np.array(purchase_rates)
    seller_revenues = np.array(seller_revenues)
    buyer_net_gains = np.array(buyer_net_gains)

    idx = int(np.argmax(seller_revenues))

    return {
        "n": n,
        "q": q,
        "price_grid": np.asarray(price_grid, dtype=float),
        "purchase_rates": purchase_rates,
        "seller_revenues": seller_revenues,
        "buyer_net_gains": buyer_net_gains,
        "optimal_price": float(price_grid[idx]),
        "optimal_seller_revenue": float(seller_revenues[idx]),
        "purchase_rate_at_optimal_price": float(purchase_rates[idx]),
        "buyer_net_gain_at_optimal_price": float(buyer_net_gains[idx]),
    }