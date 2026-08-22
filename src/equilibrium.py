import numpy as np

from .info_value import (
    generate_conditional_bank,
    optimal_bid_given_signal,
    uninformed_bid,
)


def _percentile_of_others(values: np.ndarray, idx: int, q: float) -> float:
    """q-th percentile of every value except position idx."""
    others = np.delete(values, idx)
    return float(np.percentile(others, q))


def simulate_voi_at_mu(
    n: int,
    q: float,
    mu: float,
    bank: dict,
    n_auctions: int = 1500,
    bandwidth: float = 0.02,
    min_points: int = 1500,
    seed: int = 123,
) -> dict:
    """
    Value of information to one designated bidder when each *rival* is independently
    informed with probability mu.

    Approximation (stated explicitly): the informed strategy is held at the
    best-response-to-benchmark bid from `optimal_bid_given_signal`. Only participation
    (who buys) is varied through mu; the bidding strategy itself is not re-equilibrated.
    This isolates the congestion externality — more informed rivals bidding sharper —
    without the harder joint strategy/participation fixed point.

    An informed bidder observes the q-th percentile of the *other* n-1 values and bids
    optimally; an uninformed bidder plays the benchmark bid.

    Returns VoI(mu) and, for the prisoner's-dilemma check, average per-bidder gross
    profit in the whole field when the designated bidder is informed and when uninformed.
    """
    if n < 2:
        raise ValueError("n must be at least 2")
    if not (0.0 <= mu <= 1.0):
        raise ValueError("mu must be in [0,1]")

    rng = np.random.default_rng(seed)
    alpha = (n - 1) / n
    bid_grid = np.linspace(0.0, 1.0, 401)

    informed_profit = np.empty(n_auctions)
    uninformed_profit = np.empty(n_auctions)
    # average gross profit across all n bidders, conditional on designated bidder's role
    field_profit_when_informed = np.empty(n_auctions)
    field_profit_when_uninformed = np.empty(n_auctions)

    for t in range(n_auctions):
        values = rng.uniform(0.0, 1.0, size=n)
        v = float(values[0])  # designated bidder is index 0

        # which rivals are informed this auction
        rival_informed = rng.uniform(0.0, 1.0, size=n - 1) < mu

        # rival bids (identical across the two designated-bidder scenarios)
        rival_bids = np.empty(n - 1)
        for j in range(n - 1):
            vj = float(values[j + 1])
            if rival_informed[j]:
                sj = _percentile_of_others(values, j + 1, q)
                opt = optimal_bid_given_signal(
                    v=vj,
                    signal_value=sj,
                    bank=bank,
                    bid_grid=bid_grid,
                    bandwidth=bandwidth,
                    min_points=min_points,
                )
                rival_bids[j] = opt["optimal_bid"]
            else:
                rival_bids[j] = alpha * vj
        max_rival_bid = float(np.max(rival_bids))

        # designated bidder: uninformed benchmark bid
        b_unn = uninformed_bid(v, n)

        # designated bidder: informed optimal bid
        s0 = _percentile_of_others(values, 0, q)
        opt0 = optimal_bid_given_signal(
            v=v,
            signal_value=s0,
            bank=bank,
            bid_grid=bid_grid,
            bandwidth=bandwidth,
            min_points=min_points,
        )
        b_inf = opt0["optimal_bid"]

        pi_unn = (v - b_unn) if b_unn > max_rival_bid else 0.0
        pi_inf = (v - b_inf) if b_inf > max_rival_bid else 0.0
        uninformed_profit[t] = pi_unn
        informed_profit[t] = pi_inf

        # field profit: sum of all bidders' gross profits / n (single winner takes v-b)
        # designated informed scenario
        all_bids_inf = np.concatenate(([b_inf], rival_bids))
        w = int(np.argmax(all_bids_inf))
        field_profit_when_informed[t] = (values[w] - all_bids_inf[w]) / n

        all_bids_unn = np.concatenate(([b_unn], rival_bids))
        w = int(np.argmax(all_bids_unn))
        field_profit_when_uninformed[t] = (values[w] - all_bids_unn[w]) / n

    voi = float(np.mean(informed_profit - uninformed_profit))
    return {
        "n": n,
        "q": q,
        "mu": mu,
        "n_auctions": n_auctions,
        "voi": voi,
        "voi_std": float(np.std(informed_profit - uninformed_profit)),
        "avg_informed_profit": float(np.mean(informed_profit)),
        "avg_uninformed_profit": float(np.mean(uninformed_profit)),
        "avg_field_profit_designated_informed": float(np.mean(field_profit_when_informed)),
        "avg_field_profit_designated_uninformed": float(np.mean(field_profit_when_uninformed)),
    }


def voi_curve_over_mu(
    n: int,
    q: float,
    mu_grid: np.ndarray,
    n_auctions: int = 1500,
    bank_size: int = 100_000,
    bandwidth: float = 0.02,
    min_points: int = 1500,
    seed: int = 123,
    common_random: bool = True,
) -> dict:
    """
    VoI(mu) over a grid of rival-informed probabilities.

    With common_random=True every mu point uses the same auction draws, so the informed
    set is nested and monotone across mu (common random numbers). This removes cross-mu
    sampling noise and exposes the trend in VoI(mu) cleanly.
    """
    bank = generate_conditional_bank(n=n, q=q, n_samples=bank_size, seed=seed + 1)

    mu_grid = np.asarray(mu_grid, dtype=float)
    voi = []
    voi_std = []
    field_informed = []
    field_uninformed = []

    for i, mu in enumerate(mu_grid):
        point_seed = seed + 7 if common_random else seed + 1000 * (i + 1)
        res = simulate_voi_at_mu(
            n=n,
            q=q,
            mu=float(mu),
            bank=bank,
            n_auctions=n_auctions,
            bandwidth=bandwidth,
            min_points=min_points,
            seed=point_seed,
        )
        voi.append(res["voi"])
        voi_std.append(res["voi_std"] / np.sqrt(n_auctions))
        field_informed.append(res["avg_field_profit_designated_informed"])
        field_uninformed.append(res["avg_field_profit_designated_uninformed"])

    return {
        "n": n,
        "q": q,
        "mu_grid": mu_grid,
        "voi": np.array(voi),
        "voi_stderr": np.array(voi_std),
        "field_profit_designated_informed": np.array(field_informed),
        "field_profit_designated_uninformed": np.array(field_uninformed),
    }


def solve_purchase_equilibrium(
    mu_grid: np.ndarray,
    voi: np.ndarray,
    price: float,
) -> dict:
    """
    Find the participation fixed point mu* where VoI(mu*) = price, by linear
    interpolation of the (decreasing) VoI(mu) curve.

    Returns:
        mu_star     : equilibrium purchase probability, or a boundary case
        regime       : 'all_buy', 'none_buy', or 'interior'
    """
    mu_grid = np.asarray(mu_grid, dtype=float)
    voi = np.asarray(voi, dtype=float)

    # VoI is expected to be decreasing in mu; net incentive g(mu) = VoI(mu) - price
    g = voi - price

    if g[0] <= 0:
        return {"mu_star": 0.0, "regime": "none_buy", "price": price}
    if g[-1] >= 0:
        return {"mu_star": 1.0, "regime": "all_buy", "price": price}

    # find first sign change of g and interpolate
    for i in range(len(mu_grid) - 1):
        if g[i] > 0 and g[i + 1] <= 0:
            m0, m1 = mu_grid[i], mu_grid[i + 1]
            g0, g1 = g[i], g[i + 1]
            mu_star = m0 + (0.0 - g0) * (m1 - m0) / (g1 - g0)
            return {"mu_star": float(mu_star), "regime": "interior", "price": price}

    return {"mu_star": float("nan"), "regime": "unresolved", "price": price}
