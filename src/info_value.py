import numpy as np
from .benchmark import equilibrium_bid_uniform


def rival_signal(rival_values: np.ndarray, q: float) -> float:
    """
    q-th percentile of rival values.
    Example: q=25, 50, 75
    """
    if rival_values.ndim != 1:
        raise ValueError("rival_values must be a 1D array")
    if len(rival_values) == 0:
        raise ValueError("rival_values must not be empty")
    return float(np.percentile(rival_values, q))


def uninformed_bid(v: float, n: int) -> float:
    """
    Benchmark bid without extra information.
    """
    return float(equilibrium_bid_uniform(np.array([v]), n)[0])


def realized_profit(v: float, b: float, max_rival_value: float, n: int) -> float:
    """
    Realized profit against a realized rival profile.
    Rivals use the benchmark equilibrium bid beta(x)=((n-1)/n)x.
    """
    alpha = (n - 1) / n
    rival_max_bid = alpha * max_rival_value
    return (v - b) if b > rival_max_bid else 0.0


def generate_conditional_bank(
    n: int,
    q: float,
    n_samples: int = 200_000,
    seed: int = 123
) -> dict:
    """
    Pre-generate many rival profiles to estimate conditional win probabilities.

    Stores:
    - signal = q-th percentile of rivals
    - max_rival_value
    """
    if n < 2:
        raise ValueError("n must be at least 2")

    rng = np.random.default_rng(seed)
    rivals = rng.uniform(0.0, 1.0, size=(n_samples, n - 1))

    signals = np.percentile(rivals, q, axis=1)
    max_rivals = np.max(rivals, axis=1)

    return {
        "n": n,
        "q": q,
        "signals": signals,
        "max_rivals": max_rivals,
    }


def conditional_sample_from_bank(
    signal_value: float,
    bank: dict,
    bandwidth: float = 0.02,
    min_points: int = 2000
):
    """
    Collect rival samples with similar signal values.
    Adaptive bandwidth: if too few points, widen the band.
    """
    signals = bank["signals"]
    max_rivals = bank["max_rivals"]

    h = bandwidth
    mask = np.abs(signals - signal_value) <= h

    while np.sum(mask) < min_points and h < 0.5:
        h *= 1.5
        mask = np.abs(signals - signal_value) <= h

    return max_rivals[mask], h, int(np.sum(mask))


def optimal_bid_given_signal(
    v: float,
    signal_value: float,
    bank: dict,
    bid_grid: np.ndarray = None,
    bandwidth: float = 0.02,
    min_points: int = 2000
) -> dict:
    """
    Numerically choose the bid maximizing:
        (v - b) * P(win | signal)
    """
    n = bank["n"]

    if bid_grid is None:
        bid_grid = np.linspace(0.0, 1.0, 401)

    conditional_max_rivals, used_bandwidth, n_points = conditional_sample_from_bank(
        signal_value=signal_value,
        bank=bank,
        bandwidth=bandwidth,
        min_points=min_points,
    )

    alpha = (n - 1) / n
    thresholds = np.clip(bid_grid / alpha, 0.0, 1.0)

    sorted_max = np.sort(conditional_max_rivals)
    win_probs = np.searchsorted(sorted_max, thresholds, side="right") / len(sorted_max)

    profits = (v - bid_grid) * win_probs
    idx = int(np.argmax(profits))

    return {
        "optimal_bid": float(bid_grid[idx]),
        "max_expected_profit": float(profits[idx]),
        "win_prob_at_optimal_bid": float(win_probs[idx]),
        "used_bandwidth": float(used_bandwidth),
        "n_conditional_points": int(n_points),
    }


def simulate_information_value(
    n: int,
    q: float,
    n_auctions: int = 5000,
    bank_size: int = 200_000,
    bandwidth: float = 0.02,
    min_points: int = 2000,
    seed: int = 123
) -> dict:
    """
    Compare:
    - uninformed bidder using benchmark equilibrium bid
    - informed bidder using optimal bid conditional on observed q-th percentile

    Returns average realized profits and estimated value of information.
    """
    rng = np.random.default_rng(seed)

    bank = generate_conditional_bank(
        n=n,
        q=q,
        n_samples=bank_size,
        seed=seed + 1,
    )

    bid_grid = np.linspace(0.0, 1.0, 401)

    informed_profits = []
    uninformed_profits = []
    informed_bids = []
    uninformed_bids = []
    signals = []
    values = []

    for _ in range(n_auctions):
        v = float(rng.uniform(0.0, 1.0))
        rivals = rng.uniform(0.0, 1.0, size=n - 1)

        s = rival_signal(rivals, q)
        max_rival_value = float(np.max(rivals))

        b_uninformed = uninformed_bid(v, n)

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
        uninformed_bids.append(b_uninformed)
        informed_bids.append(b_informed)
        signals.append(s)
        values.append(v)

    informed_profits = np.array(informed_profits)
    uninformed_profits = np.array(uninformed_profits)
    informed_bids = np.array(informed_bids)
    uninformed_bids = np.array(uninformed_bids)
    signals = np.array(signals)
    values = np.array(values)

    return {
        "n": n,
        "q": q,
        "n_auctions": n_auctions,
        "avg_informed_profit": float(np.mean(informed_profits)),
        "avg_uninformed_profit": float(np.mean(uninformed_profits)),
        "avg_value_of_information": float(np.mean(informed_profits) - np.mean(uninformed_profits)),
        "informed_profits": informed_profits,
        "uninformed_profits": uninformed_profits,
        "informed_bids": informed_bids,
        "uninformed_bids": uninformed_bids,
        "signals": signals,
        "values": values,
    }