import numpy as np


def sample_private_values(n: int, low: float = 0.0, high: float = 1.0) -> np.ndarray:
    """
    Sample n i.i.d. private values from Uniform[low, high].
    """
    return np.random.uniform(low, high, size=n)


def equilibrium_bid_uniform(values: np.ndarray, n: int) -> np.ndarray:
    """
    Symmetric equilibrium bid in first-price sealed-bid auction
    with n bidders and i.i.d. Uniform[0,1] private values.

    b(v) = ((n - 1) / n) * v
    """
    if n < 2:
        raise ValueError("n must be at least 2")
    return ((n - 1) / n) * values


def run_first_price_auction(values: np.ndarray, bids: np.ndarray) -> dict:
    """
    Run one first-price auction.

    Returns:
        {
            'winner': int,
            'winning_bid': float,
            'winning_value': float,
            'payoffs': np.ndarray
        }
    """
    if len(values) != len(bids):
        raise ValueError("values and bids must have the same length")

    winner = int(np.argmax(bids))
    winning_bid = float(bids[winner])
    winning_value = float(values[winner])

    payoffs = np.zeros_like(values, dtype=float)
    payoffs[winner] = winning_value - winning_bid

    return {
        "winner": winner,
        "winning_bid": winning_bid,
        "winning_value": winning_value,
        "payoffs": payoffs,
    }


def simulate_one_equilibrium_auction(n: int, low: float = 0.0, high: float = 1.0) -> dict:
    """
    Simulate one auction where all bidders use the theoretical equilibrium bid.
    """
    values = sample_private_values(n=n, low=low, high=high)
    bids = equilibrium_bid_uniform(values, n=n)
    result = run_first_price_auction(values, bids)

    return {
        "n": n,
        "values": values,
        "bids": bids,
        **result,
    }


def expected_profit_uniform(v: float, n: int) -> float:
    """
    Theoretical expected profit for a bidder with value v in the symmetric equilibrium
    of a first-price auction with Uniform[0,1] values.

    Since b(v) = ((n-1)/n)v and win prob = v^(n-1),
    expected profit = (v - b(v)) * v^(n-1) = (v/n) * v^(n-1) = v^n / n
    """
    if not (0.0 <= v <= 1.0):
        raise ValueError("v must be in [0,1]")
    if n < 2:
        raise ValueError("n must be at least 2")

    return (v ** n) / n

def expected_profit_given_bid_uniform(v: float, b: float, n: int) -> float:
    """
    Expected profit of a bidder with value v who submits bid b,
    assuming rivals use the equilibrium strategy in a Uniform[0,1] model.

    Rivals bid beta(x) = ((n-1)/n) x.
    So bidder wins if max rival value <= b / alpha,
    where alpha = (n-1)/n.

    Win probability:
        P(win) = min(max(b / alpha, 0), 1) ** (n - 1)

    Expected profit:
        (v - b) * P(win)
    """
    if n < 2:
        raise ValueError("n must be at least 2")
    if not (0.0 <= v <= 1.0):
        raise ValueError("v must be in [0,1]")

    alpha = (n - 1) / n
    threshold = b / alpha
    threshold = min(max(threshold, 0.0), 1.0)

    win_prob = threshold ** (n - 1)
    return (v - b) * win_prob