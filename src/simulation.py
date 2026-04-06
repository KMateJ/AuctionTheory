import numpy as np
from .benchmark import simulate_one_equilibrium_auction


def simulate_many_auctions(n: int, n_sim: int = 10000) -> dict:
    """
    Simulate many equilibrium auctions and collect summary statistics.
    """
    winning_bids = []
    winning_values = []
    winner_payoffs = []

    for _ in range(n_sim):
        res = simulate_one_equilibrium_auction(n=n)
        winning_bids.append(res["winning_bid"])
        winning_values.append(res["winning_value"])
        winner_payoffs.append(res["payoffs"][res["winner"]])

    winning_bids = np.array(winning_bids)
    winning_values = np.array(winning_values)
    winner_payoffs = np.array(winner_payoffs)

    return {
        "n": n,
        "n_sim": n_sim,
        "avg_winning_bid": float(np.mean(winning_bids)),
        "avg_winning_value": float(np.mean(winning_values)),
        "avg_winner_payoff": float(np.mean(winner_payoffs)),
        "winning_bids": winning_bids,
        "winning_values": winning_values,
        "winner_payoffs": winner_payoffs,
    }