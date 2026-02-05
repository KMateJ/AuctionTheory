import random
import math
from dataclasses import dataclass
from typing import List, Tuple, Dict, Callable, Optional
import numpy as np
from typing import Optional


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x

# ---------- Value + signals ----------

def sample_tv() -> float:
    return random.uniform(0.0, 100.0)

def sample_confidence_level() -> str:
    return random.choice(["high", "med", "low"])

def sigma_from_confidence(level: str, et: float) -> float:
    z_80 = 1.281551565545
    if level == "high":
        p = 0.05
    elif level == "med":
        p = 0.10
    else:
        p = 0.20
    w = p * max(abs(et), 1e-6)
    return max(w / z_80, 1e-6)

def generate_signals(tv: float, n_bidders: int) -> List[Tuple[float, float]]:
    out = []
    for _ in range(n_bidders):
        level = sample_confidence_level()
        et0 = tv + random.gauss(0.0, 10.0)
        sigma = sigma_from_confidence(level, et0)
        et = tv + random.gauss(0.0, sigma)
        out.append((et, sigma))
    return out

# ---------- Auction ----------

def run_first_price_auction(
    bidders: List["Bidder"],
    n_bidders: int,
) -> Dict:
    tv = sample_tv()
    signals = generate_signals(tv, n_bidders)

    bids = [b.bid(et, sig, n_bidders) for b, (et, sig) in zip(bidders, signals)]
    winner = int(np.argmax(bids))
    winning_bid = bids[winner]
    pnl = tv - winning_bid

    return {"tv": tv, "signals": signals, "bids": bids, "winner": winner, "pnl": pnl}

# ---------- Interface ----------

class Bidder:
    """
    Strategy interface:
    bid(et, sigma, n) -> bid
    """
    def bid(self, et: float, sigma: float, n: int) -> float:
        raise NotImplementedError

def sample_participants(population, p_join: float, min_n: int = 2):
    """
    Randomly selects active participants from a larger pool.
    Each agent joins independently with probability p_join.
    Ensures at least min_n participants.
    """
    active = [g for g in population if random.random() < p_join]
    if len(active) < min_n:
        active = random.sample(population, k=min_n)
    return active

def run_random_n_auction(population, p_join: float = 0.10, min_n: int = 2):
    """
    Runs one auction where the number of bidders n is random.
    Returns the same dict as run_first_price_auction, plus 'n'.
    """
    players = sample_participants(population, p_join=p_join, min_n=min_n)
    n = len(players)
    res = run_first_price_auction(players, n_bidders=n)
    res["n"] = n
    return res, players