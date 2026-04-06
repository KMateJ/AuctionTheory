import random, math
from dataclasses import dataclass
from legacy.auction_env import clamp, Bidder

# Family IDs
F_ET_ONLY = 0     # bid = a*ET
F_N_AWARE = 1     # bid = a*ET - g*log(n_obs)

# what uninformed agents assume about n (used outside the Genome in ga_core)
N_HAT = 10

@dataclass
class Genome(Bidder):
    family: int
    p1: float        # a
    p2: float = 0.0  # g

    def bid(self, et: float, sigma: float, n_obs: int) -> float:
        # sigma is ignored in this experiment on purpose
        if self.family == F_ET_ONLY:
            a = self.p1
            val = a * et

        elif self.family == F_N_AWARE:
            a, g = self.p1, self.p2
            val = a * et if n_obs < g else 0.0
        else:
            val = 0.0

        return clamp(val, 0.0, 200.0)

def random_genome() -> Genome:
    fam = random.choice([F_ET_ONLY, F_N_AWARE])

    if fam == F_ET_ONLY:
        return Genome(fam, p1=random.uniform(0.2, 1.2), p2=0.0)


    # N-aware: needs both a and g
    return Genome(fam, p1=random.uniform(0.2, 1.2), p2=random.uniform(2, 60))
