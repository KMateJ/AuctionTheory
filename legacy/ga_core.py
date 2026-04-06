import random
import numpy as np
from typing import List
from legacy.auction_env import clamp, run_random_n_auction, run_episode_wallets
from legacy.strategies import Genome, random_genome, F_ET_ONLY, F_N_AWARE, N_HAT

def evaluate_fitness(genome: Genome, population: List[Genome], p_join: float, n_auctions: int) -> float:
    """
    Fitness = average PnL across auctions when this genome wins (0 if it loses).
    Only N-aware agents observe true n; ET-only agents use N_HAT.
    """
    total = 0.0

    for _ in range(n_auctions):
        res, players = run_random_n_auction(population, p_join=p_join, min_n=2)
        n = res["n"]
        tv = res["tv"]
        signals = res["signals"]

        bids = []
        for g, (et, sigma) in zip(players, signals):
            n_obs = n if g.family == F_N_AWARE else N_HAT
            bids.append(g.bid(et, sigma, n_obs))

        winner = int(np.argmax(bids))
        pnl = tv - bids[winner]

        if players[winner] is genome:
            total += pnl

    return total / n_auctions

def tournament_select(pop: List[Genome], fits: List[float], k: int = 3) -> Genome:
    idxs = random.sample(range(len(pop)), k=k)
    best = max(idxs, key=lambda i: fits[i])
    return pop[best]

def crossover(a: Genome, b: Genome) -> Genome:
    family = a.family if random.random() < 0.5 else b.family
    p1 = a.p1 if random.random() < 0.5 else b.p1
    p2 = a.p2 if random.random() < 0.5 else b.p2
    return Genome(family, p1, p2)

def mutate(g: Genome, rate: float = 0.3) -> Genome:
    family, p1, p2 = g.family, g.p1, g.p2

    # rare family flip
    if random.random() < 0.05:
        family = random.choice([F_ET_ONLY, F_N_AWARE])

    # mutate p1 (a) for both families
    if random.random() < rate:
        p1 += random.gauss(0.0, 0.10)
    p1 = clamp(p1, 0.0, 2.0)

    if family == F_ET_ONLY:
        # ET-only doesn't use p2
        p2 = 0.0

    elif family == F_N_AWARE:
        # p2 is a THRESHOLD on the n-scale -> mutate & clamp on n-scale
        if random.random() < rate:
            p2 += random.gauss(0.0, 5.0)   # much bigger steps than 0.2
        p2 = clamp(p2, 2.0, 60.0)          # keep it meaningful vs min_n=2

    return Genome(family, p1, p2)


def evolve(pop_size=120, generations=60, p_join=0.10, eval_auctions=800, elite_frac=0.1, seed=42):
    random.seed(seed)
    np.random.seed(seed)

    pop = [random_genome() for _ in range(pop_size)]
    history = {"best_fit": [], "avg_fit": [], "best_family": [], "family_counts": [],
           "best_a": [], "best_g": []}


    for gen in range(generations):
        fits = [
            evaluate_fitness_longrun(
                g, pop,
                p_join=p_join,
                episode_T=200,
                n_episodes=30,
                init_wallet=1000.0,
                bankrupt_penalty=5.0,
                seed=seed + gen 
            )
            for g in pop
        ]

        ranked = sorted(zip(pop, fits), key=lambda x: x[1], reverse=True)
        pop, fits = map(list, zip(*ranked))

        best = pop[0]
        best_fit = fits[0]
        avg_fit = float(np.mean(fits))

        fams = [g.family for g in pop]
        counts = {f: fams.count(f) for f in set(fams)}

        history["best_fit"].append(best_fit)
        history["avg_fit"].append(avg_fit)
        history["best_family"].append(best.family)
        history["family_counts"].append(counts)
        history["best_a"].append(best.p1)
        history["best_g"].append(best.p2)

        print(f"Gen {gen:02d} | best_fit={best_fit: .4f} avg_fit={avg_fit: .4f} | best_family={best.family}")

        elite_n = max(1, int(pop_size * elite_frac))
        new_pop = pop[:elite_n]

        while len(new_pop) < pop_size:
            p1 = tournament_select(pop, fits, k=3)
            p2 = tournament_select(pop, fits, k=3)
            child = mutate(crossover(p1, p2), rate=0.3)
            new_pop.append(child)

        pop = new_pop

    final_fits = [
        evaluate_fitness_longrun(
            g, pop,
            p_join=p_join,
            episode_T=400,
            n_episodes=50,
            init_wallet=1000.0,
            bankrupt_penalty=5.0,
            seed=seed + 999
        )
        for g in pop
    ]

    best_i = int(np.argmax(final_fits))
    return pop[best_i], pop, history

def evaluate_value_of_n_info(population: List[Genome], p_join: float, n_auctions: int = 10000, seed: int = 0):
    """
    Estimates average PnL per auction participation for each family in a mixed population.
    Returns (avg_pnl_n_aware, avg_pnl_et_only, value = difference)
    """
    random.seed(seed); np.random.seed(seed)

    pnl_sum = {F_N_AWARE: 0.0, F_ET_ONLY: 0.0}
    win_count = {F_N_AWARE: 0,   F_ET_ONLY: 0}

    for _ in range(n_auctions):
        res, players = run_random_n_auction(population, p_join=p_join, min_n=2)
        n = res["n"]
        tv = res["tv"]
        signals = res["signals"]

        bids = []
        for g, (et, sigma) in zip(players, signals):
            n_obs = n if g.family == F_N_AWARE else N_HAT
            bids.append(g.bid(et, sigma, n_obs))

        winner = int(np.argmax(bids))
        pnl = tv - bids[winner]
        fam = players[winner].family

        pnl_sum[fam] += pnl
        win_count[fam] += 1

    avg_win_pnl_n = pnl_sum[F_N_AWARE] / max(win_count[F_N_AWARE], 1)
    avg_win_pnl_e = pnl_sum[F_ET_ONLY] / max(win_count[F_ET_ONLY], 1)

    # if you prefer "per auction participation", we can compute that too — but this is already informative
    return avg_win_pnl_n, avg_win_pnl_e, (avg_win_pnl_n - avg_win_pnl_e)

def evaluate_fitness_longrun(
    genome: Genome,
    population: List[Genome],
    p_join: float,
    episode_T: int = 200,
    n_episodes: int = 30,
    init_wallet: float = 1000.0,
    bankrupt_penalty: float = 5.0,
    seed: int = 0,
) -> float:
    """
    Long-run fitness: expected log(final_wallet) with bankruptcy penalty.

    Key point:
      - N-aware sees true n
      - ET-only uses N_HAT
    """
    # use object identity, not equality (dataclass eq could collide)
    gid = id(genome)

    scores = []
    bankrupts = 0

    for e in range(n_episodes):
        # fresh wallets per episode
        # We'll run our own loop here so we can control n_obs per family.
        # (We reuse auction_env's tv+signals logic.)
        import random
        import numpy as np
        from legacy.auction_env import sample_tv, generate_signals

        rng_seed = seed + 10_000 * e
        random.seed(rng_seed)
        np.random.seed(rng_seed)

        wallets = {id(g): float(init_wallet) for g in population}
        bankrupt_ids = set()

        for t in range(episode_T):
            alive = [g for g in population if wallets[id(g)] > 0.0]
            if len(alive) < 2:
                break

            players = [g for g in alive if random.random() < p_join]
            if len(players) < 2:
                players = random.sample(alive, k=2)

            n = len(players)
            tv = sample_tv()
            signals = generate_signals(tv, n)

            bids = []
            for g, (et, sigma) in zip(players, signals):
                n_obs = n if g.family == F_N_AWARE else N_HAT
                b = g.bid(et, sigma, n_obs)
                b = clamp(b, 0.0, 200.0)
                b = min(b, wallets[id(g)])
                bids.append(b)

            winner_i = int(np.argmax(bids))
            winner = players[winner_i]
            pnl = tv - bids[winner_i]
            wallets[id(winner)] += pnl

            if wallets[id(winner)] <= 0.0:
                wallets[id(winner)] = 0.0
                bankrupt_ids.add(id(winner))

        final_w = wallets.get(gid, 0.0)
        if gid in bankrupt_ids or final_w <= 0.0:
            bankrupts += 1

        # log utility for long-run growth; +1 to avoid log(0)
        import math
        scores.append(math.log(final_w + 1.0))

    bankrupt_rate = bankrupts / max(n_episodes, 1)
    return float(np.mean(scores)) - bankrupt_penalty * bankrupt_rate
