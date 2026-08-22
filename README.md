# Auction Theory: The Value and Pricing of Information in First-Price Auctions

## Research question

In a first-price sealed-bid auction, how much is it worth to a bidder to learn something
about their rivals — and can a seller profitably package and sell that information?

This project builds the answer up in deliberate stages, each one a self-contained
claim that the next stage relies on:

1. **Benchmark** — establish the standard no-information equilibrium and validate it.
2. **Value** — prove that, in itself, information about rivals has strictly positive value.
3. **Price** — show a monopolist seller can extract that value with a posted price.
4. **Mechanism** — realize that price in a concrete two-round auction mechanism.
5. **Comparative statics** — show how the value of information depends on competition.
6. **(Open) Equilibrium** — ask whether buying information is a game-theoretic best response.

## Model

- First-price sealed-bid auction, `n` bidders, i.i.d. private values `v ~ Uniform[0,1]`.
- Symmetric benchmark equilibrium bid: `β(v) = ((n-1)/n) · v`, expected profit `vⁿ / n`.
- The **information product** is a signal about the competition: the **q-th percentile of
  rival values** (`q = 25, 50, 75`), i.e. a low / median / high summary of the field.
- Value of information is measured as a **unilateral deviation gain**: one bidder may buy
  the signal and bid optimally, while all rivals play the benchmark. This isolates the
  value of information as a clean, unconfounded quantity.

## Project structure

```
src/
  benchmark.py    # equilibrium bid, first-price auction, theoretical profit
  simulation.py   # Monte Carlo over many benchmark auctions
  info_value.py   # conditional-win-probability bank, optimal informed bid, VoI
  pricing.py      # VoI(v) curve, posted-price demand and revenue
  two_round.py    # two-round mechanism: buy info between rounds, revise bid

notebooks/
  0setup.ipynb                          # environment / shared imports (stub)
  1basic_first_price_model.ipynb        # Stage 1: benchmark
  2theory_check_uniform.ipynb           # Stage 1: numerical vs closed-form validation
  3value_of_information_q25_q50_q75.ipynb  # Stage 2: value of information (+ robustness)
  4information_pricing.ipynb            # Stage 3: seller's posted-price problem
  5two_round_mechanism.ipynb           # Stage 4: two-round mechanism
  6value_of_information_vs_n.ipynb      # Stage 5: VoI vs number of bidders

legacy/                                # earlier genetic-algorithm exploration (superseded)
```

## Method

The value of information is estimated by Monte Carlo. A pre-generated **bank** of rival
profiles lets us estimate the conditional win probability `P(win | signal)` via an
adaptive-bandwidth kernel over the signal. The informed bidder chooses the bid maximizing
`(v − b) · P(win | signal)`; the value of information is the average profit gap versus the
uninformed benchmark bid.

## Findings

### Stage 1 — Benchmark (notebooks 1–2)
The numerical best-response optimum reproduces the closed-form equilibrium bid
`β(v) = ((n-1)/n) v`. The simulation harness is validated against theory.

### Stage 2 — Information has strictly positive value (notebook 3)
For a single bidder facing benchmark rivals, buying a rival signal yields strictly
positive value. At `n = 4`:

| Product | Value of information |
|---------|---------------------:|
| q=25    | ≈ 0.0044 |
| q=50    | ≈ 0.0058 |
| q=75    | ≈ 0.0186 |

The estimate is **stable** as the kernel sharpens (`bandwidth → 0`) and the sample grows
(`bank_size → large`), so it is not a smoothing artifact. Magnitude is ordered by
informativeness about competition: `VoI(q=25) < VoI(q=50) < VoI(q=75)`. Knowing that
rivals are strong (high percentile) is worth the most, because mis-bidding under the
uninformed benchmark is most costly there.

### Stage 3 — A seller can price the information (notebook 4)
Treating value `v` as private and letting a bidder buy iff `VoI(v) ≥ p`, a monopolist's
revenue-maximizing posted price earns strictly positive revenue for every product. At
`n = 4`:

| Product | Optimal price | Optimal revenue | Buy rate |
|---------|--------------:|----------------:|---------:|
| q=25    | 0.015 | 0.0031 | 21% |
| q=50    | 0.017 | 0.0046 | 26% |
| q=75    | **0.048** | **0.0101** | 21% |

`VoI(v)` is convex and back-loaded: information is near-worthless for low-value bidders
and rises steeply above `v ≈ 0.6`. The q=75 product both commands a ~3× higher price and
earns ~3× more revenue.

### Stage 4 — A mechanism that realizes the price (notebook 5)
A two-round auction (round-1 benchmark bids, optional purchase of the q-th percentile of
rival round-1 bids, then a revised round-2 bid) reproduces the static posted-price
optimum from Stage 3:

| Product | Two-round optimal price / revenue | Static optimal price / revenue |
|---------|----------------------------------:|-------------------------------:|
| q=25    | 0.016 / 0.0030 | 0.015 / 0.0031 |
| q=50    | 0.016 / 0.0041 | 0.017 / 0.0046 |
| q=75    | 0.048 / 0.0098 | 0.046 / 0.0097 |

Two independent methods agreeing on the optimum is a validity check on the whole pipeline.
Buyers always weakly gain versus baseline (individual rationality holds), and revenue
drops off a cliff once the price exceeds the maximum `VoI(v)`.

### Stage 5 — Information is a thin-market phenomenon (notebook 6)
Sweeping the number of bidders shows the value of information **collapses as competition
intensifies** — roughly 200× from `n = 2` to `n = 12`:

| n  | q=25 | q=50 | q=75 |
|----|-----:|-----:|-----:|
| 2  | 0.1171 | 0.1171 | 0.1171 |
| 3  | 0.0206 | 0.0356 | 0.0556 |
| 4  | 0.0044 | 0.0058 | 0.0186 |
| 6  | 0.0010 | 0.0018 | 0.0050 |
| 8  | 0.0008 | 0.0013 | 0.0032 |
| 12 | 0.0001 | 0.0002 | 0.0006 |

The decay survives normalizing by benchmark surplus `1/(n(n+1))`, so information genuinely
matters less per unit of available profit as competition rises. At `n = 2` all three
products coincide exactly (with a single rival, every percentile of one value is that
value); the q=75 premium **fans out** only as more rivals appear to summarize.

## Headline story

> Information about competitors has strictly positive value; a monopolist can price and
> extract it; a simple two-round mechanism realizes that price; and the value is greatest
> in **thin markets**, decaying rapidly with competition while the premium for
> "strong-rival" signals widens with `n`.

## Open question — is buying information a game-theoretic best response? (Stage 6)

All results above measure a **unilateral deviation gain**: the value of buying information
while rivals stay uninformed (`μ = 0`). The equilibrium question is whether buying survives
once rivals also respond:

- **Rivals react → information is worth less.** In equilibrium, rival bids already reflect
  information, so the current numbers are an **upper bound** on VoI.
- **Purchase is a fixed point.** The equilibrium purchase probability `μ*` solves
  `VoI(μ*) = price`. Because VoI falls as more rivals buy, this is self-limiting.
- **Possible prisoner's dilemma.** Information may be privately valuable but collectively
  harmful: if all buy, bids rise and surplus flows to the seller of the good, potentially
  leaving every bidder worse off than the no-information benchmark.

Planned test (simulation-tractable, covert-purchase variant first): parameterize rivals as
informed with probability `μ`, compute `VoI(μ)`, solve for the fixed point `μ*`, and
compare every bidder's equilibrium profit against the no-information benchmark.

Reference point: Persico (2000), "Information Acquisition in Auctions," *Econometrica*.

## How to run

Each notebook is self-contained and prepends the project root to `sys.path`. Open a
notebook under `notebooks/` and run cells top to bottom. Later stages (VoI, pricing,
two-round, VoI-vs-n) run Monte Carlo sweeps and can take several minutes per notebook.

Requirements: `numpy`, `matplotlib` (and a Jupyter kernel).
