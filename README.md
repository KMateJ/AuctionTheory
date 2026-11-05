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
6. **Equilibrium** — show whether buying information is a game-theoretic best response,
   and who gains when the whole field becomes informed.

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
  equilibrium.py  # VoI as a function of the share of informed rivals; participation fixed point
  strategy_equilibrium.py  # (in progress) uninformed best response against a mixed field
  two_stage.py    # two-stage elimination auction with a revision band: exact field, solver, simulation, VoI under the band
  own_value_info.py  # costly information about own value: closed-form one-shot, dual-averaging two-stage solver, simulation
  plotstyle.py    # shared matplotlib style (fixed product colours, one-hue ordinal ramps, reference lines)

notebooks/
  0setup.ipynb                          # environment / shared imports (stub)
  1basic_first_price_model.ipynb        # Stage 1: benchmark
  2theory_check_uniform.ipynb           # Stage 1: numerical vs closed-form validation
  3value_of_information_q25_q50_q75.ipynb  # Stage 2: value of information (+ robustness)
  4information_pricing.ipynb            # Stage 3: seller's posted-price problem
  5two_round_mechanism.ipynb           # Stage 4: two-round mechanism
  6value_of_information_vs_n.ipynb      # Stage 5: VoI vs number of bidders
  7information_equilibrium.ipynb        # Stage 6: equilibrium — is buying a best response?
  8two_stage_elimination.ipynb          # Stage 7: two-stage elimination mechanism (neutrality) + VoI under the band
  9band_position_and_pricing.ipynb      # Stage 7b (exploratory): round-1 positioning, demand and pricing of rival information under the band
  10own_value_information.ipynb         # Stage 8: costly information about own value, one-shot vs two-stage, with and without the band

docs/
  model.md            # Step 1 formalisation of the one-shot game with endogenous information
  two_stage_model.md  # the multi-round mechanism: timing, payoffs, Proposition 1, research agenda
  own_value_model.md  # direction A: costly own-value information in the mechanism; solution methods; round-1 result
references.bib        # bibliography (entries marked VERIFY must be checked)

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

### Stage 6 — Buying is a best response, and bidders (not the auctioneer) gain (notebook 7)

Letting each rival be independently informed with probability `μ` (informed strategy held
at best-response-to-benchmark; only participation varied) gives three results at `n = 4`:

- **Buying never unravels.** VoI stays strictly positive at every `μ`. Buying is always a
  positive-value best response; there is no collapse to zero.
- **Congestion bites only for the strong-rival product.** VoI(q=75) erodes ~31% as the
  field becomes informed (0.019 → 0.013), producing a genuine interior participation fixed
  point (`μ* ≈ 0.65` at an illustrative price). VoI(q=25) and VoI(q=50) are essentially
  flat in `μ` — no congestion, all-or-nothing participation.
- **Not a prisoner's dilemma — the opposite.** Average per-bidder surplus *rises*
  monotonically as the field becomes informed (≈ 0.050 → 0.060–0.062) for all products.
  In independent private values, more informed bidders shade sharper and collectively
  extract surplus **from the auctioneer**, not from each other. Information transfers
  surplus from the seller of the good to the bidders.

**Caveat / next refinement:** these VoI(μ) curves average over all bidder values `v`. The
monopoly prices from Stage 3 target the high-`v` tail, so a fully correct participation
model makes the buy decision depend on `v`; and the informed *strategy* itself is not yet
re-equilibrated (only participation is). Both are natural next steps.

### Stage 7 — The supervisor's multi-round mechanism is revenue-neutral; the band reshapes the value of information (notebook 8)

The thesis frame is now a genuine multi-round mechanism (`docs/two_stage_model.md`,
`src/two_stage.py`): everyone knows the top `alpha` share of round-1 bids advance, survivors
must re-bid within `±delta` of their round-1 bid, highest round-2 bid wins at its bid.

- **Proposition 1 (exact).** With survival-only feedback and no information product, every
  symmetric increasing equilibrium is efficient, round-2 bids equal the one-shot bid
  `(n-1)/n · v`, round-1 bids are pinned down only up to the band
  `[β₂/(1+δ), β₂/(1−δ)]`, and revenue is `(n-1)/(n+1)` for every `n`, `alpha`, `delta`.
  The elimination stage and the 10% rule are revenue-irrelevant in the IPV benchmark. With a
  single survivor the round-1 bid is unique (`β₂/(1−δ)`) and neutrality still holds.
- **Solver.** Damped best-response iteration with the opponent field integrated exactly from
  order statistics (no Monte Carlo in the best response), monotone smoothing, and an
  `epsilon`-equilibrium stopping rule. It certifies the exact candidates (`epsilon = 0`) in
  every environment of an `n ∈ {3,4,6,8}`, `alpha ∈ {¼,½,¾}`, `delta ∈ {0,…,0.5}` sweep,
  reproduces both ends of the round-1 interval at `n = 4`, and reports honestly that it does
  not converge from far below for `n ≥ 6`.
- **Exploratory: information under the band** (`n = 4`, one buyer, rivals at the neutral
  equilibrium). The value of the `q`-percentile product is capped by `delta` (zero at
  `delta = 0`), depends on the *direction* the band allows (shade-down-only vs bid-up-only
  selections differ by a factor of two), and the `q = 75` premium survives at every `delta`.
  The unconstrained reference reproduces the Stage 2 numbers with an independent method.

| `delta` (minimal selection) | q=25 | q=50 | q=75 |
|---|---:|---:|---:|
| 0.05 | 0.0024 | 0.0028 | 0.0053 |
| 0.10 | 0.0032 | 0.0036 | 0.0084 |
| 0.20 | 0.0033 | 0.0038 | 0.0115 |
| no band | 0.0049 | 0.0059 | 0.0178 |

Because the band's position inside the admissible interval changes the value of
information, the information product itself resolves the round-1 indeterminacy. Solving
round 1 jointly with the purchase decision inside this mechanism is the next step.

### Stage 8 — Costly information about one's own value: the format is no longer neutral (notebook 10)

Direction chosen after Stage 7: bidders only have an estimate `θ` of their value
(`ω = θ(1 ± σ)`), and survivors may learn the sign at cost `c` between the rounds
(Compte–Jehiel's idea inside the supervisor's mechanism; `docs/own_value_model.md`).

- **One-shot benchmark in closed form.** Given the acquisition rule, rivals' effective
  values are i.i.d. and the first-price bid is `β(x) = x − ∫F^{n-1}/F(x)^{n-1}`; only the
  acquisition rule needs a fixed point.
- **Two-stage game by dual averaging** (exact quadrature opponent field, ε-certificate).
  Validated against the closed form in the one-shot case. Two-stage fixed points are
  approximate equilibria at `ε ≈ 1e-2` (about 4% of the top type's payoff); reported as such.
- **Findings (n = 4, σ = 0.25).** In the one-shot format cheap information about one's
  own value *lowers* the auctioneer's revenue (0.60 → 0.58) and raises welfare and bidders'
  surplus (exact). In the two-stage format only survivors buy, fewer bidders buy than in the
  one-shot format at every cost, and welfare is lower; the band lowers acquisition, welfare
  and efficiency further. Without the band the two-stage format earns the auctioneer clearly
  less than the one-shot format. Whether the band raises revenue above the no-acquisition
  benchmark is **not yet interpretable**: the measured difference (0.002–0.008) is within
  the two-stage solver's numerical bias (about +0.003, measured at a prohibitive cost).
  **Without the band round 1 has no symmetric equilibrium** once information arrives later
  (everyone wants to out-bid the symmetric round-1 strategy because surviving stays
  valuable), so the ±10% rule is what gives the first round content. Numbers in notebook 10.

## Literature

`references.bib` collects the references (foundations, information acquisition, feedback,
two-stage / indicative bidding, entry). Entries marked `VERIFY` were added from memory and
must be checked before submission; the two working papers in `papers/` are the 2002
Compte–Jehiel and 2007 Esponda drafts, and the Lee (1984) note in `papers/` is a self-made
reconstruction, not quotable as Lee's results.

## Headline story

> Information about competitors has strictly positive value; a monopolist can price and
> extract it; a simple two-round mechanism realizes that price; the value is greatest in
> **thin markets**, decaying with competition while the premium for "strong-rival" signals
> widens with `n`; and buying remains a best response in equilibrium — with the gains
> accruing to bidders at the auctioneer's expense rather than trapping bidders in a
> prisoner's dilemma.

## Reference point

Persico (2000), "Information Acquisition in Auctions," *Econometrica*.

Each notebook is self-contained and prepends the project root to `sys.path`. Open a
notebook under `notebooks/` and run cells top to bottom. Later stages (VoI, pricing,
two-round, VoI-vs-n) run Monte Carlo sweeps and can take several minutes per notebook.

Requirements: `numpy`, `matplotlib` (and a Jupyter kernel).
