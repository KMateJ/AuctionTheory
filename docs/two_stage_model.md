# Two-stage elimination first-price auction with a bid-revision band

This document specifies the multi-round mechanism that the thesis builds on, states the
modeling choices, and records the one exact result that the numerical work is validated
against. It extends, and does not replace, `docs/model.md` (the one-shot game with an
information product). Code: `src/two_stage.py`; results: `notebooks/8two_stage_elimination.ipynb`.

Status labels follow the project standard: **exact**, **numerical best response**,
**fixed-point approximation**, **exploratory**.

## 1. Mechanism and timing

- `n >= 2` risk-neutral bidders, i.i.d. private values `v_i ~ Uniform[0,1]`, single unit.
- **Round 1.** Every bidder submits a sealed bid `b1_i >= 0`. The `k = ceil(alpha * n)`
  highest round-1 bids advance; the cut-off share `alpha` (baseline `alpha = 1/2`) is
  common knowledge. No payment is made in round 1.
- **Feedback.** Each survivor learns only that they survived (and, by construction, that
  exactly `k - 1` rivals survived). Round-1 bids are **not** revealed. (Variant R: the
  survivors' round-1 bids are published; see Section 6.)
- **Round 2.** Every survivor **must** submit a second sealed bid `b2_i` inside the band
  `(1 - delta) * b1_i <= b2_i <= (1 + delta) * b1_i` (baseline `delta = 0.10`). The
  highest `b2` wins and pays `b2` (first price). Eliminated bidders and round-2 losers pay
  nothing. Ties have probability zero under continuous strategies.
- **Information product (later stage).** Between the rounds the organiser may sell the
  `q`-th percentile of the `n - 1` rival round-1 bids to a survivor at price `p`. This is
  the object of the original thesis plan and is switched off in the baseline.

## 2. Strategies

A symmetric pure strategy is a pair `(beta1, beta2)`: `beta1(v)` is the round-1 bid and
`beta2(v)` the round-2 bid of a survivor with value `v`. We restrict attention to
symmetric, non-decreasing strategies with `beta2(v)` inside the band around `beta1(v)`.
Because round-1 bids are not revealed, a survivor's round-2 bid can depend only on `v`
(own round-1 bid is a function of `v`, and survival is the same event for every survivor).

## 3. Payoff of a unilateral deviation

Let `X_(1) >= X_(2) >= ... >= X_(n-1)` be the order statistics of the `n - 1` rival values.
Against `(beta1, beta2)` a bidder with value `v` who bids `(b1, b2)` with `b2` in the band
around `b1`:

- survives iff `b1 > beta1(X_(k))` (the `k`-th highest rival round-1 bid), when `k <= n-1`;
- conditional on surviving, the surviving rivals are the top `k - 1` rivals by round-1 bid,
  **whatever `b1` is**, so the highest rival round-2 bid is `M2 = beta2(X_(1))`;
- wins iff additionally `b2 > M2`.

Hence the interim payoff is

```
U(v, b1, b2) = (v - b2) * W(b1, b2),
W(b1, b2)    = P( X_(k) < beta1^{-1}(b1),  X_(1) < beta2^{-1}(b2) ).
```

For i.i.d. uniform rivals `W` is a finite sum of binomial terms (`joint_win_cdf_exact`):
with `x1 = beta1^{-1}(b1)`, `x2 = beta2^{-1}(b2)`, `m = n - 1`,

```
W = x2^m                                                   if x2 <= x1,
W = sum_{j=0}^{k-1} C(m, j) (x2 - x1)^j x1^(m - j)         if x2 >  x1.
```

This is what makes the numerical solver deterministic: no Monte Carlo enters the
best-response computation, only a value grid and a bid grid.

## 4. Proposition 1 (exact): neutrality of the pure mechanism

**Claim.** With survival-only feedback, no information product and `k >= 2` survivors, in
every symmetric, strictly increasing equilibrium `(beta1, beta2)`:

1. the allocation is efficient (the highest value wins);
2. the round-2 bid equals the one-shot first-price bid, `beta2(v) = (n-1)/n * v`;
3. the round-1 bid is pinned down only up to the band,
   `(n-1)/n * v / (1 + delta) <= beta1(v) <= (n-1)/n * v / (1 - delta)` (upper bound
   void if `delta >= 1`), and every strictly increasing `beta1` in this set is part of
   an equilibrium;
4. expected revenue is `(n-1)/(n+1)`, bidder surplus `2/(n(n+1))` per auction, exactly as
   in the one-shot first-price auction, for every `alpha` and `delta`.

**Proof.** (1) Strictly increasing `beta1` makes the survivor set the `k` highest values,
and strictly increasing `beta2` makes the highest surviving value win. (2) By the
revenue-equivalence theorem (Myerson 1981; Riley and Samuelson 1981), any mechanism that
is efficient and gives the lowest type zero payoff has interim expected payment
`m(v) = integral_0^v y d(y^(n-1)) = (n-1)/n * v^n`. In the two-stage mechanism a bidder
pays only when winning, which happens with probability `v^(n-1)`, so
`beta2(v) * v^(n-1) = m(v)`, i.e. `beta2(v) = (n-1)/n * v`. (3) Given (2), a bidder's
round-1 bid matters only through survival and through the band. Survival is lost
with positive probability on events where the bidder would have won round 2 as soon as
`b1 < beta1(v)` (take `X_(k)` in `(beta1^{-1}(b1), v)` and `X_(1) < v`), so lowering
`b1` below `beta1(v)` is a first-order loss; raising it above `beta1(v)` adds survival
only on events where a higher-value rival is present, which cannot be converted into a
win at the round-2 bid `(n-1)/n * v`. Thus any `beta1` for which the band around
`beta1(v)` contains `(n-1)/n * v` is a mutual best response; that is exactly the interval
in (3). (4) follows from (1)-(2). ∎

**Remarks.**
- The result is a *neutrality* result: anticipating the band, bidders position their
  non-binding round-1 bid so that the band never binds in equilibrium. The elimination
  stage and the 10% rule are revenue-irrelevant in the symmetric IPV benchmark.
- The round-1 indeterminacy is real, not a numerical artefact. At `n = 4` the solver
  converges to the lower end of the interval from a low initial guess, to the one-shot
  point from a truthful initial guess, and certifies both ends and the one-shot point as
  fixed points (`epsilon = 0`) when started there (notebook 8).
- A natural selection is the **minimal** round-1 bid `(n-1)/n * v / (1 + delta)`: it is
  the unique equilibrium if round-1 bids carry an arbitrarily small cost, or if there is
  an arbitrarily small chance that round 2 is cancelled and round-1 bids become binding.
  We use it as the baseline selection and report the others where they matter.
- **`k = 1` (a single survivor).** Round 2 is trivial: the survivor faces no rival and bids
  the lower band edge `(1 - delta) * b1`. The game is a one-shot first-price auction whose
  winner pays `(1 - delta)` times the bid, so `beta1(v) = (n-1)/n * v / (1 - delta)` is the
  unique symmetric equilibrium (the *upper* end of the interval in (3)), `beta2 = (n-1)/n * v`,
  and revenue is again `(n-1)/(n+1)`. Neutrality holds, but the round-1 selection is pinned
  down from above rather than free. For `delta >= 1` round-1 bids would be unbounded.
- The `k = 2` round-2 subgame can also be solved directly: the two survivors' values are
  the top two of `n` uniforms, which are affiliated; the symmetric first-price ODE
  `beta' = (v - beta) f(v|v)/F(v|v)` with `f(v|v)/F(v|v) = (n-1)/v` has solution
  `(n-1)/n * v`, confirming (2) without the revenue-equivalence shortcut.

## 5. What breaks neutrality (research agenda)

Proposition 1 says the baseline mechanism is a clean, revenue-neutral skeleton. The
economically interesting content comes from the variants, each of which makes round-1
bids payoff-relevant and the band binding ex post:

- **V1 Information sale between rounds (original thesis plan).** A survivor who learns
  the `q`-th percentile of rival round-1 bids wants to revise `b2`, and can only do so
  within the band. The sign of the useful revision depends on where `beta1` sits in the
  interval of Section 4: with the minimal selection the band is
  `[(1-delta)/(1+delta) * beta2, beta2]`, so a buyer can only *shade down* after good
  news and cannot *bid up* after bad news; with the maximal selection the opposite. The
  value of information therefore depends on `delta` and on the round-1 selection, and
  the round-1 bid becomes a genuine strategic choice (buy headroom vs. survive cheaply).
  Status in notebook 8: exploratory (one buyer, rivals at the neutral equilibrium).
- **V2 Round-1 bids revealed to survivors.** Round 2 becomes an auction with
  (almost) complete information inside the band; round 1 becomes a signalling game.
- **V3 Procurement.** Lowest bid wins; the band is asymmetric in percentage terms.
- **V4 Costly or binding round-1 bids** (deposit, reserve, or a positive probability
  that round 2 does not take place), which selects a unique round-1 equilibrium.

## 6. Modeling choices that change the interpretation

1. **Feedback.** *Chosen:* survival only. *Alternative:* round-1 bids published (V2).
   The choice decides whether round 1 is a signalling game. Esponda (2008) shows that the
   feedback policy alone changes first-price bidding and revenue when bidders learn from
   past outcomes.
2. **Mandatory round-2 bid.** With `beta1(v) <= v` the lower band edge
   `(1 - delta) * beta1(v)` is always below `v`, so mandatory bidding never forces a loss
   in equilibrium. It would matter under V2 or with reserve prices.
3. **Rounding of the cut-off.** `k = ceil(alpha n)`, so `n = 3, alpha = 1/2` gives
   `k = 2`; `n = 2` gives `k = 1` (round 2 is trivial and the survivor shades to the
   lower band edge; excluded from the baseline sweep).
4. **Band definition.** Symmetric percentage band around the bidder's own round-1 bid.
5. **Equilibrium selection in round 1.** Minimal bid (see Section 4 remarks). This
   choice is innocuous in the baseline and substantive under V1.

## 7. Numerical standards applied

- Opponent field integrated exactly (Section 3); Monte Carlo only in the full-mechanism
  simulation (`simulate_two_stage`, with common random numbers against the one-shot
  benchmark and reported standard errors) and in the signal conditioning of V1.
- Validation targets: `delta = 0` (round 2 is a copy of round 1, so the game is a one-shot
  first-price auction), `alpha = 1` (no elimination), `k = 2` ODE check, and Proposition 1.
- Grid sensitivity (value grid 51 to 201 points, bid grid 201 to 801 points) and an
  epsilon-equilibrium certificate (largest interim gain from any `(b1, b2)` deviation on
  the grid, computed with the exact interim payoff of the band-clipped strategy) are
  reported for every solved environment. The stopping rule is `epsilon <= 1e-4`, and the
  set of `1e-4`-equilibria is about `±0.01` wide in the bid coefficient because the
  first-price objective is flat at the optimum; converged coefficients are read at that
  precision.
- Known limitation: best-response dynamics are not globally convergent in first-price
  auctions. From the one-shot start and from above the regularised iteration converges for
  every `n` tried; from far below it stalls for `n >= 6` (atoms creeping up one grid cell
  per iteration). Variants without a closed-form candidate must therefore be started from a
  sensible guess, and non-convergence is reported, never silently accepted.
