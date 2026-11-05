# Costly information about one's own value in the two-stage elimination auction

Direction A of the research plan (decided 2026-10-30). Builds on the mechanism of
`docs/two_stage_model.md` and on Compte and Jehiel (2007), who show that multi-stage formats
improve bidders' incentives to acquire costly information about their own value because
the format reveals, for free, how strong the remaining competition is. Here that idea is
placed inside the supervisor's mechanism (top `alpha` share advance, mandatory re-bid
within `±delta`, first price). Code: `src/own_value_info.py`; results: notebook 10.

Status labels as in the rest of the project: **exact**, **numerical best response**,
**fixed-point approximation**, **exploratory**.

## 1. Why this breaks the neutrality of the pure mechanism

With known private values, Proposition 1 of `docs/two_stage_model.md` makes the elimination
stage and the band revenue-irrelevant (revenue equivalence). Once bidders do not know their
own value precisely and can learn it at a cost, the allocation depends on who acquires, the
acquisition decision depends on the format, and revenue, welfare and efficiency all move
with the parameters. Information acquisition is the channel through which `n`, `alpha`,
`delta` and the timing of the auction acquire economic content.

## 2. Primitives

- `n >= 2` risk-neutral bidders, single unit.
- Bidder `i` has an **estimate** `theta_i ~ Uniform[0,1]`, i.i.d., privately observed.
- The **true value** is `omega_i = theta_i (1 + sigma)` or `theta_i (1 - sigma)`, each with
  probability 1/2, independently across bidders, with `0 < sigma < 1`. Hence
  `E[omega_i | theta_i] = theta_i`, values are non-negative, and the only thing a bidder can
  learn is the sign of the multiplicative shock.
- Learning the sign costs `c >= 0`. Acquisition is private and unobservable.
- Payoff of the winner is `omega_i - price`; losers and eliminated bidders get zero minus any
  information cost incurred.

The two-point multiplicative noise is chosen for tractability: informed types remain
one-dimensional in `omega`, `E[omega | theta] = theta` keeps the uninformed problem identical
to the known-value problem, and for `sigma` below about 0.35 the mandatory round-2 bid never
forces a loss on an informed bidder with a low shock (the lower band edge
`(1-delta) beta1(theta)` stays below `theta(1-sigma)`).

## 3. Mechanism and timing — baseline (acquisition between the rounds)

1. Estimates `theta_i` drawn and observed.
2. **Round 1.** Sealed bids `b1_i`. The `k = ceil(alpha n)` highest advance. No payment.
3. **Feedback.** Survivors learn that they survived (hence that `k-1` rivals survived).
4. **Acquisition.** Each survivor decides whether to pay `c` and learn their sign.
5. **Round 2.** Each survivor must bid `b2_i` in `[(1-delta) b1_i, (1+delta) b1_i]`.
   Highest `b2` wins and pays `b2`.

Variants solved by the same code:

- **One-shot with acquisition (static benchmark, Compte–Jehiel's sealed-bid case).**
  `k = n` (nobody is eliminated), no band, and every bidder decides on acquisition before
  the single bidding round. In the code this is `alpha = 1`, `delta = None`.
- **No acquisition** (`c` prohibitive) reproduces Proposition 1 exactly: everyone bids on
  `theta`, round-2 bid `(n-1)/n theta`, revenue `(n-1)/(n+1)`. This is the validation target.
- Acquisition **before round 1** (informed in both rounds) is a later extension.

## 4. Strategies and payoffs

A symmetric strategy is
`(beta1(theta), mu(theta), beta2U(theta), beta2I+(theta), beta2I-(theta))`:
round-1 bid, acquisition probability for a survivor, round-2 bid of an uninformed survivor,
and round-2 bids of an informed survivor after a high / low shock. All bids are
non-decreasing in their argument; `beta2` bids lie in the band around `beta1(theta)`.

Against this profile, a focal bidder with estimate `theta` bidding `b1` in round 1 and
`b2` in round 2 wins with probability

```
W(b1, b2) = E[ 1{beta1(Theta_(k)) < b1} * prod_{j<=k-1} pi(b2, Theta_(j)) ],
pi(b, t)  = (1 - mu(t)) 1{beta2U(t) < b} + mu(t) * ( 1{beta2I+(t) < b} + 1{beta2I-(t) < b} ) / 2,
```

where `Theta_(1) >= Theta_(2) >= ...` are the order statistics of the `n-1` rival estimates.
As in the known-value model, the set of surviving rivals (the top `k-1` by estimate) does
not depend on the focal bidder's own round-1 bid, which is what makes a single joint matrix
`W` sufficient. `W` is integrated over rival estimates by Monte Carlo with common random
numbers; the acquisition and shock randomness is integrated out analytically through `pi`.

Interim payoffs (the survival probability is `S(b1) = W(b1, 1)`):

```
U_unf(theta, b1) = max_{b2 in band(b1)} (theta - b2) W(b1, b2)
U_inf(theta, b1) = 1/2 max_{b2 in band(b1)} (theta(1+sigma) - b2) W(b1, b2)
                 + 1/2 max_{b2 in band(b1)} (theta(1-sigma) - b2) W(b1, b2)  -  c S(b1)
```

The uninformed objective uses `E[omega | theta] = theta` because the payoff is linear in
`omega` and the win event is independent of the own shock. The cost is paid only on
survival. The best response picks `b1` and the acquisition decision jointly:
`max_{b1} max{U_unf, U_inf}`; `V(theta, b1) = U_inf + c S - U_unf >= 0` is the gross value of
learning one's own value, and a survivor buys iff `V / S >= c`.

## 5. Equilibrium concept and solution method

A symmetric equilibrium is a profile that is a best response to itself in all five
components. Three solution methods are implemented in `src/own_value_info.py`, because
pure best-response iteration fails in this game for a structural reason (the best reply to
a first-price field whose top bids coincide is to bid one grid cell above them, which
re-creates the atom, and acquisition decisions are strategic substitutes that flip
between iterations):

1. **One-shot benchmark — closed form.** Given the acquisition rule `mu`, rivals'
   *effective values* (`theta` if uninformed, `theta(1 +/- sigma)` if informed) are i.i.d.
   with a known CDF `F`, and the unique symmetric increasing equilibrium bid is
   `beta(x) = x - int_0^x F^(n-1) / F(x)^(n-1)`; an uninformed bidder uses it at `x = theta`.
   Only the one-dimensional acquisition rule needs a fixed point (`one_shot_closed_form`).
   Status: **exact** bids, **fixed-point** acquisition.
2. **Two-stage mechanism — dual averaging** (`solve_own_value_da`; Bichler, Fichtl and
   Oberlechner 2023 use it for discretised auction games). Every action of every estimate
   type accumulates the payoff it would have earned against the fields met so far and the
   mixed strategy is the softmax of the cumulative payoff; the round-1 bid is the pure
   maximiser of the time-averaged payoff. The opponent field is integrated exactly
   (quadrature) for `k = 2` and `k = n`. Status: **fixed-point approximation** with an
   `epsilon` certificate (largest pure-deviation gain of any estimate type). The method
   reproduces the closed form of the one-shot game to within the grid (validation in
   notebook 10) and reaches `epsilon ~ 1e-3` there; in the two-stage game it stalls at
   `epsilon ~ 1e-2`, about 4% of the top type's payoff, which is reported as such.
3. **Pure best-response iteration** (`solve_own_value_equilibrium`) is kept only for the
   `c` prohibitive validation, where it is exact and reproduces Proposition 1.

**Round 1 without a band has no symmetric equilibrium.** Once information can arrive
between the rounds, surviving is valuable even against a rival with a higher estimate
(the focal bidder may draw a high shock, the rival a low one), so every type gains by
bidding above the symmetric round-1 strategy and round-1 bids escalate to the cap. The
"no band" format is therefore solved with the round-1 ranking by estimate *imposed*; it is
an upper bound for a selection stage, not an equilibrium of a free round 1. With the band a
higher round-1 bid raises the floor of the round-2 bid, which disciplines round 1. The
supervisor's `+/-10%` rule is what gives the first round content in this model.

Results are labelled **fixed-point approximation** (strategies, acquisition rule),
**simulation with s.e.** (revenue, surplus, welfare, efficiency from 200,000 common-random-
number auctions) and **exact** for the one-shot bids and the `c` prohibitive limit.

## 6. Outcomes reported for every environment

- acquisition: share of all bidders and share of survivors who buy, expected total
  information cost per auction;
- auctioneer revenue `E[b_winner]`;
- bidder surplus `E[omega_winner - b_winner] - c * E[#buyers]`;
- welfare `E[omega_winner] - c * E[#buyers]`;
- allocative efficiency: probability that the winner has the highest true value `omega`
  (the highest estimate `theta` is also reported);
- all of the above for the one-shot-with-acquisition benchmark on the same draws, and the
  exact no-acquisition values `(n-1)/(n+1)` and `n/(n+1)`.

## 7. Modeling choices that change the interpretation

1. **Who pays the cost.** Between-round acquisition means only survivors can pay; this is
   the Compte–Jehiel channel (eliminated bidders do not waste the cost, and survivors know
   the field is strong). The one-shot benchmark has every bidder pay before bidding.
2. **Noise structure.** Two-point multiplicative noise; `sigma` controls how much there is
   to learn. A continuous shock is a straightforward extension at higher computational cost.
3. **Band.** Retained from the supervisor's mechanism; `delta = None` switches it off. With
   information arriving between the rounds the band now has real bite: an informed bidder
   with a high shock may be unable to bid up enough, with a low shock unable to shade down
   enough. This is the interaction the thesis can exploit.
4. **Observability of acquisition.** Private. Observable acquisition would turn buying into
   a signal.
5. **Timing of acquisition.** Baseline between the rounds; before round 1 as an extension.
