# Model specification — endogenous information acquisition in a first-price auction

Step 1 of the research plan (see `AGENTS.md`). This file only **formalizes the game**. It
introduces no new bidding or solver code; it fixes notation, timing, the information
structure, and the equilibrium concept, and it flags the modeling choices that materially
change the equilibrium interpretation.

## 1. Players, values, and the auction

- `n >= 2` risk-neutral bidders compete in a single-unit first-price sealed-bid auction.
- Private values `v_i` are i.i.d. `Uniform[0,1]`, drawn independently across bidders.
- The highest bid wins and pays its own bid (first-price rule). Ties are a measure-zero
  event and are broken uniformly at random.
- Benchmark (no information product): the unique symmetric increasing equilibrium is
  `b(v) = ((n-1)/n) v`, with interim expected profit `v^n / n`. This is an **exact**
  result and is the validation target at `mu = 0`.

## 2. The information product

- A single information product is offered, defined by a parameter `q` (currently the
  `q`-th percentile of rivals' values; the order-statistic variant `S = X_(k)` is the
  Step 8 analytical direction and is out of scope here).
- A bidder who buys at price `p` observes a signal `s` about the *other* `n-1` values
  before bidding. A bidder who does not buy bids on `v` alone.
- `mu` denotes the equilibrium probability that any given bidder is informed (buys). By
  symmetry it is common across bidders and is the object of the participation fixed point.

## 3. Timing (simplest defensible symmetric version)

1. Nature draws `v_1, ..., v_n` i.i.d. `Uniform[0,1]`.
2. Each bidder `i` privately observes its own `v_i`.
3. The information product `(p, q)` is offered to every bidder on identical terms.
4. Each bidder simultaneously decides whether to buy (decision may depend on `v_i`).
5. Buyers privately observe their signal `s_i`.
6. All bidders simultaneously submit bids.
7. Highest bid wins and pays its bid.

## 4. What bidders know

- The price `p`, the number of bidders `n`, the value distribution, and the signal
  definition `q` are **common knowledge**.
- Each bidder knows the **equilibrium purchase probability** `mu` and the equilibrium
  bidding strategies `b_U(.)`, `b_I(.,.)`, and therefore the induced distribution of a
  rival's bid — but **not** the realized purchase decision, value, or signal of any
  specific rival.
- Purchase decisions are **simultaneous and unobservable**: a bidder conditions on the
  equilibrium share `mu`, not on who actually bought. This is the simplest symmetric
  Bayesian game and avoids signalling through the purchase decision.

## 5. Strategies and payoffs

- Uninformed strategy: `b_U(v; mu)` — a bid as a function of own value.
- Informed strategy: `b_I(v, s; mu)` — a bid as a function of own value and signal.
- A focal bidder faces `n-1` opponents, each independently informed with probability `mu`;
  informed opponents bid `b_I`, uninformed opponents bid `b_U`. Let `M` be the maximum
  opponent bid. Interim profit from bid `b` at value `v` is
  `pi = (v - b) * P(M <= b)`.
- Value of information conditional on type/environment:
  `V(v, mu) = E[pi(b_I*) | v, mu] - E[pi(b_U*) | v, mu]`.
- Type-dependent purchase rule at price `p`: buy iff `V(v, mu) >= p`.
- Endogenous participation (with `v ~ Uniform[0,1]`):
  `mu = integral_0^1 1{ V(v, mu) >= p } dv = T(mu; p)`, and the equilibrium `mu*` solves
  `mu* = T(mu*; p)`.

## 6. Equilibrium concept and status labels

A **symmetric Bayes–Nash equilibrium with endogenous information** is a triple
`(b_U*, b_I*, mu*)` such that:

1. `b_U*(.; mu*)` is a best response for an uninformed bidder against the opponent field
   induced by `(b_U*, b_I*, mu*)`;
2. `b_I*(.,.; mu*)` is a best response for an informed bidder against the same field;
3. `mu*` satisfies the participation fixed point `mu* = T(mu*; p)` under `V` computed from
   `(b_U*, b_I*)`.

Every quantity in later steps will carry one of these labels:

- **exact** — closed-form equilibrium identity (e.g. the `mu = 0` benchmark);
- **numerical best response** — argmax against a fixed opponent field;
- **fixed-point approximation** — output of a strategy or participation iteration at a
  stated tolerance;
- **exploratory comparative static** — a sweep with no equilibrium consistency claim.

Nothing is called a Bayes–Nash equilibrium unless conditions 1–3 hold jointly.

## 7. Modeling choices that materially change the interpretation

These are surfaced now (per the project standard) and should be decided before Step 2 code
is written. The document above adopts the **first option** in each case as the "simplest
defensible symmetric version"; the alternatives are recorded for the iteration.

1. **Observability of purchase.** *Chosen:* simultaneous, unobservable — bidders condition
   on `mu` only. *Alternative:* observable purchases, which turns buying into a signal and
   changes the bidding subgame (richer, harder).
2. **Scope of the fixed point.** *Chosen target:* full mutual best response of both
   `b_U` and `b_I`. *Interim step (Step 2/3):* freeze `b_I` at best-response-to-benchmark
   and solve only the `b_U` fixed point — a **partial** strategy fixed point, not full BNE.
3. **Whether the benchmark stays optimal for uninformed bidders.** It does **not** once
   informed rivals are present; Step 2 must recompute `b_U`, not reuse `((n-1)/n) v`.
4. **Solution method for the bidding fixed point.** Naive best-response iteration is known
   to be numerically fragile in first-price auctions (the interim objective is flat near
   `v = 1`, so the argmax is ill-conditioned there and Monte-Carlo noise at the top can
   leak inward). A stable scheme (heavy averaging, monotonicity projection, or a
   FOC/ODE characterization) must be selected in Step 3 and validated against the exact
   `mu = 0` benchmark before any `mu > 0` number is reported.
5. **Signal definition.** *Chosen:* `q`-th percentile of rivals (existing product).
   *Alternative:* order statistic `S = X_(k)` (Step 8), which admits closed-form
   conditional distributions and is the route to an analytical proposition.
6. **Who is offered the product.** *Chosen:* every bidder, symmetric monopoly seller.
   This matters for the per-auction information revenue definition in Step 5.

## 8. Scope boundary for this step

Step 1 ends here. No strategy, best-response, or fixed-point solver is committed in this
step. Step 2 (recompute `b_U(v; mu)` against a mixed informed/uninformed field) is the next
iteration and will begin only on confirmation of the choices in Section 7.
