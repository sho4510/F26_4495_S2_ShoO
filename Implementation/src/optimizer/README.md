# Whole-PC NSGA-II optimizer

`nsga2_optimizer.py` connects the candidate snapshot, deterministic
compatibility validator, component performance predictions, uncertainty ranges,
and NSGA-II.

## Decision variables

One chromosome contains eight bounded integer variables. Each variable selects
one candidate for CPU, GPU, motherboard, RAM, SSD, PSU, case, and cooler. The
selected candidate uses its cheapest same-currency offer from the immutable
candidate snapshot.

The default `exploratory` policy keeps online listings when core compatibility
facts or currency confirmation are unknown, provided the requested workload
predictions and required capacities are available. These builds are explicitly
conditional and must be checked before purchase. Missing detailed connector
counts, clearance dimensions, socket evidence, CPU-support-list entries and
market currency can remain `UNKNOWN` rather than making the online candidate
disappear. The optional `strict` policy requires complete modeled compatibility
evidence and explicit currency. Every combination still runs through the
validator; known contradictions are excluded in both modes.

The same filter is exposed as an EA preflight report before the optimizer is
enabled. It lists usable/collected counts and common missing requirements for
each part category. If a category has no usable candidate, the collection
pipeline can target that category again and merge the additional offers into a
new immutable snapshot.

## Objectives and hard constraints

NSGA-II minimizes four objectives simultaneously:

1. total cached purchase price;
2. negative workload-specific performance score, which is equivalent to
   maximizing predicted performance; and
3. the relative width of the experimental 90% prediction interval; and
4. the number of unverified compatibility checks.

Every chromosome is passed to `compatibility.validator.validate_build`. A build
is feasible only when all of these conditions hold:

- total price is within the user's whole-PC budget;
- the validator admits the build under the selected policy: `COMPATIBLE`, or
  `UNVERIFIED` with known core specifications and no `FAIL` in exploratory mode;
- requested RAM, VRAM, and storage minimums are met; and
- every performance metric required by the selected workload is available.

A high performance estimate cannot compensate for an incompatible socket,
known insufficient connectors or clearance, insufficient/unknown requested
capacity, or excess price. In exploratory mode, an online price with a
market-inferred currency is an estimate rather than a confirmed quote and is
shown with a warning; it never becomes a `PASS`. Unverified detail checks
remain visible and add risk.

An incomplete motherboard CPU list cannot prove that an absent CPU is
unsupported. Absence is `UNKNOWN` unless the list is explicitly complete or an
explicit unsupported list/installed BIOS confirmation establishes a failure.
In exploratory mode a low nonstandard cooler rating is a thermal-review item;
strict mode retains the numeric rating gate.

## Output

The optimizer saves `optimization_status.json` and `optimization.json` beside
the pool's `plan.json`, `status.json`, and `pool.json`. The result contains:

- the candidate combination-space size;
- actual algorithm evaluations and unique builds evaluated;
- separate eligible, modeled-compatible, conditional and Pareto counts;
- up to the requested number of configurations across both result sections
  (six by default), with Pareto recommendations and evaluated alternatives
  clearly distinguished;
- lowest-price, highest-performance, best-value, and lowest-uncertainty labels;
- common incompatibilities and missing fields when no feasible build exists;
- full per-build compatibility evidence and selected offer URLs.

The first recommendation has the highest predicted performance among eligible
builds evaluated in that run. Other Pareto results and separately labeled
alternatives can offer lower prices or better predicted value. The total budget
is an upper limit, so a cheaper result can be useful even if budget remains.

After optimization, `api/recommendation_workflow.py` can select promising
builds with missing specification fields and blocked CPU/GPU candidates for
targeted collection. It builds a new snapshot, validates the enriched evidence,
and optimizes again. Automatic refinement is bounded to two rounds by default,
stops when there is no useful progress or targets repeat, and shares the
supplementary ScraperAPI request budget with collection and page-proxy fallback.
It never fills missing values by guessing. Explicit incompatibilities remain
failures; `UNVERIFIED` stays conditional.

The Pareto set covers only builds evaluated in that run. NSGA-II does not prove
the global optimum, prices can change, and model predictions are not measured
whole-PC benchmark results.
Selection prioritizes differences in CPU, GPU and platform. Cosmetic title,
merchant URL and snapshot aliases do not create a distinct configuration.
Alternatives are not proof of the globally best remaining options. Conditional
builds are not verified compatible, and all builds can still need manual review.
