# Whole-PC NSGA-II optimizer

`nsga2_optimizer.py` connects the candidate snapshot, deterministic
compatibility validator, component performance predictions, uncertainty ranges,
and NSGA-II.

## Decision variables

One chromosome contains eight bounded integer variables. Each variable selects
one candidate for CPU, GPU, motherboard, RAM, SSD, PSU, case, and cooler. The
selected candidate uses its cheapest same-currency offer from the immutable
candidate snapshot.

Before NSGA-II starts, candidates that can never pass a hard gate are removed.
For example, a PSU without connector counts or a motherboard without socket and
CPU-support evidence cannot become feasible in any combination. The result
reports both eligible counts and `excluded_incomplete_candidate_counts`. This
pre-filter does not assume compatibility; every remaining combination still
runs through the validator.

The same filter is exposed as an EA preflight report before the optimizer is
enabled. It lists usable/collected counts and common missing requirements for
each part category. If a category has no usable candidate, the collection
pipeline can target that category again and merge the additional offers into a
new immutable snapshot.

## Objectives and hard constraints

NSGA-II minimizes three objectives simultaneously:

1. total cached purchase price;
2. negative workload-specific performance score, which is equivalent to
   maximizing predicted performance; and
3. the relative width of the experimental 90% prediction interval.

Every chromosome is passed to `compatibility.validator.validate_build`. A build
is feasible only when all of these conditions hold:

- total price is within the user's whole-PC budget;
- validator status is `COMPATIBLE` (not `UNVERIFIED`);
- requested RAM, VRAM, and storage minimums are met; and
- every performance metric required by the selected workload is available.

A high performance estimate cannot compensate for an incompatible socket,
missing connector, unknown clearance, insufficient capacity, or excess price.

## Output

The optimizer saves `optimization_status.json` and `optimization.json` beside
the pool's `plan.json`, `status.json`, and `pool.json`. The result contains:

- the candidate combination-space size;
- actual algorithm evaluations and unique builds evaluated;
- counts of verified and Pareto builds;
- up to the requested number of Pareto recommendations;
- lowest-price, highest-performance, best-value, and lowest-uncertainty labels;
- common incompatibilities and missing fields when no feasible build exists;
- full per-build compatibility evidence and selected offer URLs.

The Pareto set covers only builds evaluated in that run. NSGA-II does not prove
the global optimum, prices can change, and model predictions are not measured
whole-PC benchmark results.
