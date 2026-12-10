# BuildWise — presenter notes

These notes are also embedded in the PowerPoint. The slide timings total approximately **4 minutes 15 seconds**; keep the slide portion under five minutes. Then use about 6 minutes for the demo and allow time for questions, staying within the one-person 11–12 minute limit.

## Slide 1: BuildWise overview

20 seconds. BuildWise helps people compare whole desktop PC configurations within a budget. It combines online product data, benchmark prediction, rule-based compatibility, and evolutionary optimization. I will explain the workflow, then demonstrate it. The result is an assistive prototype, not a guarantee that every build is ready to buy.

## Slide 2: Problem and contribution

30 seconds. Building a PC is difficult because parts must fit together and remain within budget. BuildWise combines separate steps into one transparent workflow. Its novelty is in the applied integration and explicit handling of evidence—not inventing CatBoost, NSGA-II, or compatibility rules. A result can be useful for comparison while still needing verification.

## Slide 3: System architecture

40 seconds. The user supplies budget, country and workload. The backend gathers online listings and matches product data against the specification catalog. A rule engine checks what is known, CatBoost predicts selected benchmark outcomes, the scorer computes a workload index, and NSGA-II compares build trade-offs. PHP and JavaScript provide the interface; FastAPI coordinates the Python backend. PyTorch and scikit-learn support offline research; Docker and Railway host the demo. A post-report update changed the Railway specification database from temporary SQLite to PostgreSQL; SQLite remains a local option. A listing without a confirmed exact identity cannot automatically inherit another product’s physical dimensions.

## Slide 4: Compatibility verifier

35 seconds. The rule-based verifier reports pass, fail, or unknown. For example, confirmed different CPU and motherboard sockets are a failure. Missing dimensions produce unknown, not a pass. The exploratory mode shows incomplete builds with clear review warnings; known incompatibilities remain constraints. The strict mode also rejects builds with missing evidence. Product title hints, actual installed BIOS and case clearance need careful handling; a visible result is not necessarily purchase-ready.

## Slide 5: Performance prediction

40 seconds. Ten deployed CatBoost targets estimate specific CPU, GPU, RAM and storage benchmarks. These are selected production release test MAPEs: Cinebench multi 9.5 percent, GPU Geekbench 20.4 percent, GPU Blender 60.9 percent and SSD Disk Mark 46.8 percent. The results use different test populations and must not be compared as a single leaderboard. Particularly large errors mean that predictions can be unreliable on some unseen devices. The workload score is a normalized index, not a measured universal PC performance value. Nominal 90 percent component intervals are experimental and do not establish 90 percent coverage of the combined score.

## Slide 6: NSGA-II optimization

35 seconds. A candidate solution selects one part from each category. The current optimizer considers four objectives: minimize price, maximize the workload performance index, minimize relative uncertainty, and minimize unknown compatibility checks. Budget, known compatibility conflicts, minimum capacities and valid performance impose constraints. NSGA-II produces trade-offs from the combinations it evaluated; it does not prove a globally optimal configuration, and no baseline superiority claim has been established.

## Slide 7: Demonstration transition

30 seconds. In the demo I will enter the budget and workload, show the current search stage, compare multiple options, and expand one card to explain price, predicted index and verification status. This screenshot is from the December 7 report; it shows six displayed options and says none could be fully confirmed. It is not a fresh live test. If the external provider fails or is slow, I will explain the error and use a prepared saved result or screenshots, without pretending they are current offers.

## Slide 8: Lessons and next steps

25 seconds. The largest lesson is that model quality alone does not guarantee a good recommendation: exact identities and reliable compatibility evidence matter too. The next priorities are broader verified specifications, stronger uncertainty evaluation on unseen hardware, robust provider handling, and a fair optimizer baseline comparison. A learned model that imitates and accelerates the optimizer was proposed but remains deferred. I will now demonstrate the project and show the relevant code.

## Demo checklist

1. Open the Railway app and enter the PIN privately.
2. Start a search with a budget and workload; explain the stages while it runs.
3. Open a recommendation and explain estimated price, index and each compatibility status.
4. Show a code path in `Implementation/src/compatibility/validator.py` and `Implementation/src/optimizer/nsga2_optimizer.py`.
5. If the provider fails, disclose the error and switch to an available saved result or the dated report screenshot. Do not describe saved prices as current.

The reported December 7 screenshot shows six options with unresolved checks; it is not the same run as the separate saved-pool experiment. A later update moved Railway specification storage to PostgreSQL; local deployments can use SQLite.
