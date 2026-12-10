# Original research notes (historical)

These early notes preserve proposed ideas and do not describe the final system.
See [the application overview](../Implementation/README.md) for current behavior.

research topic might be recommendation system using neural network trained thorough EA(evolutional algorithm RL) to customize PC.

steps
1. fetch information on price, product spec and something else from API or other way using LLM or services
2. put these info into trained model as input and model outputs info about best candidates of combination of desktop PC with showing performance, price and the place to get parts

a lot of patterns could be candidates as best combination or desktop PC under the condition user set up, so searching that mathmatically or limiting the scope of candidates might undermine the potential of performance. 
EA enable system or neural network to solve this issue by exploring possible candidates widely




2026/10/07
Canadian-accessible offers + manufacturer compatibility information + benchmark lookups + constraint-aware EA

accessible datasource(API)
1. eBay Canada
2. Karrot Canada
3. best buy canada
4. partDB
5. amazon API
6. still looking for...


I will use some methods for this projects

Name	Role in your project
EA / NSGA-II(evolutional algorithm) :	Search through combinations and retain good trade-offs according to the evaluator.
Blender Benchmark :	Measure a particular kind of rendering performance on actual hardware.
Blender Open Data :	Supply existing benchmark results.
JAX : Optionally implement numerical calculations efficiently; it is not automatically a PC benchmark or hardware simulator.


pick up and combine PC components among available candidates which is fetched from multiple API
Product model:
GPU model X

Offer 1:
GPU model X, used, seller A, CAD 300

Offer 2:
GPU model X, used, seller B, CAD 340



how to measure actual performance
1.blender benchmark : https://www.blender.org/news/introducing-blender-benchmark/?utm_source=chatgpt.com
-> we can test multiple combination without physical resources
Build A:
CPU A + GPU X + 32 GB RAM + case A

Build B:
CPU B + GPU X + 64 GB RAM + case B

but, blender doesn't cover all possible candidates, so we train model to predict its performance using datasource based on this benchmark



there are three constraints 
1. Input filtering
Before EA:
User requires >=32 GB RAM

16 GB kits → remove
32 GB → keep
64 GB → keep

2. During EA generation
Suppose:
CPU = AM5

Mutation shouldn't waste time repeatedly selecting incompatible motherboards.
Candidate set becomes:
AM5 motherboard A ✓
AM5 motherboard B ✓
LGA motherboard C ✗

This makes the EA much more efficient.
3. Final validation
Before returning:
Build #82
    ↓
run EVERY rule
    ↓
PASS / FAIL / CONDITIONAL / UNKNOWN

constraint data source
1. TechPowerUp Hardware Database
2. PartsDB
3. Computer-Parts-API
4. pc-builder-parts



entire flow
PC specifications / compatibility
        ↓
pc-builder-parts
TechPowerUp-licensed data
manufacturer specs

Current price / availability
        ↓
marketplace APIs

Measured performance
        ↓
Blender Open Data
other benchmark datasets

        ↓
SQL / pandas database
        ↓
Constraint-aware EA
        ↓
good PC builds

        ↓ eventually
ML model trained from EA results
        ↓
very fast candidate proposal


as a lookup, I will use pandas at first and if lookup getting bigger, I have to move on to SQL



There are two different models in this project
1. Model 1 — performance surrogate
2. Model 2 — learned search / recommendation model
