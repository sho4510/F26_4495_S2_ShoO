# BuildWise: PC build recommendations

BuildWise is an individual CSIS 4495 applied research project by Sho Ogawa. It
collects PC component offers, estimates benchmark performance, checks hardware
compatibility, and uses multi-objective search to present build alternatives.
Recommendations are estimates that can require manual review before purchase.

## Start here

- [Presentation and final report](ReportsAndDocuments/): submitted report and final presentation materials.
- [Defense and code navigation guide](Implementation/DEFENSE_GUIDE.md): workflow, important files, demo plan, and likely questions.
- [Application overview and setup](Implementation/README.md): architecture, current status, and commands.
- [Laptop setup](Implementation/LAPTOP_SETUP.md): Ubuntu and Windows WSL setup.
- [Model documentation](Implementation/src/model/README.md) and [results](Implementation/results/README.md): model artifacts, experiments, and limitations.
- [Original research notes](docs/ORIGINAL_RESEARCH_NOTES.md): historical ideas, not a description of the final implementation.

## Project layout

| Path | Purpose |
| --- | --- |
| `Implementation/src/` | Frontend, API, catalog, models, compatibility rules, and optimizer |
| `Implementation/data/` | Benchmark datasets and specification sources |
| `Implementation/results/` | Reported model and experiment results |
| `ReportsAndDocuments/` | Project reports and presentation materials |
| `Dockerfile`, `start.sh` | Container deployment and service startup |

The submitted report is a snapshot of the project at submission. The current
hosted application uses PostgreSQL for its specification catalog; local setups
can use SQLite. Later implementation changes are described in the guides.
