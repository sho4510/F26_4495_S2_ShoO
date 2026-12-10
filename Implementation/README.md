# BuildWise implementation

BuildWise helps a user explore desktop PC builds within a budget. The application
connects offers and specifications to benchmark predictions, explicit
compatibility rules, and a multi-objective optimizer. A recommendation is an
estimated alternative, not proof that the parts are in stock or fully compatible.

## Workflow

1. The PHP and JavaScript frontend accepts the budget, country, and workload.
2. FastAPI plans and runs candidate collection. A configured ScraperAPI provider
   can search online offers; local mode reuses saved information.
3. The catalog joins sufficiently identified products with known specifications.
   SQLite is available locally; the hosted Railway deployment uses PostgreSQL.
4. CatBoost models estimate separate benchmark metrics. Workload-specific
   reference-normalized scores are combined into a recommendation index.
5. Rule-based compatibility checks reject known contradictions. Missing facts
   remain unknown; exploratory recommendations can require manual review.
6. NSGA-II searches combinations for trade-offs between price, estimated
   performance, uncertainty, and the number of unknown compatibility checks.
7. The frontend displays alternatives, sources, and unresolved checks.

## Code map

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for a diagram and a detailed map of
the folders. [`MINIMUM_IMPLEMENTATION.md`](MINIMUM_IMPLEMENTATION.md) explains
the concepts and steps needed for a smaller prototype.

| Directory | Responsibility |
| --- | --- |
| `src/frontend/` | PHP interface, JavaScript, and API proxy |
| `src/api/` | FastAPI endpoints and recommendation workflow |
| `src/candidates/` | Candidate pool, enrichment, and collection jobs |
| `src/catalog/` | Product matching, evidence, and SQLite/PostgreSQL storage |
| `src/runtime/` | CatBoost input preparation and inference |
| `src/scorer/` | Workload-specific scoring |
| `src/compatibility/` | Deterministic compatibility rules |
| `src/optimizer/` | NSGA-II search and build evaluation |
| `src/process/`, `src/train/`, `src/model/` | Offline data preparation, training, models, and saved weights |

For datasets, weights, and experiments, see [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md),
[`src/model/README.md`](src/model/README.md),
and [`results/README.md`](results/README.md).

## Run locally

See [`RUN_GUIDE.md`](RUN_GUIDE.md) for the hosted demo and current Ubuntu and
Windows WSL instructions. From the repository root, install Python, PHP, and the runtime
dependencies, then run the backend and frontend in separate terminals:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r Implementation/requirements.txt
python -m uvicorn Implementation.src.api.prediction_model_api:app --host 127.0.0.1 --port 8000
```

```bash
export APP_PIN='choose-a-local-pin'
PREDICTION_API_URL=http://127.0.0.1:8000 php -d allow_url_fopen=1 -S 127.0.0.1:8081 -t Implementation/src/frontend
```

Open `http://localhost:8081/` and enter the local PIN. API keys and database
credentials belong in environment variables, not in the repository. Online
candidate collection requires a configured provider and may incur charges;
local mode depends on whatever data has already been saved. A fresh checkout
does not guarantee a complete candidate pool.

## Important limitations

- A benchmark index is workload-specific, not a measured universal PC score.
- Unknown compatibility checks and listing details must not be treated as passes.
- Prediction intervals are experimental and are not a verified 90% guarantee for a whole build.
- The project has not established that NSGA-II outperforms a simpler search baseline.
- A separate learned model that imitates the optimizer was proposed but not completed.
