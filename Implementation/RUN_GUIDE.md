# Run BuildWise locally or open the Railway demo

The frontend and backend are separate processes on a laptop. Commands below
are for Ubuntu or Windows WSL, from the repository root. The Railway demo
already runs the frontend and backend together.

## Hosted demo

Open <https://f264495s2shoo-production.up.railway.app/> and enter the PIN
provided separately by the project owner. The PIN is a server-side Railway
setting (`APP_PIN`), not an API key. It is intentionally not published in this
public repository. Contact the owner if it has changed.

## One-time laptop setup

Install Python 3, the virtual-environment package, PHP, and curl. On Ubuntu:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip php-cli curl
```

Clone the repository if needed, then use its root directory:

```bash
cd ~
git clone https://github.com/sho4510/F26_4495_S2_ShoO.git
cd F26_4495_S2_ShoO
```

If you already have a checkout, use that checkout instead of cloning again.
Check `git status` before pulling so that your local work is not overwritten.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r Implementation/requirements.txt
python -m Implementation.src.catalog.specification_import --input Implementation/data/catalog/manufacturer_verified_specs.json
python -m Implementation.src.catalog.specification_import --input Implementation/data/catalog/manufacturer_research_20261130.json
python -m Implementation.src.catalog.specification_import --input Implementation/data/catalog/manufacturer_specs_20261210.json
```

These imports seed a local SQLite specification database. They do not fetch
live offers or guarantee enough products to build a recommendation.

## Terminal 1: backend

From the repository root, activate the environment and leave this terminal open:

```bash
source .venv/bin/activate
python -m uvicorn Implementation.src.api.prediction_model_api:app --host 127.0.0.1 --port 8000
```

In another terminal, test the backend:

```bash
curl http://127.0.0.1:8000/api/health
```

The response should include `"status":"ok"` and `"model_ready":true`.

## Terminal 2: frontend

From the same repository root, choose a **local-only** PIN and start PHP:

```bash
export APP_PIN='choose-a-local-pin'
PREDICTION_API_URL=http://127.0.0.1:8000 php -d allow_url_fopen=1 -S 127.0.0.1:8081 -t Implementation/src/frontend
```

Open <http://localhost:8081/> in the laptop browser and enter that local PIN.
Keep both terminals open. Press `Ctrl+C` in each terminal to stop the services.
The PIN configured on Railway and this local PIN are separate. PHP does not
automatically read the backend's `.env` file; set `APP_PIN` for PHP as above.
The PHP proxy health endpoint requires the frontend PIN cookie, so a plain
unauthenticated `curl` to it can correctly return 401.

## Optional: fresh online listings

The default backend provider is `local`, which uses saved inventory and may
have no results in a fresh checkout. To select ScraperAPI for live listings,
set `CANDIDATE_PROVIDER=scraperapi` and `SCRAPERAPI_KEY` in a private `.env`
file at the repository root, then restart the backend. Keep the key out of Git,
screenshots and public documents. Searches and some refreshes may consume
credits, and live prices, product details, and available candidates are not
guaranteed. To perform a free startup check, use the backend health command
without starting candidate collection or a refresh.

Supported providers are `local`, `scraperapi`, and `scraperapi_amazon`.
If an older `.env` uses `CANDIDATE_PROVIDER=searchapi`, replace that value with
one of the supported providers before restarting; the backend now rejects
unsupported modes instead of silently switching providers.

## Troubleshooting

- **PIN page never unlocks:** set `APP_PIN` in the terminal that starts PHP;
  use the local value, not necessarily the hosted demo PIN.
- **Prediction service unavailable:** keep Terminal 1 running and confirm its
  health endpoint before restarting Terminal 2.
- **No candidates:** check the selected provider and the availability of saved
  data; a clean local install may not contain a complete candidate pool.
- **Search authentication or quota error:** check the provider configuration and
  account dashboard without posting the key publicly.
- **Port already in use:** stop the earlier process or select another frontend
  port and open that port in the browser.
