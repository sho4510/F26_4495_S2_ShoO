# Run the application on a laptop

These commands run the project on Windows 11 through WSL2 Ubuntu. The Python
FastAPI backend and PHP frontend must remain open in separate WSL terminals.
For a concise current walkthrough and the hosted demo URL, see [RUN_GUIDE.md](RUN_GUIDE.md).

## One-time setup

Open Ubuntu from the Windows Start menu, or enter WSL from PowerShell:

```powershell
wsl -d Ubuntu-24.04
```

Clone the repository if it is not already present:

```bash
cd ~
git clone https://github.com/sho4510/F26_4495_S2_ShoO.git
cd F26_4495_S2_ShoO
```

For an existing Git clone, update it instead:

```bash
cd ~/F26_4495_S2_ShoO
git pull origin main
```

Install the system and Python dependencies:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip php-cli curl
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r Implementation/requirements.txt
```

Create the local compatibility database from the reviewed specifications:

```bash
python -m Implementation.src.catalog.specification_import --input Implementation/data/catalog/manufacturer_verified_specs.json
python -m Implementation.src.catalog.specification_import --input Implementation/data/catalog/manufacturer_research_20261130.json
python -m Implementation.src.catalog.specification_import --input Implementation/data/catalog/manufacturer_specs_20261210.json
```

## Terminal 1: start the prediction backend

Run this from the repository root and keep the terminal open:

```bash
cd ~/F26_4495_S2_ShoO
source .venv/bin/activate
python -m uvicorn Implementation.src.api.prediction_model_api:app --host 127.0.0.1 --port 8000
```

`Application startup complete` confirms that FastAPI is ready. Test it from
another WSL terminal:

```bash
curl http://127.0.0.1:8000/api/health
```

The response should include `"model_ready":true`.

## Terminal 2: start the PHP frontend

Run this as one line and keep the terminal open:

```bash
cd ~/F26_4495_S2_ShoO/Implementation/src/frontend
export APP_PIN='choose-a-local-pin'
PREDICTION_API_URL=http://127.0.0.1:8000 php -d allow_url_fopen=1 -S 127.0.0.1:8081 -t .
```

Open the frontend in the Windows browser:

```text
http://localhost:8081/index.php
```

Enter the local PIN chosen above. It is separate from the hosted demo PIN.
The frontend runs on port `8081`; port `8000` is the JSON backend and does not
provide the web page at its root URL.

## Candidate collection without commercial API calls

The default provider is the custom local candidate inventory. Its initial
collection reuses saved candidate snapshots and the SQLite specification
catalog, so it does not need an API key and consumes no commercial search
credits. If `SEARCHAPI_KEY` is configured, missing categories and refreshes
may automatically use the bounded commercial fallback, up to 16 requests per
run. You may make the
setting explicit in `.env` at the repository root:

```dotenv
CANDIDATE_PROVIDER=local
```

Local mode cannot discover products that have never been collected, and saved
prices may be old. Confirm price and stock on the merchant website.

For optional fresh discovery through SearchAPI.io, set:

```dotenv
CANDIDATE_PROVIDER=searchapi
SEARCHAPI_KEY=replace_with_your_actual_private_key
```

Restart the FastAPI backend after changing the key. Do not commit `.env` or
share the key. The old `SERPAPI_KEY` variable is no longer used. A configured
but invalid key produces authentication errors; an account with no remaining
searches produces quota errors.

## Optional ScraperAPI product-page fallback

Create a ScraperAPI account and add these settings to the repository-root `.env`:

```dotenv
SCRAPERAPI_KEY=your_private_scraperapi_key
SCRAPERAPI_MAX_CALLS=10
CANDIDATE_PROVIDER=scraperapi
SCRAPERAPI_SHOPPING_MAX_CALLS=8
SCRAPERAPI_SHOPPING_MAX_CREDITS=25
```

Restart the backend. When a direct product-page request fails and robots.txt
allows access, the page scraper can retry it through ScraperAPI. Cached pages
are reused and matching product identity is still required before accepting
specifications. Shopping discovery uses one search per category, with a maximum
of 8 attempts per backend process and a requested `max_cost` of 25 credits per
request by default. Confirm Shopping endpoint costs in the provider dashboard. It
targets the selected country, not the city. Shopping results may lack merchant
URLs or verified identifiers and do not establish stock or compatibility.
Separate page requests are capped
at 10 credits each and 10 attempts per backend process by default. Restarting
the backend resets the attempt counter. `/api/health` reports that counter,
not your account balance. Other backend processes each have their own limit.
The SearchAPI fallback remains separate and may consume SearchAPI quota if its
key is configured. Never commit `.env` or share either key.
For a refresh, `allow_commercial: false` disables both SearchAPI and the
ScraperAPI product-page fallback. Set `CANDIDATE_PROVIDER=local` to use saved
inventory instead of live Shopping discovery.

## Connection checks

Run this from a third WSL terminal:

```bash
curl -i http://127.0.0.1:8000/api/health
```

The backend should return HTTP 200. The PHP API requires an authenticated
frontend PIN cookie; a plain unauthenticated request may return 401. If the page is visible but reports that the local
prediction service is unavailable, the browser-to-PHP connection works but the
PHP-to-FastAPI connection does not. Confirm that Terminal 1 is still running in
the same WSL distribution.
