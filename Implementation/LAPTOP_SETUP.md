# Run the application on a laptop

These commands run the project on Windows 11 through WSL2 Ubuntu. The Python
FastAPI backend and PHP frontend must remain open in separate WSL terminals.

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
PREDICTION_API_URL=http://127.0.0.1:8000 php -d allow_url_fopen=1 -S 0.0.0.0:8081 -t .
```

Open the frontend in the Windows browser:

```text
http://localhost:8081/index.php
```

The frontend runs on port `8081`; port `8000` is the JSON backend and does not
provide the web page at its root URL.

## Optional: enable live SearchAPI candidate collection

Model prediction and local catalog access work without SearchAPI. Live product
and price collection requires a valid SearchAPI.io key. Create the key at
[searchapi.io](https://www.searchapi.io/), then store it in `.env` at the
repository root:

```dotenv
SEARCHAPI_KEY=replace_with_your_actual_private_key
```

Restart the FastAPI backend after changing the key. Do not commit `.env` or
share the key. The old `SERPAPI_KEY` variable is no longer used. A configured
but invalid key produces authentication errors; an account with no remaining
searches produces quota errors.

## Connection checks

Run these separately from a third WSL terminal:

```bash
curl -i http://127.0.0.1:8000/api/health
curl -i "http://127.0.0.1:8081/api.php?action=health"
```

Both should return HTTP 200. If the page is visible but reports that the local
prediction service is unavailable, the browser-to-PHP connection works but the
PHP-to-FastAPI connection does not. Confirm that Terminal 1 is still running in
the same WSL distribution.
