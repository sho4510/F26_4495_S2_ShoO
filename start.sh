#!/bin/sh
# FastAPI backend on loopback, PHP frontend on the public $PORT.
python -m uvicorn Implementation.src.api.prediction_model_api:app --host 127.0.0.1 --port 8000 &
cd Implementation/src/frontend
PREDICTION_API_URL=http://127.0.0.1:8000 exec php -d allow_url_fopen=1 -S 0.0.0.0:${PORT:-8080} -t .
