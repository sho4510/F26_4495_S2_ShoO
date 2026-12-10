FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends php-cli curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY Implementation/requirements.txt Implementation/requirements.txt
RUN pip install --no-cache-dir -r Implementation/requirements.txt
COPY . .
RUN python -m Implementation.src.catalog.specification_import --input Implementation/data/catalog/manufacturer_verified_specs.json \
 && python -m Implementation.src.catalog.specification_import --input Implementation/data/catalog/manufacturer_research_20261130.json \
 && python -m Implementation.src.catalog.specification_import --input Implementation/data/catalog/manufacturer_specs_20261210.json
CMD ["sh", "start.sh"]
