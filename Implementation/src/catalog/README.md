# Compatibility specification catalog

`component_specs.sqlite3` is the local evidence-backed catalog used between
SerpAPI collection and whole-PC optimization. It is generated locally under
`Implementation/data/catalog/` and is intentionally excluded from Git.

## Resolution order

1. Resolve an offer by explicit GTIN, provider product ID, or brand plus
   MPN/model.
2. Reuse a matching local SQLite record without a network request.
3. If required fields are missing, request the SerpAPI immersive-product record.
4. If fields are still missing and GTIN or brand-plus-MPN is available, request
   the matching Open Icecat JSON datasheet.
5. Verify the returned GTIN or brand-plus-MPN before accepting any fields.
6. Normalize explicit label/value pairs with `specification_enrichment.py`.
7. Store the extracted fields, source URL, original evidence and retrieval time.
8. Pass the enriched candidate to the compatibility validator and NSGA-II.

Product titles are not exact identifiers. Only explicit RAM/SSD capacity and
interface tokens from an exact offer may be retained as limited evidence;
unknown or multi-variant values remain unknown.

## Files

- `specification_store.py`: SQLite schema, exact lookup, source precedence,
  search and statistics.
- `specification_enrichment.py`: Converts structured provider fields into the
  validator schema and extracts explicit product identifiers.
- `specification_import.py`: Imports reviewed manufacturer/Icecat records.
- `icecat_client.py`: Performs cached, exact-identifier Open Icecat JSON
  lookups. Credentials and tokens are never returned in API results.
- `feature_catalog.py`: Separate benchmark-feature catalog used for model
  prediction. It is not the authority for physical compatibility.
- `data/catalog/manufacturer_verified_specs.json`: Reviewed manufacturer fields
  used by the current live integration fixture. Importing it is reproducible;
  the generated SQLite database itself remains local.

## Import reviewed specifications

Copy and edit `data/catalog/specifications.example.json`, then run:

```bash
python -m Implementation.src.catalog.specification_import \
  --input Implementation/data/catalog/specifications.example.json
```

Supported source precedence is:

```text
manual_verified > manufacturer > open_icecat
                > serpapi_immersive_product > retailer
```

A lower-priority source may add a missing field but cannot overwrite a field
from a higher-priority source.

## Read-only API

```text
GET /api/specifications/stats
GET /api/specifications?component=GPU&q=4070&limit=30
```

Candidate collection automatically reads and updates the database. The API does
not expose a public write endpoint; reviewed bulk updates use the import CLI.
