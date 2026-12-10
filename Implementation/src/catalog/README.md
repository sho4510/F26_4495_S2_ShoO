# Compatibility specification catalog

The evidence-backed catalog supplies compatibility facts to collection and
whole-PC optimization. By default it is a SQLite database at
`Implementation/data/catalog/component_specs.sqlite3`, excluded from Git.
Set `SPECIFICATION_DATABASE_URL` to a PostgreSQL connection URL to use the
durable PostgreSQL catalog instead. On Railway, reference a private PostgreSQL
service variable; never commit a connection URL or credentials.

## Resolution order

1. Resolve an offer by explicit GTIN, provider product ID, or brand plus
   MPN/model.
2. Reuse a matching catalog record without a shopping-provider request.
3. If fields are missing, optionally request available product details through
   direct pages or the configured provider; availability and request limits vary.
4. Check explicit identifiers and evidence before accepting supported fields.
5. Normalize explicit label/value pairs with `specification_enrichment.py`.
6. Store the extracted fields, source URL, original evidence and retrieval time.
7. Pass the enriched candidate to the compatibility validator and NSGA-II.

Product titles alone do not establish an exact product identity. Unknown or
multi-variant values remain unknown. Missing facts can produce a conditional
recommendation under exploratory policy; they are not a verified pass.

Candidate discovery and specification enrichment are separate operations.
`specification_scraper.py` processes allowed product pages and extracts
structured information such as JSON-LD, specification tables, and metadata.
It checks robots rules, limits redirects and response size, rejects private
network destinations, and caches pages. An optional configured ScraperAPI
fallback may use paid credits. A page can still lack reliable identifiers or
the details needed by the validator; collection cannot guarantee completion.

## Files

- `specification_store.py`: SQLite schema, exact lookup, source precedence,
  search and statistics.
- `postgres_specification_store.py`: PostgreSQL implementation with
  transactional updates and conflict-safe identity matching.
- `migrate_sqlite_to_postgres.py`: Read-only SQLite snapshot migration that
  preserves identifiers, fields, provenance and timestamps; conflicting
  records are reported rather than merged or overwritten.
- `capture_railway_catalog.py`: Captures the running Railway app's SQLite
  catalog through authenticated Railway SSH without restarting the service.
- `specification_bootstrap.py`: Initializes the PostgreSQL catalog from an
  optional private migration snapshot and the bundled SQLite seed.
- `specification_enrichment.py`: Converts structured provider fields into the
  validator schema and extracts explicit product identifiers.
- `specification_scraper.py`: Retrieves and parses permitted product pages.
- `storage_interface.py`: Conservatively distinguishes M.2, SATA, and NVMe
  evidence for compatibility checking.
- `specification_import.py`: Imports reviewed manual or manufacturer records.
- `import_manufacturer_postgres.py`: Archives the current PostgreSQL catalog
  before importing a reviewed manufacturer manifest; it reads its connection
  string from the environment, not the command line.
- `feature_catalog.py`: Separate benchmark-feature catalog used for model
  prediction. It is not the authority for physical compatibility.
## Import reviewed specifications

To import a reviewed JSON file into the local SQLite catalog, run:

```bash
python -m Implementation.src.catalog.specification_import \
  --input /path/to/specifications.json
```

To migrate that catalog to PostgreSQL, configure `SPECIFICATION_DATABASE_URL`
in the environment and run `python -m Implementation.src.catalog.migrate_sqlite_to_postgres --dry-run`.
After reviewing any conflicts, run the command without `--dry-run`. A conflict
aborts the import by default; `--skip-conflicts` imports only nonconflicting
records and reports those skipped. Avoid putting credentials in shell history.
Every committed migration also archives the original rows and their source
label. Conflicts remain in the archive for review; archived records are not
used as compatibility facts until separately reviewed.

Supported source precedence is:

```text
manual_verified > manufacturer > historical searchapi_google_product > scraperapi_product > retailer
```

A lower-priority source may add a missing field but cannot overwrite a field
from a higher-priority source. `searchapi_google_product` is retained only as
a provenance label for historical records, not as an active search provider.

## Read-only API

```text
GET /api/specifications/stats
GET /api/specifications?component=GPU&q=4070&limit=30
```

Candidate collection automatically reads and updates the database. The API does
not expose a public write endpoint; reviewed bulk updates use the import CLI.
The counts describe stored records, not fully verified or complete products.
The separate candidate pools and search caches are not stored in PostgreSQL.
