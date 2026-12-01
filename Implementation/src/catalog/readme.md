# Component specification catalog

This directory converts raw product evidence into model and compatibility
inputs.

Candidate discovery and specification enrichment are intentionally separate.
The default candidate provider reads saved `pool.json` snapshots without using
commercial API credits. The specification scraper may then read an allowed
HTTPS product page, validate GTIN or brand plus MPN/model, and store verified
fields in SQLite. It does not bypass robots rules, authentication, CAPTCHA, or
anti-bot controls.

```text
Saved or optional-provider product and offer URLs
  -> specification_scraper.py
  -> specification_enrichment.py
  -> specification_store.py (SQLite)
  -> compatibility validator and model runtime
```

`specification_scraper.py` downloads at most two direct product pages per
component category in one collection job. It honors `robots.txt`, accepts only
public HTTPS destinations, rejects private-network addresses, limits redirects
and response size, and caches HTML for seven days. It parses JSON-LD Product
data, HTML specification tables, definition lists, and product metadata.

Scraped fields are accepted only when the page exposes a GTIN matching the
candidate or a matching brand plus MPN/model. A product title alone is not
identity evidence. Manufacturer-domain evidence receives a higher SQLite
source priority than retailer evidence. Missing or ambiguous values remain
unknown and therefore cannot silently pass the compatibility validator.

`specification_enrichment.py` maps explicit label/value pairs into fields such
as sockets, dimensions, slot width, power connectors, memory type, and case
clearance. `specification_store.py` persists accepted values with their source
URL, retrieval time, original label/value, and parser version.

The scraper cannot guarantee complete coverage. Some sites deny automated
access, render specifications only with JavaScript, omit identifiers, or do not
publish a required measurement. The frontend reports these failures and the
remaining unknown fields before NSGA-II can start.
