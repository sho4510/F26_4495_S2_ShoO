/**
 * One-shot Railway Function for importing a private catalog snapshot.
 *
 * SPECIFICATION_DATABASE_URL is a private Railway variable reference, never a
 * literal credential. SPECIFICATION_SNAPSHOT_PARTS and numbered PART_N
 * contain a gzip/base64 JSON snapshot. This function exposes no HTTP endpoint.
 * It never updates or deletes existing facts and archives conflicting rows.
 */

import { SQL } from "bun";

const columns = [
  "spec_id", "component", "brand", "brand_key", "mpn", "mpn_key", "gtin",
  "provider_product_id", "model", "model_key", "features_json", "evidence_json",
  "source_type", "source_url", "status", "retrieved_at", "updated_at",
] as const;
type CatalogRow = Record<(typeof columns)[number], string | null>;
type Snapshot = { origin: string; records: CatalogRow[] };

function canonicalRow(row: CatalogRow): string {
  // Match Python json.dumps(..., sort_keys=True, ensure_ascii=False,
  // separators=(",", ":")) so future Python imports are idempotent too.
  return JSON.stringify(Object.fromEntries([...columns].sort().map(key => [key, row[key]])));
}

function sameRow(left: CatalogRow, right: CatalogRow): boolean {
  return columns.every(key => {
    if (key === "features_json" || key === "evidence_json") {
      // Raw JSON may differ in whitespace or key order. Canonical recursive
      // sorting below handles nested evidence objects without losing fields.
      return canonicalJson(JSON.parse(left[key] || "null")) === canonicalJson(JSON.parse(right[key] || "null"));
    }
    return left[key] === right[key];
  });
}

function canonicalJson(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(",")}]`;
  if (value && typeof value === "object") {
    const record = value as Record<string, unknown>;
    return `{${Object.keys(record).sort().map(key => `${JSON.stringify(key)}:${canonicalJson(record[key])}`).join(",")}}`;
  }
  return JSON.stringify(value);
}

function snapshotsFromEnvironment(): Snapshot[] {
  const rawCount = Bun.env.SPECIFICATION_SNAPSHOT_PARTS || "";
  if (!/^[1-9]\d?$/.test(rawCount)) throw new Error("Snapshot part count is invalid");
  const count = Number(rawCount);
  if (count > 20) throw new Error("Snapshot has too many parts");
  const chunks = Array.from({ length: count }, (_, index) => Bun.env[`SPECIFICATION_SNAPSHOT_PART_${index + 1}`]);
  if (chunks.some(value => !value)) throw new Error("Snapshot is incomplete");
  const encoded = chunks.join("");
  if (encoded.length > 16 * 1024 * 1024 || !/^[A-Za-z0-9+/]*={0,2}$/.test(encoded)) throw new Error("Snapshot encoding is invalid");
  const uncompressed = Bun.gunzipSync(Buffer.from(encoded, "base64"));
  if (uncompressed.length > 64 * 1024 * 1024) throw new Error("Snapshot is too large");
  const payload: unknown = JSON.parse(new TextDecoder().decode(uncompressed));
  const snapshots: unknown = Array.isArray(payload)
    ? [{ origin: "imported_snapshot", records: payload }]
    : payload && typeof payload === "object" ? (payload as { snapshots?: unknown }).snapshots : null;
  if (!Array.isArray(snapshots) || !snapshots.length || snapshots.length > 10) throw new Error("Snapshot records are invalid");
  let total = 0;
  const origins = new Set<string>();
  for (const snapshot of snapshots) {
    if (!snapshot || typeof snapshot !== "object" || !/^[a-zA-Z0-9_-]{1,80}$/.test(snapshot.origin) || !Array.isArray(snapshot.records) || origins.has(snapshot.origin)) throw new Error("Snapshot origin is invalid");
    origins.add(snapshot.origin);
    total += snapshot.records.length;
    if (total > 100_000) throw new Error("Snapshot has too many records");
    for (const row of snapshot.records) {
      if (!row || typeof row !== "object" || Object.keys(row).length !== columns.length || columns.some(key => !(key in row)) || !row.spec_id || !row.component) throw new Error("Snapshot contains an invalid record");
      for (const key of ["features_json", "evidence_json"]) {
        const parsed = JSON.parse(row[key]);
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("Snapshot evidence is invalid");
      }
    }
  }
  return snapshots as Snapshot[];
}

async function main(): Promise<void> {
  const url = Bun.env.SPECIFICATION_DATABASE_URL || "";
  if (!url && !Bun.env.SPECIFICATION_SNAPSHOT_PARTS) {
    // A newly-created Railway Function may start before variables are wired.
    // Exit cleanly without touching any database until explicitly configured.
    console.log(JSON.stringify({ status: "waiting_for_configuration" }));
    return;
  }
  if (!/^postgres(?:ql)?:\/\//.test(url)) throw new Error("Private PostgreSQL connection is not configured");
  const snapshots = snapshotsFromEnvironment();
  const sql = new SQL(url);
  const summary: Record<string, unknown>[] = [];
  try {
    await sql.begin(async tx => {
      await tx`SELECT pg_advisory_xact_lock(hashtext('pc_component_specifications'))`;
      await tx`CREATE TABLE IF NOT EXISTS component_specifications (
        spec_id TEXT PRIMARY KEY, component TEXT NOT NULL, brand TEXT, brand_key TEXT,
        mpn TEXT, mpn_key TEXT, gtin TEXT, provider_product_id TEXT, model TEXT,
        model_key TEXT, features_json TEXT NOT NULL, evidence_json TEXT NOT NULL,
        source_type TEXT NOT NULL, source_url TEXT, status TEXT NOT NULL,
        retrieved_at TEXT NOT NULL, updated_at TEXT NOT NULL
      )`;
      await tx`CREATE UNIQUE INDEX IF NOT EXISTS specs_gtin ON component_specifications(component, gtin) WHERE gtin IS NOT NULL`;
      await tx`CREATE UNIQUE INDEX IF NOT EXISTS specs_brand_mpn ON component_specifications(component, brand_key, mpn_key) WHERE brand_key IS NOT NULL AND mpn_key IS NOT NULL`;
      await tx`CREATE UNIQUE INDEX IF NOT EXISTS specs_provider_product ON component_specifications(component, provider_product_id) WHERE provider_product_id IS NOT NULL`;
      await tx`CREATE INDEX IF NOT EXISTS specs_brand_model ON component_specifications(component, brand_key, model_key)`;
      await tx`CREATE TABLE IF NOT EXISTS component_specification_archive (
        archive_hash TEXT PRIMARY KEY, origin TEXT NOT NULL, source_spec_id TEXT NOT NULL,
        component TEXT NOT NULL, row_json TEXT NOT NULL,
        archived_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
      )`;
      const insertSql = `INSERT INTO component_specifications (${columns.join(", ")}) VALUES (${columns.map((_, i) => `$${i + 1}`).join(", ")}) ON CONFLICT DO NOTHING RETURNING spec_id`;
      for (const { origin, records } of snapshots) {
        let inserted = 0, identical = 0, conflicts = 0, archived = 0, alreadyArchived = 0;
        for (const row of records) {
          const serialized = canonicalRow(row);
          const hash = new Bun.CryptoHasher("sha256").update(origin + "\0" + serialized).digest("hex");
          const savedArchive = await tx`INSERT INTO component_specification_archive
            (archive_hash, origin, source_spec_id, component, row_json)
            VALUES (${hash}, ${origin}, ${row.spec_id}, ${row.component}, ${serialized})
            ON CONFLICT (archive_hash) DO NOTHING RETURNING archive_hash`;
          savedArchive.length ? archived++ : alreadyArchived++;
          const saved = await tx.unsafe(insertSql, columns.map(key => row[key]));
          if (saved.length) { inserted++; continue; }
          const existing = await tx`SELECT * FROM component_specifications WHERE spec_id = ${row.spec_id}`;
          existing.length === 1 && sameRow(existing[0] as CatalogRow, row) ? identical++ : conflicts++;
        }
        summary.push({ origin, source_records: records.length, inserted, identical, conflicts, archived, already_archived: alreadyArchived });
      }
    });
    console.log(JSON.stringify({ status: "complete", snapshots: summary }));
  } finally {
    await sql.close();
  }
}

try {
  await main();
} catch (error) {
  // Driver errors can contain connection details. Never log them or the input.
  console.error(JSON.stringify({ status: "failed", error: "Catalog migration failed; no changes were committed." }));
  process.exitCode = 1;
}
