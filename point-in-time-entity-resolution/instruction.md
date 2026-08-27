You have four input files in `/app/input/`:

- `/app/input/schema_mapping.json` — maps legacy/variant field names to canonical attributes and documents four schema versions (v1–v3 and a v4 nested variant) that evolved over time.
- `/app/input/server_logs.json` — server-side microservice event log (JSON array). Records use one of the schema versions described in `schema_mapping.json`. Some records have null or unparseable `event_id` / `event_timestamp` fields.
- `/app/input/client_logs.json` — client-side analytics event log (JSON array). Contains duplicates of some server events (same `event_id`), out-of-order events (true `event_timestamp` earlier than arrival), and a nested v4 schema variant where event fields are inside `user`, `event`, and `payment` sub-objects.
- `/app/input/identity_links.json` — each record maps an `anonymous_id` and/or `device_id` to an authenticated `account_id` at a specific `link_timestamp`.

Produce two Parquet files in `/app/output/`:

---

**Output 1: `/app/output/canonical_user_events.parquet`**

Columns (exact names and types):
- `canonical_user_id` VARCHAR
- `event_id` VARCHAR
- `event_timestamp` TIMESTAMP (UTC)
- `event_name` VARCHAR
- `amount_usd` DOUBLE
- `metadata` VARCHAR (JSON string of all unmapped fields)

Processing rules:
1. Map every field to canonical names using `schema_mapping.json` `field_aliases`. Flatten nested structures (e.g. `event.id` → `event_id`). Any unmapped or legacy fields from the raw nested JSON must be preserved and packed into a valid JSON string column named `metadata`.
2. Drop any records where the `event_id` is a JSON null, an empty string, or a literal string placeholder (such as 'null', 'N/A', 'None', or 'NULL'). Also drop any record where the `event_timestamp` is null or not parseable as a UTC datetime. Do not drop records for any other reason.
3. Deduplicate on `event_id`: if the same `event_id` appears in both server and client logs, keep the server log record and discard the client log record.
4. Resolve `canonical_user_id` point-in-time as of each event's `event_timestamp` (`t`):
   - First, check for any qualifying links using the event's `device_id` (from metadata or record). If one or more device links exist at `<= t`, use the earliest device link. ONLY if no qualifying device link exists, check for qualifying links using the `anonymous_id` (and use the earliest of those). If a `device_id` links to an `anonymous_id`, and that `anonymous_id` links to an `account_id`, you must resolve the chain (`device -> anon -> account`) provided both links have a `link_timestamp <= t`. Preserve device-first priority. If an identity chain is incomplete (e.g., a `device_id` links to an `anonymous_id`, but that `anonymous_id` does not have a qualifying link to an `account_id` at `<= t`), you must resolve the identity to the furthest valid step in the chain (in this case, the `anonymous_id`).
   - If no qualifying link exists at or before `t`, set `canonical_user_id = "anon:<anonymous_id_or_actor_id>"`.
   - Never use a link whose `link_timestamp > t`.

5. Set `amount_usd = 0.0` (not NULL) for events with no monetary amount.

---

**Output 2: `/app/output/user_daily_features.parquet`**

Columns:
- `canonical_user_id` VARCHAR
- `snapshot_date` DATE
- `cumulative_spend_30d` DOUBLE — sum of `amount_usd` where `snapshot_time - 30 days < event_timestamp <= snapshot_time` (snapshot_time = `snapshot_date 23:59:59 UTC`)
- `active_days_7d` INT — count of distinct UTC calendar days with ≥ 1 event where `snapshot_time - 7 days < event_timestamp <= snapshot_time`

The table must contain one row per (`canonical_user_id`, `snapshot_date`) for **every calendar day from the user's first observed `event_timestamp` (inclusive, calendar day in UTC) through `2026-06-30` (inclusive)**. There must be no missing days for any active user.
