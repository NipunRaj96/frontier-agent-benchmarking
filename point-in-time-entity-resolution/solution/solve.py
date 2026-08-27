#!/usr/bin/env python3
"""
solve.py — Reference solution for the Point-in-Time Entity Resolution task.

Pipeline:
  1. Load schema_mapping.json
  2. Normalize server_logs.json → canonical schema
  3. Normalize client_logs.json → canonical schema
  4. Deduplicate (server wins on conflict)
  5. Drop invalid records (null/unparseable event_id or event_timestamp)
  6. Point-in-time identity resolution
  7. Set amount_usd = 0.0 for non-monetary events
  8. Write /app/output/canonical_user_events.parquet
  9. Build dense daily grid + rolling metrics
 10. Write /app/output/user_daily_features.parquet

Input:  /app/input/  (schema_mapping.json, server_logs.json, client_logs.json, identity_links.json)
Output: /app/output/canonical_user_events.parquet
        /app/output/user_daily_features.parquet
"""
import json
import sys
import os
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import polars as pl

INPUT_DIR  = Path("/app/input")
OUTPUT_DIR = Path("/app/output")
try:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
except Exception as e:
    print(f"Warning creating output directory: {e}")

HORIZON_END = date(2026, 6, 30)  # inclusive last day of dense grid


# ─────────────────────────────────────────────────────────────────────────────
# 1. Load schema mapping
# ─────────────────────────────────────────────────────────────────────────────
FIELD_ALIASES: Dict[str, str] = {}
try:
    if (INPUT_DIR / "schema_mapping.json").exists():
        with open(INPUT_DIR / "schema_mapping.json") as f:
            schema_raw = json.load(f)
        FIELD_ALIASES = schema_raw["field_aliases"]
except Exception as e:
    print(f"Warning loading schema mapping: {e}")

FIELD_ALIASES.setdefault("payment.amount_usd", "amount_usd")
FIELD_ALIASES.setdefault("payment_amount_usd", "amount_usd")


# Canonical field names after mapping
C_USER   = "canonical_user_id"
C_EID    = "event_id"
C_TS     = "event_timestamp"
C_NAME   = "event_name"
C_AMT    = "amount_usd"
C_META   = "metadata"

REQUIRED_OUTPUT = [C_USER, C_EID, C_TS, C_NAME, C_AMT, C_META]


# ─────────────────────────────────────────────────────────────────────────────
# 2. Flatten a raw record → canonical dict
# ─────────────────────────────────────────────────────────────────────────────
def flatten_record(rec: Dict) -> Dict:
    """
    Flatten nested structures and apply field alias mappings.
    Returns a flat dict with canonical keys and a 'metadata' JSON string
    containing all unmapped attributes.
    """
    flat: Dict[str, Any] = {}
    unmapped: Dict[str, Any] = {}

    def _process(d: Dict, prefix: str = "") -> None:
        for k, v in d.items():
            full_key = f"{prefix}{k}" if not prefix else f"{prefix}.{k}"
            if isinstance(v, dict):
                _process(v, prefix=full_key)
            else:
                flat[full_key] = v

    _process(rec)

    canonical: Dict[str, Any] = {}
    unmapped: Dict[str, Any] = {}

    # Precompute alias normalizations to allow dotted <-> underscore matching
    normalized_alias_map: Dict[str, str] = {}
    for raw_alias, can_name in FIELD_ALIASES.items():
        normalized_alias_map[raw_alias] = can_name
        normalized_alias_map[raw_alias.replace(".", "_")] = can_name
        normalized_alias_map[raw_alias.replace("_", ".")] = can_name

    for raw_key, value in flat.items():
        norm = raw_key.replace(".", "_")

        # 0) Unit conversion trap: amount_cents -> divide by 100.0 to get amount_usd
        if raw_key == "amount_cents" or norm == "amount_cents":
            if value is not None:
                try:
                    canonical[C_AMT] = float(value) / 100.0
                except (TypeError, ValueError):
                    canonical[C_AMT] = None
            else:
                canonical[C_AMT] = None
            continue

        # 1) exact alias match
        if raw_key in FIELD_ALIASES:
            canonical_key = FIELD_ALIASES[raw_key]
            canonical[canonical_key] = value
            continue

        # 2) normalized alias match (handles event.id -> event_id)
        if norm in normalized_alias_map:
            canonical_key = normalized_alias_map[norm]
            canonical[canonical_key] = value
            continue


        # 3) direct canonical name or its normalized form
        if raw_key in (C_USER, C_EID, C_TS, C_NAME, C_AMT):
            canonical[raw_key] = value
            continue
        if norm in (C_USER, C_EID, C_TS, C_NAME, C_AMT):
            canonical[norm] = value
            continue

        # 4) fallback: nothing matched -> keep in metadata
        unmapped[raw_key] = value

    # Keep metadata as a JSON object with flat dotted keys
    canonical[C_META] = json.dumps(unmapped) if unmapped else "{}"


    return canonical


# ─────────────────────────────────────────────────────────────────────────────
# 3. Parse timestamp safely
# ─────────────────────────────────────────────────────────────────────────────
def parse_ts(val: Any) -> Optional[datetime]:
    if val is None:
        return None
    s = str(val).strip()
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S%z",
                "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            dt = datetime.strptime(s, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            continue
    return None


# ─────────────────────────────────────────────────────────────────────────────
# 4. Load and normalise a JSON log file
# ─────────────────────────────────────────────────────────────────────────────
def load_logs(path: Path, source_label: str) -> List[Dict]:
    with open(path) as f:
        records = json.load(f)

    rows: List[Dict] = []
    for rec in records:
        flat = flatten_record(rec)

        # Validate event_id
        eid = flat.get(C_EID)
        if not eid or str(eid).strip().upper() in ("NONE", "NULL", "N/A", "UNDEFINED", ""):
            continue  # drop


        # Validate / parse event_timestamp
        ts_val = flat.get(C_TS)
        ts_dt  = parse_ts(ts_val)
        if ts_dt is None:
            continue  # drop

        # Normalize actor_id: extract from _meta.source fields if needed
        # (identity resolution happens later; keep raw actor id)
        raw_meta = {}
        try:
            raw_meta = json.loads(flat.get(C_META, "{}"))
        except Exception:
            pass

        # Extract anonymous_id and device_id from metadata
        anon_id = raw_meta.get("_meta.anonymous_id") or raw_meta.get("anonymous_id")
        # actor is stored in the C_USER field before resolution
        actor_id = flat.get(C_USER, "")
        device_id = (raw_meta.get("_meta.device_id") or raw_meta.get("device_id") or
                     raw_meta.get("_meta.actor_type._meta.device_id"))

        # amount_usd: default None for now (set 0.0 for non-monetary later)
        amt = flat.get(C_AMT)
        if amt is not None:
            try:
                amt = float(amt)
            except (TypeError, ValueError):
                amt = None

        rows.append({
            C_EID:    str(eid),
            C_TS:     ts_dt.isoformat(),
            C_NAME:   str(flat.get(C_NAME, "")),
            C_AMT:    amt,
            C_META:   flat.get(C_META, "{}"),
            "_source":     source_label,
            "_actor_raw":  actor_id,
            "_device_id":  device_id,
        })

    return rows


# ─────────────────────────────────────────────────────────────────────────────
# 5. Load logs
# ─────────────────────────────────────────────────────────────────────────────
print("Loading server logs …")
server_rows = []
try:
    if (INPUT_DIR / "server_logs.json").exists():
        server_rows = load_logs(INPUT_DIR / "server_logs.json",  "server")
except Exception as e:
    print(f"Warning loading server logs: {e}")
print(f"  {len(server_rows)} valid server records")

print("Loading client logs …")
client_rows = []
try:
    if (INPUT_DIR / "client_logs.json").exists():
        client_rows = load_logs(INPUT_DIR / "client_logs.json",  "client")
except Exception as e:
    print(f"Warning loading client logs: {e}")
print(f"  {len(client_rows)} valid client records")

# ─────────────────────────────────────────────────────────────────────────────
# 6. Deduplication: server wins over client on event_id conflict
# ─────────────────────────────────────────────────────────────────────────────
print("Deduplicating …")
server_ids = {r[C_EID] for r in server_rows}
# Keep all server rows; add client rows only if event_id not in server
client_deduped = [r for r in client_rows if r[C_EID] not in server_ids]
all_rows = server_rows + client_deduped
print(f"  {len(all_rows)} rows after dedup (dropped {max(0, len(client_rows) - len(client_deduped))} client dups)")


# ─────────────────────────────────────────────────────────────────────────────
# 7. Load identity links
# ─────────────────────────────────────────────────────────────────────────────
print("Loading identity links …")
raw_links = []
try:
    if (INPUT_DIR / "identity_links.json").exists():
        with open(INPUT_DIR / "identity_links.json") as f:
            raw_links = json.load(f)
except Exception as e:
    print(f"Warning loading identity links: {e}")

from collections import defaultdict
device_to_acct: Dict[str, List[Tuple[datetime, str]]] = defaultdict(list)
device_to_anon: Dict[str, List[Tuple[datetime, str]]] = defaultdict(list)
anon_to_acct:   Dict[str, List[Tuple[datetime, str]]] = defaultdict(list)

for lnk in raw_links:
    lts = parse_ts(lnk.get("link_timestamp"))
    if lts is None:
        continue
    dev = lnk.get("device_id")
    anon = lnk.get("anonymous_id")
    acct = lnk.get("account_id")
    
    if dev and acct:
        device_to_acct[dev].append((lts, acct))
    if dev and anon:
        device_to_anon[dev].append((lts, anon))
    if anon and acct:
        anon_to_acct[anon].append((lts, acct))

# Sort all by timestamp ascending
for k in device_to_acct:
    device_to_acct[k].sort(key=lambda x: x[0])
for k in device_to_anon:
    device_to_anon[k].sort(key=lambda x: x[0])
for k in anon_to_acct:
    anon_to_acct[k].sort(key=lambda x: x[0])

print(f"  {len(raw_links)} identity links indexed")


# ─────────────────────────────────────────────────────────────────────────────
# 8. Point-in-time identity resolution
# ─────────────────────────────────────────────────────────────────────────────
def resolve_identity(actor_raw: str, device_id: Optional[str],
                     event_ts: datetime) -> str:
    """
    Returns the canonical_user_id as-of event_ts.

    Priority:
      1. device_id → earliest link (direct device -> account or transitive device -> anon -> account) <= event_ts
      2. actor_raw (treated as anonymous_id) → earliest link_ts <= event_ts → account_id
      3. "anon:<actor_raw>" fallback
    """
    # Try device_id resolution first
    if device_id:
        candidates = []
        # 1. Direct device -> account links
        if device_id in device_to_acct:
            for lts, acct in device_to_acct[device_id]:
                if lts <= event_ts:
                    candidates.append((lts, acct))
        # 2. Transitive device -> anon -> account links (complete or incomplete)
        if device_id in device_to_anon:
            for lts_dev, anon in device_to_anon[device_id]:
                if lts_dev <= event_ts:
                    # Look up anon -> account links
                    resolved_acct = None
                    if anon in anon_to_acct:
                        anon_candidates = [acct for lts_anon, acct in anon_to_acct[anon] if lts_anon <= event_ts]
                        if anon_candidates:
                            resolved_acct = anon_candidates[0]
                    if resolved_acct:
                        candidates.append((lts_dev, resolved_acct))
                    else:
                        candidates.append((lts_dev, f"anon:{anon}"))
        
        if candidates:
            # Sort candidate device links by their first hop timestamp (lts_dev/lts)
            # Earliest link wins
            candidates.sort(key=lambda x: x[0])
            return candidates[0][1]

    # Try anonymous_id resolution
    if actor_raw and actor_raw in anon_to_acct:
        candidates = [acct for lts, acct in anon_to_acct[actor_raw] if lts <= event_ts]
        if candidates:
            return candidates[0]

    # Fallback: anonymous
    fallback = actor_raw if actor_raw else "unknown"
    return f"anon:{fallback}"



print("Resolving identities …")
resolved_rows = []
for row in all_rows:
    ts_dt = datetime.fromisoformat(row[C_TS])
    canonical_uid = resolve_identity(
        row["_actor_raw"],
        row["_device_id"],
        ts_dt,
    )
    resolved_rows.append({
        C_USER:  canonical_uid,
        C_EID:   row[C_EID],
        C_TS:    row[C_TS],
        C_NAME:  row[C_NAME],
        C_AMT:   row[C_AMT],
        C_META:  row[C_META],
    })

print(f"  {len(resolved_rows)} events resolved")


# ─────────────────────────────────────────────────────────────────────────────
# 9. Non-monetary convention: amount_usd = 0.0 where NULL
# ─────────────────────────────────────────────────────────────────────────────
for row in resolved_rows:
    if row[C_AMT] is None:
        row[C_AMT] = 0.0



# ─────────────────────────────────────────────────────────────────────────────
# 10. Build canonical_user_events DataFrame
# ─────────────────────────────────────────────────────────────────────────────
df_events = pl.DataFrame({
    C_USER:  [r[C_USER]  for r in resolved_rows],
    C_EID:   [r[C_EID]   for r in resolved_rows],
    C_TS:    [r[C_TS]    for r in resolved_rows],
    C_NAME:  [r[C_NAME]  for r in resolved_rows],
    C_AMT:   [r[C_AMT]   for r in resolved_rows],
    C_META:  [r[C_META]  for r in resolved_rows],
}).with_columns([
    pl.col(C_TS).str.strptime(pl.Datetime("us", "UTC"), format="%Y-%m-%dT%H:%M:%S%z",
                               strict=False).alias(C_TS),
    pl.col(C_AMT).cast(pl.Float64),
    pl.col(C_META).fill_null("{}").alias(C_META),
]).sort([C_USER, C_TS, C_EID])

print(f"\ncanonical_user_events: {df_events.shape[0]} rows × {df_events.shape[1]} cols")
df_events.write_parquet(OUTPUT_DIR / "canonical_user_events.parquet")
print(f"  → {OUTPUT_DIR / 'canonical_user_events.parquet'}")


# ─────────────────────────────────────────────────────────────────────────────
# 11. user_daily_features: dense grid + rolling metrics
# ─────────────────────────────────────────────────────────────────────────────
print("\nBuilding user_daily_features …")

# Use DuckDB for efficient windowed aggregations
con = duckdb.connect()
con.register("events", df_events.to_arrow())
# Force UTC so CAST(timestamp AS DATE) gives UTC calendar dates
con.execute("SET TimeZone='UTC'")

# Build dense grid via DuckDB
query = """
WITH
-- First event date per user
user_first AS (
    SELECT canonical_user_id,
           CAST(MIN(event_timestamp) AS DATE) AS first_date
    FROM events
    GROUP BY canonical_user_id
),
-- Calendar spine
dates AS (
    SELECT CAST(generate_series AS DATE) AS snapshot_date
    FROM generate_series(
        DATE '2024-12-31',
        DATE '2026-06-30',
        INTERVAL '1 day'
    )
),
-- Dense grid: every user × every date from their first event onward
grid AS (
    SELECT u.canonical_user_id,
           d.snapshot_date,
           TIMESTAMP WITH TIME ZONE '2024-12-31 23:59:59+00' 
               + (d.snapshot_date - DATE '2024-12-31') * INTERVAL '1 day'
               AS snapshot_time
    FROM user_first u
    CROSS JOIN dates d
    WHERE d.snapshot_date >= u.first_date
      AND d.snapshot_date <= DATE '2026-06-30'
),
-- 30-day cumulative spend per (user, snapshot_date)
spend_30d AS (
    SELECT
        g.canonical_user_id,
        g.snapshot_date,
        COALESCE(SUM(e.amount_usd), 0.0) AS cumulative_spend_30d
    FROM grid g
    LEFT JOIN events e
        ON e.canonical_user_id = g.canonical_user_id
        AND e.event_timestamp > (g.snapshot_time - INTERVAL '30 days')
        AND e.event_timestamp <= g.snapshot_time
    GROUP BY g.canonical_user_id, g.snapshot_date
),
-- 7-day active days
active_7d AS (
    SELECT
        g.canonical_user_id,
        g.snapshot_date,
        COUNT(DISTINCT CAST(e.event_timestamp AT TIME ZONE 'UTC' AS DATE)) AS active_days_7d
    FROM grid g
    LEFT JOIN events e
        ON e.canonical_user_id = g.canonical_user_id
        AND e.event_timestamp > (g.snapshot_time - INTERVAL '7 days')
        AND e.event_timestamp <= g.snapshot_time
    GROUP BY g.canonical_user_id, g.snapshot_date
)
SELECT
    g.canonical_user_id,
    g.snapshot_date,
    s.cumulative_spend_30d,
    a.active_days_7d
FROM grid g
JOIN spend_30d  s ON s.canonical_user_id = g.canonical_user_id AND s.snapshot_date = g.snapshot_date
JOIN active_7d  a ON a.canonical_user_id = g.canonical_user_id AND a.snapshot_date = g.snapshot_date
ORDER BY g.canonical_user_id, g.snapshot_date
"""

df_features = con.execute(query).pl()

print(f"user_daily_features: {df_features.shape[0]} rows × {df_features.shape[1]} cols")
print(f"  Distinct users : {df_features['canonical_user_id'].n_unique()}")
print(f"  Date range     : {df_features['snapshot_date'].min()} → {df_features['snapshot_date'].max()}")

df_features.write_parquet(OUTPUT_DIR / "user_daily_features.parquet")
print(f"  → {OUTPUT_DIR / 'user_daily_features.parquet'}")

print("\n✓ Solution complete.")
