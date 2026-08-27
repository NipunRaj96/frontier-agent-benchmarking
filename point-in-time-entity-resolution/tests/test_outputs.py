"""
test_outputs.py — Verifier for the Point-in-Time Entity Resolution task.

Reads:
  /app/output/canonical_user_events.parquet
  /app/output/user_daily_features.parquet
  /app/input/server_logs.json
  /app/input/client_logs.json
  /app/input/identity_links.json
  /app/input/schema_mapping.json

Ground-truth expected values are computed here from the raw inputs so that any
valid correct implementation passes; no hard-coded expected dataframes.
"""

import json
import math
import re
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import duckdb
import polars as pl
import pytest

# ── Paths ──────────────────────────────────────────────────────────────────────
INPUT_DIR  = Path("/app/input")
OUTPUT_DIR = Path("/app/output")
EVENTS_FILE   = OUTPUT_DIR / "canonical_user_events.parquet"
FEATURES_FILE = OUTPUT_DIR / "user_daily_features.parquet"

HORIZON_END = date(2026, 6, 30)

TOLERANCE = 1e-4  # floating-point tolerance for monetary metrics

# ── Shared fixture-level helpers ───────────────────────────────────────────────

def _load_events() -> pl.DataFrame:
    return pl.read_parquet(EVENTS_FILE)


def _load_features() -> pl.DataFrame:
    return pl.read_parquet(FEATURES_FILE)


# ══════════════════════════════════════════════════════════════════════════════
# Test 1: File existence and schema integrity
# ══════════════════════════════════════════════════════════════════════════════

def test_output_files_exist():
    """Both output Parquet files must exist and be non-empty."""
    assert EVENTS_FILE.exists(),   f"Missing: {EVENTS_FILE}"
    assert FEATURES_FILE.exists(), f"Missing: {FEATURES_FILE}"
    assert EVENTS_FILE.stat().st_size > 0,   "canonical_user_events.parquet is empty"
    assert FEATURES_FILE.stat().st_size > 0, "user_daily_features.parquet is empty"


def test_events_schema():
    """
    canonical_user_events.parquet must have exactly the required columns
    with compatible types.
    """
    df = _load_events()
    schema = df.schema

    required = {
        "canonical_user_id": pl.Utf8,
        "event_id":          pl.Utf8,
        "event_name":        pl.Utf8,
        "amount_usd":        pl.Float64,
        "metadata":          pl.Utf8,
    }
    for col, expected_type in required.items():
        assert col in schema, f"Missing column '{col}' in canonical_user_events"
        assert schema[col] == expected_type or schema[col].base_type() == expected_type, \
            f"Column '{col}' has type {schema[col]}, expected {expected_type}"

    # event_timestamp must be a Datetime type (UTC)
    assert "event_timestamp" in schema, "Missing column 'event_timestamp'"
    assert schema["event_timestamp"].base_type() == pl.Datetime, \
        f"event_timestamp must be Datetime, got {schema['event_timestamp']}"


def test_features_schema():
    """
    user_daily_features.parquet must have the required columns.
    """
    df = _load_features()
    schema = df.schema

    assert "canonical_user_id"  in schema, "Missing 'canonical_user_id'"
    assert "snapshot_date"       in schema, "Missing 'snapshot_date'"
    assert "cumulative_spend_30d" in schema, "Missing 'cumulative_spend_30d'"
    assert "active_days_7d"      in schema, "Missing 'active_days_7d'"

    assert schema["cumulative_spend_30d"].base_type() == pl.Float64, \
        "cumulative_spend_30d must be Float64"
    assert schema["active_days_7d"].base_type() in (pl.Int32, pl.Int64, pl.UInt32, pl.UInt64), \
        "active_days_7d must be an integer type"


# ══════════════════════════════════════════════════════════════════════════════
# Test 2: Primary key uniqueness in events
# ══════════════════════════════════════════════════════════════════════════════

def test_event_id_unique():
    """
    After deduplication, event_id must be unique across all rows in
    canonical_user_events.parquet.
    """
    df = _load_events()
    total     = df.height
    unique_id = df["event_id"].n_unique()
    assert unique_id == total, (
        f"Duplicate event_ids found: {total} rows but only {unique_id} unique event_ids"
    )


def test_features_pk_unique():
    """
    (canonical_user_id, snapshot_date) must be a unique primary key in
    user_daily_features.parquet.
    """
    df = _load_features()
    total = df.height
    unique_pk = df.select(["canonical_user_id", "snapshot_date"]).unique().height
    assert unique_pk == total, (
        f"Duplicate (user, date) pairs in user_daily_features: {total} rows, {unique_pk} unique"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Test 3: Bad records must be dropped
# ══════════════════════════════════════════════════════════════════════════════

def _parse_ts(val) -> Optional[datetime]:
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


def _extract_eid_from_raw(rec: dict) -> Optional[str]:
    """Extract event_id equivalent from a raw log record across schema versions."""
    for field in ("event_id", "txn_id", "eid", "evt_id"):
        v = rec.get(field)
        if v is not None:
            return str(v)
    ev = rec.get("event")
    if isinstance(ev, dict):
        v = ev.get("id")
        if v is not None:
            return str(v)
    return None


def _extract_ts_from_raw(rec: dict) -> Optional[str]:
    for field in ("event_timestamp", "timestamp", "ts", "created_at", "event_ts"):
        v = rec.get(field)
        if v is not None:
            return str(v)
    ev = rec.get("event")
    if isinstance(ev, dict):
        v = ev.get("ts")
        if v is not None:
            return str(v)
    return None


def test_bad_records_dropped():
    """
    Records with null/missing event_id or unparseable event_timestamp must not
    appear in canonical_user_events.parquet.
    """
    with open(INPUT_DIR / "server_logs.json") as f:
        server = json.load(f)
    with open(INPUT_DIR / "client_logs.json") as f:
        client = json.load(f)

    bad_eids: Set[str] = set()
    bad_ts_eids: Set[str] = set()

    for rec in server + client:
        eid = _extract_eid_from_raw(rec)
        ts_str = _extract_ts_from_raw(rec)

        if not eid or eid in ("None", "null", ""):
            # null event_id — track by ts or skip
            continue
        ts_dt = _parse_ts(ts_str)
        if ts_dt is None:
            bad_ts_eids.add(eid)

    df = _load_events()
    present_ids = set(df["event_id"].to_list())

    for bad_eid in bad_ts_eids:
        assert bad_eid not in present_ids, (
            f"Record with unparseable timestamp (event_id={bad_eid}) must be dropped"
        )


# ══════════════════════════════════════════════════════════════════════════════
# Test 4: Valid records not incorrectly dropped
# ══════════════════════════════════════════════════════════════════════════════

def _flatten_record_aliases(rec: dict) -> dict:
    """
    Flatten nested record and apply field aliases — mirrors solve.py's logic.
    Returns dict with canonical field names.
    """
    FIELD_ALIASES = {
        "user_id": "canonical_user_id", "account_uuid": "canonical_user_id",
        "uid": "canonical_user_id",
        "txn_id": "event_id", "transaction_id": "event_id",
        "eid": "event_id", "evt_id": "event_id",
        "ts": "event_timestamp", "timestamp": "event_timestamp",
        "event_ts": "event_timestamp", "created_at": "event_timestamp",
        "event_type": "event_name", "evt_name": "event_name", "action": "event_name",
        "value": "amount_usd", "amount": "amount_usd",
        "amount_cents": "amount_usd", "payment_amount": "amount_usd",
    }
    CANONICAL = {"canonical_user_id", "event_id", "event_timestamp", "event_name", "amount_usd"}

    flat: dict = {}
    def _process(d: dict, prefix: str = "") -> None:
        for k, v in d.items():
            full_key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                _process(v, prefix=full_key)
            else:
                flat[full_key] = v
    _process(rec)

    canonical: dict = {}
    unmapped: dict = {}
    FIELD_ALIASES.setdefault("payment.amount_usd", "amount_usd")
    FIELD_ALIASES.setdefault("payment_amount_usd", "amount_usd")

    normalized_alias_map: dict = {}
    for raw_alias, can_name in FIELD_ALIASES.items():
        normalized_alias_map[raw_alias] = can_name
        normalized_alias_map[raw_alias.replace(".", "_")] = can_name
        normalized_alias_map[raw_alias.replace("_", ".")] = can_name



    for raw_key, value in flat.items():
        norm = raw_key.replace(".", "_")
        if raw_key == "amount_cents" or norm == "amount_cents":
            if value is not None:
                try:
                    canonical["amount_usd"] = float(value) / 100.0
                except (TypeError, ValueError):
                    canonical["amount_usd"] = None
            else:
                canonical["amount_usd"] = None
            continue
        if raw_key in FIELD_ALIASES:
            canonical[FIELD_ALIASES[raw_key]] = value
            continue

        norm = raw_key.replace(".", "_")
        if norm in normalized_alias_map:
            canonical[normalized_alias_map[norm]] = value
            continue
        if raw_key in CANONICAL:
            canonical[raw_key] = value
            continue
        if norm in CANONICAL:
            canonical[norm] = value
            continue

        unmapped[raw_key] = value

    canonical["metadata"] = json.dumps(unmapped) if unmapped else "{}"
    return canonical



def _rederive_ground_truth_events() -> pl.DataFrame:
    """
    Independently load raw server_logs.json and client_logs.json, deduplicate
    preferring server events, and resolve canonical_user_id point-in-time
    using identity_links.json with strict device-first priority.
    """
    with open(INPUT_DIR / "server_logs.json") as f:
        server = json.load(f)
    with open(INPUT_DIR / "client_logs.json") as f:
        client = json.load(f)
    with open(INPUT_DIR / "identity_links.json") as f:
        links = json.load(f)

    device_to_acct = defaultdict(list)
    device_to_anon = defaultdict(list)
    anon_to_acct   = defaultdict(list)
    for lnk in links:
        lts = _parse_ts(lnk.get("link_timestamp"))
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

    for k in device_to_acct:
        device_to_acct[k].sort(key=lambda x: x[0])
    for k in device_to_anon:
        device_to_anon[k].sort(key=lambda x: x[0])
    for k in anon_to_acct:
        anon_to_acct[k].sort(key=lambda x: x[0])

    valid_records = {}

    def _process_log(recs: List[dict]):
        for rec in recs:
            flat = _flatten_record_aliases(rec)
            eid = flat.get("event_id")
            if not eid or str(eid).strip().upper() in ("NONE", "NULL", "N/A", "UNDEFINED", ""):
                continue
            ts_dt = _parse_ts(flat.get("event_timestamp"))
            if ts_dt is None:
                continue

            raw_meta = {}
            try:
                raw_meta = json.loads(flat.get("metadata", "{}"))
            except Exception:
                pass

            actor_id = flat.get("canonical_user_id", "")
            device_id = (raw_meta.get("_meta.device_id") or raw_meta.get("device_id") or
                         raw_meta.get("_meta.actor_type._meta.device_id"))

            amt = flat.get("amount_usd")
            if amt is not None:
                try:
                    amt = float(amt)
                except (TypeError, ValueError):
                    amt = None

            valid_records[str(eid)] = {
                "event_id": str(eid),
                "event_timestamp": ts_dt,
                "event_name": str(flat.get("event_name", "")),
                "amount_usd": amt if amt is not None else 0.0,
                "_actor_raw": str(actor_id),
                "_device_id": device_id,
                "metadata": flat.get("metadata", "{}"),
            }

    _process_log(client)
    _process_log(server)  # Server overwrites client on deduplication

    rows = []
    for eid, rec in valid_records.items():
        event_ts = rec["event_timestamp"]
        dev_id   = rec["_device_id"]
        actor    = rec["_actor_raw"]

        canonical_uid = None
        # 1. Device-first priority
        if dev_id:
            dev_candidates = []
            if dev_id in device_to_acct:
                for lts, acct in device_to_acct[dev_id]:
                    if lts <= event_ts:
                        dev_candidates.append((lts, acct))
            if dev_id in device_to_anon:
                for lts_dev, anon in device_to_anon[dev_id]:
                    if lts_dev <= event_ts:
                        resolved_acct = None
                        if anon in anon_to_acct:
                            anon_candidates = [acct for lts_anon, acct in anon_to_acct[anon] if lts_anon <= event_ts]
                            if anon_candidates:
                                resolved_acct = anon_candidates[0]
                        if resolved_acct:
                            dev_candidates.append((lts_dev, resolved_acct))
                        else:
                            dev_candidates.append((lts_dev, f"anon:{anon}"))
            if dev_candidates:
                dev_candidates.sort(key=lambda x: x[0])
                canonical_uid = dev_candidates[0][1]

        # 2. ONLY if no qualifying device link, check anonymous_id
        if not canonical_uid and actor and actor in anon_to_acct:
            candidates = [acct for lts, acct in anon_to_acct[actor] if lts <= event_ts]
            if candidates:
                canonical_uid = candidates[0]

        # 3. Fallback
        if not canonical_uid:
            fallback = actor if actor else "unknown"
            canonical_uid = f"anon:{fallback}"

        rows.append({
            "canonical_user_id": canonical_uid,
            "event_id": eid,
            "event_timestamp": event_ts,
            "event_name": rec["event_name"],
            "amount_usd": rec["amount_usd"],
            "metadata": rec["metadata"],
        })

    return pl.DataFrame(rows)


def _rederive_ground_truth_features(gt_events: pl.DataFrame) -> pl.DataFrame:
    con = duckdb.connect()
    con.register("events", gt_events.to_arrow())
    con.execute("SET TimeZone='UTC'")
    query = """
    WITH
    user_first AS (
        SELECT canonical_user_id,
               CAST(MIN(event_timestamp) AS DATE) AS first_date
        FROM events
        GROUP BY canonical_user_id
    ),
    dates AS (
        SELECT CAST(generate_series AS DATE) AS snapshot_date
        FROM generate_series(
            DATE '2024-12-31',
            DATE '2026-06-30',
            INTERVAL '1 day'
        )
    ),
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
    return con.execute(query).pl()





def test_valid_records_not_dropped():
    """
    The total number of events in canonical_user_events must be at least the
    number of unique valid server event_ids (server events are authoritative).
    Uses the same flatten+alias logic as the reference solution so the comparison
    is apples-to-apples across all schema versions.
    """
    with open(INPUT_DIR / "server_logs.json") as f:
        server = json.load(f)
    with open(INPUT_DIR / "client_logs.json") as f:
        client = json.load(f)

    valid_server_ids: Set[str] = set()
    valid_client_ids: Set[str] = set()

    for rec in server:
        flat = _flatten_record_aliases(rec)
        eid = flat.get("event_id")
        ts_str = flat.get("event_timestamp")
        if not eid or str(eid).strip().upper() in ("NONE", "NULL", "N/A", "UNDEFINED", ""):
            continue
        if _parse_ts(ts_str) is None:
            continue
        valid_server_ids.add(str(eid))

    for rec in client:
        flat = _flatten_record_aliases(rec)
        eid = flat.get("event_id")
        ts_str = flat.get("event_timestamp")
        if not eid or str(eid).strip().upper() in ("NONE", "NULL", "N/A", "UNDEFINED", ""):
            continue
        if _parse_ts(ts_str) is None:
            continue
        valid_client_ids.add(str(eid))

    # After dedup: all server + client-only (server wins on conflict)
    expected_ids = valid_server_ids | (valid_client_ids - valid_server_ids)
    expected_count = len(expected_ids)

    df = _load_events()
    actual_count = df.height

    assert actual_count == expected_count, (
        f"Expected {expected_count} events after dedup + bad-record drop "
        f"(using same field-alias mapping as the solution), got {actual_count}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Test 5: Point-in-time identity resolution correctness
# ══════════════════════════════════════════════════════════════════════════════

def _build_identity_index() -> Tuple[Dict, Dict]:
    """Return (device_links, anon_links) sorted by link_timestamp asc."""
    with open(INPUT_DIR / "identity_links.json") as f:
        raw_links = json.load(f)

    device_links: Dict[str, List[Tuple]] = defaultdict(list)
    anon_links:   Dict[str, List[Tuple]] = defaultdict(list)

    for lnk in raw_links:
        lts = _parse_ts(lnk.get("link_timestamp"))
        if lts is None:
            continue
        acct = lnk.get("account_id", "")
        dev_id = lnk.get("device_id")
        anon_id = lnk.get("anonymous_id")
        if dev_id:
            device_links[dev_id].append((lts, acct))
        if anon_id:
            anon_links[anon_id].append((lts, acct))

    for k in device_links:
        device_links[k].sort(key=lambda x: x[0])
    for k in anon_links:
        anon_links[k].sort(key=lambda x: x[0])

    return dict(device_links), dict(anon_links)


def test_anon_prefix_for_unlinked_events():
    """
    Any event whose actor was never linked to an account (no link exists at all)
    must have canonical_user_id starting with 'anon:'.
    """
    device_links, anon_links = _build_identity_index()

    all_linked_anon: Set[str] = set(anon_links.keys())
    all_linked_dev:  Set[str] = set(device_links.keys())

    df = _load_events()
    # Find rows whose canonical_user_id does NOT start with 'anon:' and
    # whose actor is in neither link set — these would be errors.
    # We do this at the metadata level; the key check is that anon: prefix
    # is present when the raw actor was never linked.
    anon_rows = df.filter(pl.col("canonical_user_id").str.starts_with("anon:"))
    non_anon_rows = df.filter(~pl.col("canonical_user_id").str.starts_with("anon:"))

    # All non-anon canonical_user_ids must look like real account_ids (acc_*)
    # or at minimum not start with "anon_sess_" (which would be an unresolved anonymous id)
    bad = non_anon_rows.filter(
        pl.col("canonical_user_id").str.starts_with("anon_sess_")
    )
    assert bad.height == 0, (
        f"Found {bad.height} rows where raw anonymous_id was used as canonical_user_id "
        f"without the 'anon:' prefix"
    )


def test_no_future_link_leakage():
    """
    No event may use an identity link whose link_timestamp is strictly after
    the event's event_timestamp.

    We check this by replaying resolution for a sample of non-anon events and
    verifying the link_timestamp of the assigned account is <= event_timestamp.
    """
    device_links, anon_links = _build_identity_index()

    # Build reverse map: account_id → sorted list of (link_ts, dev_or_anon_id, kind)
    acct_earliest_link: Dict[str, datetime] = {}
    for dev_id, pairs in device_links.items():
        for ts, acct in pairs:
            if not acct:
                continue
            if acct not in acct_earliest_link or ts < acct_earliest_link[acct]:
                acct_earliest_link[acct] = ts
    for anon_id, pairs in anon_links.items():
        for ts, acct in pairs:
            if not acct:
                continue
            if acct not in acct_earliest_link or ts < acct_earliest_link[acct]:
                acct_earliest_link[acct] = ts


    df = _load_events()
    non_anon = df.filter(~pl.col("canonical_user_id").str.starts_with("anon:"))

    violations = 0
    for row in non_anon.iter_rows(named=True):
        acct = row["canonical_user_id"]
        evt_ts = row["event_timestamp"]
        if isinstance(evt_ts, datetime):
            if evt_ts.tzinfo is None:
                evt_ts = evt_ts.replace(tzinfo=timezone.utc)
        else:
            continue

        earliest_link_ts = acct_earliest_link.get(acct)
        assert earliest_link_ts is not None, (
            f"Account '{acct}' assigned in canonical_user_events is not present in identity_links.json"
        )
        if earliest_link_ts > evt_ts:
            violations += 1


    assert violations == 0, (
        f"Found {violations} events where the assigned account's earliest link_timestamp "
        f"is after the event_timestamp (future data leakage)"
    )


def test_tie_break_earliest_account():
    """
    For device_ids that map to multiple accounts, the canonical_user_id must be
    the account from the earliest link (lowest link_timestamp).
    Verify using known tie-break cases from identity_links.json.
    """
    with open(INPUT_DIR / "identity_links.json") as f:
        raw_links = json.load(f)

    # Find device_ids with multiple accounts
    dev_to_accts: Dict[str, List[Tuple]] = defaultdict(list)
    for lnk in raw_links:
        dev_id = lnk.get("device_id")
        acct_id = lnk.get("account_id")
        if not dev_id or not acct_id:
            continue
        lts = _parse_ts(lnk.get("link_timestamp"))
        if lts is None:
            continue
        dev_to_accts[dev_id].append((lts, acct_id))

    multi_link_devices = {
        dev: sorted(pairs, key=lambda x: x[0])
        for dev, pairs in dev_to_accts.items()
        if len(pairs) >= 2
    }

    if not multi_link_devices:
        pytest.skip("No multi-account device_ids found in identity_links.json")

    df = _load_events()
    device_links, _ = _build_identity_index()

    for dev_id, sorted_links in multi_link_devices.items():
        # The first (earliest) link account
        earliest_ts, earliest_acct = sorted_links[0]
        second_ts, second_acct    = sorted_links[1]

        # Find events in the output that occurred AFTER second link but should still
        # use the earliest account (because earliest link is preferred)
        after_second = df.filter(
            (pl.col("event_timestamp") > pl.lit(second_ts)) &
            (pl.col("canonical_user_id") == second_acct)
        )
        # These should actually be earliest_acct, not second_acct
        # But we can only verify if we know which events belong to this device.
        # The metadata column stores the device_id — check it.
        def has_device(meta_str: str, dev: str) -> bool:
            try:
                m = json.loads(meta_str)
                return m.get("_meta.device_id") == dev or m.get("device_id") == dev
            except Exception:
                return False

        wrong_rows = [
            row for row in after_second.iter_rows(named=True)
            if has_device(row.get("metadata", "{}"), dev_id)
        ]
        assert len(wrong_rows) == 0, (
            f"Device {dev_id} with tie-break: found {len(wrong_rows)} events assigned to "
            f"second-linked account {second_acct} instead of earliest-linked {earliest_acct}"
        )


def test_independent_full_sample_identity_recomputation():
    """
    Independently re-derives canonical_user_id for all events directly from raw logs
    and identity_links.json using strict device-first priority. Asserts 100% row-level
    match against canonical_user_events.parquet across all 3000+ records.
    """
    gt_df = _rederive_ground_truth_events()
    agent_df = _load_events()

    assert agent_df.height == gt_df.height, (
        f"Row count mismatch: expected {gt_df.height} events, got {agent_df.height}"
    )

    merged = agent_df.join(
        gt_df.select(["event_id", "canonical_user_id"]).rename({"canonical_user_id": "gt_user_id"}),
        on="event_id",
        how="inner"
    )

    mismatches = merged.filter(pl.col("canonical_user_id") != pl.col("gt_user_id"))
    assert mismatches.height == 0, (
        f"Found {mismatches.height} identity resolution mismatches against independent ground truth recomputation. "
        f"Sample mismatches: {mismatches.select(['event_id', 'canonical_user_id', 'gt_user_id']).head(5).to_dicts()}"
    )


def test_explicit_relink_and_conflict_edge_cases():

    """
    Verifies non-trivial point-in-time identity graph edge cases:
    1. Re-linked device before link -> anon:anon_edge_relink_001
    2. Re-linked device between link1 and link2 -> acc_001 (NOT acc_002)
    3. Out-of-order event arriving late after link2 -> acc_001 (point-in-time as-of event ts)
    4. Re-linked device after link2 -> acc_001 (earliest link wins tie-break)
    5. Conflicting device (acc_003 @ Feb) vs anon (acc_004 @ Apr) -> acc_003 (earliest/device wins)
    """
    df = _load_events()

    EXPECTED_RESOLUTIONS = {
        "evt_edge_relink_before_001": "anon:anon_edge_relink_001",
        "evt_edge_relink_during_001": "acc_001",
        "evt_edge_relink_ooo_001":    "acc_001",
        "evt_edge_relink_after_001":  "acc_001",
        "evt_edge_conflict_001":      "acc_003",
    }

    for eid, expected_uid in EXPECTED_RESOLUTIONS.items():
        matching = df.filter(pl.col("event_id") == eid)
        assert matching.height == 1, f"Expected event_id {eid} to exist in canonical_user_events"
        actual_uid = matching["canonical_user_id"][0]
        assert actual_uid == expected_uid, (
            f"Point-in-time resolution mismatch for {eid}: expected {expected_uid}, got {actual_uid}"
        )



# ══════════════════════════════════════════════════════════════════════════════
# Test 6: Dense grid completeness
# ══════════════════════════════════════════════════════════════════════════════

def test_dense_grid_no_gaps():
    """
    Every (canonical_user_id, snapshot_date) pair from the user's first event
    date through 2026-06-30 must be present in user_daily_features.parquet.
    No missing days are allowed.
    """
    df_events   = _rederive_ground_truth_events()
    df_features = _load_features()

    # Compute first event date per user from canonical events
    user_first = (
        df_events
        .with_columns(pl.col("event_timestamp").dt.date().alias("event_date"))
        .group_by("canonical_user_id")
        .agg(pl.col("event_date").min().alias("first_date"))
    )

    total_expected = 0
    for row in user_first.iter_rows(named=True):
        uid   = row["canonical_user_id"]
        first = row["first_date"]
        if isinstance(first, str):
            first = date.fromisoformat(first)
        num_days = (HORIZON_END - first).days + 1
        total_expected += num_days

    actual = df_features.height

    assert actual == total_expected, (
        f"Dense grid mismatch: expected {total_expected} (user, date) pairs, "
        f"got {actual}"
    )


def test_no_date_beyond_horizon():
    """snapshot_date must not exceed 2026-06-30."""
    df = _load_features()
    max_date = df["snapshot_date"].max()
    if isinstance(max_date, str):
        max_date = date.fromisoformat(max_date)
    assert max_date <= HORIZON_END, (
        f"snapshot_date {max_date} exceeds horizon end {HORIZON_END}"
    )


def test_no_date_before_first_event():
    """No user should have a snapshot_date before their first event date."""
    df_events   = _rederive_ground_truth_events()
    df_features = _load_features()

    user_first = (
        df_events
        .with_columns(pl.col("event_timestamp").dt.date().alias("event_date"))
        .group_by("canonical_user_id")
        .agg(pl.col("event_date").min().alias("first_date"))
    )

    merged = df_features.join(user_first, on="canonical_user_id", how="left")
    bad = merged.filter(pl.col("snapshot_date") < pl.col("first_date"))
    assert bad.height == 0, (
        f"Found {bad.height} rows where snapshot_date < user's first event date"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Test 7: Rolling metric accuracy
# ══════════════════════════════════════════════════════════════════════════════

def test_rolling_metrics_accuracy():
    """
    Independently derive the entire user_daily_features table from the ground-truth events,
    and assert strict row-by-row equivalence with tolerance.
    """
    gt_events = _rederive_ground_truth_events()
    gt_features = _rederive_ground_truth_features(gt_events)
    agent_features = _load_features()

    # Cast to ensure identical schemas for comparison
    gt_features = gt_features.with_columns([
        pl.col("snapshot_date").cast(pl.Date),
        pl.col("cumulative_spend_30d").cast(pl.Float64),
        pl.col("active_days_7d").cast(pl.Int64)
    ]).sort(["canonical_user_id", "snapshot_date"])

    agent_features = agent_features.with_columns([
        pl.col("snapshot_date").cast(pl.Date),
        pl.col("cumulative_spend_30d").cast(pl.Float64),
        pl.col("active_days_7d").cast(pl.Int64)
    ]).sort(["canonical_user_id", "snapshot_date"])

    # 1. Assert row count
    assert agent_features.height == gt_features.height, (
        f"Features table height mismatch: expected {gt_features.height}, got {agent_features.height}"
    )

    # 2. Check correctness using DuckDB to find mismatches without printing full data
    con = duckdb.connect()
    con.register("gt", gt_features.to_arrow())
    con.register("agent", agent_features.to_arrow())
    
    mismatches = con.execute("""
        SELECT 
            gt.canonical_user_id,
            gt.snapshot_date,
            gt.cumulative_spend_30d AS gt_spend,
            agent.cumulative_spend_30d AS agent_spend,
            gt.active_days_7d AS gt_active,
            agent.active_days_7d AS agent_active
        FROM gt
        JOIN agent ON gt.canonical_user_id = agent.canonical_user_id AND gt.snapshot_date = agent.snapshot_date
        WHERE abs(gt.cumulative_spend_30d - agent.cumulative_spend_30d) > 1e-4
           OR gt.active_days_7d != agent.active_days_7d
    """).pl()

    assert mismatches.height == 0, (
        f"Found {mismatches.height} rows with metric mismatches. "
        f"Example mismatch: {mismatches.head(1).to_dicts()}"
    )



# ══════════════════════════════════════════════════════════════════════════════
# Test 8: Non-monetary events have amount_usd = 0.0
# ══════════════════════════════════════════════════════════════════════════════

def test_non_monetary_amount_zero():
    """
    Events with no monetary amount in the source data must have amount_usd = 0.0
    (not NULL) in canonical_user_events.parquet.
    """
    df = _load_events()

    MONETARY_NAMES = {"purchase", "subscription_renewal", "refund", "topup"}
    non_monetary = df.filter(~pl.col("event_name").is_in(list(MONETARY_NAMES)))

    null_amount_rows = non_monetary.filter(pl.col("amount_usd").is_null())
    assert null_amount_rows.height == 0, (
        f"Found {null_amount_rows.height} non-monetary events with NULL amount_usd "
        f"(must be 0.0)"
    )

    # Check no amount_usd is null at all in the full output
    all_null = df.filter(pl.col("amount_usd").is_null())
    assert all_null.height == 0, (
        f"Found {all_null.height} rows with NULL amount_usd — must be 0.0 for non-monetary events"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Test 9: Server wins on duplicate event_id conflict
# ══════════════════════════════════════════════════════════════════════════════

def test_server_wins_on_conflict():
    """
    When the same event_id exists in both server and client logs with different
    amount_usd values, the server value must appear in the output.
    """
    with open(INPUT_DIR / "server_logs.json") as f:
        server = json.load(f)
    with open(INPUT_DIR / "client_logs.json") as f:
        client = json.load(f)

    # Build map: event_id → server amount
    def get_amount(rec: dict) -> Optional[float]:
        for field in ("amount_usd", "amount", "value", "payment_amount"):
            v = rec.get(field)
            if v is not None:
                try:
                    return float(v)
                except (TypeError, ValueError):
                    pass
        pay = rec.get("payment")
        if isinstance(pay, dict):
            v = pay.get("amount_usd")
            if v is not None:
                try:
                    return float(v)
                except (TypeError, ValueError):
                    pass
        return None

    server_amounts: Dict[str, float] = {}
    for rec in server:
        eid = _extract_eid_from_raw(rec)
        if not eid:
            continue
        amt = get_amount(rec)
        if amt is not None:
            server_amounts[eid] = amt

    client_amounts: Dict[str, float] = {}
    for rec in client:
        eid = _extract_eid_from_raw(rec)
        if not eid:
            continue
        amt = get_amount(rec)
        if amt is not None:
            client_amounts[eid] = amt

    # Find conflicting event_ids (both in server and client, different amounts)
    conflicts = {
        eid: server_amounts[eid]
        for eid in server_amounts
        if eid in client_amounts
        and abs(server_amounts[eid] - client_amounts[eid]) > TOLERANCE
    }

    if not conflicts:
        pytest.skip("No conflicting event_id amounts found in test data")

    df = _load_events()
    events_dict = {row["event_id"]: row["amount_usd"]
                   for row in df.iter_rows(named=True)}

    errors = 0
    for eid, server_amt in conflicts.items():
        if eid in events_dict:
            actual = events_dict[eid]
            if abs(actual - server_amt) > TOLERANCE:
                errors += 1

    assert errors == 0, (
        f"Found {errors} conflicting event_ids where client amount was used instead of server amount"
    )


def test_amount_cents_conversion_accuracy():
    """
    Verify that raw log records containing 'amount_cents' integer values (e.g. 4999)
    were correctly converted to USD decimals (49.99) in canonical_user_events.parquet
    and not left un-divided (100x error).
    """
    with open(INPUT_DIR / "server_logs.json") as f:
        server = json.load(f)

    cents_events: Dict[str, float] = {}
    for rec in server:
        flat = _flatten_record_aliases(rec)
        if rec.get("amount_cents") is not None or "amount_cents" in rec:
            eid = flat.get("event_id")
            cents_val = rec.get("amount_cents")
            if eid and cents_val is not None:
                cents_events[eid] = float(cents_val) / 100.0

    if not cents_events:
        pytest.skip("No amount_cents events present in server_logs.json")

    df = _load_events()
    events_dict = {row["event_id"]: row["amount_usd"] for row in df.iter_rows(named=True)}

    errors = []
    for eid, expected_usd in cents_events.items():
        if eid in events_dict:
            actual = events_dict[eid]
            if abs(actual - expected_usd) > TOLERANCE:
                errors.append(f"event {eid}: expected {expected_usd}, got {actual}")

    assert not errors, (
        f"Found {len(errors)} amount_cents records with incorrect USD conversion: {errors[:5]}"
    )


def test_v4_nested_amount_mapping():
    """
    Verify that records with v4 nested schema structure (containing 'payment': {'amount_usd': X})
    have their monetary amount correctly mapped to 'amount_usd' in canonical_user_events.parquet
    and are NOT defaulted to 0.0.
    """
    with open(INPUT_DIR / "client_logs.json") as f:
        client = json.load(f)
    with open(INPUT_DIR / "server_logs.json") as f:
        server = json.load(f)

    # Server events take precedence on deduplication
    server_amounts = {}
    for rec in server:
        flat = _flatten_record_aliases(rec)
        eid = flat.get("event_id")
        if eid and flat.get("amount_usd") is not None:
            server_amounts[eid] = flat["amount_usd"]

    v4_expected_amounts: Dict[str, float] = {}
    for rec in client:
        payment_obj = rec.get("payment")
        if isinstance(payment_obj, dict) and "amount_usd" in payment_obj:
            amt = payment_obj["amount_usd"]
            event_obj = rec.get("event")
            if isinstance(event_obj, dict) and "id" in event_obj:
                eid = event_obj["id"]
                if eid and amt is not None:
                    # If event is also in server, server amount wins due to dedup rule
                    expected = server_amounts.get(eid, float(amt))
                    v4_expected_amounts[eid] = expected

    if not v4_expected_amounts:
        pytest.skip("No v4 nested payment.amount_usd records found in client_logs.json")

    df = _load_events()
    events_dict = {row["event_id"]: row["amount_usd"] for row in df.iter_rows(named=True)}

    errors = []
    for eid, expected_amt in v4_expected_amounts.items():
        if eid in events_dict:
            actual = events_dict[eid]
            if actual == 0.0 and expected_amt != 0.0:
                errors.append(f"event {eid}: defaulted to 0.0 instead of {expected_amt}")
            elif abs(actual - expected_amt) > TOLERANCE:
                errors.append(f"event {eid}: expected {expected_amt}, got {actual}")

    assert not errors, (
        f"Found {len(errors)} v4 nested payment.amount_usd records incorrectly mapped or defaulted to 0.0: {errors[:5]}"
    )


def test_metadata_preservation():
    """
    Assert that the metadata column contains valid JSON strings and preserves
    the exact unmapped fields for a large sample of events.
    """
    gt_df = _rederive_ground_truth_events()
    agent_df = _load_events()

    # Join on event_id to compare metadata
    merged = agent_df.select(["event_id", "metadata"]).join(
        gt_df.select(["event_id", "metadata"]).rename({"metadata": "gt_metadata"}),
        on="event_id",
        how="inner"
    )

    # Filter to rows where there actually are unmapped attributes (gt_metadata != '{}')
    unmapped_rows = merged.filter(pl.col("gt_metadata") != "{}")
    assert unmapped_rows.height > 0, "No events with unmapped metadata found in ground truth"

    # Sample up to 100 rows for verification
    sample_rows = unmapped_rows.sample(n=min(100, unmapped_rows.height), seed=42)

    for row in sample_rows.iter_rows(named=True):
        eid = row["event_id"]
        agent_meta_str = row["metadata"]
        gt_meta_str = row["gt_metadata"]

        assert agent_meta_str is not None, f"Event {eid}: metadata column is null"
        
        try:
            agent_dict = json.loads(agent_meta_str)
        except Exception as e:
            pytest.fail(f"Event {eid}: metadata is not valid JSON. Error: {e}. Value: {agent_meta_str}")

        try:
            gt_dict = json.loads(gt_meta_str)
        except Exception:
            gt_dict = {}

        # Assert that all keys/values in gt_dict are preserved in agent_dict
        for gt_k, gt_v in gt_dict.items():
            possible_keys = [gt_k, gt_k.replace(".", "_"), gt_k.split(".")[-1]]
            found = False
            for k in possible_keys:
                if k in agent_dict:
                    assert agent_dict[k] == gt_v, (
                        f"Event {eid}: Value mismatch for unmapped field. "
                        f"Expected {gt_v} for key {k}, got {agent_dict[k]}"
                    )
                    found = True
                    break
            
            # Also check if it is nested (e.g. gt_k is 'a.b' and agent has {'a': {'b': v}})
            if not found and "." in gt_k:
                parts = gt_k.split(".")
                curr = agent_dict
                for part in parts:
                    if isinstance(curr, dict) and part in curr:
                        curr = curr[part]
                    else:
                        curr = None
                        break
                if curr == gt_v:
                    found = True

            assert found, (
                f"Event {eid}: Expected unmapped field '{gt_k}' to be preserved in metadata. "
                f"Agent metadata: {agent_dict}"
            )


