# Task 2: Point-in-Time Entity Resolution & Schema Drift Pipeline

> **Category**: Data Science & Reporting  
> **Sub-Category**: Dataset Preparation for Analysis / Feature Engineering  
> **Domain**: Asynchronous Event Processing, Temporal Identity Graphs, Machine Learning Feature Stores  
> **Estimated Expert Effort**: ~4.0 Hours  

---

## 📌 Problem Overview

In modern SaaS, FinTech, and e-commerce platforms, user telemetry is fragmented across client-side analytics trackers (e.g., Segment, Mixpanel), server microservices, and transactional databases. 

Before feeding event streams into downstream machine learning models (e.g., churn prediction, lifetime value modeling, fraud detection) or regulatory financial reporting, data engineers must reconcile **schema drift**, resolve **anonymous-to-authenticated identity graphs**, and compute **point-in-time feature snapshots** without **data leakage** or **survivorship bias**.

This benchmark evaluates an autonomous AI agent's ability to ingest 18 months of raw, asynchronous, multi-source event streams, reconcile structural schema evolution, resolve causal identity links, and build a production-grade analytical Parquet feature store.

---

## ⚙️ Core Architecture & Data Processing Rules

```text
[ Raw Server Logs ] ──┐
                      ├──► [ Deduplication: Server > Client ] ──► [ Schema Normalization (v1-v4) ]
[ Raw Client Logs ] ──┘                                                      │
                                                                             ▼
[ Identity Links ] ───────► [ Point-in-Time Identity Graph ] ──► /app/output/canonical_user_events.parquet
                               (Causal as-of timestamp t)                    │
                                                                             ▼
                                                                [ Dense Daily Calendar Spine ]
                                                                             │
                                                                             ▼
                                                                /app/output/user_daily_features.parquet
                                                                (30d spend & 7d active-day rolling metrics)
```

### 1. Schema Unification & Defensive Parsing
- **Schema Drift Across 4 Versions**: Ingests logs across four evolving format versions (v1, v2, v3, and nested v4 sub-objects).
- **Field Alias Mapping**: Canonicalizes all field variants (`user_id`, `actor_uuid`, `account_id` $\to$ `canonical_user_id`; `timestamp`, `created_at_utc` $\to$ `event_timestamp`).
- **Metadata Preservation**: Any unmapped or legacy attributes must be packed into a valid JSON string column named `metadata`.
- **Defensive Anomaly Filtering**: Corrupted records must be dropped *only* if `event_id` is null, empty, or a literal string placeholder (e.g., `'null'`, `'N/A'`, `'None'`), or if `event_timestamp` cannot be parsed as UTC.

### 2. Multi-Source Deduplication
- Records from server microservice logs take precedence over client analytics logs when identical `event_id` records appear in both sources.

### 3. Point-in-Time Identity Graph Resolution (Zero Data Leakage)
- Every event's `canonical_user_id` is resolved **strictly as-of its `event_timestamp` ($t$)**:
  - **Device-First Priority**: Search for qualifying links using `device_id`. If links exist with `link_timestamp <= t`, use the earliest link.
  - **Anonymous Fallback**: If no device link exists at $\le t$, search for qualifying links using `anonymous_id`.
  - **Multi-Hop Transitive Chains**: Support chained resolution (`device_id` $\to$ `anonymous_id` $\to$ `account_id`) provided all links in the path occurred at $\le t$.
  - **Incomplete Chains**: Resolve to the furthest valid intermediate step in the chain.
  - **Anonymous Tagging**: If no link was established at or before $t$, assign `canonical_user_id = "anon:<anonymous_id_or_actor_id>"`.
  - **Anti-Leakage Rule**: Future links ($\text{link\_timestamp} > t$) must *never* retroactively rewrite historical events.

### 4. Dense Daily Feature Engineering
- **Evaluation Horizon**: Daily snapshots from each user's first observed event date through `2026-06-30` (evaluated at `23:59:59 UTC`).
- **Dense Grid Spine**: Exactly one row per `(canonical_user_id, snapshot_date)` without missing date gaps.
- **Rolling Window Features**:
  - `cumulative_spend_30d`: Sum of `amount_usd` in the strict rolling 30-day window (`snapshot_time - 30 days < event_timestamp <= snapshot_time`).
  - `active_days_7d`: Count of distinct UTC calendar days with $\ge 1$ event in the rolling 7-day window (`snapshot_time - 7 days < event_timestamp <= snapshot_time`).

---

## 🧠 Key Reasoning Traps & Anti-Shortcuts

1. **Target Contamination / Future Lookahead**: Naively joining on the final global identity graph leaks future user authentication states into historical events, causing ML target contamination.
2. **Calendar Gap Omission**: Aggregating only on days when events occurred creates ragged time-series, failing the required dense feature store specification.
3. **Multiplicity & Fan-Out Errors**: Joining raw event streams on non-unique temporal identity maps without causal bounds causes row inflation.
4. **String Serialization Traps**: Missing literal `'null'` and `'N/A'` string tokens causes corrupted records to pass through standard null checks.

---

## 📂 Deliverables & Output Schema

### Output 1: `/app/output/canonical_user_events.parquet`
```text
├── canonical_user_id: VARCHAR (e.g., "acc_usr_104" or "anon:guest_982")
├── event_id: VARCHAR (UUID)
├── event_timestamp: TIMESTAMP (UTC)
├── event_name: VARCHAR
├── amount_usd: DOUBLE (0.0 for non-monetary events)
└── metadata: VARCHAR (JSON string of unmapped fields)
```

### Output 2: `/app/output/user_daily_features.parquet`
```text
├── canonical_user_id: VARCHAR
├── snapshot_date: DATE (YYYY-MM-DD)
├── cumulative_spend_30d: DOUBLE
└── active_days_7d: INT
```

---

## 🎯 Verification & Acceptance Criteria

The test suite (`tests/test_outputs.py`) evaluates outputs against deterministic reference standards:
- **Schema & Type Integrity**: Strict matching of Parquet schemas, column types, and nullability constraints.
- **Primary Key Uniqueness**: `event_id` must be 100% unique in `canonical_user_events.parquet`.
- **Identity Graph Correctness**: Deterministic verification of pre/post-authentication event boundaries, tie-breaking rules, and transitive chain resolutions.
- **Dense Grid Completeness**: Exact row set match on `(canonical_user_id, snapshot_date)` from user onboarding through `2026-06-30`.
- **Metric Tolerance**: Float epsilon tolerance $\le 10^{-4}$ for floating-point monetary accumulation.

---

## 🚀 How to Run Locally

### With Harbor CLI:
```bash
# Run the oracle reference solution
harbor run -p point-in-time-entity-resolution --agent oracle

# Run a baseline non-action agent
harbor run -p point-in-time-entity-resolution --agent nop
```
