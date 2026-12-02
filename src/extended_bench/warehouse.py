"""Block-window collection from the public BigQuery dataset, under budget controls.

The historical cohort is collected by `extended_bench.collect` (RPC) and
`extended_bench.enrich` (call trees). A block window has no release behind it, so its
envelopes, receipts, logs and call frames come from the warehouse views here.
Every read lands in the same `CacheStore`, one record per transaction per view,
so nothing is fetched twice and a warehouse read is never mistaken for an RPC
read.

Three limits apply to every job, in this order, and none can be raised from
inside this module:

  * the lifetime byte budget in `data/collection/bigquery_budget.json`;
  * a per-job ceiling (5 GiB unless the caller names another);
  * an optional cap on what one collection may bill across its jobs.

Each job is dry-run first; `maximum_bytes_billed` is the smallest of the three.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from .cache import CacheRef, CacheStore

DATASET = "bigquery-public-data.goog_blockchain_ethereum_mainnet_us"
#: One cache method per source view.
VIEWS = {
    "transactions": ("bigquery_transactions",
                     ["block_hash", "block_number", "block_timestamp", "transaction_hash",
                      "transaction_index", "nonce", "from_address", "to_address",
                      "value_lossless", "gas", "gas_price", "input", "transaction_type"]),
    "receipts": ("bigquery_receipts",
                 ["block_hash", "block_number", "block_timestamp", "transaction_hash",
                  "transaction_index", "contract_address", "cumulative_gas_used", "gas_used",
                  "root", "status"]),
    "logs": ("bigquery_logs",
             ["block_number", "block_timestamp", "transaction_hash", "transaction_index",
              "log_index", "address", "data", "topics", "removed"]),
}
HEADER_METHOD = "bigquery_block_header"
DEFAULT_JOB_CEILING = 5 * 1024 ** 3


def view_ref(chain_id: int, tx_hash: str, method: str) -> CacheRef:
    return CacheRef.for_tx(chain_id, tx_hash, method, tracer_config=DATASET)


def cached_view_rows(store: CacheStore, chain_id: int, tx_hash: str, view: str
                     ) -> list[dict[str, Any]] | None:
    payload = store.load(view_ref(chain_id, tx_hash, VIEWS[view][0]))
    if payload is None:
        return None
    return list(payload.get("rows") or [])


def store_view_rows(store: CacheStore, chain_id: int, tx_hash: str, view: str,
                    rows: list[dict[str, Any]], *, block_number: int | None) -> None:
    store.put(view_ref(chain_id, tx_hash, VIEWS[view][0]),
              {"view": view, "dataset": DATASET, "tx_hash": tx_hash, "rows": rows,
               "row_count": len(rows)},
              provider="bigquery", completeness="complete" if rows else "empty",
              block_number=block_number)


def datetime_to_unix(value: Any) -> int:
    """Seconds from a BigQuery TIMESTAMP, however the client hands it over."""
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).replace("Z", "+00:00")
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        moment = datetime.strptime(text[:19], "%Y-%m-%d %H:%M:%S")
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return int(moment.timestamp())


def utc(ts: int | float) -> str:
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def time_bound(start_unix: int, end_unix: int) -> str:
    """A half-open UTC predicate on `block_timestamp`."""
    fmt = "%Y-%m-%d %H:%M:%S+00"
    lo = datetime.fromtimestamp(int(start_unix), timezone.utc)
    hi = datetime.fromtimestamp(int(end_unix), timezone.utc)
    return (f"block_timestamp >= TIMESTAMP('{lo:{fmt}}')"
            f" AND block_timestamp < TIMESTAMP('{hi:{fmt}}')")


class Query:
    """SQL plus named string-array parameters, in the shape `extended_bench.bq.execute` expects."""

    def __init__(self, sql: str, **arrays: list[str]):
        self.sql = sql
        self.arrays = arrays

    def parameters(self):
        from google.cloud import bigquery
        return [bigquery.ArrayQueryParameter(name, "STRING", values)
                for name, values in self.arrays.items()]


class CappedBudget:
    """The lifetime ledger, with one job's `maximum_bytes_billed` held to a smaller limit.

    `extended_bench.bq.execute` asks the budget for the job's ceiling and charges it
    afterwards; this answers with the smaller of the lifetime remainder and
    `limit`, and passes the charge through to the real ledger unchanged.
    """

    def __init__(self, budget, limit: int):
        self._budget, self._limit = budget, int(limit)

    def ceiling_for(self, estimate):
        return min(self._budget.ceiling_for(estimate), self._limit)

    def charge(self, **kwargs) -> None:
        self._budget.charge(**kwargs)


class Warehouse:
    """Dry-run every query, refuse what a limit cannot cover, record both figures."""

    def __init__(self, layout, cfg, *, label: str, dry_run: bool,
                 job_ceiling: int = DEFAULT_JOB_CEILING, collection_cap: int | None = None):
        from . import bq
        self.bq = bq
        self.label = label
        self.dry = dry_run
        #: No single job runs above this without being asked for by name, however
        #: much of the lifetime budget is left.
        self.job_ceiling = job_ceiling
        #: Bytes this one collection may bill in total, across its jobs.
        self.collection_cap = collection_cap
        self.collection_billed = 0
        self.client = bq.load_client(None)
        self.budget = bq.Budget.load(layout.data / "collection" / "bigquery_budget.json",
                                     cfg.bigquery.total_byte_budget)
        self.jobs: list[dict[str, Any]] = []
        self.before = self.budget.snapshot()

    def price(self, query: Query) -> int:
        from google.cloud import bigquery
        job = self.client.query(query.sql, job_config=bigquery.QueryJobConfig(
            dry_run=True, use_query_cache=False, query_parameters=query.parameters()))
        return int(job.total_bytes_processed or 0)

    def run(self, name: str, query: Query) -> list[dict[str, Any]] | None:
        """Rows, or None when the job was only priced or was stopped by a limit."""
        from .enrich import jsonable_rows
        estimate = self.price(query)
        remaining = self.budget.remaining
        record = {"query": name, "sql": query.sql,
                  "parameters": {k: len(v) for k, v in query.arrays.items()},
                  "estimated_bytes": estimate, "budget_remaining_before": remaining,
                  "within_existing_cap": remaining is None or estimate <= remaining}
        self.jobs.append(record)
        if self.dry:
            record["result"] = "priced only; nothing was scanned"
            return None
        if not record["within_existing_cap"]:
            record["result"] = "stopped: exceeds the remaining cumulative byte budget"
            return None
        if estimate > self.job_ceiling:
            record["result"] = (f"stopped: {estimate} bytes is above the per-job ceiling of "
                                f"{self.job_ceiling}; rerun with --job-ceiling-bytes to allow it")
            return None
        allowance = (None if self.collection_cap is None
                     else self.collection_cap - self.collection_billed)
        record["collection_allowance_before"] = allowance
        if allowance is not None and estimate > allowance:
            record["result"] = (f"stopped: {estimate} bytes is above the {allowance} bytes left "
                                f"of this collection's cap of {self.collection_cap}")
            return None
        limits = [self.job_ceiling] + ([allowance] if allowance is not None else [])
        capped = CappedBudget(self.budget, min(limits))
        done = self.bq.execute(self.client, query, budget=capped, estimate=estimate,
                               label=f"{self.label}-{name}")
        self.budget.save()
        self.collection_billed += int(done["bytes_billed"])
        record["maximum_bytes_billed"] = done["maximum_bytes_billed"]
        record.update({"billed_bytes": done["bytes_billed"], "job_id": done["job_id"],
                       "rows": len(done["rows"]), "result": "executed"})
        return jsonable_rows(done["rows"])

    def report(self) -> dict[str, Any]:
        return {"dataset": DATASET, "budget_before": self.before,
                "budget_after": self.budget.snapshot(), "jobs": self.jobs,
                "estimated_bytes_total": sum(j["estimated_bytes"] for j in self.jobs),
                "billed_bytes_total": sum(j.get("billed_bytes", 0) for j in self.jobs)}


def fetch_view(store: CacheStore, chain_id: int, wh: Warehouse, name: str, view: str,
               wanted: dict[str, int], bound: str) -> dict[str, Any]:
    """One view's rows for {hash: block_number}, cached per hash. Cached hashes are skipped."""
    misses = {h: b for h, b in wanted.items()
              if cached_view_rows(store, chain_id, h, view) is None}
    out = {"view": view, "hashes": len(wanted), "cached": len(wanted) - len(misses),
           "to_fetch": len(misses)}
    if not misses:
        return out
    columns = ", ".join(VIEWS[view][1])
    rows = wh.run(name, Query(
        f"-- extended_bench: {view} for listed hashes, half-open UTC window.\n"
        f"SELECT {columns}\n  FROM `{DATASET}.{view}`\n WHERE {bound}\n"
        f"   AND transaction_hash IN UNNEST(@hashes)\n", hashes=sorted(misses)))
    if rows is None:
        return out
    found: dict[str, list[dict[str, Any]]] = {h: [] for h in misses}
    for row in rows:
        key = str(row.get("transaction_hash", "")).lower()
        if key in found:
            found[key].append(row)
    for tx_hash, mine in found.items():
        store_view_rows(store, chain_id, tx_hash, view, mine, block_number=int(misses[tx_hash]))
    out["rows"] = len(rows)
    out["hashes_with_rows"] = sum(1 for v in found.values() if v)
    return out


def fetch_traces(store: CacheStore, chain_id: int, table: str, wh: Warehouse, name: str,
                 wanted: dict[str, tuple[int, int]]) -> dict[str, Any]:
    """Call frames for {hash: (block_number, timestamp_unix)}, through the project's own
    query builder and cache. Hashes already cached are not fetched again."""
    from .enrich import cached_rows, store_rows
    misses = {h: v for h, v in wanted.items()
              if cached_rows(store, chain_id, h, table) is None}
    out = {"hashes": len(wanted), "cached": len(wanted) - len(misses), "to_fetch": len(misses)}
    if not misses:
        return out
    description = wh.bq.describe_table(wh.client, table)
    resolved = wh.bq.resolve_columns(description)
    blocks_by_date: dict[str, list[int]] = {}
    for _h, (block, ts) in misses.items():
        blocks_by_date.setdefault(utc(ts)[:10], []).append(int(block))
    built = wh.bq.build_query(description, resolved, hashes=sorted(misses),
                              dates=sorted(blocks_by_date), blocks_by_date=blocks_by_date)
    rows = wh.run(name, Query(built.sql, hashes=built.hashes))
    if rows is None:
        return out
    by_hash: dict[str, list[dict[str, Any]]] = {h: [] for h in misses}
    for row in rows:
        key = str(row.get("tx_hash", "")).lower()
        if key in by_hash:
            by_hash[key].append(row)
    for tx_hash, (block, _ts) in misses.items():
        store_rows(store, chain_id, tx_hash, table, by_hash[tx_hash], block_number=int(block))
    out["hashes_matched"] = sum(1 for v in by_hash.values() if v)
    out["rows"] = len(rows)
    return out
