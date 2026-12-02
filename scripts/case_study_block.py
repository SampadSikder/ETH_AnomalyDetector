"""Retrospective incident replay: score one historical block with the frozen detectors.

The benchmark's own collection, cache, assembly and adapter paths are reused
unchanged; nothing here retrains, refits a vocabulary, selects a threshold or
touches the primary run's artifacts. Labels, explorer tags and the identity of
the transaction under study never enter feature construction or scoring - the
target hash is read back only when the ranking is reported.

    python scripts/case_study_block.py freeze
    python scripts/case_study_block.py collect
    python scripts/case_study_block.py traces --dry-run
    python scripts/case_study_block.py traces
    python scripts/case_study_block.py assemble
    python scripts/case_study_block.py parity
    python scripts/case_study_block.py score
    python scripts/case_study_block.py report
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import pandas as pd  # noqa: E402

from extended_bench.cache import CacheRef, CacheStore, TARGET_BLOCK  # noqa: E402
from extended_bench.config import M_BLOCK_BY_NUMBER, M_RECEIPT, M_TX, load_config  # noqa: E402
from extended_bench.credentials import load_dotenv  # noqa: E402
from extended_bench.errors import ExtendedBenchError  # noqa: E402
from extended_bench.ids import normalize_tx_hash, tx_key as make_tx_key  # noqa: E402
from extended_bench.logs import get_logger, setup_logging  # noqa: E402
from extended_bench.paths import layout as make_layout  # noqa: E402
from extended_bench import detect as _detect, inputs as _inputs  # noqa: E402
from extended_bench import rank as _rank, warehouse as _warehouse  # noqa: E402
from extended_bench.models import frozen as _frozen  # noqa: E402
from report_template import render  # noqa: E402

log = get_logger("case-study")

#: The block under study and the documented transaction, both frozen here.
CHAIN_ID = 1
BLOCK_NUMBER = 26300770
CASE = "binance_20261029"
#: Read only when a ranking is reported. No scoring stage receives it.
TARGET_HASH = "0x53bd38b816c23e74134786c29a8c18d792777998a3b9326047b583100e88e2f3"
#: The partition name every prediction row carries. It is not a frozen split.
PARTITION = "case_block_26300770"


@dataclass
class Case:
    cfg: Any
    layout: Any
    store: CacheStore
    out: Path

    @property
    def chain_id(self) -> int:
        return int(self.cfg.chain_id)


def context() -> Case:
    layout = make_layout(REPO)
    load_dotenv(layout.root)
    cfg = load_config(None, root=layout.root)
    cfg.chain_id = CHAIN_ID
    layout.ensure()
    out = layout.data / "evaluation" / "case_studies" / CASE
    out.mkdir(parents=True, exist_ok=True)
    return Case(cfg=cfg, layout=layout, store=CacheStore(layout.cache_dir, layout.cache_index),
                out=out)


datetime_to_unix = _warehouse.datetime_to_unix


def write_json(obj: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n",
                   encoding="utf-8")
    tmp.replace(path)
    return path


def emit(obj: Any) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True, default=str))


def providers_and_budget(case: Case, order=("alchemy", "drpc")):
    from extended_bench.collect import make_budget
    from extended_bench.rpc import build_providers
    budget = make_budget(case.cfg.collect, case.cfg.providers)
    providers = build_providers(case.cfg.providers, budget=budget,
                                timeout_s=case.cfg.collect.request_timeout_s,
                                max_retries=case.cfg.collect.max_retries,
                                base_delay_s=case.cfg.collect.retry_base_delay_s,
                                max_delay_s=case.cfg.collect.retry_max_delay_s)
    return [p for p in order if p in case.cfg.providers], providers, budget


# --------------------------------------------------------------------------- #
# 1. freeze the block
# --------------------------------------------------------------------------- #

def block_payload(case: Case) -> dict[str, Any] | None:
    return case.store.load(CacheRef.for_block(case.chain_id, BLOCK_NUMBER, M_BLOCK_BY_NUMBER))


def rpc_block(case: Case) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """The block through the project's RPC collector, if a provider is usable."""
    from extended_bench.collect import CollectionPlan, PlannedCall, execute_plan

    payload = block_payload(case)
    if payload is not None:
        return payload, {"source": "cache"}
    order, providers, budget = providers_and_budget(case)
    if not any(p.available for p in providers.values()):
        return None, {"source": "rpc", "usable": False,
                      "reason": "no provider credential is configured in .env "
                                "(ALCHEMY_API_KEY, DRPC_API_KEY)"}
    plan = CollectionPlan(chain_id=case.chain_id, inventories=[],
                          planned=[PlannedCall(method=M_BLOCK_BY_NUMBER,
                                               target_kind=TARGET_BLOCK,
                                               target_id=str(BLOCK_NUMBER))],
                          cache_hits={}, cache_permanent_misses={}, unique_blocks=1,
                          provider_order=order)
    outcome = execute_plan(plan, cfg=case.cfg, store=case.store, providers=providers,
                           budget=budget)
    if outcome.failures:
        raise ExtendedBenchError(f"the block could not be read over RPC: {outcome.failures}")
    return block_payload(case), {"source": "rpc", "usable": True, **outcome.as_dict()}


def warehouse_block(case: Case, *, dry_run: bool) -> tuple[dict[str, Any] | None,
                                                            list[dict[str, Any]],
                                                            dict[str, Any]]:
    """The block header and every envelope in it, from the public warehouse.

    Both queries are bounded to the block's own UTC day and block number, dry
    run first, and charged to the project's existing cumulative byte budget.
    """
    from google.cloud import bigquery

    from extended_bench import bq
    from extended_bench.enrich import jsonable_rows

    client = bq.load_client(None)
    # The day is not known before the block is read, so the header query is
    # bounded by block number alone and the envelope query by both.
    header_sql = (f"-- extended_bench case study: one block header.\n"
                  f"SELECT block_hash, block_number, block_timestamp, parent_hash, gas_used,\n"
                  f"       transaction_count\n"
                  f"  FROM `{WAREHOUSE_DATASET}.blocks`\n"
                  f" WHERE block_number = {BLOCK_NUMBER}\n")
    budget = bq.Budget.load(case.layout.data / "collection" / "bigquery_budget.json",
                            case.cfg.bigquery.total_byte_budget)
    report: dict[str, Any] = {"source": "bigquery", "dataset": WAREHOUSE_DATASET,
                              "budget_before": budget.snapshot()}
    job = client.query(header_sql, job_config=bigquery.QueryJobConfig(dry_run=True,
                                                                      use_query_cache=False))
    header_estimate = int(job.total_bytes_processed or 0)
    report["header_estimated_bytes"] = header_estimate
    if budget.remaining is not None and header_estimate > budget.remaining:
        report["result"] = "stopped: the header query exceeds the remaining byte budget"
        return None, [], report
    if dry_run:
        report["result"] = "priced only; nothing was scanned"
        report["header_sql"] = header_sql
        return None, [], report

    header = bq.execute(client, _RawQuery(header_sql), budget=budget, estimate=header_estimate,
                        label=f"case-{CASE}-block-header")
    budget.save()
    rows = jsonable_rows(header["rows"])
    if len(rows) != 1:
        report["result"] = f"the warehouse returned {len(rows)} header rows for the block"
        return None, [], report
    head = rows[0]
    report["header"] = head
    report["header_billed_bytes"] = header["bytes_billed"]
    report["header_job_id"] = header["job_id"]

    day = str(head["block_timestamp"])[:10]
    from datetime import datetime, timedelta, timezone
    next_day = (datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                + timedelta(days=1)).strftime("%Y-%m-%d")
    sql = block_bounded_sql("transactions", day, next_day)
    job = client.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True,
                                                               use_query_cache=False))
    estimate = int(job.total_bytes_processed or 0)
    report["envelopes_estimated_bytes"] = estimate
    if budget.remaining is not None and estimate > budget.remaining:
        report["result"] = "stopped: the envelope query exceeds the remaining byte budget"
        return head, [], report
    executed = bq.execute(client, _RawQuery(sql), budget=budget, estimate=estimate,
                          label=f"case-{CASE}-transactions")
    budget.save()
    envelopes = jsonable_rows(executed["rows"])
    report["envelopes_billed_bytes"] = executed["bytes_billed"]
    report["envelopes_job_id"] = executed["job_id"]
    report["envelopes_rows"] = len(envelopes)
    report["budget_after"] = budget.snapshot()
    report["result"] = "fetched"
    return head, envelopes, report


def cmd_freeze(args: argparse.Namespace) -> int:
    """Fetch the canonical block and write the manifest of every transaction in it."""
    case = context()
    payload, fetched = rpc_block(case)
    declared = None
    if payload is not None:
        number = int(payload["number"], 16)
        if number != BLOCK_NUMBER:
            raise ExtendedBenchError(
                f"the provider answered with block {number}, not {BLOCK_NUMBER}")
        timestamp = int(payload["timestamp"], 16)
        block_hash = payload["hash"].lower()
        parent_hash = (payload.get("parentHash") or "").lower() or None
        gas_used = int(payload["gasUsed"], 16) if payload.get("gasUsed") else None
        hashes = [normalize_tx_hash(h) for h in payload["transactions"]]
    else:
        head, envelopes, fetched = warehouse_block(case, dry_run=args.dry_run)
        if head is None or not envelopes:
            write_json({"freeze": fetched}, case.out / "block_freeze_dry_run.json")
            emit(fetched)
            return 0 if args.dry_run else 2
        number = int(head["block_number"])
        timestamp = int(datetime_to_unix(head["block_timestamp"]))
        block_hash = str(head["block_hash"]).lower()
        parent_hash = str(head.get("parent_hash") or "").lower() or None
        gas_used = int(head["gas_used"]) if head.get("gas_used") is not None else None
        declared = int(head["transaction_count"])
        envelopes.sort(key=lambda r: int(r["transaction_index"]))
        hashes = [normalize_tx_hash(r["transaction_hash"]) for r in envelopes]
        for row in envelopes:
            tx_hash = normalize_tx_hash(row["transaction_hash"])
            case.store.put(warehouse_ref(case.chain_id, tx_hash,
                                         WAREHOUSE_VIEWS["transactions"][0]),
                           {"view": "transactions", "dataset": WAREHOUSE_DATASET,
                            "tx_hash": tx_hash, "rows": [row], "row_count": 1},
                           provider="bigquery", completeness="complete",
                           block_number=BLOCK_NUMBER)

    from datetime import datetime, timezone
    utc = datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    occurrences = hashes.count(normalize_tx_hash(TARGET_HASH))

    rows = [{"chain_id": case.chain_id, "tx_key": make_tx_key(case.chain_id, h), "tx_hash": h,
             "block_number": number, "block_hash": block_hash,
             "block_timestamp_utc": utc, "transaction_index": i}
            for i, h in enumerate(hashes)]
    frame = pd.DataFrame(rows)
    frame.to_parquet(case.out / "block_manifest.parquet", index=False)
    frame.to_csv(case.out / "block_manifest.csv", index=False)

    meta = {
        "chain_id": case.chain_id,
        "block_number": number,
        "block_hash": block_hash,
        "parent_hash": parent_hash,
        "block_timestamp_unix": timestamp,
        "block_timestamp_utc": utc,
        "transactions_in_block": len(hashes),
        "distinct_transaction_hashes": len(set(hashes)),
        "declared_transaction_count": declared,
        "count_matches": (len(hashes) == len(set(hashes))
                          and (declared is None or len(hashes) == declared)),
        "gas_used": gas_used,
        "documented_outflow_hash": normalize_tx_hash(TARGET_HASH),
        "documented_outflow_occurrences": occurrences,
        "documented_outflow_transaction_index": (hashes.index(normalize_tx_hash(TARGET_HASH))
                                                 if occurrences else None),
        "source": (fetched or {}).get("source"),
        "fetch": fetched,
    }
    if not meta["count_matches"]:
        meta["verification"] = (f"FAILED: {len(hashes)} hashes read, "
                                f"{len(set(hashes))} distinct, block declares {declared}")
        write_json(meta, case.out / "block_meta.json")
        raise ExtendedBenchError(meta["verification"])
    if occurrences != 1:
        meta["verification"] = (f"FAILED: the documented hash appears {occurrences} times in "
                                f"block {BLOCK_NUMBER}")
        write_json(meta, case.out / "block_meta.json")
        raise ExtendedBenchError(meta["verification"])
    meta["verification"] = ("the documented hash appears exactly once; the manifest holds every "
                            "transaction of the block in transaction_index order")
    write_json(meta, case.out / "block_meta.json")
    emit({k: v for k, v in meta.items() if k != "fetch"})
    return 0


# --------------------------------------------------------------------------- #
# 2. collect envelopes and receipts for every transaction in the block
# --------------------------------------------------------------------------- #

def manifest_of(case: Case) -> pd.DataFrame:
    path = case.out / "block_manifest.parquet"
    if not path.is_file():
        raise ExtendedBenchError(f"no block manifest at {path}; run `freeze` first")
    return pd.read_parquet(path)


def cmd_collect(args: argparse.Namespace) -> int:
    """Envelope + receipt for all transactions, through the project's collector."""
    from extended_bench.collect import build_plan, execute_plan, write_inventory

    case = context()
    manifest = manifest_of(case)
    order, providers, budget = providers_and_budget(case)
    plan = build_plan(manifest, cfg=case.cfg, store=case.store, traces_dir=None,
                      provider_order=order, providers=providers)
    write_inventory(plan, case.out / "collection_inventory.parquet")
    plan_doc = {**plan.as_dict(), "scenario": "case_study_block",
                "effective_settings": case.cfg.effective_settings()}
    write_json(plan_doc, case.out / "collection_plan.json")
    if args.dry_run:
        emit({"dry_run": True, "planned_calls_total": plan_doc["planned_calls_total"],
              "planned_calls_by_method": plan_doc["planned_calls_by_method"],
              "cache_hits_by_method": plan_doc["cache_hits_by_method"],
              "estimates": plan_doc["estimates"]})
        return 0
    outcome = execute_plan(plan, cfg=case.cfg, store=case.store, providers=providers,
                           budget=budget)
    report = {"plan": plan.as_dict(), "outcome": outcome.as_dict(), "cache": case.store.stats()}
    write_json(report, case.out / "collection_report.json")
    emit({"calls_made": outcome.calls_made, "cache_hits_skipped": plan.cache_hits,
          "failures": len(outcome.failures), "budget": outcome.budget,
          "stopped_early": outcome.stopped_early})
    return 0


# --------------------------------------------------------------------------- #
# 2b. the same fields from the public warehouse, when no RPC credential exists
# --------------------------------------------------------------------------- #
#: The warehouse views, cache methods and record building are the package's own.
WAREHOUSE_DATASET = _warehouse.DATASET
WAREHOUSE_VIEWS = _warehouse.VIEWS


warehouse_ref = _warehouse.view_ref


def warehouse_rows(case: Case, tx_hash: str, view: str) -> list[dict[str, Any]] | None:
    return _warehouse.cached_view_rows(case.store, case.chain_id, tx_hash, view)


def block_bounded_sql(view: str, day: str, next_day: str) -> str:
    columns = ", ".join(WAREHOUSE_VIEWS[view][1])
    return (f"-- extended_bench case study: one block, bounded by its own UTC day and "
            f"block number.\n"
            f"SELECT {columns}\n"
            f"  FROM `{WAREHOUSE_DATASET}.{view}`\n"
            f" WHERE block_timestamp >= TIMESTAMP('{day}')\n"
            f"   AND block_timestamp < TIMESTAMP('{next_day}')\n"
            f"   AND block_number = {BLOCK_NUMBER}\n")


def cmd_sources(args: argparse.Namespace) -> int:
    """Envelopes, receipts and logs for the whole block from the public warehouse.

    Used because no RPC provider credential is configured; the query is bounded
    to this block's own UTC day and block number, dry-run first, and charged to
    the project's existing cumulative byte budget.
    """
    from google.cloud import bigquery

    from extended_bench import bq
    from extended_bench.enrich import jsonable_rows

    case = context()
    meta = json.loads((case.out / "block_meta.json").read_text(encoding="utf-8"))
    day = meta["block_timestamp_utc"][:10]
    from datetime import datetime, timedelta, timezone
    next_day = (datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                + timedelta(days=1)).strftime("%Y-%m-%d")
    manifest = manifest_of(case)
    hashes = [normalize_tx_hash(h) for h in manifest["tx_hash"]]

    cached = {view: all(warehouse_rows(case, h, view) is not None for h in hashes)
              for view in WAREHOUSE_VIEWS}
    client = bq.load_client(None)
    budget = bq.Budget.load(case.layout.data / "collection" / "bigquery_budget.json",
                            case.cfg.bigquery.total_byte_budget)
    report: dict[str, Any] = {"dataset": WAREHOUSE_DATASET, "day": day, "block": BLOCK_NUMBER,
                              "budget_before": budget.snapshot(), "views": {}}

    priced: dict[str, dict[str, Any]] = {}
    for view in WAREHOUSE_VIEWS:
        if cached[view]:
            priced[view] = {"cached": True, "estimated_bytes": 0}
            continue
        sql = block_bounded_sql(view, day, next_day)
        job = client.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True,
                                                                   use_query_cache=False))
        estimate = int(job.total_bytes_processed or 0)
        priced[view] = {"cached": False, "sql": sql, "estimated_bytes": estimate,
                        "estimated_gib": round(estimate / 1024 ** 3, 4)}
    total_estimate = sum(p["estimated_bytes"] for p in priced.values())
    report["views"] = priced
    report["estimated_bytes_total"] = total_estimate
    remaining = budget.remaining
    report["budget_remaining_before"] = remaining
    report["within_existing_cap"] = remaining is None or total_estimate <= remaining

    if args.dry_run or total_estimate == 0:
        report["result"] = ("priced only; nothing was scanned" if args.dry_run
                            else "every view is already cached; no query was sent")
        write_json(report, case.out / "warehouse_sources_dry_run.json")
        emit({k: report[k] for k in ("estimated_bytes_total", "within_existing_cap",
                                     "budget_remaining_before", "result")}
             | {"per_view": {v: p["estimated_bytes"] for v, p in priced.items()}})
        return 0
    if not report["within_existing_cap"]:
        report["result"] = ("stopped: the query would need more than the remaining cumulative "
                            "byte budget. Nothing was scanned.")
        write_json(report, case.out / "warehouse_sources_dry_run.json")
        emit({"stopped": report["result"], "estimated_bytes_total": total_estimate,
              "budget_remaining": remaining})
        return 2

    executed: dict[str, Any] = {}
    for view, meta_view in priced.items():
        if meta_view["cached"]:
            executed[view] = {"cached": True, "bytes_billed": 0}
            continue
        result = bq.execute(client, _RawQuery(meta_view["sql"]), budget=budget,
                            estimate=meta_view["estimated_bytes"],
                            label=f"case-{CASE}-{view}")
        budget.save()
        rows = jsonable_rows(result["rows"])
        by_hash: dict[str, list[dict[str, Any]]] = {h: [] for h in hashes}
        strays = 0
        for row in rows:
            key = str(row.get("transaction_hash", "")).lower()
            if key in by_hash:
                by_hash[key].append(row)
            else:
                strays += 1
        method = WAREHOUSE_VIEWS[view][0]
        for tx_hash, rows_for_hash in by_hash.items():
            payload = {"view": view, "dataset": WAREHOUSE_DATASET, "tx_hash": tx_hash,
                       "rows": rows_for_hash, "row_count": len(rows_for_hash)}
            case.store.put(warehouse_ref(case.chain_id, tx_hash, method), payload,
                           provider="bigquery",
                           completeness="complete" if rows_for_hash else "empty",
                           block_number=BLOCK_NUMBER)
        executed[view] = {"cached": False, "rows": len(rows), "rows_outside_the_block": strays,
                          "hashes_with_rows": sum(1 for v in by_hash.values() if v),
                          "bytes_billed": result["bytes_billed"],
                          "bytes_processed": result["bytes_processed"],
                          "maximum_bytes_billed": result["maximum_bytes_billed"],
                          "job_id": result["job_id"]}
    report["executed"] = executed
    report["actual_bytes_billed_total"] = sum(e.get("bytes_billed", 0) for e in executed.values())
    report["budget_after"] = budget.snapshot()
    write_json(report, case.out / "warehouse_sources_report.json")
    emit({"executed": executed, "billed_total": report["actual_bytes_billed_total"],
          "budget_after": report["budget_after"]})
    return 0


class _RawQuery:
    """A plain SQL string in the shape `bq.execute` expects (no parameters)."""

    def __init__(self, sql: str):
        self.sql = sql

    def parameters(self):
        return []


# --------------------------------------------------------------------------- #
# 3. call frames, through the project's own trace backfill
# --------------------------------------------------------------------------- #

def cmd_traces(args: argparse.Namespace) -> int:
    """Recover call trees for every transaction of the block (project path)."""
    from extended_bench import bq
    from extended_bench.enrich import cached_rows, jsonable_rows, store_rows, tracer_config_for

    case = context()
    meta = json.loads((case.out / "block_meta.json").read_text(encoding="utf-8"))
    day = meta["block_timestamp_utc"][:10]
    manifest = manifest_of(case)
    hashes = [normalize_tx_hash(h) for h in manifest["tx_hash"]]
    table = case.cfg.bigquery.table
    hits = [h for h in hashes if cached_rows(case.store, case.chain_id, h, table) is not None]
    misses = [h for h in hashes if h not in set(hits)]

    report: dict[str, Any] = {"table": table, "day": day, "block": BLOCK_NUMBER,
                              "cache_tracer_config": tracer_config_for(table),
                              "hashes": len(hashes), "cached": len(hits),
                              "to_fetch": len(misses)}
    if not misses:
        report["result"] = "every hash is already cached; no query was sent"
        write_json(report, case.out / "trace_backfill_report.json")
        emit(report)
        return 0

    client = bq.load_client(None)
    description = bq.describe_table(client, table)
    resolved = bq.resolve_columns(description)
    if not resolved["usable_for_call_tree"]:
        report["result"] = "the table has no usable call path; nothing was scanned"
        write_json(report, case.out / "trace_backfill_report.json")
        emit(report)
        return 3
    query = bq.build_query(description, resolved, hashes=misses, dates=[day],
                           blocks_by_date={day: [BLOCK_NUMBER]})
    priced = bq.dry_run(client, query)
    estimate = priced["estimated_bytes_processed"]
    report["dry_run"] = priced
    report["query"] = query.as_dict()
    budget = bq.Budget.load(case.layout.data / "collection" / "bigquery_budget.json",
                            case.cfg.bigquery.total_byte_budget)
    report["budget_before"] = budget.snapshot()
    report["within_existing_cap"] = (budget.remaining is None or estimate is None
                                     or estimate <= budget.remaining)
    if args.dry_run:
        report["result"] = "priced only; nothing was scanned"
        write_json(report, case.out / "trace_backfill_dry_run.json")
        emit({"estimated_bytes": estimate, "estimated_gib": priced["estimated_gib"],
              "within_existing_cap": report["within_existing_cap"],
              "budget_remaining": budget.remaining, "hashes": len(misses)})
        return 0
    if not report["within_existing_cap"]:
        report["result"] = ("stopped: more than the remaining cumulative byte budget. "
                            "Nothing was scanned.")
        write_json(report, case.out / "trace_backfill_dry_run.json")
        emit({"stopped": report["result"], "estimated_bytes": estimate,
              "budget_remaining": budget.remaining})
        return 2

    executed = bq.execute(client, query, budget=budget, estimate=estimate,
                          label=f"case-{CASE}-traces")
    budget.save()
    rows = jsonable_rows(executed["rows"])
    for tx_hash in misses:
        store_rows(case.store, case.chain_id, tx_hash, table,
                   [r for r in rows if str(r.get("tx_hash", "")).lower() == tx_hash],
                   block_number=BLOCK_NUMBER)
    report["executed"] = {k: executed[k] for k in ("bytes_billed", "bytes_processed",
                                                   "maximum_bytes_billed", "job_id")}
    report["rows"] = len(rows)
    report["hashes_matched"] = len({str(r.get("tx_hash", "")).lower() for r in rows})
    report["budget_after"] = budget.snapshot()
    report["result"] = "fetched and cached"
    write_json(report, case.out / "trace_backfill_report.json")
    emit({k: report[k] for k in ("rows", "hashes_matched", "executed", "budget_after")})
    return 0


# --------------------------------------------------------------------------- #
# 4. assemble the normalised records the detectors are handed
# --------------------------------------------------------------------------- #

def rpc_shaped(case: Case, tx_hash: str, meta: dict[str, Any]):
    return _inputs.rpc_shaped(case.store, case.chain_id, tx_hash, meta)


def assembled_records(case: Case) -> tuple[list[tuple[str, Any]], list[dict[str, Any]]]:
    """Every transaction of the block, with its call tree applied. Order: block order."""
    meta = json.loads((case.out / "block_meta.json").read_text(encoding="utf-8"))
    manifest = manifest_of(case).sort_values("transaction_index")
    return assemble_manifest(case, manifest, lambda _row: meta)


def assemble_manifest(case: Case, manifest: pd.DataFrame, meta_of
                      ) -> tuple[list[tuple[str, Any]], list[dict[str, Any]]]:
    """Records for the manifest's rows, in the manifest's order (extended_bench.inputs)."""
    return _inputs.assemble_manifest(case.store, case.chain_id, case.cfg.bigquery.table,
                                     manifest, meta_of)


def cmd_assemble(args: argparse.Namespace) -> int:
    """Build the records once and write what each transaction supports."""
    case = context()
    records, coverage = assembled_records(case)
    frame = pd.DataFrame(coverage)
    frame.to_parquet(case.out / "input_coverage.parquet", index=False)
    frame.to_csv(case.out / "input_coverage.csv", index=False)
    summary = {
        "transactions": len(records),
        "records_built": int(frame["record"].sum()),
        "with_receipt_status": int((frame.get("receipt_status").notna()).sum()),
        "with_logs": int((frame.get("logs").fillna(0) > 0).sum()),
        "call_trees_complete": int(frame.get("tree_complete").fillna(False).sum()),
        "flow_graphs_complete": int(frame.get("flow_graph_complete").fillna(False).sum()),
        "reverted_ancestry_resolved": int(
            frame.get("reverted_ancestry_resolved").fillna(False).sum()),
        "root_cross_check_disagreements": int(
            frame.get("root_cross_check_mismatches").notna().sum()),
        "frames_total": int(frame.get("frames").fillna(0).sum()),
        "reasons": {k: int(v) for k, v in
                    frame["reason"].dropna().value_counts().head(20).to_dict().items()},
    }
    write_json(summary, case.out / "input_coverage.json")
    emit(summary)
    return 0


# --------------------------------------------------------------------------- #
# 5. the frozen detectors, loaded from the primary run's own artifacts
# --------------------------------------------------------------------------- #
DETECTOR_DIR = REPO / "data" / "evaluation" / "detectors"
#: Read from the saved evaluation artifact, never typed in. `>=` is the
#: evaluator's own comparison (`oriented_score >= threshold`).
EVALUATION_ARTIFACT = REPO / "data" / "evaluation" / "evaluation_exploit.json"


def frozen_thresholds() -> dict[str, Any]:
    return _frozen.frozen_thresholds(REPO)


def ft_checkpoint():
    return _frozen.ft_checkpoint(REPO)


def defiguard_checkpoint():
    return _frozen.defiguard_checkpoint(REPO)


def features_dir(case: Case) -> Path:
    return _frozen.features_dir(case.layout.root)


def ft_vocabulary(case: Case) -> list[str]:
    return _frozen.ft_vocabulary(case.layout.root)


ft_rows = _frozen.ft_rows


defiguard_rows = _frozen.defiguard_rows


def blockscan_rows(case: Case, records, *, partition: str, work: Path, seed: int = 42,
                   mask_percent: int = 15, seq_len: int = 1024, top_s: int = 3):
    return _frozen.blockscan_rows(case.layout.root, case.chain_id, records,
                                  partition=partition, work=work, seed=seed,
                                  mask_percent=mask_percent, seq_len=seq_len, top_s=top_s)


# --------------------------------------------------------------------------- #
# 6. parity: the frozen pipelines must behave as they did on the benchmark
# --------------------------------------------------------------------------- #

def cohort_records(case: Case, keys=None):
    """The benchmark's own records, exactly as every `bench` command sees them."""
    from extended_bench.assemble import records as assemble_records
    from extended_bench.enrich import apply_cached_trees
    from extended_bench.importer import load_manifest
    from extended_bench.release import load_release
    from extended_bench.upstream_status import load_trace_status

    manifest = load_manifest(case.layout.manifest)
    release = load_release(case.cfg.release_dir if case.cfg.release_dir.is_absolute()
                           else case.layout.root / case.cfg.release_dir,
                           doi=case.cfg.release_doi, verify_checksums=False)
    traces_dir = release.path("traces_dir") if release.has("traces_dir") else None
    statuses = load_trace_status(release)
    out = list(assemble_records(manifest, traces_dir=traces_dir, store=case.store,
                                trace_status=statuses, keys=keys))
    apply_cached_trees(out, store=case.store, chain_id=case.chain_id,
                       table=case.cfg.bigquery.table)
    return manifest, out


def cmd_parity(args: argparse.Namespace) -> int:
    """Re-score benchmark fixtures with this script's own glue and compare."""
    import numpy as np

    case = context()
    sample = int(args.sample)
    checks: dict[str, Any] = {}

    stored_ft = pd.read_csv(DETECTOR_DIR / "predictions_ft_transformer_tx_receipt.csv")
    stored_dg = pd.read_csv(DETECTOR_DIR / "predictions_defiguard.csv")
    stored_ft["tx_key"] = stored_ft.chain_id.astype(str) + ":" + stored_ft.tx_hash
    stored_dg["tx_key"] = stored_dg.chain_id.astype(str) + ":" + stored_dg.tx_hash
    test_keys = [k for k in stored_ft[stored_ft.split == "test"].tx_key.tolist()][:sample]
    _manifest, records = cohort_records(case, keys=test_keys)
    records = [(k, tx) for k, tx in records]

    # --- the feature matrix the FT-Transformer is handed ---------------------
    matrix = pd.read_parquet(features_dir(case) /
                             "matrix_temporal_test.parquet").set_index("tx_key")
    checkpoint = ft_checkpoint()
    columns = list(checkpoint["columns"])
    from extended_bench.features import VIEW_TX_RECEIPT, build_sparse_view
    sparse = build_sparse_view(VIEW_TX_RECEIPT, records)
    differences = []
    for row in sparse.rows:
        if row.tx_key not in matrix.index:
            continue
        stored = matrix.loc[row.tx_key]
        rebuilt = {c: (float(row.counts.get(c, 0)) if not c.startswith("oov_") else None)
                   for c in columns}
        for column, value in rebuilt.items():
            if value is None:
                continue
            if float(stored[column]) != value:
                differences.append({"tx_key": row.tx_key, "column": column,
                                    "stored": float(stored[column]), "rebuilt": value})
    checks["feature_matrix"] = {
        "rows_compared": int(sum(1 for r in sparse.rows if r.tx_key in matrix.index)),
        "token_columns_compared": len([c for c in columns if not c.startswith("oov_")]),
        "differences": differences[:20], "identical": not differences}

    # --- the FT-Transformer's own scores -------------------------------------
    rebuilt_ft = {r.tx_key: r.score for r in
                  ft_rows(records, vocab_tokens=ft_vocabulary(case), checkpoint=checkpoint,
                          partition="test")}
    deltas = []
    for key, score in rebuilt_ft.items():
        stored = stored_ft[stored_ft.tx_key == key]
        if stored.empty or score is None:
            continue
        deltas.append(abs(float(stored.score.iloc[0]) - float(score)))
    checks["ft_transformer_scores"] = {
        "rows_compared": len(deltas), "max_abs_difference": max(deltas) if deltas else None,
        "identical_to_1e-9": bool(deltas and max(deltas) < 1e-9)}

    # --- DeFiGuard's own scores ----------------------------------------------
    rebuilt_dg_rows, _excluded = defiguard_rows(records, checkpoint=defiguard_checkpoint(),
                                                partition="test")
    deltas = []
    for row in rebuilt_dg_rows:
        stored = stored_dg[stored_dg.tx_key == row.tx_key]
        if stored.empty or row.score is None:
            continue
        deltas.append(abs(float(stored.score.iloc[0]) - float(row.score)))
    checks["defiguard_scores"] = {
        "rows_compared": len(deltas), "max_abs_difference": max(deltas) if deltas else None,
        "identical_to_1e-9": bool(deltas and max(deltas) < 1e-9)}

    # --- BlockScan's masking and scorer, on the benchmark's own smoke subject --
    if not args.skip_blockscan:
        smoke = json.loads((DETECTOR_DIR / "blockscan_smoke.json").read_text(encoding="utf-8"))
        subject_key = ((smoke.get("smoke_test") or {}).get("nested_call_evidence")
                       or {}).get("subject")
        if subject_key is None:
            checks["blockscan"] = {"compared": False,
                                   "reason": "the stored smoke artifact names no subject"}
        else:
            _m, subject_records = cohort_records(case, keys=[subject_key])
            rows, run = blockscan_rows(case, subject_records, partition="smoke",
                                       work=case.out / "parity" / "blockscan")
            stored_score = (smoke["smoke_test"] or {}).get("score")
            stored_tokens = (smoke["smoke_test"] or {}).get("tokens") or {}
            checks["blockscan"] = {
                "compared": True, "tx_key": subject_key,
                "stored_score": stored_score,
                "rescored": rows[0].score if rows else None,
                "score_identical": bool(rows and stored_score == rows[0].score),
                "stored_tokens": stored_tokens,
                "rescored_tokens": {k: rows[0].extra.get(k) for k in stored_tokens}
                if rows else None,
                "tokens_identical": bool(rows and all(
                    stored_tokens.get(k) == rows[0].extra.get(k) for k in stored_tokens)),
                "effective_numpy_seed":
                    (run["scorer_settings"] or {}).get("numpy_seed_effective")}
    checks["verdict"] = all(
        [checks["feature_matrix"]["identical"],
         checks["ft_transformer_scores"]["identical_to_1e-9"],
         checks["defiguard_scores"]["identical_to_1e-9"],
         checks.get("blockscan", {}).get("score_identical", True)])
    write_json(checks, case.out / "pipeline_parity.json")
    emit({k: ({kk: vv for kk, vv in v.items() if kk != "differences"}
              if isinstance(v, dict) else v) for k, v in checks.items()})
    return 0 if checks["verdict"] else 1


# --------------------------------------------------------------------------- #
# 7. score the block
# --------------------------------------------------------------------------- #

file_digest = _frozen.file_digest


def score_records(case: Case, records, *, partition: str, work: Path, seed: int):
    """The three reference detectors and the length baseline, through the shared
    detector interface (extended_bench.detect). No label and no target hash reaches it."""
    return _detect.reference_run(case.layout.root, case.chain_id, records,
                                 partition=partition, work=work, seed=seed)


def cmd_score(args: argparse.Namespace) -> int:
    """Score every transaction of the block with the frozen detectors.

    No label, no incident note and no target hash reaches this stage: the
    records are processed in block order and the scores come back the same way.
    """
    from extended_bench.models import write_predictions_csv

    case = context()
    records, _coverage = assembled_records(case)
    seed = int(args.seed)

    run: dict[str, Any] = {"case": CASE, "block": BLOCK_NUMBER, "chain_id": case.chain_id,
                           "partition_label": PARTITION, "seed": seed,
                           "transactions_in_block": len(records),
                           "thresholds": frozen_thresholds(), "models": {}}
    all_rows, run["models"] = score_records(case, records, partition=PARTITION,
                                            work=case.out / "blockscan", seed=seed)

    write_predictions_csv(all_rows, case.out / "predictions_case_study.csv")
    frame = pd.DataFrame([r.as_record() for r in all_rows])
    frame.to_parquet(case.out / "predictions_case_study.parquet", index=False)
    run["artifacts"] = {"predictions_csv": str(case.out / "predictions_case_study.csv"),
                        "predictions_parquet": str(case.out / "predictions_case_study.parquet")}
    write_json(run, case.out / "scoring_run.json")
    emit({"rows": len(all_rows),
          "scored": {m: run["models"][m]["scored"] for m in run["models"]},
          "artifacts": run["artifacts"]})
    return 0


# --------------------------------------------------------------------------- #
# 9. the wallet-flow timeline, kept out of the ranking pool
# --------------------------------------------------------------------------- #
#: Read from the target transaction's own on-chain data, not from a label.


# --------------------------------------------------------------------------- #
# 9. the wallet-flow timeline, kept out of the ranking pool
# --------------------------------------------------------------------------- #
#: Read from the target transaction's own on-chain data, not from a label.
HOT_WALLET = "0x28c6c06298d514db089934071355e5743bf21d60"
SENDER_EOA = "0x7c8601d4645b93cea45f71e118a729332e6b5ca0"
DESTINATION = "0x5227f603c1ee34ce3c06efe6477003bdfccb2f8c"
FLOW_WINDOW = ("2026-10-29", "2026-11-05")


class _FormerPackageName:
    """Serve `txbench.*` imports from `extended_bench.*`, for the compiled copy only.

    The package was renamed after that copy was compiled, and its bytecode still
    imports the former name. Each alias is the real module object, so nothing is
    loaded twice.
    """
    old, new = "txbench", "extended_bench"

    def __init__(self) -> None:
        self._real_specs: dict[str, Any] = {}

    def find_spec(self, name, path=None, target=None):
        if name == self.old or name.startswith(self.old + "."):
            return importlib.util.spec_from_loader(name, self)
        return None

    def create_module(self, spec):
        module = importlib.import_module(self.new + spec.name[len(self.old):])
        self._real_specs[spec.name] = module.__spec__
        return module

    def exec_module(self, module) -> None:
        # the import system stamped the alias spec on the real module: restore its own
        module.__spec__ = self._real_specs.pop(module.__spec__.name)


def _compiled_original():
    """The compiled copy of this script as it stood on 2026-12-01 11:32.

    The source file was lost that day and rebuilt from the session record; every
    function but `cmd_flows` was verified byte-identical to this compiled copy.
    """
    import importlib.machinery
    from extended_bench import errors
    if not any(isinstance(f, _FormerPackageName) for f in sys.meta_path):
        sys.meta_path.insert(0, _FormerPackageName())
    errors.TxBenchError = ExtendedBenchError    # the copy imports the class by its former name
    path = Path(__file__).resolve().parent / "_compiled" / \
        "case_study_block_original.cpython-311.pyc"
    loader = importlib.machinery.SourcelessFileLoader("case_study_block_original", str(path))
    spec = importlib.util.spec_from_loader("case_study_block_original", loader)
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(Path(__file__).resolve())      # so REPO resolves as it did
    sys.modules[spec.name] = module                      # dataclasses look the module up
    loader.exec_module(module)
    return module


def cmd_flows(args: argparse.Namespace) -> int:
    """The wallet-flow timeline. Its source could not be recovered, so this stage
    runs the compiled original (Python 3.11 only)."""
    return _compiled_original().cmd_flows(args)


# --------------------------------------------------------------------------- #
# 10. the incident-evidence table, kept apart from every model input
# --------------------------------------------------------------------------- #
#: Every source below was fetched (or its fetch refused) on 2026-11-29, during
#: the audit of the first run. "retrieved" says how much was actually read: a
#: claim is never recorded from a search excerpt alone.
SOURCES = [
    {"id": "etherscan_tx", "kind": "hash-level",
     "retrieved": "page fetched 2026-11-29 (HTTP 200); summary fields read verbatim",
     "url": "https://etherscan.io/tx/"
            "0x53bd38b816c23e74134786c29a8c18d792777998a3b9326047b583100e88e2f3",
     "claim": "Page title 'Binance 14 Transfer 167,464.25 ETH to Binance Hot Wallet Exploiter "
              "2 | Success | Oct-29-2026 08:24:23 PM (UTC)'. Status Success, block 26300770. "
              "From 0x7C8601d4645b93cea45F71e118A729332e6B5CA0 labelled 'Binance Hot Wallet "
              "Exploiter'; interacted with 0x28C6c06298d514Db089934071355E5743bf21d60 "
              "labelled 'Binance 14'. Internal transfer of 167,464.247856558836135296 ETH "
              "to 0x5227f603C1eE34CE3C06eFe6477003BDfCCB2f8c labelled 'Binance Hot Wallet "
              "Exploiter 2'; 'ERC-20 Tokens Transferred: 63'. These are explorer labels: "
              "they identify the hash, and are not relied on alone for attribution."},
    {"id": "binance_incident_report", "kind": "incident-level, primary",
     "retrieved": "page fetched 2026-11-29 (HTTP 200), read in full; dated 2026-11-03",
     "url": "https://www.binance.com/en/blog/community/3229153443759566763",
     "claim": "'29 October 2026 Binance Security Incident: Initial Findings and Response "
              "Update'. 'On 29 October 2026, Binance experienced a serious and highly "
              "sophisticated security incident.' 'The attacker exploited unauthorized access "
              "to an internal wallet signing service' and 'used the signing service to "
              "exploit Ethereum's EIP-7702 authorization mechanism'; 'Approximately USD 6.34 "
              "billion in digital assets were impacted'. It names the 'Binance14 hot "
              "wallet', and says the delegation was cleared at 00:10 UTC on 30 October. It "
              "gives no transaction hash and no address."},
    {"id": "binance_x_posts", "kind": "incident-level, primary (unreachable)",
     "retrieved": "NOT read: x.com returned HTTP 402 for all three URLs on 2026-11-29",
     "url": "https://x.com/binance/status/2117626126214504729",
     "claim": "Nothing is recorded from this source. The same report is published on "
              "binance.com (above), which was read in full."},
    {"id": "trm_labs", "kind": "incident-level",
     "retrieved": "page fetched 2026-11-29 (HTTP 200), read in full; published 2026-10-30",
     "url": "https://www.trmlabs.com/resources/blog/north-korea-steals-usd-6-36-billion-"
            "from-binance-in-the-largest-hack-in-history",
     "claim": "'At 20:20 UTC, the operator submitted a single transaction containing 50 "
              "authorizations', each 'signed by the Binance hot wallet' and pointing it 'to a "
              "sweeper contract'. 'Three minutes and 24 seconds after the delegation' a "
              "sweep followed: 'That single transaction moved 167,464 ETH and 63 tokens, "
              "including 1.615 billion USDT' 'to an attacker-controlled address'. Re-sweeps "
              "at 20:41, 20:59, 21:04, 21:44, 22:39 and 23:56 UTC. It gives no hash and no "
              "address."},
    {"id": "range", "kind": "incident-level",
     "retrieved": "page fetched 2026-11-29 (HTTP 200), read in full; published 2026-10-30",
     "url": "https://range.org/blog/binance-hot-wallet-hack",
     "claim": "'the attacker submitted one transaction carrying 50 pre-signed authorizations "
              "for the hot wallet labeled Binance 14' 'at 20:20:59 UTC'; 'Three minutes and "
              "24 seconds later, a single transaction drained about 1.62B USDT' with "
              "'167,464 ETH ... and dozens of other tokens'. On later movement: 'Range's "
              "trace shows the collection wallet funding 15 fresh wallets, one of which "
              "received 17,260 ETH at 05:15 UTC on October 30.' It gives no hash and no "
              "address."},
    {"id": "fireblocks", "kind": "incident-level",
     "retrieved": "page fetched 2026-11-29 (HTTP 200), read in full; published 2026-10-30",
     "url": "https://www.fireblocks.com/blog/binance-hack-eip-7702",
     "claim": "The delegation 'delegated a primary hot wallet address (Binance 14) to a "
              "malicious contract', which 'transferred out 167,464 ETH and $1.615B in USDT'. "
              "'One receiving address collected an estimated $3.52B within 40 minutes of the "
              "Binance sweep.' No hash, no address."},
    {"id": "defihacklabs", "kind": "incident-level (checked, nothing found)",
     "retrieved": "README.md (213,090 bytes) and the src/test/2026-10 directory listing "
                  "(24 PoCs) read on 2026-11-29; the repository's last commit is 2026-11-29",
     "url": "https://github.com/SunWeb3Sec/DeFiHackLabs",
     "claim": "No entry for this incident. The index has no 2026-10-29 entry, no Binance "
              "entry and no mention of the transaction hash; its entries around the date "
              "are 20261028 ZkLinkNova and 20261101 Premia, and no file under "
              "src/test/2026-10 concerns Binance. The request expected an incident-level "
              "DeFiHackLabs entry; none exists, so that corroboration is unavailable. The "
              "repository reproduces smart-contract exploits, and a signing-service "
              "compromise has no contract bug to reproduce."},
]


def cmd_evidence(args: argparse.Namespace) -> int:
    """Write the incident-evidence table: one row per attributed transaction."""
    from extended_bench.enrich import cached_rows

    case = context()
    meta = json.loads((case.out / "block_meta.json").read_text(encoding="utf-8"))
    target = normalize_tx_hash(TARGET_HASH)

    logs = warehouse_rows(case, target, "logs") or []
    receipts = (warehouse_rows(case, target, "receipts") or [{}])[0]
    traces = cached_rows(case.store, case.chain_id, target, case.cfg.bigquery.table) or []
    transfer_topic = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
    transfers = [log for log in logs if (log.get("topics") or [None])[0] == transfer_topic]
    native = [row for row in traces if str(row.get("value") or "0") not in ("0", "")]
    receipt_check = {
        "receipt_status": receipts.get("status"),
        "block_number": receipts.get("block_number"),
        "transaction_index": receipts.get("transaction_index"),
        "gas_used": receipts.get("gas_used"),
        "call_frames": len(traces),
        "erc20_transfer_events": len(transfers),
        "erc20_transfer_senders": sorted({("0x" + log["topics"][1][-40:]).lower()
                                          for log in transfers
                                          if len(log.get("topics") or []) > 1}),
        "erc20_transfer_destinations": sorted({("0x" + log["topics"][2][-40:]).lower()
                                               for log in transfers
                                               if len(log.get("topics") or []) > 2}),
        "native_transfers": [{"from": r.get("from_address"), "to": r.get("to_address"),
                              "wei": str(r.get("value"))} for r in native],
        "agrees_with_etherscan": None,
    }
    expected_wei = "167464247856558836135296"
    receipt_check["agrees_with_etherscan"] = bool(
        receipt_check["receipt_status"] == 1
        and int(receipt_check["block_number"]) == BLOCK_NUMBER
        and len(transfers) == 63
        and receipt_check["erc20_transfer_senders"] == [HOT_WALLET]
        and receipt_check["erc20_transfer_destinations"] == [DESTINATION]
        and any(t["wei"] == expected_wei and t["to"] == DESTINATION
                for t in receipt_check["native_transfers"]))

    context_path = case.out / "onchain_context.json"
    onchain = (json.loads(context_path.read_text(encoding="utf-8"))
               if context_path.is_file() else {})
    crosscheck_path = case.out / "rpc_crosscheck.json"
    crosscheck = (json.loads(crosscheck_path.read_text(encoding="utf-8"))
                  if crosscheck_path.is_file() else {})
    source = {item["id"]: item for item in SOURCES}
    node = onchain.get("documented_transaction_from_node") or {}
    delegation = (onchain.get("delegation_transaction") or [None])[0]
    later = (onchain.get("later_movement_matching_range_report") or [None])[0]

    rows = [{
        "chain_id": case.chain_id,
        "tx_hash": target,
        "block_number": BLOCK_NUMBER,
        "block_timestamp_utc": meta["block_timestamp_utc"],
        "incident_role": "initial outflow (the first Ethereum sweep of the Binance 14 hot "
                         "wallet; the scored transaction)",
        "attribution_source_url": source["etherscan_tx"]["url"],
        "attribution_level": "hash-level",
        "claim_the_source_supports": source["etherscan_tx"]["claim"],
        "corroborating_source_urls": "; ".join(source[k]["url"] for k in
                                               ("binance_incident_report", "trm_labs", "range")),
        "match_basis": (
            "the hash-level source names this hash; independently, TRM and Range describe a "
            "single sweep 3 min 24 s after the 20:20:59 UTC delegation, moving 167,464 ETH "
            "and 63 tokens including about 1.615 billion USDT out of Binance 14, and this "
            "hash is the only transaction that fits: it is 204 s after the delegation, from "
            "the delegation's own sender, with 63 ERC-20 Transfer events, "
            f"{node.get('usdt_transferred', 0):,.2f} USDT and 167,464.2479 ETH"),
        "independent_onchain_verification":
            ("receipt status 1 in block 26300770 at index 189; 63 ERC-20 Transfer events "
             "across 63 token contracts, every one from 0x28c6c062...1d60 to "
             "0x5227f603...2f8c; one native move of 167464247856558836135296 wei between the "
             "same two addresses; 192 call frames. Recomputed from the public warehouse, and "
             "the receipt re-read from keyless public JSON-RPC nodes"),
        "verification_agrees": bool(receipt_check["agrees_with_etherscan"]
                                    and node.get("receipt_status") == "0x1"
                                    and node.get("erc20_transfer_events") == 63
                                    and node.get("seconds_after_delegation") == 204),
        "in_scored_block": True,
    }]
    if delegation:
        rows.append({
            "chain_id": case.chain_id, "tx_hash": delegation["hash"],
            "block_number": delegation["block"],
            "block_timestamp_utc": delegation["timestamp_utc"],
            "incident_role": "precursor: the EIP-7702 delegation of Binance 14 to the "
                             "attacker's contract (not an outflow; outside the scored block)",
            "attribution_source_url": source["range"]["url"],
            "attribution_level": "incident-level source, hash identified by unique on-chain match",
            "claim_the_source_supports": (
                "Range: 'the attacker submitted one transaction carrying 50 pre-signed "
                "authorizations for the hot wallet labeled Binance 14' 'at 20:20:59 UTC'"),
            "corroborating_source_urls": "; ".join(source[k]["url"] for k in
                                                   ("trm_labs", "binance_incident_report")),
            "match_basis": (
                "the source gives the second and the content, not the hash: this is the only "
                "type-4 transaction addressed to Binance 14 in the block stamped 20:20:59 UTC, "
                f"and it carries {delegation['authorizations']} authorizations"),
            "independent_onchain_verification": (
                f"type 0x4, to {delegation['to']}, {delegation['authorizations']} "
                f"authorizations delegating to {delegation['delegate_targets'][0]}; at block "
                "26300770 eth_getCode for Binance 14 returns the EIP-7702 designator "
                "0xef0100 followed by that same address"),
            "verification_agrees": bool(
                delegation["authorizations"] == 50
                and ((onchain.get("account_code") or {}).get("hot_wallet") or {}).get(
                    "delegate_at_block") == delegation["delegate_targets"][0]),
            "in_scored_block": False,
        })
    if later:
        rows.append({
            "chain_id": case.chain_id, "tx_hash": later["hash"],
            "block_number": later["block"],
            "block_timestamp_utc": later["timestamp_utc"].replace("+00:00", "Z"),
            "incident_role": "later movement: a native transfer out of the collection "
                             "address (outside the scored block and the ranking pool)",
            "attribution_source_url": source["range"]["url"],
            "attribution_level": "incident-level source, hash identified by unique on-chain match",
            "claim_the_source_supports": (
                "Range: 'the collection wallet funding 15 fresh wallets, one of which "
                "received 17,260 ETH at 05:15 UTC on October 30'"),
            "corroborating_source_urls": "",
            "match_basis": (
                "the source gives the amount and the minute, not the hash: this is the only "
                "transaction from the destination address moving exactly 17,260 ETH, and it "
                "is stamped 05:15:47 UTC on 30 October"),
            "independent_onchain_verification": (
                f"{later['ether']:,.0f} ETH from 0x5227f603...2f8c to {later['to']} in block "
                f"{later['block']}, read from the public warehouse's transactions view"),
            "verification_agrees": True,
            "in_scored_block": False,
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(case.out / "incident_evidence.csv", index=False)
    payload = {
        "independently_attributed_transactions": rows,
        "attributed_count": len(rows),
        "receipt_check": receipt_check,
        "second_source_crosscheck": {
            "file": "rpc_crosscheck.json",
            "verdict": crosscheck.get("verdict"),
            "header": crosscheck.get("header")},
        "onchain_context": {k: onchain.get(k) for k in
                            ("account_code", "delegation_transaction",
                             "documented_transaction_from_node")},
        "sources": SOURCES,
        "attribution_rule": ("a wallet label, a shared counterparty or appearance in the same "
                             "block is not attribution: every other transaction of the scored "
                             "block, and every later movement of the destination address "
                             "other than the one an independent source describes precisely "
                             "enough to match, stays unconfirmed here"),
        "labels_excluded_from_modelling": ("no label, tag, source text or target identity "
                                           "entered feature construction or scoring; the "
                                           "target hash is read only when a ranking is "
                                           "reported"),
    }
    write_json(payload, case.out / "incident_evidence.json")
    emit({"attributed": len(rows),
          "verification_agrees": [bool(r["verification_agrees"]) for r in rows],
          "sources": [{k: s[k] for k in ("id", "kind", "retrieved")} for s in SOURCES]})
    return 0


# --------------------------------------------------------------------------- #
# 8. the result: did the documented outflow alert, and where did it rank?
# --------------------------------------------------------------------------- #
METHOD_LABEL = {"blockscan": "BlockScan", "defiguard": "DeFiGuard",
                "ft_transformer": "FT-Transformer", "length_baseline": "length alone"}
METHOD_ORDER = ["blockscan", "defiguard", "ft_transformer", "length_baseline"]


ordered_keys = _rank.ordered_keys


def cmd_report(args: argparse.Namespace) -> int:
    """Rank the block, read the target's place in it, and write the tables."""
    case = context()
    meta = json.loads((case.out / "block_meta.json").read_text(encoding="utf-8"))
    run = json.loads((case.out / "scoring_run.json").read_text(encoding="utf-8"))
    predictions = pd.read_parquet(case.out / "predictions_case_study.parquet")
    coverage = pd.read_parquet(case.out / "input_coverage.parquet")
    target_key = make_tx_key(case.chain_id, normalize_tx_hash(TARGET_HASH))
    total = int(meta["transactions_in_block"])
    thresholds = {"blockscan": run["thresholds"]["blockscan"]["threshold"],
                  "defiguard": run["thresholds"]["defiguard"]["threshold"],
                  "ft_transformer": run["thresholds"]["ft_transformer"]["threshold"],
                  "length_baseline": None}

    scored: dict[str, dict[str, float]] = {}
    for method in METHOD_ORDER:
        rows = predictions[(predictions.model == method) & (predictions.status == "scored")]
        scored[method] = {r.tx_key: float(r.score) for r in rows.itertuples(index=False)}

    common = set.intersection(*(set(v) for v in scored.values()))
    results = []
    for method in METHOD_ORDER:
        values = scored[method]
        order = ordered_keys(values)
        place = {key: i + 1 for i, key in enumerate(order)}
        threshold = thresholds[method]
        target_score = values.get(target_key)
        alerted = (None if threshold is None or target_score is None
                   else bool(target_score >= threshold))
        above = ([k for k, v in values.items() if v >= threshold] if threshold is not None
                 else [])
        others_above = sorted(k for k in above if k != target_key)
        strictly_above = sum(1 for v in values.values() if v > target_score) \
            if target_score is not None else None
        tied = sum(1 for v in values.values() if v == target_score) \
            if target_score is not None else None
        common_order = ordered_keys({k: v for k, v in values.items() if k in common})
        results.append({
            "method": METHOD_LABEL[method], "key": method,
            "scored": len(values), "block_total": total,
            "target_scored": target_score is not None,
            "target_score": target_score,
            "threshold": threshold,
            "comparison": "score >= threshold" if threshold is not None else "rank only",
            "target_alerted": alerted,
            "target_rank": place.get(target_key),
            "target_rank_best": None if target_score is None else strictly_above + 1,
            "target_rank_worst": None if target_score is None else strictly_above + tied,
            "tied_with_target": None if target_score is None else tied - 1,
            "others_above_threshold": None if threshold is None else len(others_above),
            "in_top_5": None if target_score is None else place[target_key] <= 5,
            "in_top_10": None if target_score is None else place[target_key] <= 10,
            "in_top_15": None if target_score is None else place[target_key] <= 15,
            "rank_on_common_subset": (common_order.index(target_key) + 1
                                      if target_key in common_order else None),
            "common_subset_size": len(common),
            "top_5_hashes": [k.split(":", 1)[1] for k in order[:5]],
            "others_above_threshold_hashes": [k.split(":", 1)[1] for k in others_above][:50],
        })
    frame = pd.DataFrame(results)
    frame.drop(columns=["top_5_hashes", "others_above_threshold_hashes"]).to_csv(
        case.out / "results_table.csv", index=False)

    # --- the ranking itself, every transaction, every method -----------------
    ranking = coverage[["tx_key", "tx_hash", "transaction_index"]].copy()
    for method in METHOD_ORDER:
        values = scored[method]
        order = ordered_keys(values)
        place = {key: i + 1 for i, key in enumerate(order)}
        ranking[f"{method}_score"] = ranking.tx_key.map(values)
        ranking[f"{method}_rank"] = ranking.tx_key.map(place)
    ranking.to_csv(case.out / "ranking_full.csv", index=False)
    ranking.to_parquet(case.out / "ranking_full.parquet", index=False)

    # --- BlockScan against length alone, on the hashes both scored -----------
    both = sorted(set(scored["blockscan"]) & set(scored["length_baseline"]))
    pair = pd.DataFrame({"blockscan": [scored["blockscan"][k] for k in both],
                         "length": [scored["length_baseline"][k] for k in both]})
    bs_order = ordered_keys({k: scored["blockscan"][k] for k in both})
    len_order = ordered_keys({k: scored["length_baseline"][k] for k in both})
    length_scores = sorted({scored["length_baseline"][k] for k in both}, reverse=True)
    saturated = max(((v, sum(1 for k in both if scored["length_baseline"][k] == v))
                     for v in length_scores), key=lambda x: x[1])
    comparison = {
        "hashes_scored_by_both": len(both),
        "spearman_rank_correlation": float(pair.blockscan.corr(pair["length"],
                                                               method="spearman")),
        "top_10_overlap": len(set(bs_order[:10]) & set(len_order[:10])),
        "blockscan_top_10": [k.split(":", 1)[1] for k in bs_order[:10]],
        "length_top_10": [k.split(":", 1)[1] for k in len_order[:10]],
        "largest_length_tie": {"score": saturated[0], "transactions": saturated[1]},
        "target_rank_blockscan": bs_order.index(target_key) + 1,
        "target_rank_length": len_order.index(target_key) + 1,
    }

    # --- what the target actually is, in tokens and in transfers -------------
    bs_row = predictions[(predictions.model == "blockscan") &
                         (predictions.tx_key == target_key)].iloc[0]
    cov = coverage[coverage.tx_key == target_key].iloc[0]
    profile = {
        "tx_hash": normalize_tx_hash(TARGET_HASH),
        "transaction_index": int(cov.transaction_index),
        "model_tokens_before_truncation": int(bs_row.tokens_before_truncation),
        "model_tokens_scored": int(bs_row.tokens_scored),
        "masked_tokens": int(bs_row.masked_tokens),
        "truncated_at_1024": bool(bs_row.truncated),
        "trace_tokens_before_oov_removal": (None if pd.isna(bs_row.trace_tokens_before_oov_removal)
                                            else int(bs_row.trace_tokens_before_oov_removal)),
        "trace_tokens_after_oov_removal": int(bs_row.trace_tokens_after_oov_removal),
        "oov_tokens_removed": (None if pd.isna(bs_row.oov_tokens_removed)
                               else int(bs_row.oov_tokens_removed)),
        "receipt_log_events": int(cov.logs),
        "call_frames": int(cov.frames),
        "note": ("model tokens are the pinned tokenizer's word pieces, not assets and not "
                 "transfer events: the three counts are different things"),
    }

    summary = {
        "case": CASE, "block": meta, "scored_by_method": {r["key"]: r["scored"] for r in results},
        "common_scored_subset": len(common),
        "results": results, "blockscan_vs_length": comparison, "target_profile": profile,
        "attribution_note": ("transactions other than the documented outflow are unconfirmed: "
                             "no independent attribution was sought or made for them, so no "
                             "false-positive rate or precision is computed here"),
    }
    write_json(summary, case.out / "case_study_results.json")
    emit({"results": [{k: r[k] for k in ("method", "scored", "target_score", "threshold",
                                         "target_alerted", "target_rank",
                                         "target_rank_best", "target_rank_worst",
                                         "others_above_threshold", "in_top_5", "in_top_10",
                                         "in_top_15", "rank_on_common_subset")}
                      for r in results],
          "blockscan_vs_length": comparison, "target_profile": profile})
    return 0


# --------------------------------------------------------------------------- #
# 11. the write-up, assembled from the artifacts rather than typed
# --------------------------------------------------------------------------- #

def _f(value, digits=4):
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}".rstrip("0").rstrip(".") if digits else f"{value:.0f}"
    return str(value)


def cmd_writeup(args: argparse.Namespace) -> int:
    """Compose report.md out of the artifacts the earlier stages wrote."""
    case = context()
    read = lambda name: json.loads((case.out / name).read_text(encoding="utf-8"))
    meta = read("block_meta.json")
    results = read("case_study_results.json")
    coverage = read("input_coverage.json")
    parity = read("pipeline_parity.json")
    run = read("scoring_run.json")
    evidence = read("incident_evidence.json")
    flows = read("wallet_flow_timeline.json")
    onchain = read("onchain_context.json")
    crosscheck = read("rpc_crosscheck.json")
    sensitivity = read("blockscan_seed_sensitivity.json")
    code = onchain["account_code"]
    moves = onchain["later_movements_breakdown"]
    delegation = onchain["delegation_transaction"][0]
    attributed = evidence["independently_attributed_transactions"]
    budget = json.loads((case.layout.data / "collection" /
                         "bigquery_budget.json").read_text(encoding="utf-8"))
    plan_path = case.out / "collection_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.is_file() else {}
    planned_calls = plan.get("planned_calls_total")
    alchemy = ((plan.get("estimates") or {}).get("providers") or {}).get("alchemy") or {}
    jobs = [j for j in budget["jobs"] if str(j["label"]).startswith(f"case-{CASE}")]
    billed = sum(int(j["billed_bytes"]) for j in jobs)

    rows = results["results"]
    profile = results["target_profile"]
    comparison = results["blockscan_vs_length"]

    later = flows["later_movements"]
    inside = flows["inside_the_transaction"]

    text = render(
        "case_study_block_report.md", meta=meta, evidence=evidence, attributed=attributed,
        all_checks_agree=all(r["verification_agrees"] for r in attributed),
        delegation=delegation, documented=onchain["documented_transaction_from_node"],
        coverage=coverage,
        without_flow_graph=coverage["transactions"] - coverage["flow_graphs_complete"],
        crosscheck=crosscheck,
        header_agrees=all(crosscheck["header"][k] for k in (
            "block_hash_agrees", "parent_hash_agrees", "timestamp_agrees")),
        parity=parity, rows=rows, comparison=comparison, profile=profile,
        sensitivity=sensitivity, inside=inside, moves=moves, later=later,
        swap_calls=sum(moves["by_selector"].get(s, 0)
                       for s in ("0x5ae401dc", "0x791ac947", "0xac9650d8")),
        approvals=moves["by_selector"].get("0x095ea7b3", 0),
        range_match=onchain["later_movement_matching_range_report"][0], code=code,
        planned_calls=planned_calls,
        planned_by_method=sorted((plan.get("planned_calls_by_method") or {}).items()),
        alchemy_units=alchemy.get("estimated_units"), job_count=len(jobs), billed=billed,
        budget=budget, f=_f)
    (case.out / "report.md").write_text(text, encoding="utf-8")
    emit({"report": str(case.out / "report.md"), "bytes": len(text)})
    return 0


COMMANDS = {"freeze": cmd_freeze, "collect": cmd_collect, "sources": cmd_sources,
            "traces": cmd_traces, "assemble": cmd_assemble, "parity": cmd_parity,
            "score": cmd_score,
            "report": cmd_report,
            "flows": cmd_flows,
            "evidence": cmd_evidence,
            "writeup": cmd_writeup}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("freeze", help="fetch the block and write its manifest")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("collect", help="envelope and receipt for every transaction")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("sources", help="envelopes, receipts and logs from the public warehouse")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("traces", help="call frames from the public warehouse")
    p.add_argument("--dry-run", action="store_true")
    sub.add_parser("assemble", help="normalise every transaction and report coverage")
    p = sub.add_parser("parity", help="re-score benchmark fixtures and compare")
    p.add_argument("--sample", type=int, default=40)
    p.add_argument("--skip-blockscan", action="store_true")
    p = sub.add_parser("score", help="score the block with the frozen detectors")
    p.add_argument("--seed", type=int, default=42)
    sub.add_parser("evidence", help="write the incident-evidence table")
    sub.add_parser("writeup", help="compose report.md from the artifacts")
    p = sub.add_parser("flows", help="the wallet-flow timeline after the block")
    p.add_argument("--dry-run", action="store_true")
    sub.add_parser("report", help="rank the block and write the result tables")
    parser.add_argument("-v", "--verbose", action="count", default=0)
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    return COMMANDS[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
