"""Detector inputs for a block window: warehouse rows -> normalised records.

The historical cohort's records come from `extended_bench.assemble`; a window's come
from here. Both produce the same `NormalizedTx`, with recovered call trees
applied by the same `extended_bench.enrich.rebuild_one`, so a detector cannot tell
which workflow handed it a record.
"""
from __future__ import annotations

from typing import Any, Callable

import pandas as pd

from .cache import CacheStore
from .ids import normalize_tx_hash
from .warehouse import cached_view_rows


def rpc_shaped(store: CacheStore, chain_id: int, tx_hash: str, meta: dict[str, Any]
               ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any]]:
    """Warehouse rows in the shape `trace_model.from_rpc` already understands.

    Field for field, nothing is invented: a column the warehouse does not
    supply stays absent, so the normaliser records it as a gap.
    """
    envelopes = cached_view_rows(store, chain_id, tx_hash, "transactions") or []
    receipts = cached_view_rows(store, chain_id, tx_hash, "receipts") or []
    logs = cached_view_rows(store, chain_id, tx_hash, "logs") or []
    tx_payload = None
    if envelopes:
        row = envelopes[0]
        tx_payload = {"blockNumber": row.get("block_number"), "blockHash": row.get("block_hash"),
                      "transactionIndex": row.get("transaction_index"),
                      "nonce": row.get("nonce"), "from": row.get("from_address"),
                      "to": row.get("to_address"),
                      "value": row.get("value_lossless"), "gas": row.get("gas"),
                      "gasPrice": row.get("gas_price"), "input": row.get("input"),
                      "type": row.get("transaction_type")}
    receipt_payload = None
    if receipts:
        row = receipts[0]
        receipt_payload = {"status": row.get("status"), "gasUsed": row.get("gas_used"),
                           "contractAddress": row.get("contract_address"),
                           "root": row.get("root"),
                           "cumulativeGasUsed": row.get("cumulative_gas_used"),
                           "blockNumber": row.get("block_number"),
                           "blockHash": row.get("block_hash"),
                           "transactionIndex": row.get("transaction_index"),
                           "logs": [{"logIndex": log.get("log_index"),
                                     "address": log.get("address"),
                                     "topics": list(log.get("topics") or []),
                                     "data": log.get("data")}
                                    for log in sorted(logs, key=lambda x: int(x["log_index"]))]}
    block_payload = {"timestamp": meta["block_timestamp_unix"], "hash": meta["block_hash"]}
    sources = {"envelope_rows": len(envelopes), "receipt_rows": len(receipts),
               "log_rows": len(logs)}
    return tx_payload, receipt_payload, {"block": block_payload, **sources}


def assemble_manifest(store: CacheStore, chain_id: int, table: str, manifest: pd.DataFrame,
                      meta_of: Callable[[Any], dict[str, Any]]
                      ) -> tuple[list[tuple[str, Any]], list[dict[str, Any]]]:
    """Records for the manifest's rows, in the manifest's order, plus a coverage row each.

    `meta_of(row)` supplies the row's own block hash and timestamp, so a manifest
    may span blocks. A transaction with no envelope and no receipt keeps its row,
    with the reason.
    """
    from .enrich import cached_rows, rebuild_one
    from .trace_model import from_rpc

    records: list[tuple[str, Any]] = []
    coverage: list[dict[str, Any]] = []
    for row in manifest.itertuples(index=False):
        tx_hash = normalize_tx_hash(row.tx_hash)
        tx_payload, receipt_payload, extra = rpc_shaped(store, chain_id, tx_hash, meta_of(row))
        if tx_payload is None and receipt_payload is None:
            records.append((row.tx_key, None))
            coverage.append({"tx_key": row.tx_key, "tx_hash": tx_hash,
                             "transaction_index": int(row.transaction_index),
                             "record": False,
                             "reason": "no envelope and no receipt row in the warehouse"})
            continue
        tx = from_rpc(tx_payload, receipt_payload, chain_id=chain_id, tx_hash=tx_hash,
                      block_payload=extra["block"], source="bigquery")
        rows = cached_rows(store, chain_id, tx_hash, table)
        rebuild = rebuild_one(tx, rows, tx_key=row.tx_key, tx_hash=tx_hash, table=table)
        records.append((row.tx_key, tx))
        coverage.append({
            "tx_key": row.tx_key, "tx_hash": tx_hash,
            "transaction_index": int(row.transaction_index), "record": True,
            "envelope_rows": extra["envelope_rows"], "receipt_rows": extra["receipt_rows"],
            "log_rows": extra["log_rows"],
            "receipt_status": tx.receipt_status,
            "receipt_status_source": tx.receipt_status_source,
            "logs": tx.log_count,
            "frames": len(tx.frames),
            "call_tree_status": tx.call_tree_status,
            "tree_complete": rebuild.tree_complete,
            "reverted_ancestry_resolved": rebuild.ancestry_resolved,
            "flow_graph_complete": rebuild.graph_rebuilt,
            "root_cross_check_mismatches": ",".join(sorted(
                rebuild.root_check.get("mismatches") or [])) or None,
            "reason": rebuild.missing_reason,
        })
    return records, coverage


def coverage_summary(frame: pd.DataFrame) -> dict[str, Any]:
    def column(name, default):
        return frame[name] if name in frame else pd.Series([default] * len(frame))
    return {
        "transactions": int(len(frame)), "records_built": int(frame["record"].sum()),
        "with_receipt_status": int(column("receipt_status", None).notna().sum()),
        "receipt_status_success": int((column("receipt_status", None) == 1).sum()),
        "with_logs": int((column("logs", 0).fillna(0) > 0).sum()),
        "call_trees_complete": int(column("tree_complete", False).fillna(False).sum()),
        "flow_graphs_complete": int(column("flow_graph_complete", False).fillna(False).sum()),
        "root_cross_check_disagreements": int(
            column("root_cross_check_mismatches", None).notna().sum()),
        "frames_total": int(column("frames", 0).fillna(0).sum()),
        "reasons": {k: int(v) for k, v in frame["reason"].dropna().value_counts().items()}}
