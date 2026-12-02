"""Selecting transactions: the frozen cohort, or a custom block window.

A window is `--blocks N` consecutive blocks starting at a block number or at
the first block at or after a UTC timestamp, and holds every transaction of
those blocks in canonical order. The manifest it produces has the columns the
rest of the pipeline reads (`tx_key`, `tx_hash`, block fields), and a digest so
a later stage can tell whether it is still looking at the same list.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

from .cache import CacheRef, CacheStore
from .errors import ExtendedBenchError
from .ids import normalize_tx_hash, tx_key as make_tx_key
from .rank import digest_of
from .warehouse import (DATASET, HEADER_METHOD, VIEWS, Query, Warehouse, cached_view_rows,
                        datetime_to_unix, store_view_rows, time_bound, utc)

HEADER_COLUMNS = ("block_hash, block_number, block_timestamp, parent_hash, gas_used, "
                  "transaction_count")
MAX_BLOCKS = 500


def parse_utc(text: str) -> int:
    """`2026-11-21T07:10:59Z`, `2026-11-21 07:10:59`, or a date; always read as UTC."""
    value = str(text).strip().replace("Z", "+00:00")
    try:
        moment = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ExtendedBenchError(f"cannot read {text!r} as a UTC timestamp "
                                 "(use e.g. 2026-11-21T07:10:59Z)") from exc
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return int(moment.timestamp())


def window_name(start_block: int, blocks: int) -> str:
    return f"blocks_{int(start_block)}_{int(blocks)}"


def _header_ref(chain_id: int, number: int) -> CacheRef:
    return CacheRef.for_block(chain_id, number, HEADER_METHOD, tracer_config=DATASET)


def cached_headers(store: CacheStore, chain_id: int, start_block: int, blocks: int
                   ) -> list[dict[str, Any]] | None:
    out = []
    for number in range(start_block, start_block + blocks):
        payload = store.load(_header_ref(chain_id, number))
        if payload is None:
            return None
        out.append(payload["header"])
    return out


def resolve_headers(store: CacheStore, chain_id: int, wh: Warehouse | None, *,
                    start_block: int | None, start_utc: int | None, blocks: int
                    ) -> tuple[list[dict[str, Any]] | None, str]:
    """Headers of the window's blocks: from the cache, else one warehouse query."""
    if (start_block is None) == (start_utc is None):
        raise ExtendedBenchError(
            "give exactly one of a starting block and a starting UTC timestamp")
    if not 1 <= int(blocks) <= MAX_BLOCKS:
        raise ExtendedBenchError(f"--blocks must be between 1 and {MAX_BLOCKS}")
    if start_block is None:
        # Resolve the timestamp to a block number with the narrowest query that can
        # answer it, then read headers by number like any other window.
        if wh is None:
            return None, "a UTC start needs one warehouse lookup, and none was offered"
        # blocks are at least 12 s apart; an hour of slack covers missed slots
        bound = time_bound(start_utc, start_utc + 3600)
        found = wh.run("window-start-block", Query(
            f"-- extended_bench window: the first block at or after a UTC timestamp.\n"
            f"SELECT MIN(block_number) AS block_number\n  FROM `{DATASET}.blocks`\n"
            f" WHERE {bound}\n"))
        if found is None:
            return None, wh.jobs[-1]["result"]
        if not found or found[0].get("block_number") is None:
            raise ExtendedBenchError(f"no block within an hour after {utc(start_utc)}")
        start_block = int(found[0]["block_number"])
    cached = cached_headers(store, chain_id, int(start_block), int(blocks))
    if cached is not None:
        return cached, "cache"
    sql = (f"-- extended_bench window: block headers by number.\n"
           f"SELECT {HEADER_COLUMNS}\n  FROM `{DATASET}.blocks`\n"
           f" WHERE block_number >= {int(start_block)}"
           f" AND block_number < {int(start_block) + int(blocks)}\n")
    if wh is None:
        return None, "not cached, and no warehouse was offered"
    rows = wh.run("window-headers", Query(sql))
    if rows is None:
        return None, wh.jobs[-1]["result"]
    rows.sort(key=lambda r: int(r["block_number"]))
    numbers = [int(r["block_number"]) for r in rows]
    if len(rows) != int(blocks) or numbers != list(range(numbers[0], numbers[0] + int(blocks))):
        raise ExtendedBenchError(f"the warehouse returned {len(rows)} header(s) {numbers[:3]}..., "
                                 f"not {blocks} consecutive blocks")
    for row in rows:
        store.put(_header_ref(chain_id, int(row["block_number"])), {"header": row},
                  provider="bigquery", completeness="complete",
                  block_number=int(row["block_number"]))
    return rows, "bigquery"


def cached_envelopes_by_block(store: CacheStore, chain_id: int, numbers: set[int]
                              ) -> dict[int, list[dict[str, Any]]]:
    """Envelope rows already in the cache, grouped by block."""
    found: dict[int, dict[str, dict[str, Any]]] = {n: {} for n in numbers}
    for entry in store.iter_entries(method=VIEWS["transactions"][0]):
        if entry.block_number not in numbers or not entry.is_hit:
            continue
        payload = store.read_payload(entry)
        for row in (payload or {}).get("rows") or []:
            if int(row.get("block_number", -1)) == entry.block_number:
                found[entry.block_number][str(row["transaction_hash"]).lower()] = row
    return {n: list(rows.values()) for n, rows in found.items()}


def select_window(store: CacheStore, chain_id: int, wh: Warehouse | None, *,
                  start_block: int | None = None, start_utc: int | None = None,
                  blocks: int = 1) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """The manifest of every transaction in the window, canonical order.

    A block whose declared transaction count is already matched by cached
    envelopes is listed from the cache; only the others are read from the
    warehouse. Returns (None, meta) when a query was only priced or was stopped.
    """
    headers, header_source = resolve_headers(store, chain_id, wh, start_block=start_block,
                                             start_utc=start_utc, blocks=blocks)
    meta: dict[str, Any] = {"chain_id": chain_id, "requested": {
        "start_block": start_block, "start_utc": None if start_utc is None else utc(start_utc),
        "blocks": int(blocks)}, "header_source": header_source}
    if headers is None:
        meta["result"] = f"block headers unavailable: {header_source}"
        return None, meta
    numbers = [int(h["block_number"]) for h in headers]
    declared = {int(h["block_number"]): int(h["transaction_count"]) for h in headers}
    stamps = {int(h["block_number"]): datetime_to_unix(h["block_timestamp"]) for h in headers}
    cached = cached_envelopes_by_block(store, chain_id, set(numbers))
    from_cache = [n for n in numbers if len(cached[n]) == declared[n]]
    to_read = [n for n in numbers if n not in set(from_cache)]
    listing = {n: cached[n] for n in from_cache}
    if to_read:
        if wh is None:
            meta["result"] = f"{len(to_read)} block(s) are not fully cached"
            return None, meta
        columns = ", ".join(VIEWS["transactions"][1])
        bound = time_bound(min(stamps[n] for n in to_read), max(stamps[n] for n in to_read) + 1)
        rows = wh.run("window-transactions", Query(
            f"-- extended_bench window: every transaction of the listed blocks.\n"
            f"SELECT {columns}\n  FROM `{DATASET}.transactions`\n WHERE {bound}\n"
            f"   AND block_number IN ({', '.join(str(n) for n in to_read)})\n"))
        if rows is None:
            meta["result"] = wh.jobs[-1]["result"]
            meta["blocks_listed_from_cache"] = len(from_cache)
            meta["blocks_to_read"] = len(to_read)
            return None, meta
        for n in to_read:
            listing[n] = [r for r in rows if int(r["block_number"]) == n]
        for row in rows:
            store_view_rows(store, chain_id, normalize_tx_hash(row["transaction_hash"]),
                            "transactions", [row], block_number=int(row["block_number"]))
    members = []
    for header in headers:
        number = int(header["block_number"])
        rows = sorted(listing[number], key=lambda r: int(r["transaction_index"]))
        if len(rows) != declared[number]:
            raise ExtendedBenchError(f"block {number}: {len(rows)} transactions read, the header "
                                     f"declares {declared[number]}")
        for row in rows:
            tx_hash = normalize_tx_hash(row["transaction_hash"])
            members.append({"chain_id": chain_id, "tx_key": make_tx_key(chain_id, tx_hash),
                            "tx_hash": tx_hash, "block_number": number,
                            "block_hash": str(header["block_hash"]).lower(),
                            "block_timestamp_unix": stamps[number],
                            "block_timestamp_utc": utc(stamps[number]),
                            "transaction_index": int(row["transaction_index"])})
    frame = pd.DataFrame(members, columns=["chain_id", "tx_key", "tx_hash", "block_number",
                                           "block_hash", "block_timestamp_unix",
                                           "block_timestamp_utc", "transaction_index"])
    if frame.tx_hash.duplicated().any():
        raise ExtendedBenchError("a transaction hash appears twice in the window")
    meta.update({
        "result": "selected", "first_block": numbers[0], "last_block": numbers[-1],
        "blocks": [{"block_number": n, "block_hash": str(h["block_hash"]).lower(),
                    "block_timestamp_utc": utc(stamps[n]), "transactions": declared[n],
                    "listed_from": "cache" if n in set(from_cache) else "bigquery"}
                   for n, h in zip(numbers, headers)],
        "transactions": len(frame), "sha256": digest_of(frame.tx_hash),
        "digest_rule": "sha256 over the lower-case hashes, one per line, in manifest order"})
    return frame, meta


def cohort_keys(partitions: dict[str, str], wanted: list[str]) -> list[str]:
    """The frozen cohort's keys in the named split partitions, in a stable order."""
    unknown = sorted(set(wanted) - set(partitions.values()))
    if unknown:
        raise ExtendedBenchError(f"no such partition(s) {unknown}; the frozen split has "
                                 f"{sorted(set(partitions.values()))}")
    return sorted(k for k, p in partitions.items() if p in set(wanted))


def missing_inputs(store: CacheStore, chain_id: int, table: str, manifest: pd.DataFrame
                   ) -> dict[str, list[str]]:
    """Which hashes still lack each input in the cache."""
    from .enrich import cached_rows
    out = {view: [h for h in manifest.tx_hash
                  if cached_view_rows(store, chain_id, h, view) is None]
           for view in ("receipts", "logs")}
    out["traces"] = [h for h in manifest.tx_hash
                     if cached_rows(store, chain_id, h, table) is None]
    return out
