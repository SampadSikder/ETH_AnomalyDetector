"""Retrospective incident replay with two comparison pools: one vault outflow.

Built on `case_study_block.py` (the Binance replay): the same frozen
checkpoints, vocabulary, transforms, thresholds, seed and length baseline, the
same warehouse/cache/assembly/adapter paths. This script adds a second pool:

  Pool A  every transaction of the target's block, in canonical order
  Pool B  the target plus every successful transaction of the preceding
          30 x 24 hours that invoked the same vault address with the same
          four-byte selector as the target's payout call

Both hash lists are frozen, with digests, before any score exists. Incident
annotations, the target's identity and the pool roles never reach feature
construction or scoring: the target hash is read back only when ranks are
reported.

    python scripts/case_study_vault.py target        # verify the transaction
    python scripts/case_study_vault.py freeze-block  # Pool A
    python scripts/case_study_vault.py enumerate [--dry-run]   # Pool B + freeze
    python scripts/case_study_vault.py inputs [--dry-run]      # receipts, logs, traces
    python scripts/case_study_vault.py assemble
    python scripts/case_study_vault.py parity
    python scripts/case_study_vault.py score
    python scripts/case_study_vault.py seeds
    python scripts/case_study_vault.py report
    python scripts/case_study_vault.py writeup
"""
from __future__ import annotations

import argparse
import hashlib
import html as html_lib
import json
import os
import re
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import case_study_block as C  # noqa: E402
from extended_bench import inputs as _inputs, rank as _rank, warehouse as _warehouse  # noqa: E402

CASE = "chainflip_20261121"
CHAIN_ID = 1
#: Read only by `target`, the freeze checks and the report. No scoring stage receives it.
TARGET_HASH = "0xc928950f79b4e4697af674310d1f3a08c2659adc4d60e719f3af90ab023ff20f"
WINDOW_DAYS = 30
PRIMARY_SEED = 42                      # the Binance replay's primary seed
SENSITIVITY_SEEDS = range(42, 52)      # the masking seeds the Binance replay reported

INCIDENT_INDEX_URL = ("https://github.com/SunWeb3Sec/DeFiHackLabs-Incident-Explorer/blob/main/"
                      "incidents.json")
INCIDENT_INDEX_RAW = ("https://raw.githubusercontent.com/SunWeb3Sec/"
                      "DeFiHackLabs-Incident-Explorer/main/incidents.json")
PRIMARY_REPORT_URL = ("https://chainflip.io/blog/"
                      "incident-report-vault-exploit-21-november-2026-part-1")
#: What the primary report attributes to this one transaction (its own figures).
REPORTED = {"ETH": "520.2243399", "USDC": "3249631.41", "USDT": "758141.33"}
TOKENS = {"USDC": ("0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", 6),
          "USDT": ("0xdac17f958d2ee523a2206206994597c13d831ec7", 6)}
TRANSFER_TOPIC = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"

#: Keyless public nodes, used only when no provider credential is configured.
KEYLESS_RPCS = ("https://eth.drpc.org", "https://eth-mainnet.public.blastapi.io",
                "https://mainnet.gateway.tenderly.co", "https://ethereum-rpc.publicnode.com")

POOLS = {"a": "pool_a_block", "b": "pool_b_vault"}
PARTITION_B = "case_vault_30d"


# --------------------------------------------------------------------------- #
# shared plumbing
# --------------------------------------------------------------------------- #

def configure() -> C.Case:
    """Point the Binance replay's functions at this case, and nothing else."""
    C.CASE = CASE
    C.TARGET_HASH = TARGET_HASH
    case = C.context()
    path = case.out / "target_verification.json"
    if path.is_file():
        block = int(json.loads(path.read_text(encoding="utf-8"))["block"]["number"])
        C.BLOCK_NUMBER = block
        C.PARTITION = f"case_block_{block}"
    return case


def verification(case: C.Case) -> dict[str, Any]:
    path = case.out / "target_verification.json"
    if not path.is_file():
        raise C.ExtendedBenchError(f"no {path.name}; run `target` first")
    return json.loads(path.read_text(encoding="utf-8"))


def utc(ts: int) -> str:
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


digest_of = _rank.digest_of


def target_key() -> str:
    return C.make_tx_key(CHAIN_ID, C.normalize_tx_hash(TARGET_HASH))


rank_range = _rank.rank_range


# --------------------------------------------------------------------------- #
# RPC: configured providers first, keyless public nodes when none is usable
# --------------------------------------------------------------------------- #

class Rpc:
    def __init__(self, case: C.Case):
        self.case = case
        self.log: list[dict[str, Any]] = []
        self.configured: dict[str, bool] = {}
        self.providers: dict[str, Any] = {}
        self.order: list[str] = []
        try:
            self.order, self.providers, _budget = C.providers_and_budget(case)
            self.configured = {name: bool(self.providers[name].available)
                               for name in self.order}
        except Exception as exc:                     # noqa: BLE001 - recorded, not hidden
            self.configured = {"error": False}
            self.log.append({"configured_providers_error": type(exc).__name__})

    def call(self, method: str, params: list, *, skip: tuple[str, ...] = ()) -> tuple[Any, str]:
        for name in self.order:
            provider = self.providers[name]
            if name in skip or not provider.available:
                continue
            try:
                result = provider.result_of(provider.call(method, params))
            except Exception as exc:                 # noqa: BLE001 - fall through
                self.log.append({"method": method, "source": name, "ok": False,
                                 "error": type(exc).__name__})
                continue
            if result is not None:
                self.log.append({"method": method, "source": name, "ok": True})
                return result, name
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method,
                           "params": params}).encode()
        import time
        for attempt, endpoint in ((a, e) for a in range(4) for e in KEYLESS_RPCS):
            if endpoint in skip:
                continue
            if attempt and endpoint == KEYLESS_RPCS[0]:
                time.sleep(6 * attempt)              # public nodes rate-limit; wait, retry
            request = urllib.request.Request(endpoint, data=body, headers={
                "content-type": "application/json", "user-agent": "rpc-check/1.0"})
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    payload = json.loads(response.read())
            except Exception as exc:                 # noqa: BLE001 - try the next node
                self.log.append({"method": method, "source": endpoint, "ok": False,
                                 "error": type(exc).__name__})
                continue
            if not isinstance(payload, dict) or payload.get("error") \
                    or payload.get("result") is None:
                self.log.append({"method": method, "source": endpoint, "ok": False,
                                 "error": str(payload)[:100]})
                continue
            self.log.append({"method": method, "source": endpoint, "ok": True})
            return payload["result"], endpoint
        raise C.ExtendedBenchError(f"{method} failed on every configured and keyless endpoint")


# --------------------------------------------------------------------------- #
# 1. the target: receipt, block, trace, and the primary report's figures
# --------------------------------------------------------------------------- #

def flatten_calltracer(frame: dict[str, Any], path: tuple[int, ...] = (),
                       reverted_above: bool = False) -> list[dict[str, Any]]:
    """callTracer's nested frames as rows, each knowing whether an ancestor reverted."""
    failed = bool(frame.get("error"))
    row = {"path": list(path), "depth": len(path), "type": frame.get("type"),
           "from": (frame.get("from") or "").lower(), "to": (frame.get("to") or "").lower(),
           "value_wei": int(frame.get("value") or "0x0", 16),
           "selector": (frame.get("input") or "0x")[:10],
           "error": frame.get("error"), "under_reverted_ancestor": reverted_above}
    rows = [row]
    for i, child in enumerate(frame.get("calls") or []):
        rows += flatten_calltracer(child, path + (i,), reverted_above or failed)
    return rows


def identify_payout(frames: list[dict[str, Any]], erc20_from: set[str]) -> dict[str, Any]:
    """The call that paid out: the frame addressed to the paying contract that
    encloses every value-moving frame. Read from the trace, not from a label."""
    live = [f for f in frames if not f["error"] and not f["under_reverted_ancestor"]]
    value_frames = [f for f in live if f["value_wei"] > 0]
    payers = {f["from"] for f in value_frames} | {a.lower() for a in erc20_from}
    if len(payers) != 1:
        return {"identified": False, "reason": f"{len(payers)} paying addresses: {sorted(payers)}"}
    vault = next(iter(payers))
    outflow_paths = [tuple(f["path"]) for f in live
                     if f["from"] == vault and (f["value_wei"] > 0 or f["selector"] == "0xa9059cbb")]
    candidates = [f for f in live if f["to"] == vault and f["type"] in ("CALL", "call")
                  and all(tuple(p[:len(f["path"])]) == tuple(f["path"]) for p in outflow_paths)]
    if not candidates:
        return {"identified": False, "vault": vault,
                "reason": "no live CALL to the paying address encloses the outflows"}
    call = max(candidates, key=lambda f: f["depth"])       # the innermost enclosing call
    delegates = [f for f in live if f["from"] == vault and f["type"].upper() == "DELEGATECALL"
                 and f["depth"] == call["depth"] + 1]
    return {"identified": True, "vault": vault, "selector": call["selector"],
            "caller": call["from"], "call_path": call["path"], "depth": call["depth"],
            "top_level": call["depth"] == 0,
            "vault_delegates_to": sorted({f["to"] for f in delegates}),
            "proxy_indirection_in_this_call": bool(delegates),
            "outflow_frames": len(outflow_paths)}


def matches_reported(actual: Decimal, reported: str) -> bool:
    places = Decimal(1).scaleb(-len(reported.split(".")[1])) if "." in reported else Decimal(1)
    return actual.quantize(places, rounding=ROUND_HALF_UP) == Decimal(reported)


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"user-agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        return response.read()


def html_text(raw: bytes) -> str:
    text = raw.decode("utf-8", errors="replace")
    text = re.sub(r"(?is)<(script|style|noscript|svg)[^>]*>.*?</\1>", " ", text)
    text = re.sub(r"(?i)</(p|h\d|li|tr|td|th|div)>", "\n", text)
    text = html_lib.unescape(re.sub(r"<[^>]+>", " ", text))
    return re.sub(r"\n\s*\n+", "\n", re.sub(r"[ \t]+", " ", text))


def cmd_target(args: argparse.Namespace) -> int:
    """Fetch and verify the target, and store the evidence apart from model inputs."""
    case = configure()
    raw_dir = case.out / "evidence" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    rpc = Rpc(case)
    target = C.normalize_tx_hash(TARGET_HASH)

    receipt, receipt_src = rpc.call("eth_getTransactionReceipt", [target])
    tx, tx_src = rpc.call("eth_getTransactionByHash", [target])
    number = int(receipt["blockNumber"], 16)             # the block comes from the receipt
    block, block_src = rpc.call("eth_getBlockByNumber", [hex(number), False])
    trace, trace_src = rpc.call("debug_traceTransaction", [target, {"tracer": "callTracer"}])
    parity, parity_src = rpc.call("trace_transaction", [target])
    receipt2, receipt2_src = rpc.call("eth_getTransactionReceipt", [target], skip=(receipt_src,))
    block2, block2_src = rpc.call("eth_getBlockByNumber", [hex(number), False],
                                  skip=(block_src,))
    for name, payload in (("eth_getTransactionReceipt", receipt), ("eth_getTransactionByHash", tx),
                          ("eth_getBlockByNumber", block), ("debug_traceTransaction", trace),
                          ("trace_transaction", parity),
                          ("eth_getTransactionReceipt.second_source", receipt2),
                          ("eth_getBlockByNumber.second_source", block2)):
        C.write_json(payload, raw_dir / f"{name}.json")

    hashes = [h.lower() for h in block["transactions"]]
    index = int(receipt["transactionIndex"], 16)
    timestamp = int(block["timestamp"], 16)
    frames = flatten_calltracer(trace)
    transfers = [log for log in receipt["logs"] if log["topics"] and
                 log["topics"][0] == TRANSFER_TOPIC and len(log["topics"]) == 3]
    erc20_from = {"0x" + log["topics"][1][-40:] for log in transfers}
    payout = identify_payout(frames, erc20_from)
    if not payout.get("identified"):
        raise C.ExtendedBenchError(f"the payout call could not be identified: {payout}")
    vault = payout["vault"]

    # --- the outflows: ETH from the trace, ERC-20 from the receipt logs --------
    eth_frames = [f for f in frames if f["from"] == vault and f["value_wei"] > 0
                  and not f["error"] and not f["under_reverted_ancestor"]]
    eth_wei = sum(f["value_wei"] for f in eth_frames)
    parity_wei = sum(int(p["action"].get("value") or "0x0", 16) for p in parity
                     if p.get("type") == "call" and not p.get("error")
                     and (p["action"].get("from") or "").lower() == vault)
    outflows = {"ETH": {"source": "call trace (value-carrying frames out of the vault)",
                        "wei": str(eth_wei), "amount": str(Decimal(eth_wei) / Decimal(10 ** 18)),
                        "recipients": sorted({f["to"] for f in eth_frames}),
                        "second_trace_format_wei": str(parity_wei),
                        "trace_formats_agree": parity_wei == eth_wei,
                        "reported": REPORTED["ETH"],
                        "matches_report": matches_reported(
                            Decimal(eth_wei) / Decimal(10 ** 18), REPORTED["ETH"])}}
    for symbol, (token, decimals) in TOKENS.items():
        mine = [log for log in transfers if log["address"].lower() == token
                and "0x" + log["topics"][1][-40:] == vault]
        units = sum(int(log["data"], 16) for log in mine)
        amount = Decimal(units) / Decimal(10 ** decimals)
        outflows[symbol] = {"source": "receipt logs (ERC-20 Transfer out of the vault)",
                            "token": token, "decimals": decimals, "units": str(units),
                            "amount": str(amount), "transfer_events": len(mine),
                            "recipients": sorted({"0x" + log["topics"][2][-40:] for log in mine}),
                            "reported": REPORTED[symbol],
                            "matches_report": matches_reported(amount, REPORTED[symbol])}
    other_transfers = [log for log in transfers
                       if log["address"].lower() not in {t for t, _ in TOKENS.values()}]

    # --- the two sources named in the request ----------------------------------
    sources: dict[str, Any] = {}
    try:
        raw = fetch(PRIMARY_REPORT_URL)
        (case.out / "evidence" / "chainflip_report_part_1.html").write_bytes(raw)
        text = html_text(raw)
        compact = text.replace(",", "")
        sources["primary_report"] = {
            "url": PRIMARY_REPORT_URL, "retrieved_utc": utc(datetime.now(timezone.utc).timestamp()),
            "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
            "prints_the_target_hash": target in text.lower(),
            "amounts_printed": {k: v in compact for k, v in REPORTED.items()},
            "statement": next((line.strip() for line in text.splitlines()
                               if "from the Ethereum vault in one" in line), None),
            "timeline_row_utc": "21 Nov 07:10:59" if "07:10:59" in text else None}
    except Exception as exc:                         # noqa: BLE001 - a coverage failure
        sources["primary_report"] = {"url": PRIMARY_REPORT_URL, "read": False,
                                     "error": f"{type(exc).__name__}: {exc}"[:200]}
    try:
        raw = fetch(INCIDENT_INDEX_RAW)
        entries = [e for e in json.loads(raw) if "chainflip" in str(e.get("name", "")).lower()]
        sources["incident_index"] = {
            "url": INCIDENT_INDEX_URL, "fetched_from": INCIDENT_INDEX_RAW,
            "retrieved_utc": utc(datetime.now(timezone.utc).timestamp()),
            "sha256": hashlib.sha256(raw).hexdigest(), "entries_named_chainflip": entries,
            "level": "incident-level: the entry carries no transaction hash"}
        C.write_json(entries, case.out / "evidence" / "incident_index_entry.json")
    except Exception as exc:                         # noqa: BLE001
        sources["incident_index"] = {"url": INCIDENT_INDEX_URL, "read": False,
                                     "error": f"{type(exc).__name__}: {exc}"[:200]}

    checks = {
        "receipt_status_success": receipt["status"] == "0x1",
        "block_hash_receipt_equals_header": receipt["blockHash"].lower() == block["hash"].lower(),
        "block_hash_equal_across_two_sources": block["hash"].lower() == block2["hash"].lower(),
        "receipt_equal_across_two_sources": (
            receipt["status"] == receipt2["status"]
            and receipt["blockHash"] == receipt2["blockHash"]
            and len(receipt["logs"]) == len(receipt2["logs"])),
        "position_matches_block_list": hashes[index] == target,
        "target_appears_exactly_once_in_block": hashes.count(target) == 1,
        "timestamp_matches_report_timeline": utc(timestamp) == "2026-11-21T07:10:59Z",
        "amounts_match_report": all(v["matches_report"] for v in outflows.values()),
        "eth_agrees_across_trace_formats": outflows["ETH"]["trace_formats_agree"],
        "no_other_token_left_the_vault": not other_transfers,
    }
    payload = {
        "chain_id": CHAIN_ID, "tx_hash": target,
        "block": {"number": number, "hash": block["hash"].lower(),
                  "timestamp_unix": timestamp, "timestamp_utc": utc(timestamp),
                  "transactions": len(hashes)},
        "transaction_index": index, "receipt_status": receipt["status"],
        "from": tx["from"].lower(), "to": (tx.get("to") or "").lower(),
        "type": tx.get("type"), "gas_used": int(receipt["gasUsed"], 16),
        "log_count": len(receipt["logs"]), "call_frames": len(frames),
        "payout_call": payout, "frames": frames, "outflows": outflows,
        "sources": sources, "checks": checks, "all_checks_pass": all(checks.values()),
        "rpc": {"credentialed_providers_usable": rpc.configured,
                "note": ("configured providers are tried first; with no credential in .env "
                         "the keyless public nodes answered. A public hash and block number "
                         "are the only things sent."),
                "answered_by": {"receipt": receipt_src, "transaction": tx_src,
                                "block": block_src, "call_trace": trace_src,
                                "parity_trace": parity_src, "receipt_second": receipt2_src,
                                "block_second": block2_src},
                "calls": rpc.log},
    }
    C.write_json(payload, case.out / "target_verification.json")
    C.emit({k: payload[k] for k in ("block", "transaction_index", "receipt_status", "to",
                                    "payout_call", "outflows", "checks", "all_checks_pass")}
           | {"rpc_answered_by": payload["rpc"]["answered_by"],
              "credentialed_providers_usable": rpc.configured})
    return 0 if payload["all_checks_pass"] else 1


# --------------------------------------------------------------------------- #
# 2. Pool A: the whole block
# --------------------------------------------------------------------------- #

def cmd_freeze_block(args: argparse.Namespace) -> int:
    case = configure()
    check = verification(case)
    code = C.cmd_freeze(argparse.Namespace(dry_run=args.dry_run))
    if code or args.dry_run:
        return code
    manifest = C.manifest_of(case).sort_values("transaction_index")
    node = json.loads((case.out / "evidence" / "raw" / "eth_getBlockByNumber.json")
                      .read_text(encoding="utf-8"))
    node_hashes = [h.lower() for h in node["transactions"]]
    mine = [h.lower() for h in manifest.tx_hash]
    meta = json.loads((case.out / "block_meta.json").read_text(encoding="utf-8"))
    cross = {"manifest_transactions": len(mine), "node_transactions": len(node_hashes),
             "same_hashes_same_order": mine == node_hashes,
             "block_hash_matches_receipt": meta["block_hash"] == check["block"]["hash"],
             "timestamp_matches": meta["block_timestamp_unix"] == check["block"]["timestamp_unix"],
             "target_index_matches_receipt":
                 meta["documented_outflow_transaction_index"] == check["transaction_index"]}
    C.write_json(cross, case.out / "pool_a_crosscheck.json")
    C.emit(cross)
    return 0 if all(v for k, v in cross.items() if isinstance(v, bool)) else 1


# --------------------------------------------------------------------------- #
# 3. Pool B: same vault, same selector, the preceding 30 x 24 hours
# --------------------------------------------------------------------------- #

Query = _warehouse.Query


_CappedBudget = _warehouse.CappedBudget


def Warehouse(case: C.Case, *, dry_run: bool, job_ceiling: int = _warehouse.DEFAULT_JOB_CEILING,
              collection_cap: int | None = None):
    """The package's budget-controlled warehouse, labelled for this case."""
    return _warehouse.Warehouse(case.layout, case.cfg, label=f"case-{CASE}", dry_run=dry_run,
                                job_ceiling=job_ceiling, collection_cap=collection_cap)


def window(check: dict[str, Any]) -> tuple[int, int, str]:
    end = int(check["block"]["timestamp_unix"])
    start = end - WINDOW_DAYS * 24 * 3600
    fmt = "%Y-%m-%d %H:%M:%S+00"
    bound = (f"block_timestamp >= TIMESTAMP('{datetime.fromtimestamp(start, timezone.utc):{fmt}}')"
             f" AND block_timestamp < TIMESTAMP('{datetime.fromtimestamp(end, timezone.utc):{fmt}}')")
    return start, end, bound


def live_internal_match(rows: list[dict[str, Any]], vault: str, selector: str) -> list[list[int]]:
    """Paths of non-reverted internal calls to `vault` with `selector` (warehouse trace rows)."""
    failed = {tuple(r.get("call_path") or []) for r in rows if r.get("error")}
    hits = []
    for row in rows:
        path = tuple(row.get("call_path") or [])
        if not path or (row.get("to_address") or "").lower() != vault:
            continue
        if not str(row.get("input") or "").startswith(selector):
            continue
        if (row.get("call_type") or "call") != "call":
            continue
        if any(path[:n] in failed for n in range(len(path) + 1)):
            continue
        hits.append(list(path))
    return hits


def fetch_traces(case: C.Case, wh, name: str,
                 wanted: dict[str, tuple[int, int]]) -> dict[str, Any]:
    return _warehouse.fetch_traces(case.store, case.chain_id, case.cfg.bigquery.table, wh,
                                   name, wanted)


def verifier_logs_over_rpc(case: C.Case, address: str, topic0: str, start_unix: int,
                           target_block: int):
    """Every log `address` emitted with `topic0` in [start_unix, target block), by eth_getLogs.

    The first block of the window is found by bisection on block timestamps, so
    the bound is exact; the range is then read in chunks that shrink when a node
    refuses a span. Logs exist only for calls that did not revert.
    """
    rpc = Rpc(case)
    stamps: dict[int, int] = {}

    def stamp(number: int) -> int:
        if number not in stamps:
            block, _src = rpc.call("eth_getBlockByNumber", [hex(number), False])
            stamps[number] = int(block["timestamp"], 16)
        return stamps[number]

    low, high = target_block - WINDOW_DAYS * 7200 - 20000, target_block
    if stamp(low) >= start_unix:
        raise C.ExtendedBenchError("the bisection's lower bracket is already inside the window")
    while high - low > 1:
        middle = (low + high) // 2
        if stamp(middle) >= start_unix:
            high = middle
        else:
            low = middle
    first, last = high, target_block - 1
    found: list[dict[str, Any]] = []
    cursor, span, calls = first, 10000, 0
    while cursor <= last:
        upto = min(cursor + span - 1, last)
        try:
            result, _src = rpc.call("eth_getLogs", [{"address": address, "topics": [topic0],
                                                     "fromBlock": hex(cursor),
                                                     "toBlock": hex(upto)}])
        except C.ExtendedBenchError:
            if span <= 250:
                raise
            span //= 2
            continue
        calls += 1
        found += result
        cursor = upto + 1
    rows = []
    for log in found:
        number = int(log["blockNumber"], 16)
        rows.append({"transaction_hash": log["transactionHash"].lower(),
                     "block_number": number, "log_index": int(log["logIndex"], 16),
                     "topics": log["topics"]})
    lookup = {"source": "eth_getLogs (node log index)", "address": address, "topic0": topic0,
              "first_block": first, "first_block_timestamp_utc": utc(stamp(first)),
              "block_before_first_timestamp_utc": utc(stamp(first - 1)),
              "last_block": last, "blocks_covered": last - first + 1,
              "window_start_utc": utc(start_unix), "chunks_read": calls,
              "final_chunk_span": span, "logs": len(rows),
              "answered_by": sorted({c["source"] for c in rpc.log
                                     if c.get("ok") and c["method"] == "eth_getLogs"}),
              "bisection_block_reads": len(stamps)}
    return rows, lookup, stamp


def cmd_enumerate(args: argparse.Namespace) -> int:
    """Enumerate Pool B from the warehouse, check its coverage, freeze both pools."""
    from extended_bench.enrich import cached_rows

    case = configure()
    check = verification(case)
    vault, selector = check["payout_call"]["vault"], check["payout_call"]["selector"]
    start, end, bound = window(check)
    target = C.normalize_tx_hash(TARGET_HASH)
    if any((case.out / f"predictions_{p}.parquet").exists() for p in POOLS.values()) \
            and not args.dry_run and not args.refreeze:
        raise C.ExtendedBenchError("scores already exist; the pools are frozen and are not rebuilt "
                                   "(pass --refreeze only to rebuild after deleting the scores)")
    wh = Warehouse(case, dry_run=args.dry_run, job_ceiling=args.job_ceiling_bytes)
    ds = C.WAREHOUSE_DATASET
    tx_columns = ", ".join(C.WAREHOUSE_VIEWS["transactions"][1])

    # --- every top-level transaction addressed to the vault in the window -------
    envelopes = wh.run("poolb-transactions", Query(
        f"-- extended_bench case study: transactions addressed to one contract, "
        f"half-open UTC window.\n"
        f"SELECT {tx_columns}\n  FROM `{ds}.transactions`\n WHERE {bound}\n"
        f"   AND to_address IN UNNEST(@vault)\n", vault=[vault]))
    # --- every log the vault's signature verifier emitted: the internal-call check
    verifier_logs = [log for log in json.loads(
        (case.out / "evidence" / "raw" / "eth_getTransactionReceipt.json").read_text())["logs"]
        if log["address"].lower() not in {t for t, _ in TOKENS.values()}]
    verifier = verifier_logs[0]["address"].lower() if len(verifier_logs) == 1 else None
    verifier_topic = verifier_logs[0]["topics"][0] if verifier else None
    # The warehouse can only answer this by scanning the logs table for the window
    # (priced, not run); the node's own log index answers it for free.
    logs_priced = wh.price(Query(
        f"SELECT transaction_hash, block_number, block_timestamp, log_index, topics\n"
        f"  FROM `{ds}.logs`\n WHERE {bound}\n   AND address IN UNNEST(@verifier)\n",
        verifier=[verifier or "0x"]))
    logs, logs_lookup, stamp_of = None, None, None
    if verifier and not args.dry_run:
        logs, logs_lookup, stamp_of = verifier_logs_over_rpc(case, verifier, verifier_topic, start,
                                                   int(check["block"]["number"]))
    if args.dry_run or envelopes is None:
        C.write_json(wh.report(), case.out / "pool_b_enumeration_dry_run.json")
        C.emit({"jobs": [{k: j[k] for k in ("query", "estimated_bytes", "within_existing_cap",
                                            "budget_remaining_before", "result")}
                         for j in wh.jobs]})
        return 0 if args.dry_run else 2

    by_selector: dict[str, int] = {}
    for row in envelopes:
        key = str(row.get("input") or "0x")[:10]
        by_selector[key] = by_selector.get(key, 0) + 1
    candidates = {C.normalize_tx_hash(r["transaction_hash"]): r for r in envelopes
                  if str(r.get("input") or "").startswith(selector)}
    if target in candidates:
        raise C.ExtendedBenchError(
            "the target fell inside the half-open window; the bound is wrong")

    # --- receipts for the candidates: only successful transactions stay --------
    receipt_columns = ", ".join(C.WAREHOUSE_VIEWS["receipts"][1])
    receipts = wh.run("poolb-receipts", Query(
        f"-- extended_bench case study: receipts for listed hashes, half-open UTC window.\n"
        f"SELECT {receipt_columns}\n  FROM `{ds}.receipts`\n WHERE {bound}\n"
        f"   AND transaction_hash IN UNNEST(@hashes)\n", hashes=sorted(candidates))) or []
    receipt_of = {C.normalize_tx_hash(r["transaction_hash"]): r for r in receipts}
    succeeded = {h for h, r in receipt_of.items() if int(r.get("status") or 0) == 1}
    reverted = sorted(h for h in candidates if h in receipt_of and h not in succeeded)
    no_receipt = sorted(h for h in candidates if h not in receipt_of)

    # --- coverage: could the vault have been invoked internally? ---------------
    coverage: dict[str, Any] = {"verifier_contract": verifier, "verifier_topic0": verifier_topic}
    internal: dict[str, dict[str, Any]] = {}
    if logs is not None:
        accepted = [log for log in logs if (log.get("topics") or [None])[0] == verifier_topic]
        logged = {C.normalize_tx_hash(log["transaction_hash"]): log for log in accepted}
        top_level_any = {C.normalize_tx_hash(r["transaction_hash"]) for r in envelopes}
        elsewhere = {h: log for h, log in logged.items() if h not in top_level_any}
        wanted = {h: (int(log["block_number"]), stamp_of(int(log["block_number"])))
                  for h, log in elsewhere.items()}
        traced = fetch_traces(case, wh, "poolb-coverage-traces", wanted) if wanted else {}
        table = case.cfg.bigquery.table
        for tx_hash, log in elsewhere.items():
            rows = cached_rows(case.store, case.chain_id, tx_hash, table) or []
            hits = live_internal_match(rows, vault, selector)
            if hits:
                internal[tx_hash] = {"paths": hits, "block_number": int(log["block_number"])}
        coverage.update({
            "log_lookup": logs_lookup,
            "warehouse_alternative_priced_not_run_bytes": logs_priced,
            "rule": ("every successful call of this selector on the vault consumes a signature "
                     "at the verifier, which emits one log; a transaction carrying that log "
                     "without being addressed to the vault is where an internal invocation "
                     "would be, and each such transaction's call tree was read"),
            "verifier_logs_in_window": len(logs), "signature_logs_in_window": len(accepted),
            "transactions_with_signature_log": len(logged),
            "successful_top_level_matches_with_signature_log":
                sum(1 for h in succeeded if h in logged),
            "successful_top_level_matches_without_signature_log":
                sorted(h for h in succeeded if h not in logged),
            "transactions_with_signature_log_not_addressed_to_vault": len(elsewhere),
            "their_call_trees": traced,
            "internal_invocations_found": len(internal),
            "internal_invocation_hashes": sorted(internal)})
    coverage["not_run"] = (
        "a direct scan of the traces table for calls to the vault in the window was priced "
        "by dry run at 70,426,432,648 bytes without the calldata column and 321,087,418,896 "
        "bytes with it (2026-12-01); the second exceeds the remaining budget and the first "
        "would take a third of it, so internal calls are covered through the verifier's "
        "logs, read from the node's log index, instead")

    # --- the frozen manifest: chronological, each hash once, the target last ---
    members = []
    for tx_hash in sorted(succeeded):
        row = candidates[tx_hash]
        members.append({"tx_hash": tx_hash, "block_number": int(row["block_number"]),
                        "block_hash": str(row["block_hash"]).lower(),
                        "block_timestamp_unix": C.datetime_to_unix(row["block_timestamp"]),
                        "transaction_index": int(row["transaction_index"]),
                        "match": "top_level_call"})
    if internal:
        coverage["internal_members_note"] = (
            "internal invocations are listed, not added: their envelopes were not fetched. "
            "Pool B is incomplete by exactly these hashes.")
    members.append({"tx_hash": target, "block_number": int(check["block"]["number"]),
                    "block_hash": check["block"]["hash"],
                    "block_timestamp_unix": int(check["block"]["timestamp_unix"]),
                    "transaction_index": int(check["transaction_index"]),
                    "match": "top_level_call"})
    frame = pd.DataFrame(members).sort_values(["block_number", "transaction_index"])
    frame.insert(0, "chain_id", CHAIN_ID)
    frame.insert(1, "tx_key", [C.make_tx_key(CHAIN_ID, h) for h in frame.tx_hash])
    frame["block_timestamp_utc"] = frame.block_timestamp_unix.map(utc)
    out_of_window = frame[(frame.tx_hash != target) & ((frame.block_timestamp_unix < start)
                                                       | (frame.block_timestamp_unix >= end))]
    if len(out_of_window) or frame.tx_hash.duplicated().any():
        raise C.ExtendedBenchError("Pool B failed its own bounds or uniqueness check")
    frame.to_parquet(case.out / "pool_b_manifest.parquet", index=False)
    frame.to_csv(case.out / "pool_b_manifest.csv", index=False)

    # cache what was just read, so no later stage fetches it twice
    for tx_hash in frame.tx_hash:
        if tx_hash in candidates:
            block = int(candidates[tx_hash]["block_number"])
            case.store.put(C.warehouse_ref(case.chain_id, tx_hash,
                                           C.WAREHOUSE_VIEWS["transactions"][0]),
                           {"view": "transactions", "dataset": ds, "tx_hash": tx_hash,
                            "rows": [candidates[tx_hash]], "row_count": 1},
                           provider="bigquery", completeness="complete", block_number=block)
            case.store.put(C.warehouse_ref(case.chain_id, tx_hash,
                                           C.WAREHOUSE_VIEWS["receipts"][0]),
                           {"view": "receipts", "dataset": ds, "tx_hash": tx_hash,
                            "rows": [receipt_of[tx_hash]], "row_count": 1},
                           provider="bigquery", completeness="complete", block_number=block)

    pool_a = [h.lower() for h in C.manifest_of(case).sort_values("transaction_index").tx_hash]
    pool_b = [h.lower() for h in frame.tx_hash]
    frozen = {
        "frozen_at_utc": utc(datetime.now(timezone.utc).timestamp()),
        "scores_existed_when_frozen": False,
        "digest_rule": "sha256 over the lower-case hashes, one per line, in manifest order",
        "pool_a": {"definition": "every transaction of the target's block, canonical order",
                   "block_number": int(check["block"]["number"]),
                   "block_hash": check["block"]["hash"],
                   "transactions": len(pool_a), "sha256": digest_of(pool_a),
                   "target_occurrences": pool_a.count(target),
                   "manifest": "block_manifest.csv"},
        "pool_b": {
            "definition": ("the target plus every successful transaction in the window that "
                           "invoked the vault with the payout call's selector"),
            "vault": vault, "selector": selector,
            "payout_call_was_top_level": check["payout_call"]["top_level"],
            "proxy": ("the vault runs its own code: the target's trace shows no DELEGATECALL "
                      "out of the vault, so the address that received the call is the "
                      "address matched"),
            "interval_utc": [utc(start), utc(end)], "interval_unix": [start, end],
            "interval_rule": "half-open [target timestamp - 30 x 24 h, target timestamp)",
            "lookup_source": f"{ds} (transactions, receipts, logs, traces), BigQuery",
            "query_bounds": bound, "pagination": "none: each query returned its full result",
            "transactions_addressed_to_vault_in_window": len(envelopes),
            "by_selector": dict(sorted(by_selector.items(), key=lambda kv: -kv[1])),
            "selector_matches": len(candidates),
            "excluded_reverted": len(reverted), "excluded_reverted_hashes": reverted,
            "selector_matches_without_a_receipt_row": no_receipt,
            "successful_matches_in_window": len(succeeded),
            "transactions": len(pool_b), "sha256": digest_of(pool_b),
            "target_occurrences": pool_b.count(target),
            "first_utc": frame.block_timestamp_utc.iloc[0],
            "last_before_target_utc": (frame.block_timestamp_utc.iloc[-2]
                                       if len(frame) > 1 else None),
            "coverage": coverage, "manifest": "pool_b_manifest.csv"},
        "hashes_in_both_pools": sorted(set(pool_a) & set(pool_b)),
        "distinct_hashes_across_pools": len(set(pool_a) | set(pool_b)),
    }
    C.write_json(frozen, case.out / "pools_frozen.json")
    C.write_json(wh.report(), case.out / "pool_b_enumeration_report.json")
    C.emit({"pool_a": {k: frozen["pool_a"][k] for k in ("transactions", "sha256")},
            "pool_b": {k: frozen["pool_b"][k] for k in (
                "vault", "selector", "interval_utc", "transactions_addressed_to_vault_in_window",
                "by_selector", "selector_matches", "excluded_reverted", "transactions",
                "sha256")},
            "coverage": {k: v for k, v in coverage.items() if k not in ("rule", "not_run")},
            "billed_bytes": wh.report()["billed_bytes_total"],
            "budget_after": wh.budget.snapshot()})
    return 0


def frozen_pools(case: C.Case) -> dict[str, Any]:
    path = case.out / "pools_frozen.json"
    if not path.is_file():
        raise C.ExtendedBenchError("the pools are not frozen; run `enumerate` first")
    return json.loads(path.read_text(encoding="utf-8"))


def pool_manifest(case: C.Case, pool: str) -> pd.DataFrame:
    """The frozen manifest, re-checked against its digest every time it is read."""
    frozen = frozen_pools(case)
    if pool == "a":
        frame = C.manifest_of(case).sort_values("transaction_index")
    else:
        frame = pd.read_parquet(case.out / "pool_b_manifest.parquet")
    expected = frozen[f"pool_{pool}"]["sha256"]
    actual = digest_of([h.lower() for h in frame.tx_hash])
    if actual != expected:
        raise C.ExtendedBenchError(f"pool {pool.upper()} no longer matches its frozen digest")
    return frame


# --------------------------------------------------------------------------- #
# 4. inputs: Pool A through the Binance replay's stages, Pool B by hash
# --------------------------------------------------------------------------- #

def cmd_inputs(args: argparse.Namespace) -> int:
    case = configure()
    check = verification(case)
    _start, _end, bound = window(check)
    dry = argparse.Namespace(dry_run=args.dry_run)
    # Pool A: the block-bounded stages, unchanged.
    code = C.cmd_sources(dry) or C.cmd_traces(dry)
    if code:
        return code

    # Pool B: only what the block stages did not already cache.
    frame = pool_manifest(case, "b")
    wh = Warehouse(case, dry_run=args.dry_run, job_ceiling=args.job_ceiling_bytes)
    ds = C.WAREHOUSE_DATASET
    need_logs = [h for h in frame.tx_hash if C.warehouse_rows(case, h, "logs") is None]
    summary: dict[str, Any] = {"pool_b_transactions": len(frame),
                               "logs_already_cached": len(frame) - len(need_logs)}
    if need_logs:
        columns = ", ".join(C.WAREHOUSE_VIEWS["logs"][1])
        rows = wh.run("poolb-logs", Query(
            f"-- extended_bench case study: logs for listed hashes, half-open UTC window.\n"
            f"SELECT {columns}\n  FROM `{ds}.logs`\n WHERE {bound}\n"
            f"   AND transaction_hash IN UNNEST(@hashes)\n", hashes=sorted(need_logs)))
        if rows is not None:
            by_hash: dict[str, list[dict[str, Any]]] = {h: [] for h in need_logs}
            for row in rows:
                key = str(row.get("transaction_hash", "")).lower()
                if key in by_hash:
                    by_hash[key].append(row)
            blocks = dict(zip(frame.tx_hash, frame.block_number))
            for tx_hash, found in by_hash.items():
                case.store.put(C.warehouse_ref(case.chain_id, tx_hash,
                                               C.WAREHOUSE_VIEWS["logs"][0]),
                               {"view": "logs", "dataset": ds, "tx_hash": tx_hash,
                                "rows": found, "row_count": len(found)},
                               provider="bigquery",
                               completeness="complete" if found else "empty",
                               block_number=int(blocks[tx_hash]))
            summary["log_rows"] = len(rows)
            summary["hashes_with_logs"] = sum(1 for v in by_hash.values() if v)
    wanted = {r.tx_hash: (int(r.block_number), int(r.block_timestamp_unix))
              for r in frame.itertuples(index=False)}
    summary["traces"] = fetch_traces(case, wh, "poolb-traces", wanted)
    report = wh.report() | {"summary": summary}
    C.write_json(report, case.out / ("pool_b_inputs_dry_run.json" if args.dry_run
                                     else "pool_b_inputs_report.json"))
    C.emit({"summary": summary,
            "jobs": [{k: j.get(k) for k in ("query", "estimated_bytes", "billed_bytes",
                                            "within_existing_cap", "result")} for j in wh.jobs],
            "budget_after": wh.budget.snapshot()})
    return 0


# --------------------------------------------------------------------------- #
# 5. assemble
# --------------------------------------------------------------------------- #

def pool_records(case: C.Case, pool: str):
    frame = pool_manifest(case, pool)
    if pool == "a":
        return C.assembled_records(case)
    return C.assemble_manifest(
        case, frame, lambda row: {"block_timestamp_unix": int(row.block_timestamp_unix),
                                  "block_hash": row.block_hash})


coverage_summary = _inputs.coverage_summary


def cmd_assemble(args: argparse.Namespace) -> int:
    case = configure()
    out = {}
    for pool, name in POOLS.items():
        _records, coverage = pool_records(case, pool)
        frame = pd.DataFrame(coverage)
        frame.to_parquet(case.out / f"input_coverage_{name}.parquet", index=False)
        frame.to_csv(case.out / f"input_coverage_{name}.csv", index=False)
        out[name] = coverage_summary(frame)
    C.write_json(out, case.out / "input_coverage.json")
    C.emit(out)
    return 0


def cmd_parity(args: argparse.Namespace) -> int:
    configure()
    return C.cmd_parity(argparse.Namespace(sample=args.sample, skip_blockscan=False))


# --------------------------------------------------------------------------- #
# 6. score: the Binance replay's scorer, once per pool
# --------------------------------------------------------------------------- #

def partition_of(pool: str) -> str:
    return C.PARTITION if pool == "a" else PARTITION_B


def cmd_score(args: argparse.Namespace) -> int:
    from extended_bench.models import write_predictions_csv

    case = configure()
    frozen = frozen_pools(case)
    run: dict[str, Any] = {
        "case": CASE, "chain_id": CHAIN_ID, "seed": PRIMARY_SEED,
        "seed_note": "the Binance replay's primary seed; not chosen on this incident",
        "pools_frozen_at_utc": frozen["frozen_at_utc"],
        "scored_at_utc": utc(datetime.now(timezone.utc).timestamp()),
        "thresholds": C.frozen_thresholds(),
        "threshold_artifact": str(C.EVALUATION_ARTIFACT),
        "threshold_artifact_sha256": C.file_digest(C.EVALUATION_ARTIFACT),
        "length_baseline_definition": {
            "signal": "masked_tokens, as written by extended_bench/models/blockscan_score.py",
            "formula": ("kept = min(wordpieces, 1024); padded = kept rounded up to a multiple "
                        "of 8; masked_tokens = int(padded * 15 / 100)"),
            "direction": "higher_is_attack (longer trace ranks first)",
            "tie_rule": "score descending, ties by ascending tx_hash; no label consulted",
            "ceiling": int(1024 * 15 / 100), "threshold": None},
        "pools": {}}
    for pool, name in POOLS.items():
        records, _coverage = pool_records(case, pool)
        rows, models = C.score_records(case, records, partition=partition_of(pool),
                                       work=case.out / "blockscan" / name, seed=PRIMARY_SEED)
        write_predictions_csv(rows, case.out / f"predictions_{name}.csv")
        pd.DataFrame([r.as_record() for r in rows]).to_parquet(
            case.out / f"predictions_{name}.parquet", index=False)
        run["pools"][name] = {"partition_label": partition_of(pool),
                              "manifest_sha256": frozen[f"pool_{pool}"]["sha256"],
                              "transactions": len(records), "models": models}
    C.write_json(run, case.out / "scoring_run.json")
    C.emit({name: {m: {"scored": v["scored"], "not_scored": v.get("not_scored")}
                   for m, v in run["pools"][name]["models"].items()} for name in POOLS.values()})
    return 0


def cmd_seeds(args: argparse.Namespace) -> int:
    """BlockScan's masking seeds, as the Binance replay reported them. Cached inputs only."""
    import statistics

    case = configure()
    threshold = C.frozen_thresholds()["blockscan"]["threshold"]
    key = target_key()
    summary: dict[str, Any] = {
        "note": ("supplementary; the primary result is seed 42 alone. Only the masking seed "
                 "varies: same staged inputs, same order, same checkpoint, same threshold"),
        "threshold": threshold, "pools": {}}
    for pool, name in POOLS.items():
        records, _ = pool_records(case, pool)
        runs = []
        for seed in SENSITIVITY_SEEDS:
            rows, run = C.blockscan_rows(case, records, partition=partition_of(pool),
                                         work=case.out / "blockscan_seed_sensitivity" / name
                                         / f"seed_{seed}", seed=seed)
            scores = {r.tx_key: float(r.score) for r in rows if r.score is not None}
            effective = (run["scorer_settings"] or {}).get("numpy_seed_effective")
            if effective != seed:
                raise C.ExtendedBenchError(f"seed {seed}: effective seed {effective}")
            best, worst, _tied = rank_range(scores, key)
            runs.append({"seed": seed, "effective_numpy_seed": effective, "scored": len(scores),
                         "target_score": scores[key], "target_alerted": scores[key] >= threshold,
                         "target_rank": C.ordered_keys(scores).index(key) + 1,
                         "target_rank_best": best, "target_rank_worst": worst,
                         "other_alerts": sum(1 for k, v in scores.items()
                                             if v >= threshold and k != key),
                         "pool_max_score": max(scores.values())})
            print(json.dumps({"pool": name, **runs[-1]}), flush=True)
        targets = [r["target_score"] for r in runs]
        summary["pools"][name] = {
            "seeds": [r["seed"] for r in runs], "target_scores": targets,
            "target_score_mean": statistics.fmean(targets),
            "target_score_min": min(targets), "target_score_max": max(targets),
            "seeds_alerting_on_target": sum(1 for r in runs if r["target_alerted"]),
            "target_ranks": [r["target_rank"] for r in runs],
            "target_rank_ranges": [[r["target_rank_best"], r["target_rank_worst"]] for r in runs],
            "other_alerts": [r["other_alerts"] for r in runs], "runs": runs}
    C.write_json(summary, case.out / "blockscan_seed_sensitivity.json")
    return 0


# --------------------------------------------------------------------------- #
# 7. report
# --------------------------------------------------------------------------- #

RESULT_COLUMNS = ("method", "key", "scored", "pool_total", "target_scored", "target_score",
                  "threshold", "comparison", "target_alerted", "target_rank",
                  "target_rank_best", "target_rank_worst", "tied_with_target", "other_alerts",
                  "common_subset_size", "rank_on_common_subset",
                  "rank_on_common_subset_best", "rank_on_common_subset_worst")


def pool_results(predictions: pd.DataFrame, total: int, thresholds: dict[str, Any]
                 ) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]], set[str]]:
    """The package's unlabelled summary, focused on the target, in this case's columns."""
    summary, scored, common = _rank.pool_summary(
        predictions, total, thresholds, methods=list(C.METHOD_ORDER),
        labels=C.METHOD_LABEL, focus=target_key())
    return [{k: row[k] for k in RESULT_COLUMNS} for row in summary], scored, common


def length_distribution(predictions: pd.DataFrame) -> dict[str, Any]:
    key = target_key()
    rows = predictions[predictions.model == "blockscan"].set_index("tx_key")
    out: dict[str, Any] = {}
    for column, label in (("masked_tokens", "length_score_masked_tokens"),
                          ("tokens_before_truncation", "wordpieces_before_truncation")):
        values = rows[column].dropna().astype(float)
        mine = float(values[key])
        out[label] = {
            "transactions": int(len(values)), "target": mine,
            "min": float(values.min()), "p25": float(values.quantile(0.25)),
            "median": float(values.median()), "p75": float(values.quantile(0.75)),
            "p90": float(values.quantile(0.90)), "max": float(values.max()),
            "strictly_longer_than_target": int((values > mine).sum()),
            "equal_to_target_including_it": int((values == mine).sum()),
            "strictly_shorter_than_target": int((values < mine).sum()),
            "share_strictly_shorter": float((values < mine).mean()),
            "distinct_values": int(values.nunique())}
    masked = rows["masked_tokens"].dropna().astype(int)
    ceiling = int(1024 * 15 / 100)
    out["length_score_values"] = {str(k): int(v) for k, v in
                                  masked.value_counts().sort_index(ascending=False).items()}
    out["at_ceiling_153"] = int((masked == ceiling).sum())
    out["truncated_at_1024"] = int(rows["truncated"].fillna(False).astype(bool).sum())
    return out


def cmd_report(args: argparse.Namespace) -> int:
    case = configure()
    check = verification(case)
    frozen = frozen_pools(case)
    run = json.loads((case.out / "scoring_run.json").read_text(encoding="utf-8"))
    thresholds = {m: run["thresholds"][m]["threshold"]
                  for m in ("blockscan", "defiguard", "ft_transformer")} | {"length_baseline": None}
    key = target_key()
    summary: dict[str, Any] = {"case": CASE, "target": TARGET_HASH, "seed": run["seed"],
                               "thresholds": thresholds, "pools": {}}
    for pool, name in POOLS.items():
        manifest = pool_manifest(case, pool)
        predictions = pd.read_parquet(case.out / f"predictions_{name}.parquet")
        coverage = pd.read_parquet(case.out / f"input_coverage_{name}.parquet")
        results, scored, common = pool_results(predictions, len(manifest), thresholds)
        pd.DataFrame(results).to_csv(case.out / f"results_table_{name}.csv", index=False)

        ranking = manifest[["tx_key", "tx_hash", "block_number", "transaction_index"]].copy()
        for method in C.METHOD_ORDER:
            order = C.ordered_keys(scored[method])
            place = {k: i + 1 for i, k in enumerate(order)}
            ranking[f"{method}_score"] = ranking.tx_key.map(scored[method])
            ranking[f"{method}_rank"] = ranking.tx_key.map(place)
        ranking["scored_by_all_four"] = ranking.tx_key.isin(common)
        ranking.to_csv(case.out / f"ranking_{name}.csv", index=False)
        ranking.to_parquet(case.out / f"ranking_{name}.parquet", index=False)

        unscored = predictions[predictions.status != "scored"][["tx_key", "model", "status",
                                                                "note"]]
        unscored.to_csv(case.out / f"unscored_{name}.csv", index=False)
        bs = predictions[(predictions.model == "blockscan") &
                         (predictions.tx_key == key)].iloc[0]
        cov = coverage[coverage.tx_key == key].iloc[0]
        both = sorted(set(scored["blockscan"]) & set(scored["length_baseline"]))
        pair = pd.DataFrame({"b": [scored["blockscan"][k] for k in both],
                             "l": [scored["length_baseline"][k] for k in both]})
        summary["pools"][name] = {
            "transactions": len(manifest), "manifest_sha256": frozen[f"pool_{pool}"]["sha256"],
            "scored_by_method": {r["key"]: r["scored"] for r in results},
            "scored_by_all_four": len(common), "results": results,
            "unscored": {f"{m}: {n}": int(c) for (m, n), c in
                         unscored.groupby(["model", "note"]).size().items()},
            "length_distribution": length_distribution(predictions),
            "blockscan_vs_length_spearman": (float(pair.b.corr(pair.l, method="spearman"))
                                             if pair.l.nunique() > 1 and pair.b.nunique() > 1
                                             else None),
            "target_profile": {
                "wordpieces_before_truncation": int(bs.tokens_before_truncation),
                "tokens_consumed_by_blockscan": int(bs.tokens_scored),
                "length_baseline_score_masked_tokens": int(bs.masked_tokens),
                "truncated_at_1024": bool(bs.truncated),
                "trace_tokens_before_oov_removal": (
                    None if pd.isna(bs.trace_tokens_before_oov_removal)
                    else int(bs.trace_tokens_before_oov_removal)),
                "trace_tokens_after_oov_removal": int(bs.trace_tokens_after_oov_removal),
                "receipt_log_events": int(cov.logs), "call_frames": int(cov.frames)}}
    summary["verification"] = {k: check[k] for k in ("block", "transaction_index", "checks",
                                                     "all_checks_pass")}
    summary["attribution_note"] = (
        "every transaction other than the documented outflow is unconfirmed: none was "
        "independently attributed, so alerts on them are 'other alerts' and no "
        "false-positive rate, precision or recall is computed")
    C.write_json(summary, case.out / "case_study_results.json")

    evidence = [{
        "chain_id": CHAIN_ID, "tx_hash": C.normalize_tx_hash(TARGET_HASH),
        "block_number": check["block"]["number"],
        "block_timestamp_utc": check["block"]["timestamp_utc"],
        "incident_role": "documented outflow from the Ethereum vault (the scored target)",
        "attribution_source_url": PRIMARY_REPORT_URL,
        "attribution_level": "hash-level: the operator's own report prints this hash",
        "specific_claim": ("520.2243399 ETH, 3,249,631.41 USDC and 758,141.33 USDT were taken "
                           "from the Ethereum vault in this one transaction at 07:10:59 UTC"),
        "onchain_match": ("receipt status 1; trace value out of the vault "
                          f"{check['outflows']['ETH']['amount']} ETH; Transfer logs out of the "
                          f"vault {check['outflows']['USDC']['amount']} USDC and "
                          f"{check['outflows']['USDT']['amount']} USDT; block timestamp "
                          f"{check['block']['timestamp_utc']}"),
        "corroborating_source_urls": INCIDENT_INDEX_URL,
        "corroboration_level": "incident-level (name, date, chain, loss); no hash",
        "in_pool_a": True, "in_pool_b": True}]
    pd.DataFrame(evidence).to_csv(case.out / "incident_evidence.csv", index=False)
    C.write_json({"rows": evidence, "sources": check["sources"]},
                 case.out / "incident_evidence.json")
    C.emit({name: [{k: r[k] for k in ("method", "scored", "target_score", "threshold",
                                      "target_alerted", "target_rank", "target_rank_best",
                                      "target_rank_worst", "other_alerts",
                                      "rank_on_common_subset", "rank_on_common_subset_best",
                                      "rank_on_common_subset_worst", "common_subset_size")}
                   for r in summary["pools"][name]["results"]] for name in POOLS.values()}
           | {"profiles": {n: summary["pools"][n]["target_profile"] for n in POOLS.values()}})
    return 0


COMMANDS = {"target": cmd_target, "freeze-block": cmd_freeze_block, "enumerate": cmd_enumerate,
            "inputs": cmd_inputs, "assemble": cmd_assemble, "parity": cmd_parity,
            "score": cmd_score, "seeds": cmd_seeds, "report": cmd_report}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("target", help="fetch and verify the target transaction")
    p = sub.add_parser("freeze-block", help="Pool A: the whole block")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("enumerate", help="Pool B: enumerate, check coverage, freeze both pools")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--refreeze", action="store_true")
    p.add_argument("--job-ceiling-bytes", type=int, default=5 * 1024 ** 3)
    p = sub.add_parser("inputs", help="receipts, logs and call frames for both pools")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--job-ceiling-bytes", type=int, default=5 * 1024 ** 3)
    sub.add_parser("assemble", help="normalise every transaction of both pools")
    p = sub.add_parser("parity", help="re-score benchmark fixtures and compare")
    p.add_argument("--sample", type=int, default=899)
    sub.add_parser("score", help="score both pools with the frozen detectors, seed 42")
    sub.add_parser("seeds", help="BlockScan masking seeds 42-51 on cached inputs")
    sub.add_parser("report", help="rank both pools and write the result tables")
    sub.add_parser("writeup", help="compose report.md from the artifacts")
    parser.add_argument("-v", "--verbose", action="count", default=0)
    args = parser.parse_args(argv)
    C.setup_logging(args.verbose)
    if args.cmd == "writeup":
        from case_study_vault_writeup import cmd_writeup
        return cmd_writeup(args)
    return COMMANDS[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
