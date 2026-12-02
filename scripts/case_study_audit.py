"""Audit of the block case study: an independent second source for its inputs.

The case study read envelopes, receipts and logs from the public BigQuery
dataset because no RPC credential is configured. This script fetches the same
block from a keyless public JSON-RPC node (two calls: the full block and its
receipts), rebuilds every record through the benchmark's own `from_rpc`, and
compares what each frozen detector would be handed against the warehouse-derived
records. Nothing here scores anything, and nothing is written outside the case
directory.

    python scripts/case_study_audit.py rpc-crosscheck
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import case_study_block as C  # noqa: E402

#: Keyless public nodes, tried in order. Some prune receipts for older blocks
#: and answer `null`, which is treated as "ask the next one", never as data.
PUBLIC_RPCS = ("https://eth-mainnet.public.blastapi.io",
               "https://gateway.tenderly.co/public/mainnet",
               "https://ethereum-public.nodies.app",
               "https://1rpc.io/eth",
               "https://ethereum-rpc.publicnode.com")
USED: dict[str, str] = {}


def rpc(method: str, params: list):
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode()
    failures = []
    for endpoint in PUBLIC_RPCS:
        request = urllib.request.Request(endpoint, data=body, headers={
            "content-type": "application/json", "user-agent": "rpc-check/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                payload = json.loads(response.read())
        except Exception as exc:                     # noqa: BLE001 - try the next node
            failures.append(f"{endpoint}: {type(exc).__name__}")
            continue
        if payload.get("error") or payload.get("result") is None:
            failures.append(f"{endpoint}: {str(payload)[:80]}")
            continue
        USED[method] = endpoint
        return payload["result"]
    raise SystemExit(f"{method} failed on every public node: {failures}")


def cmd_rpc_crosscheck(args: argparse.Namespace) -> int:
    from extended_bench.enrich import cached_rows, rebuild_one
    from extended_bench.features import VIEW_TX_RECEIPT, build_sparse_view
    from extended_bench.models import blockscan_run as B
    from extended_bench.models.defiguard_gnn import build_graphs
    from extended_bench.adapters.blockscan_smoke import default_repo_dir, load_entry_module
    from extended_bench.trace_model import from_rpc

    case = C.context()
    out = case.out / "rpc_crosscheck"
    out.mkdir(parents=True, exist_ok=True)
    tag = hex(C.BLOCK_NUMBER)
    block_path, receipts_path = out / "eth_getBlockByNumber.json", out / "eth_getBlockReceipts.json"
    if not block_path.is_file() or args.refetch:
        block_path.write_text(json.dumps(rpc("eth_getBlockByNumber", [tag, True])))
        receipts_path.write_text(json.dumps(rpc("eth_getBlockReceipts", [tag])))
        (out / "endpoints.json").write_text(json.dumps(USED, indent=2))
    block = json.loads(block_path.read_text())
    receipts = {r["transactionHash"].lower(): r for r in json.loads(receipts_path.read_text())}

    meta = json.loads((case.out / "block_meta.json").read_text())
    manifest = C.manifest_of(case).sort_values("transaction_index")
    rpc_hashes = [t["hash"].lower() for t in block["transactions"]]
    header = {
        "rpc_endpoints": json.loads((out / "endpoints.json").read_text()),
        "block_hash_rpc": block["hash"], "block_hash_warehouse": meta["block_hash"],
        "block_hash_agrees": block["hash"].lower() == meta["block_hash"].lower(),
        "timestamp_rpc": int(block["timestamp"], 16),
        "timestamp_agrees": int(block["timestamp"], 16) == meta["block_timestamp_unix"],
        "parent_hash_agrees": block["parentHash"].lower() == meta["parent_hash"].lower(),
        "transactions_rpc": len(rpc_hashes),
        "receipts_rpc": len(receipts),
        "hash_order_agrees": rpc_hashes == [h.lower() for h in manifest.tx_hash],
        "indices_agree": all(int(t["transactionIndex"], 16) == i
                             for i, t in enumerate(block["transactions"])),
    }

    # Records from the RPC payloads, through the benchmark's own normaliser,
    # with the *same* cached call trees applied - only the envelope / receipt /
    # log source differs from the warehouse-derived records.
    table = case.cfg.bigquery.table
    block_payload = {"timestamp": block["timestamp"], "hash": block["hash"]}
    rpc_records = []
    for row, tx_payload in zip(manifest.itertuples(index=False), block["transactions"]):
        tx_hash = tx_payload["hash"].lower()
        tx = from_rpc(tx_payload, receipts[tx_hash], chain_id=case.chain_id, tx_hash=tx_hash,
                      block_payload=block_payload, source="rpc")
        rebuild_one(tx, cached_rows(case.store, case.chain_id, tx_hash, table),
                    tx_key=row.tx_key, tx_hash=tx_hash, table=table)
        rpc_records.append((row.tx_key, tx))
    wh_records, _coverage = C.assembled_records(case)

    # --- FT-Transformer: the sparse token counts -----------------------------
    a = {r.tx_key: (dict(r.counts), bool(r.status.get("usable")))
         for r in build_sparse_view(VIEW_TX_RECEIPT, rpc_records).rows}
    b = {r.tx_key: (dict(r.counts), bool(r.status.get("usable")))
         for r in build_sparse_view(VIEW_TX_RECEIPT, wh_records).rows}
    ft_diff = sorted(k for k in a if a[k] != b.get(k))

    # --- DeFiGuard: the graphs -----------------------------------------------
    def graph_signature(records):
        graphs, excluded = build_graphs(records, {k: "x" for k, _ in records})
        sig = {}
        for g in graphs:
            sig[g.tx_key] = json.dumps(
                {k: (v.tolist() if hasattr(v, "tolist") else v)
                 for k, v in sorted(vars(g).items()) if k not in ("partition", "label")},
                sort_keys=True, default=str)
        return sig, {e.tx_key: e.reason for e in excluded}
    ga, ea = graph_signature(rpc_records)
    gb, eb = graph_signature(wh_records)
    dg_diff = sorted(k for k in set(ga) | set(gb) if ga.get(k) != gb.get(k))

    # --- BlockScan: the staged extractor input -------------------------------
    preprocess = load_entry_module(default_repo_dir(case.layout.root))
    staged = {}
    for name, records in (("rpc", rpc_records), ("warehouse", wh_records)):
        stage = out / "blockscan_stage" / name
        B.clear_directory(stage)
        B.stage_records(records, {k: "p" for k, _ in records}, stage,
                        extract_function_calls=preprocess.extract_function_calls)
        staged[name] = {p.name: p.read_text() for p in sorted((stage / "p").glob("*.json"))}
    bs_diff = sorted(k for k in set(staged["rpc"]) | set(staged["warehouse"])
                     if staged["rpc"].get(k) != staged["warehouse"].get(k))

    # --- the documented transaction's envelope, as the node reports it -------
    target = C.normalize_tx_hash(C.TARGET_HASH)
    t = next(x for x in block["transactions"] if x["hash"].lower() == target)
    r = receipts[target]
    target_view = {
        "hash": target, "transaction_index": int(t["transactionIndex"], 16),
        "type": t.get("type"), "from": t["from"], "to": t.get("to"),
        "value_wei": int(t["value"], 16), "input_bytes": (len(t["input"]) - 2) // 2,
        "selector": t["input"][:10],
        "authorization_list_entries": len(t.get("authorizationList") or []),
        "authorization_list": t.get("authorizationList"),
        "receipt_status": r["status"], "gas_used": int(r["gasUsed"], 16),
        "logs": len(r["logs"]),
    }

    report = {
        "purpose": ("independent second source for the block's envelopes, receipts and logs: "
                    "a keyless public JSON-RPC node instead of the BigQuery dataset"),
        "header": header,
        "records_compared": len(rpc_records),
        "ft_transformer_token_counts": {"transactions_differing": len(ft_diff),
                                        "examples": ft_diff[:5]},
        "defiguard_graphs": {"graphs_rpc": len(ga), "graphs_warehouse": len(gb),
                             "excluded_rpc": len(ea), "excluded_warehouse": len(eb),
                             "transactions_differing": len(dg_diff), "examples": dg_diff[:5]},
        "blockscan_staged_inputs": {"files_rpc": len(staged["rpc"]),
                                    "files_warehouse": len(staged["warehouse"]),
                                    "files_differing": len(bs_diff), "examples": bs_diff[:5]},
        "target_transaction_as_the_node_reports_it": target_view,
        "verdict": bool(all(header[k] for k in header if k.endswith("agrees") or
                            k.endswith("agree")) and not ft_diff and not dg_diff and not bs_diff),
    }
    C.write_json(report, case.out / "rpc_crosscheck.json")
    print(json.dumps({k: v for k, v in report.items()}, indent=2, default=str))
    return 0


def cmd_seed_sensitivity(args: argparse.Namespace) -> int:
    """Supplementary: how much of BlockScan's verdict on the target is the mask draw?

    The primary result is seed 42 and stays seed 42. BlockScan's score counts
    wrong predictions over a *random* 15 % of positions, so a transaction a few
    points under the threshold may cross it under another draw. This rescoring
    of the same staged block under other seeds says how firm the seed-42 verdict
    is. It writes to its own directory and touches no primary artifact.
    """
    import statistics

    case = C.context()
    records, _ = C.assembled_records(case)
    target_key = C.make_tx_key(case.chain_id, C.normalize_tx_hash(C.TARGET_HASH))
    threshold = C.frozen_thresholds()["blockscan"]["threshold"]
    out = case.out / "blockscan_seed_sensitivity"
    rows_out = []
    for seed in range(int(args.first), int(args.last) + 1):
        rows, run = C.blockscan_rows(case, records, partition=C.PARTITION,
                                     work=out / f"seed_{seed}", seed=seed)
        scores = {r.tx_key: float(r.score) for r in rows if r.score is not None}
        effective = (run["scorer_settings"] or {}).get("numpy_seed_effective")
        if effective != seed:
            raise SystemExit(f"seed {seed}: effective seed {effective}")
        order = C.ordered_keys(scores)
        t = scores[target_key]
        rows_out.append({
            "seed": seed, "effective_numpy_seed": effective, "scored": len(scores),
            "target_score": t, "threshold": threshold, "target_alerted": bool(t >= threshold),
            "target_rank": order.index(target_key) + 1,
            "target_rank_best": sum(1 for v in scores.values() if v > t) + 1,
            "target_rank_worst": sum(1 for v in scores.values() if v >= t),
            "others_at_or_above_threshold": sum(1 for k, v in scores.items()
                                                if v >= threshold and k != target_key),
            "block_max_score": max(scores.values()),
        })
        print(json.dumps(rows_out[-1]), flush=True)
    targets = [r["target_score"] for r in rows_out]
    summary = {
        "note": ("supplementary sensitivity analysis; the primary result is seed 42 alone. "
                 "Only the masking seed varies: same staged inputs, same transaction order, "
                 "same checkpoint, same frozen threshold"),
        "seeds": [r["seed"] for r in rows_out], "threshold": threshold,
        "target_scores": targets,
        "target_score_mean": statistics.fmean(targets),
        "target_score_min": min(targets), "target_score_max": max(targets),
        "seeds_alerting_on_target": sum(1 for r in rows_out if r["target_alerted"]),
        "target_ranks": [r["target_rank"] for r in rows_out],
        "others_at_or_above_threshold": [r["others_at_or_above_threshold"] for r in rows_out],
        "runs": rows_out,
    }
    C.write_json(summary, case.out / "blockscan_seed_sensitivity.json")
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=2))
    return 0


TRANSFER_TOPIC = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
USDT = "0xdac17f958d2ee523a2206206994597c13d831ec7"
DELEGATION_BLOCK = 26300753          # 20:20:59 UTC, the time the incident reports give


def cmd_onchain_context(args: argparse.Namespace) -> int:
    """On-chain facts the incident reports can be matched against, hash by hash.

    None of this enters feature construction or scoring. It exists so that the
    attribution of the documented transaction rests on a unique match between
    what independent sources describe and what the chain records, not on a
    wallet label.
    """
    import datetime

    import pandas as pd

    case = C.context()
    out = case.out / "rpc_crosscheck"
    target = C.normalize_tx_hash(C.TARGET_HASH)
    tag = hex(C.BLOCK_NUMBER)

    # --- account code: at the scored block, and now --------------------------
    code = {}
    for name, address in (("hot_wallet", C.HOT_WALLET), ("destination", C.DESTINATION),
                          ("sender", C.SENDER_EOA)):
        at_block = rpc_allow_empty("eth_getCode", [address, tag])
        latest = rpc_allow_empty("eth_getCode", [address, "latest"])
        designator = at_block.lower().startswith("0xef0100") and len(at_block) == 2 + 46
        code[name] = {
            "address": address, "code_at_block": at_block, "code_latest": latest,
            "code_bytes_at_block": (len(at_block) - 2) // 2,
            "eip7702_delegation_designator_at_block": bool(designator),
            "delegate_at_block": ("0x" + at_block[8:]) if designator else None,
            "is_contract_at_block": bool((len(at_block) - 2) // 2 > 0 and not designator),
        }

    # --- the type-4 transaction that delegated the hot wallet -----------------
    block = rpc("eth_getBlockByNumber", [hex(DELEGATION_BLOCK), True])
    delegation = []
    for tx in block["transactions"]:
        auths = tx.get("authorizationList") or []
        if tx.get("type") == "0x4" and (tx.get("to") or "").lower() == C.HOT_WALLET:
            delegation.append({
                "hash": tx["hash"], "block": DELEGATION_BLOCK,
                "timestamp_unix": int(block["timestamp"], 16),
                "timestamp_utc": datetime.datetime.fromtimestamp(
                    int(block["timestamp"], 16), datetime.timezone.utc
                ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "from": tx["from"], "to": tx["to"], "type": tx["type"],
                "authorizations": len(auths),
                "delegate_targets": sorted({a.get("address") for a in auths})})

    # --- the documented transaction's receipt, from the node ------------------
    receipts = {r["transactionHash"].lower(): r
                for r in json.loads((out / "eth_getBlockReceipts.json").read_text())}
    receipt = receipts[target]
    transfers = [log for log in receipt["logs"] if log["topics"][0] == TRANSFER_TOPIC]
    usdt = [int(log["data"], 16) / 1e6 for log in transfers if log["address"].lower() == USDT]
    meta = json.loads((case.out / "block_meta.json").read_text())
    sweep = {
        "hash": target, "receipt_status": receipt["status"],
        "logs": len(receipt["logs"]), "erc20_transfer_events": len(transfers),
        "distinct_token_contracts": len({log["address"].lower() for log in transfers}),
        "usdt_transferred": usdt[0] if len(usdt) == 1 else usdt,
        "seconds_after_delegation": (meta["block_timestamp_unix"] - delegation[0]["timestamp_unix"]
                                     if delegation else None),
    }

    # --- later movements out of the destination, broken down by what they are -
    outgoing = pd.read_csv(case.out / "wallet_flow_outgoing.csv", dtype=str)
    outgoing["wei"] = outgoing.value_lossless.map(int)
    outgoing["selector"] = outgoing.input.fillna("0x").str[:10]
    native = outgoing[outgoing.wei > 0]
    erc20 = outgoing[outgoing.selector == "0xa9059cbb"].copy()
    erc20["recipient"] = "0x" + erc20.input.str[34:74]
    by_native = (native.groupby("to_address")
                 .agg(transactions=("wei", "size"), wei=("wei", "sum"),
                      first_utc=("block_timestamp", "min"))
                 .sort_values("wei", ascending=False))
    breakdown = {
        "outgoing_transactions": int(len(outgoing)),
        "first_utc": outgoing.block_timestamp.min(), "last_utc": outgoing.block_timestamp.max(),
        "by_selector": {k: int(v) for k, v in outgoing.selector.value_counts().items()},
        "selector_meaning": {
            "0x5ae401dc": "multicall(uint256,bytes[]) - a DEX router call",
            "0x791ac947": "swapExactTokensForETHSupportingFeeOnTransferTokens - a DEX swap",
            "0xac9650d8": "multicall(bytes[]) - a DEX router call",
            "0x095ea7b3": "approve(address,uint256)",
            "0xa9059cbb": "transfer(address,uint256) - an ERC-20 transfer",
            "0x": "no calldata - a plain native-value transfer"},
        "native_value_transfers": int(len(native)),
        "native_value_distinct_recipients": int(native.to_address.nunique()),
        "native_value_total_ether": float(sum(native.wei)) / 1e18,
        "native_value_top_recipients": [
            {"address": address, "transactions": int(row.transactions),
             "ether": float(row.wei) / 1e18, "first_utc": row.first_utc}
            for address, row in by_native.head(5).iterrows()],
        "erc20_transfer_calls": int(len(erc20)),
        "erc20_transfer_distinct_token_contracts": int(erc20.to_address.nunique()),
        "erc20_transfer_distinct_recipients": int(erc20.recipient.nunique()),
        "distinct_value_recipients_native_or_erc20": int(
            len(set(native.to_address) | set(erc20.recipient))),
        "note": ("most outgoing transactions are swaps and approvals addressed to DEX routers "
                 "and token contracts; a transaction's `to` is therefore not a recipient of "
                 "funds, and the count of distinct `to` addresses is not a count of wallets "
                 "the funds were split across"),
    }
    # the one later movement an independent source describes precisely enough to match
    match = native[(native.wei == 17260 * 10 ** 18)]
    later = [{"hash": r.transaction_hash, "block": int(r.block_number),
              "timestamp_utc": r.block_timestamp, "to": r.to_address,
              "ether": float(r.wei) / 1e18} for r in match.itertuples(index=False)]

    payload = {"account_code": code, "delegation_transaction": delegation,
               "documented_transaction_from_node": sweep,
               "later_movements_breakdown": breakdown,
               "later_movement_matching_range_report": later,
               "rpc_endpoints": dict(USED)}
    C.write_json(payload, case.out / "onchain_context.json")
    print(json.dumps(payload, indent=2, default=str))
    return 0


def rpc_allow_empty(method: str, params: list):
    """`eth_getCode` answers "0x" for an account with no code: that is data."""
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode()
    for endpoint in PUBLIC_RPCS:
        request = urllib.request.Request(endpoint, data=body, headers={
            "content-type": "application/json", "user-agent": "rpc-check/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = json.loads(response.read())
        except Exception:                            # noqa: BLE001 - try the next node
            continue
        if payload.get("error") or not isinstance(payload.get("result"), str):
            continue
        USED[f"{method}:{params[-1]}"] = endpoint
        return payload["result"]
    raise SystemExit(f"{method} failed on every public node")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("rpc-crosscheck")
    p.add_argument("--refetch", action="store_true")
    p.set_defaults(func=cmd_rpc_crosscheck)
    p = sub.add_parser("onchain-context")
    p.set_defaults(func=cmd_onchain_context)
    p = sub.add_parser("seed-sensitivity")
    p.add_argument("--first", default=42)
    p.add_argument("--last", default=51)
    p.set_defaults(func=cmd_seed_sensitivity)
    args = parser.parse_args(argv)
    C.setup_logging()
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
