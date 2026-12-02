"""Pool C for the vault replay: the preceding 24 hours of successful direct vault activity.

Every successful transaction sent directly to the verified vault in
[target timestamp - 24 h, target timestamp), whatever its selector, plus the
documented outflow once. Pools A and B and their outputs are not touched: every
file written here carries `pool_c` in its name.

    python scripts/case_study_vault_pool_c.py enumerate [--dry-run]
    python scripts/case_study_vault_pool_c.py inputs [--dry-run]
    python scripts/case_study_vault_pool_c.py assemble
    python scripts/case_study_vault_pool_c.py masking-order
    python scripts/case_study_vault_pool_c.py score
    python scripts/case_study_vault_pool_c.py report
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import case_study_vault as V  # noqa: E402
from report_template import render  # noqa: E402

C = V.C
NAME = "pool_c_vault_24h"
LABEL = "preceding 24 hours of successful direct vault activity"
PARTITION_C = "case_vault_24h"
WINDOW_HOURS = 24
EXPECTED_WINDOW = ("2026-11-20T07:10:59Z", "2026-11-21T07:10:59Z")
SOURCE_POOL = "pool_a_block"          # where an already-scored transaction's score comes from


def window_c(check: dict[str, Any]) -> tuple[int, int, str]:
    end = int(check["block"]["timestamp_unix"])
    start = end - WINDOW_HOURS * 3600
    if (V.utc(start), V.utc(end)) != EXPECTED_WINDOW:
        raise C.ExtendedBenchError(f"window {V.utc(start)}..{V.utc(end)} is not {EXPECTED_WINDOW}")
    fmt = "%Y-%m-%d %H:%M:%S+00"
    bound = (f"block_timestamp >= TIMESTAMP('{datetime.fromtimestamp(start, timezone.utc):{fmt}}')"
             f" AND block_timestamp < TIMESTAMP('{datetime.fromtimestamp(end, timezone.utc):{fmt}}')")
    return start, end, bound


def frozen_c(case) -> dict[str, Any]:
    path = case.out / "pool_c_frozen.json"
    if not path.is_file():
        raise C.ExtendedBenchError("Pool C is not frozen; run `enumerate` first")
    return json.loads(path.read_text(encoding="utf-8"))


def manifest_c(case) -> pd.DataFrame:
    frame = pd.read_parquet(case.out / "pool_c_manifest.parquet")
    if V.digest_of([h.lower() for h in frame.tx_hash]) != frozen_c(case)["sha256"]:
        raise C.ExtendedBenchError("Pool C no longer matches its frozen digest")
    return frame


def records_c(case, frame: pd.DataFrame | None = None):
    frame = manifest_c(case) if frame is None else frame
    return C.assemble_manifest(
        case, frame, lambda row: {"block_timestamp_unix": int(row.block_timestamp_unix),
                                  "block_hash": row.block_hash})


# --------------------------------------------------------------------------- #
# 1. enumerate and freeze
# --------------------------------------------------------------------------- #

def cmd_enumerate(args: argparse.Namespace) -> int:
    case = V.configure()
    check = V.verification(case)
    vault = check["payout_call"]["vault"]
    if len(vault) != 42 or vault != check["to"]:
        raise C.ExtendedBenchError("the vault address in target_verification.json is not usable")
    start, end, bound = window_c(check)
    target = C.normalize_tx_hash(V.TARGET_HASH)
    if (case.out / f"predictions_{NAME}.parquet").exists() and not args.dry_run:
        raise C.ExtendedBenchError("Pool C already has scores; it is frozen and is not rebuilt")
    ds = C.WAREHOUSE_DATASET
    tx_columns = ", ".join(C.WAREHOUSE_VIEWS["transactions"][1])
    receipt_columns = ", ".join(C.WAREHOUSE_VIEWS["receipts"][1])
    wh = V.Warehouse(case, dry_run=args.dry_run, job_ceiling=args.job_ceiling_bytes)
    envelopes = wh.run("poolc-transactions", V.Query(
        f"-- extended_bench case study: transactions addressed to one contract, "
        f"half-open UTC window.\n"
        f"SELECT {tx_columns}\n  FROM `{ds}.transactions`\n WHERE {bound}\n"
        f"   AND to_address IN UNNEST(@vault)\n", vault=[vault]))
    if envelopes is None:
        # The receipts query needs the hash list; price it over the same window unfiltered
        # hashes cannot be known before the first query runs.
        C.write_json(wh.report(), case.out / "pool_c_enumeration_dry_run.json")
        C.emit({"jobs": [{k: j.get(k) for k in ("query", "estimated_bytes", "result")}
                         for j in wh.jobs],
                "note": "the receipts query is priced once the hash list exists"})
        return 0 if args.dry_run else 2
    by_hash = {C.normalize_tx_hash(r["transaction_hash"]): r for r in envelopes}
    if target in by_hash:
        raise C.ExtendedBenchError("the target fell inside the half-open window")
    receipts = wh.run("poolc-receipts", V.Query(
        f"-- extended_bench case study: receipts for listed hashes, half-open UTC window.\n"
        f"SELECT {receipt_columns}\n  FROM `{ds}.receipts`\n WHERE {bound}\n"
        f"   AND transaction_hash IN UNNEST(@hashes)\n", hashes=sorted(by_hash)))
    if receipts is None:
        C.write_json(wh.report(), case.out / "pool_c_enumeration_dry_run.json")
        C.emit({"stopped": wh.jobs[-1]})
        return 2
    receipt_of = {C.normalize_tx_hash(r["transaction_hash"]): r for r in receipts}
    succeeded = sorted(h for h, r in receipt_of.items() if int(r.get("status") or 0) == 1)
    reverted = sorted(h for h in by_hash if h in receipt_of and h not in set(succeeded))
    no_receipt = sorted(h for h in by_hash if h not in receipt_of)

    def selector(row) -> str:
        return str(row.get("input") or "0x")[:10]

    members = [{"tx_hash": h, "block_number": int(by_hash[h]["block_number"]),
                "block_hash": str(by_hash[h]["block_hash"]).lower(),
                "block_timestamp_unix": C.datetime_to_unix(by_hash[h]["block_timestamp"]),
                "transaction_index": int(by_hash[h]["transaction_index"]),
                "selector": selector(by_hash[h])} for h in succeeded]
    members.append({"tx_hash": target, "block_number": int(check["block"]["number"]),
                    "block_hash": check["block"]["hash"],
                    "block_timestamp_unix": int(check["block"]["timestamp_unix"]),
                    "transaction_index": int(check["transaction_index"]),
                    "selector": check["payout_call"]["selector"]})
    frame = pd.DataFrame(members).sort_values(["block_number", "transaction_index"])
    frame.insert(0, "chain_id", V.CHAIN_ID)
    frame.insert(1, "tx_key", [C.make_tx_key(V.CHAIN_ID, h) for h in frame.tx_hash])
    frame["block_timestamp_utc"] = frame.block_timestamp_unix.map(V.utc)
    history = frame[frame.tx_hash != target]
    if frame.tx_hash.duplicated().any() or len(frame) != len(history) + 1 or \
            ((history.block_timestamp_unix < start) | (history.block_timestamp_unix >= end)).any():
        raise C.ExtendedBenchError("Pool C failed its own bounds or uniqueness check")
    frame.to_parquet(case.out / "pool_c_manifest.parquet", index=False)
    frame.to_csv(case.out / "pool_c_manifest.csv", index=False)
    for h in succeeded:
        block = int(by_hash[h]["block_number"])
        for view, row in (("transactions", by_hash[h]), ("receipts", receipt_of[h])):
            case.store.put(C.warehouse_ref(case.chain_id, h, C.WAREHOUSE_VIEWS[view][0]),
                           {"view": view, "dataset": ds, "tx_hash": h, "rows": [row],
                            "row_count": 1},
                           provider="bigquery", completeness="complete", block_number=block)

    def counts(rows) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in rows:
            out[r] = out.get(r, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0])))

    hashes = [h.lower() for h in frame.tx_hash]
    frozen = {
        "pool": NAME, "label": LABEL,
        "frozen_at_utc": V.utc(datetime.now(timezone.utc).timestamp()),
        "scores_existed_when_frozen": False,
        "definition": ("every successful transaction sent directly to the vault in the window, "
                       "whatever its selector, plus the documented outflow once"),
        "vault": vault, "interval_utc": [V.utc(start), V.utc(end)],
        "interval_rule": "half-open [target timestamp - 24 h, target timestamp)",
        "lookup_source": f"{ds} (transactions, receipts), BigQuery", "query_bounds": bound,
        "direct_only": ("top-level transactions whose `to` is the vault; calls reaching the "
                        "vault through another contract are not part of this pool"),
        "transactions_addressed_to_vault_in_window": len(by_hash),
        "excluded_reverted": len(reverted), "excluded_reverted_hashes": reverted,
        "without_a_receipt_row": no_receipt,
        "historical_transactions": len(history), "target_appended": 1,
        "transactions": len(frame), "target_occurrences": hashes.count(target),
        "sha256": V.digest_of(hashes),
        "digest_rule": "sha256 over the lower-case hashes, one per line, in manifest order",
        "by_selector_successful_historical": counts(history.selector.tolist()),
        "by_selector_all_addressed": counts(selector(r) for r in by_hash.values()),
        "by_selector_reverted": counts(selector(by_hash[h]) for h in reverted),
        "target_selector": check["payout_call"]["selector"],
        "target_selector_among_historical": int((history.selector ==
                                                 check["payout_call"]["selector"]).sum()),
        "first_utc": frame.block_timestamp_utc.iloc[0],
        "last_before_target_utc": history.block_timestamp_utc.iloc[-1] if len(history) else None,
        "manifest": "pool_c_manifest.csv",
    }
    C.write_json(frozen, case.out / "pool_c_frozen.json")
    C.write_json(wh.report(), case.out / "pool_c_enumeration_report.json")
    C.emit({k: frozen[k] for k in (
        "label", "interval_utc", "transactions_addressed_to_vault_in_window",
        "excluded_reverted", "historical_transactions", "transactions", "sha256",
        "by_selector_successful_historical", "by_selector_reverted",
        "target_selector_among_historical")}
        | {"jobs": [{k: j.get(k) for k in ("query", "estimated_bytes", "billed_bytes")}
                    for j in wh.jobs], "budget_after": wh.budget.snapshot()})
    return 0


# --------------------------------------------------------------------------- #
# 2. inputs: inventory the misses, price every job, then run or stop
# --------------------------------------------------------------------------- #

def _input_jobs(case, wh, frame: pd.DataFrame, bound: str) -> dict[str, Any]:
    """Run (or, on a dry-run warehouse, price) the logs and trace jobs for the misses."""
    ds = C.WAREHOUSE_DATASET
    need_logs = [h for h in frame.tx_hash if C.warehouse_rows(case, h, "logs") is None]
    summary: dict[str, Any] = {"transactions": len(frame),
                               "logs_cached": len(frame) - len(need_logs),
                               "logs_to_fetch": len(need_logs)}
    if need_logs:
        columns = ", ".join(C.WAREHOUSE_VIEWS["logs"][1])
        rows = wh.run("poolc-logs", V.Query(
            f"-- extended_bench case study: logs for listed hashes, half-open UTC window.\n"
            f"SELECT {columns}\n  FROM `{ds}.logs`\n WHERE {bound}\n"
            f"   AND transaction_hash IN UNNEST(@hashes)\n", hashes=sorted(need_logs)))
        if rows is not None:
            found: dict[str, list[dict[str, Any]]] = {h: [] for h in need_logs}
            for row in rows:
                key = str(row.get("transaction_hash", "")).lower()
                if key in found:
                    found[key].append(row)
            blocks = dict(zip(frame.tx_hash, frame.block_number))
            for h, mine in found.items():
                case.store.put(C.warehouse_ref(case.chain_id, h, C.WAREHOUSE_VIEWS["logs"][0]),
                               {"view": "logs", "dataset": ds, "tx_hash": h, "rows": mine,
                                "row_count": len(mine)},
                               provider="bigquery", completeness="complete" if mine else "empty",
                               block_number=int(blocks[h]))
            summary["log_rows"] = len(rows)
            summary["hashes_with_logs"] = sum(1 for v in found.values() if v)
    wanted = {r.tx_hash: (int(r.block_number), int(r.block_timestamp_unix))
              for r in frame.itertuples(index=False)}
    summary["traces"] = V.fetch_traces(case, wh, "poolc-traces", wanted)
    return summary


def cmd_inputs(args: argparse.Namespace) -> int:
    case = V.configure()
    _start, _end, bound = window_c(V.verification(case))
    frame = manifest_c(case)
    # Every remaining job is priced before any is submitted.
    pricing = V.Warehouse(case, dry_run=True, job_ceiling=args.job_ceiling_bytes)
    inventory = _input_jobs(case, pricing, frame, bound)
    estimates = {j["query"]: j["estimated_bytes"] for j in pricing.jobs}
    plan = {"inventory": inventory, "jobs": pricing.jobs,
            "cumulative_estimate_bytes": sum(estimates.values()),
            "largest_single_job": (max(estimates.items(), key=lambda kv: kv[1])
                                   if estimates else None),
            "per_job_ceiling_bytes": args.job_ceiling_bytes,
            "budget_remaining_bytes": pricing.budget.remaining,
            "jobs_above_ceiling": {k: v for k, v in estimates.items()
                                   if v > args.job_ceiling_bytes},
            "collection_cap_bytes": args.collection_cap_bytes,
            "within_collection_cap": (args.collection_cap_bytes is None or
                                      sum(estimates.values()) <= args.collection_cap_bytes),
            "within_lifetime_budget": (pricing.budget.remaining is None or
                                       sum(estimates.values()) <= pricing.budget.remaining)}
    C.write_json(plan, case.out / "pool_c_inputs_dry_run.json")
    brief = {k: plan[k] for k in ("inventory", "cumulative_estimate_bytes", "largest_single_job",
                                  "per_job_ceiling_bytes", "budget_remaining_bytes",
                                  "jobs_above_ceiling", "collection_cap_bytes",
                                  "within_collection_cap", "within_lifetime_budget")}
    if args.dry_run:
        C.emit(brief | {"result": "priced only; nothing was scanned"})
        return 0
    if plan["jobs_above_ceiling"] or not plan["within_lifetime_budget"] \
            or not plan["within_collection_cap"]:
        C.emit(brief | {"result": "stopped before submitting anything: a job is above the "
                                  "per-job ceiling, or the total is above the collection cap "
                                  "or the lifetime budget"})
        return 2
    wh = V.Warehouse(case, dry_run=False, job_ceiling=args.job_ceiling_bytes,
                     collection_cap=args.collection_cap_bytes)
    summary = _input_jobs(case, wh, frame, bound)
    C.write_json(wh.report() | {"summary": summary, "priced_before_submission": brief,
                                "collection_cap_bytes": args.collection_cap_bytes,
                                "collection_billed_bytes": wh.collection_billed},
                 case.out / "pool_c_inputs_report.json")
    C.emit({"summary": summary,
            "jobs": [{k: j.get(k) for k in ("query", "estimated_bytes", "billed_bytes",
                                            "result")} for j in wh.jobs],
            "budget_after": wh.budget.snapshot()})
    return 0


def cmd_assemble(args: argparse.Namespace) -> int:
    case = V.configure()
    _records, coverage = records_c(case)
    frame = pd.DataFrame(coverage)
    frame.to_parquet(case.out / f"input_coverage_{NAME}.parquet", index=False)
    frame.to_csv(case.out / f"input_coverage_{NAME}.csv", index=False)
    summary = V.coverage_summary(frame)
    C.write_json(summary, case.out / f"input_coverage_{NAME}.json")
    C.emit(summary)
    return 0


# --------------------------------------------------------------------------- #
# 3. does BlockScan's mask depend on what else is scored? measured, not assumed
# --------------------------------------------------------------------------- #

def cmd_masking_order(args: argparse.Namespace) -> int:
    """Three rescoring runs of Pool A's cached inputs, seed 42, written apart from Pool A."""
    case = V.configure()
    key = V.target_key()
    records, _ = V.pool_records(case, "a")
    stored = pd.read_parquet(case.out / f"predictions_{SOURCE_POOL}.parquet")
    stored = {r.tx_key: float(r.score) for r in
              stored[(stored.model == "blockscan") & (stored.status == "scored")]
              .itertuples(index=False)}
    order = sorted(k for k, _ in records)                 # the scorer's own order: by hash
    position = order.index(key)
    work = case.out / "blockscan_masking_order"

    def score(name: str, keep: set[str]) -> dict[str, float]:
        subset = [(k, tx) for k, tx in records if k in keep]
        rows, run = C.blockscan_rows(case, subset, partition=name, work=work / name,
                                     seed=V.PRIMARY_SEED)
        if (run["scorer_settings"] or {}).get("numpy_seed_effective") != V.PRIMARY_SEED:
            raise C.ExtendedBenchError("effective seed is not the primary seed")
        return {r.tx_key: float(r.score) for r in rows if r.score is not None}

    same = score("same_pool_again", set(order))
    from_target = score("target_scored_first", set(order[position:]))
    dropped = order[position - 1]
    without_one = score("one_earlier_transaction_removed", set(order) - {dropped})
    before = order[:position - 1]
    after = order[position:]
    pool_b = pd.read_parquet(case.out / "predictions_pool_b_vault.parquet")
    pool_b_score = float(pool_b[(pool_b.model == "blockscan") &
                                (pool_b.tx_key == key)].score.iloc[0])
    result = {
        "seed": V.PRIMARY_SEED, "inputs": "Pool A's cached records; nothing was fetched",
        "scoring_order": "ascending transaction hash (the staged file names), one at a time",
        "target_position_in_pool_a_order": position + 1, "pool_a_size": len(order),
        "mechanism_in_code": (
            "data/upstream/detectors/blockscan/src_eth/detection.py draws one "
            "np.random.choice per transaction, in file order, from a single generator seeded "
            "once; the model then scores that one sequence on its own. The draw a transaction "
            "gets therefore depends on the seed and on the number and lengths of the "
            "transactions scored before it, not on what is in the pool after it."),
        "experiments": {
            "same_pool_again": {
                "transactions": len(same),
                "identical_to_stored": sum(1 for k in order if same.get(k) == stored.get(k)),
                "target_score": same[key], "stored_target_score": stored[key]},
            "target_scored_first": {
                "what": "the transactions before the target in scoring order were left out",
                "transactions": len(from_target), "target_score": from_target[key],
                "pool_b_target_score": pool_b_score,
                "equals_pool_b_score": from_target[key] == pool_b_score},
            "one_earlier_transaction_removed": {
                "what": "the one transaction scored immediately before the target was left out",
                "removed": dropped, "transactions": len(without_one),
                "scored_before_the_removal_point": len(before),
                "of_those_identical_to_stored": sum(1 for k in before
                                                    if without_one[k] == stored[k]),
                "scored_after_the_removal_point": len(after),
                "of_those_identical_to_stored": None,
                "of_those_after_identical_to_stored": sum(1 for k in after
                                                          if without_one[k] == stored[k]),
                "target_score": without_one[key], "stored_target_score": stored[key]}},
    }
    result["experiments"]["one_earlier_transaction_removed"].pop("of_those_identical_to_stored")
    result["experiments"]["one_earlier_transaction_removed"]["before_identical_to_stored"] = \
        sum(1 for k in before if without_one[k] == stored[k])
    C.write_json(result, case.out / "blockscan_masking_order.json")
    C.emit(result)
    return 0


# --------------------------------------------------------------------------- #
# 4. score: reuse a transaction's existing score, run the rest
# --------------------------------------------------------------------------- #

def cmd_score(args: argparse.Namespace) -> int:
    case = V.configure()
    frozen = frozen_c(case)
    frame = manifest_c(case)
    primary = json.loads((case.out / "scoring_run.json").read_text(encoding="utf-8"))
    if primary["seed"] != V.PRIMARY_SEED:
        raise C.ExtendedBenchError("the primary run's seed is not the primary seed")
    existing = pd.read_parquet(case.out / f"predictions_{SOURCE_POOL}.parquet")
    reusable = sorted(set(frame.tx_key) & set(existing.tx_key))
    fresh = frame[~frame.tx_key.isin(reusable)]
    records, _coverage = records_c(case, fresh)
    rows, models = C.score_records(case, records, partition=PARTITION_C,
                                   work=case.out / "blockscan" / NAME, seed=V.PRIMARY_SEED)
    new = pd.DataFrame([r.as_record() for r in rows])
    new["score_source"] = "scored in the Pool C run"
    carried = existing[existing.tx_key.isin(reusable)].copy()
    carried["split"] = PARTITION_C
    carried["score_source"] = f"carried from {SOURCE_POOL} (same model, artifacts and seed)"
    # The two deterministic models must give the carried transactions the same score again.
    recheck_records, _ = records_c(case, frame[frame.tx_key.isin(reusable)])
    ft = C.ft_rows(recheck_records, vocab_tokens=C.ft_vocabulary(case),
                   checkpoint=C.ft_checkpoint(), partition=PARTITION_C)
    dg, _excluded = C.defiguard_rows(recheck_records, checkpoint=C.defiguard_checkpoint(),
                                     partition=PARTITION_C)
    recheck = {}
    for model, again in (("ft_transformer", ft), ("defiguard", dg)):
        for r in again:
            old = carried[(carried.model == model) & (carried.tx_key == r.tx_key)].score
            recheck[f"{model}:{r.tx_key}"] = {
                "carried": None if old.empty else float(old.iloc[0]), "rescored": r.score,
                "identical": (not old.empty) and r.score is not None
                and float(old.iloc[0]) == float(r.score)}
    out = pd.concat([new, carried], ignore_index=True)
    out.to_parquet(case.out / f"predictions_{NAME}.parquet", index=False)
    out.to_csv(case.out / f"predictions_{NAME}.csv", index=False)
    run = {"case": V.CASE, "pool": NAME, "label": LABEL, "partition_label": PARTITION_C,
           "seed": V.PRIMARY_SEED, "manifest_sha256": frozen["sha256"],
           "pool_frozen_at_utc": frozen["frozen_at_utc"],
           "scored_at_utc": V.utc(datetime.now(timezone.utc).timestamp()),
           "thresholds": primary["thresholds"],
           "threshold_artifact_sha256": primary["threshold_artifact_sha256"],
           "length_baseline_definition": primary["length_baseline_definition"],
           "transactions": len(frame), "scored_in_this_run": len(fresh),
           "scores_carried": {"from": SOURCE_POOL, "transactions": reusable,
                              "deterministic_models_rescored_identically": recheck},
           "artifacts_match_primary_run": {
               m: models[m].get("checkpoint_sha256") ==
               primary["pools"][SOURCE_POOL]["models"][m].get("checkpoint_sha256")
               for m in ("ft_transformer", "defiguard")},
           "models": models}
    C.write_json(run, case.out / "scoring_run_pool_c.json")
    C.emit({"scored_in_this_run": len(fresh), "carried": reusable, "recheck": recheck,
            "artifacts_match_primary_run": run["artifacts_match_primary_run"],
            "by_model": {m: {"scored": v["scored"], "not_scored": v.get("not_scored")}
                         for m, v in models.items()}})
    return 0


# --------------------------------------------------------------------------- #
# 5. report: Pool C, and Pool A beside it
# --------------------------------------------------------------------------- #

top_k = V._rank.top_k


def side_by_side(pool: str, total: int, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for r in results:
        best, worst = r["target_rank_best"], r["target_rank_worst"]
        rows.append({
            "pool": pool, "method": r["method"], "pool_transactions": total,
            "scored": r["scored"], "target_score": r["target_score"],
            "threshold": r["threshold"], "alerted": r["target_alerted"],
            "other_alerts": r["other_alerts"], "target_rank": r["target_rank"],
            "rank_best": best, "rank_worst": worst,
            "ranked_ahead_of_target_min": None if best is None else best - 1,
            "ranked_ahead_of_target_max": None if worst is None else worst - 1,
            "top_5": top_k(best, worst, 5), "top_10": top_k(best, worst, 10),
            "top_15": top_k(best, worst, 15),
            "common_subset_size": r["common_subset_size"],
            "rank_on_common_subset": r["rank_on_common_subset"],
            "rank_on_common_subset_best": r["rank_on_common_subset_best"],
            "rank_on_common_subset_worst": r["rank_on_common_subset_worst"]})
    return rows


def cmd_report(args: argparse.Namespace) -> int:
    case = V.configure()
    frozen = frozen_c(case)
    frame = manifest_c(case)
    run = json.loads((case.out / "scoring_run_pool_c.json").read_text(encoding="utf-8"))
    thresholds = {m: run["thresholds"][m]["threshold"]
                  for m in ("blockscan", "defiguard", "ft_transformer")} | {"length_baseline": None}
    key = V.target_key()
    predictions = pd.read_parquet(case.out / f"predictions_{NAME}.parquet")
    results, scored, common = V.pool_results(predictions, len(frame), thresholds)
    pd.DataFrame(results).to_csv(case.out / f"results_table_{NAME}.csv", index=False)

    ranking = frame[["tx_key", "tx_hash", "block_number", "transaction_index",
                     "block_timestamp_utc", "selector"]].copy()
    for method in C.METHOD_ORDER:
        place = {k: i + 1 for i, k in enumerate(C.ordered_keys(scored[method]))}
        ranking[f"{method}_score"] = ranking.tx_key.map(scored[method])
        ranking[f"{method}_rank"] = ranking.tx_key.map(place)
    ranking["scored_by_all_four"] = ranking.tx_key.isin(common)
    ranking.to_csv(case.out / f"ranking_{NAME}.csv", index=False)
    ranking.to_parquet(case.out / f"ranking_{NAME}.parquet", index=False)
    unscored = predictions[predictions.status != "scored"][["tx_key", "model", "status", "note"]]
    unscored.to_csv(case.out / f"unscored_{NAME}.csv", index=False)

    # who is ahead of the target, by selector, per method
    ahead = {}
    selectors = dict(zip(frame.tx_key, frame.selector))
    for method in C.METHOD_ORDER:
        mine = scored[method].get(key)
        counts: dict[str, int] = {}
        for k, v in scored[method].items():
            if mine is not None and v > mine:
                counts[selectors[k]] = counts.get(selectors[k], 0) + 1
        ahead[method] = dict(sorted(counts.items(), key=lambda kv: -kv[1]))

    pool_a = json.loads((case.out / "case_study_results.json").read_text(encoding="utf-8"))
    a = pool_a["pools"][SOURCE_POOL]
    table = side_by_side("A: whole block", a["transactions"], a["results"]) + \
        side_by_side(f"C: {LABEL}", len(frame), results)
    pd.DataFrame(table).to_csv(case.out / "pool_a_vs_pool_c.csv", index=False)

    budget = json.loads((case.layout.data / "collection" / "bigquery_budget.json").read_text())
    jobs = [j for j in budget["jobs"] if str(j["label"]).startswith(f"case-{V.CASE}-poolc")]
    order = json.loads((case.out / "blockscan_masking_order.json").read_text()) \
        if (case.out / "blockscan_masking_order.json").is_file() else None
    coverage = json.loads((case.out / f"input_coverage_{NAME}.json").read_text())
    summary = {
        "case": V.CASE, "pool": NAME, "label": LABEL, "seed": run["seed"],
        "frozen": {k: frozen[k] for k in (
            "interval_utc", "historical_transactions", "transactions", "sha256",
            "excluded_reverted", "by_selector_successful_historical",
            "target_selector_among_historical", "frozen_at_utc")},
        "scored_by_method": {r["key"]: r["scored"] for r in results},
        "scored_by_all_four": len(common), "results": results,
        "unscored": {f"{m}: {n}": int(c) for (m, n), c in
                     unscored.groupby(["model", "note"]).size().items()},
        "ahead_of_target_by_selector": ahead,
        "length_distribution": V.length_distribution(predictions),
        "side_by_side": table, "input_coverage": coverage,
        "warehouse_jobs": jobs,
        "warehouse_billed_bytes": sum(int(j["billed_bytes"]) for j in jobs),
        "attribution_note": ("every transaction other than the documented outflow is "
                             "unconfirmed; alerts on them are 'other alerts' and no "
                             "false-positive rate, precision or recall is computed")}
    C.write_json(summary, case.out / "case_study_results_pool_c.json")

    successful = frozen["by_selector_successful_historical"]
    selector_rows = [(sel, n, frozen["by_selector_reverted"].get(sel, 0))
                     for sel, n in sorted(successful.items(), key=lambda kv: -kv[1])]
    selector_rows += [(sel, 0, n) for sel, n in frozen["by_selector_reverted"].items()
                      if sel not in successful]
    text = render(
        "case_study_vault_pool_c_report.md", label=LABEL, frozen=frozen, run=run,
        digest_scope=frozen["digest_rule"].split("sha256 ")[1], selector_rows=selector_rows,
        rechecks=[(name.split(":")[0], r) for name, r in
                  run["scores_carried"]["deterministic_models_rescored_identically"].items()],
        masking_order=bool(order), results=results, pool_size=len(frame),
        unscored=summary["unscored"], methods=C.METHOD_ORDER, method_label=C.METHOD_LABEL,
        ahead=ahead, length=summary["length_distribution"]["length_score_masked_tokens"],
        jobs=[(j["label"], int(j["estimated_bytes"]), int(j["billed_bytes"])) for j in jobs],
        billed_total=summary["warehouse_billed_bytes"], budget=budget,
        alerted=[r["method"] for r in results if r["target_alerted"]], f=C._f, top_k=top_k)
    (case.out / "report_pool_c.md").write_text(text, encoding="utf-8")
    C.emit({"results": [{k: r[k] for k in ("method", "scored", "target_score", "threshold",
                                           "target_alerted", "other_alerts", "target_rank",
                                           "target_rank_best", "target_rank_worst",
                                           "rank_on_common_subset",
                                           "rank_on_common_subset_best",
                                           "rank_on_common_subset_worst", "common_subset_size")}
                        for r in results], "ahead_by_selector": ahead,
            "unscored": summary["unscored"], "billed": summary["warehouse_billed_bytes"]})
    return 0


COMMANDS = {"enumerate": cmd_enumerate, "inputs": cmd_inputs, "assemble": cmd_assemble,
            "masking-order": cmd_masking_order, "score": cmd_score, "report": cmd_report}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("enumerate", "inputs"):
        p = sub.add_parser(name)
        p.add_argument("--dry-run", action="store_true")
        p.add_argument("--job-ceiling-bytes", type=int, default=5 * 1024 ** 3)
        p.add_argument("--collection-cap-bytes", type=int, default=20_000_000_000,
                       help="cumulative bytes the logs and traces jobs may bill together")
    for name in ("assemble", "masking-order", "score", "report"):
        sub.add_parser(name)
    parser.add_argument("-v", "--verbose", action="count", default=0)
    args = parser.parse_args(argv)
    C.setup_logging(args.verbose)
    return COMMANDS[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
