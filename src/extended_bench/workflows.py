"""The two evaluation workflows, as sequences of the same five steps.

    select      extended_bench.window     (frozen cohort partitions, or a block window)
    collect     extended_bench.warehouse  (cache first; warehouse under the budget limits)
    build       extended_bench.assemble / extended_bench.inputs   (normalised records)
    detect      extended_bench.detect     (one interface for every detector)
    evaluate    extended_bench.evaluate (labelled)  /  extended_bench.rank (unlabelled)

`bench run-detectors` and `bench window` call these; the CLI adds only argument
parsing. Neither function reads a label.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence

import pandas as pd

from . import detect as D
from .errors import ExtendedBenchError
from .models import PredictionRow, write_json, write_predictions_csv


def _write_predictions(rows: Sequence[PredictionRow], out_dir: Path) -> dict[str, str]:
    """One intake CSV per detector (what `bench evaluate` reads) and one parquet for all."""
    paths: dict[str, str] = {}
    by_model: dict[str, list[PredictionRow]] = {}
    for row in rows:
        by_model.setdefault(row.model, []).append(row)
    for model, mine in by_model.items():
        paths[model] = str(write_predictions_csv(mine, out_dir / f"predictions_{model}.csv"))
    pd.DataFrame([r.as_record() for r in rows]).to_parquet(out_dir / "predictions.parquet",
                                                           index=False)
    paths["all"] = str(out_dir / "predictions.parquet")
    return paths


def thresholds_for(detectors: Sequence[D.Detector], ctx: D.RunContext,
                   thresholds_from: Path | None) -> dict[str, float | None]:
    """Each detector's frozen operating point: its own, or one carried from a saved
    evaluation artifact. Never chosen on the pool being scored."""
    carried: dict[str, float | None] = {}
    if thresholds_from is not None:
        payload = json.loads(Path(thresholds_from).read_text(encoding="utf-8"))
        for name, block in (payload.get("models") or {}).items():
            carried[name.split("@", 1)[0]] = (block.get("threshold_selection")
                                              or {}).get("threshold")
    out = {}
    for detector in detectors:
        own = detector.frozen_threshold(ctx)
        out[detector.name] = own if own is not None else carried.get(detector.name)
    return out


def run_cohort(*, root: Path, chain_id: int, partitions: dict[str, str], wanted: list[str],
               records_for: Callable[[list[str]], list[D.Record]],
               detectors: Sequence[D.Detector], out_dir: Path, seed: int,
               stored_dir: Path | None = None) -> dict[str, Any]:
    """Run detectors over the frozen cohort's partitions, one partition at a time."""
    from .window import cohort_keys
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[PredictionRow] = []
    run: dict[str, Any] = {"pool": "frozen TxBench cohort", "partitions": {}, "seed": seed,
                           "detectors": [d.declaration() for d in detectors]}
    for partition in wanted:
        keys = cohort_keys(partitions, [partition])
        records = records_for(keys)
        ctx = D.RunContext(root=root, chain_id=chain_id, partition=partition,
                           work_dir=out_dir / "work" / partition, seed=seed)
        rows, described = D.run_detectors(detectors, records, ctx)
        all_rows += rows
        run["partitions"][partition] = {"transactions": len(records), "models": described}
    run["artifacts"] = _write_predictions(all_rows, out_dir)
    if stored_dir is not None:
        run["agreement_with_stored_predictions"] = compare_with_stored(all_rows, stored_dir)
    write_json(run, out_dir / "run.json")
    return run


def compare_with_stored(rows: Sequence[PredictionRow], stored_dir: Path) -> dict[str, Any]:
    """Do the reference detectors, run through the interface, reproduce the saved scores?"""
    names = {"ft_transformer": "predictions_ft_transformer_tx_receipt.csv",
             "defiguard": "predictions_defiguard.csv", "blockscan": "predictions_blockscan.csv"}
    out: dict[str, Any] = {}
    for model, filename in names.items():
        mine = {r.tx_key: r for r in rows if r.model == model}
        path = Path(stored_dir) / filename
        if not mine or not path.is_file():
            continue
        stored = pd.read_csv(path)
        stored["tx_key"] = stored.chain_id.astype(str) + ":" + stored.tx_hash
        stored = stored[stored.tx_key.isin(mine)].set_index("tx_key")
        deltas, status_differs = [], 0
        for key, row in mine.items():
            if key not in stored.index:
                continue
            old = stored.loc[key]
            if str(old.status) != row.status:
                status_differs += 1
            elif row.score is not None and not pd.isna(old.score):
                deltas.append(abs(float(old.score) - float(row.score)))
        out[model] = {"rows_compared": int(len(stored)), "status_differs": status_differs,
                      "max_abs_score_difference": max(deltas) if deltas else None,
                      "identical": status_differs == 0 and (not deltas or max(deltas) == 0.0)}
    return out


def run_window(*, layout, cfg, store, detectors: Sequence[D.Detector], out_dir: Path,
               start_block: int | None, start_utc: int | None, blocks: int, seed: int,
               dry_run: bool, job_ceiling: int, collection_cap: int | None,
               thresholds_from: Path | None = None, focus: str | None = None
               ) -> dict[str, Any]:
    """Select a block window, collect what the cache lacks, build records, run the
    detectors and rank. Stops before any job a limit does not cover."""
    from . import inputs as I
    from . import rank as R
    from . import warehouse as W
    from . import window as S
    from .ids import normalize_tx_hash, tx_key as make_tx_key

    chain_id = int(cfg.chain_id)
    table = cfg.bigquery.table
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"out_dir": str(out_dir)}

    # --- 1. select -----------------------------------------------------------
    manifest, meta = S.select_window(store, chain_id, None, start_block=start_block,
                                     start_utc=start_utc, blocks=blocks) \
        if start_block is not None else (None, {"result": "needs a header lookup"})
    wh = None
    if manifest is None:
        wh = W.Warehouse(layout, cfg, label=f"window-{out_dir.name}", dry_run=dry_run,
                         job_ceiling=job_ceiling, collection_cap=collection_cap)
        manifest, meta = S.select_window(store, chain_id, wh, start_block=start_block,
                                         start_utc=start_utc, blocks=blocks)
    if manifest is None:
        result.update({"stage": "select", "selection": meta,
                       "warehouse": wh.report() if wh else None,
                       "result": "stopped before the window could be listed"})
        write_json(result, out_dir / "window_plan.json")
        return result
    manifest.to_csv(out_dir / "manifest.csv", index=False)
    manifest.to_parquet(out_dir / "manifest.parquet", index=False)
    write_json(meta, out_dir / "window.json")
    result["selection"] = {k: meta[k] for k in ("first_block", "last_block", "transactions",
                                                "sha256", "header_source")}

    # --- 2. collect: inventory, price everything, then run or stop ------------
    wanted_blocks = dict(zip(manifest.tx_hash, manifest.block_number.astype(int)))
    wanted_traces = {r.tx_hash: (int(r.block_number), int(r.block_timestamp_unix))
                     for r in manifest.itertuples(index=False)}
    bound = W.time_bound(int(manifest.block_timestamp_unix.min()),
                         int(manifest.block_timestamp_unix.max()) + 1) if len(manifest) else ""
    missing = S.missing_inputs(store, chain_id, table, manifest)
    plan: dict[str, Any] = {"cache_misses": {k: len(v) for k, v in missing.items()},
                            "transactions": len(manifest)}

    def collect(warehouse) -> dict[str, Any]:
        return {"receipts": W.fetch_view(store, chain_id, warehouse, "window-receipts",
                                         "receipts", wanted_blocks, bound),
                "logs": W.fetch_view(store, chain_id, warehouse, "window-logs", "logs",
                                     wanted_blocks, bound),
                "traces": W.fetch_traces(store, chain_id, table, warehouse, "window-traces",
                                         wanted_traces)}

    if any(missing.values()):
        pricing = W.Warehouse(layout, cfg, label=f"window-{out_dir.name}", dry_run=True,
                              job_ceiling=job_ceiling, collection_cap=collection_cap)
        collect(pricing)
        estimates = {j["query"]: j["estimated_bytes"] for j in pricing.jobs}
        total = sum(estimates.values())
        plan.update({
            "estimated_bytes_by_job": estimates, "cumulative_estimate_bytes": total,
            "largest_single_job": max(estimates.items(), key=lambda kv: kv[1])
            if estimates else None,
            "per_job_ceiling_bytes": job_ceiling, "collection_cap_bytes": collection_cap,
            "budget_remaining_bytes": pricing.budget.remaining,
            "jobs_above_ceiling": {k: v for k, v in estimates.items() if v > job_ceiling},
            "within_collection_cap": collection_cap is None or total <= collection_cap,
            "within_lifetime_budget": (pricing.budget.remaining is None
                                       or total <= pricing.budget.remaining)})
        write_json(plan | {"jobs": pricing.jobs}, out_dir / "collection_plan.json")
        blocked = (plan["jobs_above_ceiling"] or not plan["within_collection_cap"]
                   or not plan["within_lifetime_budget"])
        if dry_run or blocked:
            result.update({"stage": "collect", "collection_plan": plan,
                           "result": ("priced only; nothing was scanned" if dry_run else
                                      "stopped before submitting anything: a job is above a "
                                      "limit")})
            return result
        wh = wh if wh is not None and not wh.dry else W.Warehouse(
            layout, cfg, label=f"window-{out_dir.name}", dry_run=False,
            job_ceiling=job_ceiling, collection_cap=collection_cap)
        fetched = collect(wh)
        write_json(wh.report() | {"fetched": fetched, "priced_before_submission": plan},
                   out_dir / "collection.json")
        result["collection"] = {"billed_bytes": wh.report()["billed_bytes_total"],
                                "fetched": fetched}
    else:
        write_json(plan | {"result": "every input was already cached; no query was sent"},
                   out_dir / "collection.json")
        result["collection"] = {"billed_bytes": 0, "result": "every input was already cached"}
    if dry_run:
        result.update({"stage": "collect", "result": "nothing to collect; scoring was not "
                                                     "run because --dry-run was given"})
        return result

    # --- 3. build detector inputs --------------------------------------------
    records, coverage = I.assemble_manifest(
        store, chain_id, table, manifest,
        lambda row: {"block_timestamp_unix": int(row.block_timestamp_unix),
                     "block_hash": row.block_hash})
    cov = pd.DataFrame(coverage)
    cov.to_csv(out_dir / "input_coverage.csv", index=False)
    cov.to_parquet(out_dir / "input_coverage.parquet", index=False)
    write_json(I.coverage_summary(cov), out_dir / "input_coverage.json")

    # --- 4. detect ------------------------------------------------------------
    partition = f"window_{out_dir.name}"
    ctx = D.RunContext(root=layout.root, chain_id=chain_id, partition=partition,
                       work_dir=out_dir / "work", seed=seed)
    rows, described = D.run_detectors(detectors, records, ctx)
    artifacts = _write_predictions(rows, out_dir)
    thresholds = thresholds_for(detectors, ctx, thresholds_from)
    write_json({"pool": "block window", "window": meta, "partition_label": partition,
                "seed": seed, "thresholds": thresholds, "models": described,
                "artifacts": artifacts}, out_dir / "run.json")

    # --- 5. evaluate without labels -------------------------------------------
    predictions = pd.read_parquet(out_dir / "predictions.parquet")
    methods = [d.name for d in detectors]
    focus_key = make_tx_key(chain_id, normalize_tx_hash(focus)) if focus else None
    if focus_key is not None and focus_key not in set(manifest.tx_key):
        raise ExtendedBenchError(f"--focus {focus} is not a transaction of this window")
    summary, scored, common = R.pool_summary(predictions, len(manifest), thresholds,
                                             methods=methods, focus=focus_key)
    R.ranking_table(manifest, scored, common,
                    columns=["tx_key", "tx_hash", "block_number", "transaction_index"]
                    ).to_csv(out_dir / "ranking.csv", index=False)
    unscored = predictions[predictions.status != "scored"][["tx_key", "model", "status", "note"]]
    unscored.to_csv(out_dir / "unscored.csv", index=False)
    write_json({"window": meta, "methods": summary, "scored_by_all": len(common),
                "unscored_reasons": {f"{m}: {n}": int(c) for (m, n), c in
                                     unscored.groupby(["model", "note"]).size().items()},
                "note": ("no label exists for these transactions: alerts are counts at "
                         "operating points frozen elsewhere, and no false-positive rate, "
                         "precision or recall is computed")}, out_dir / "summary.json")
    result.update({"stage": "done", "result": "scored and ranked",
                   "methods": [{k: m.get(k) for k in ("method", "scored", "not_scored",
                                                      "threshold", "alerts", "target_score",
                                                      "target_alerted", "target_rank_best",
                                                      "target_rank_worst")} for m in summary],
                   "artifacts": {"manifest": str(out_dir / "manifest.csv"),
                                 "coverage": str(out_dir / "input_coverage.csv"),
                                 "predictions": artifacts,
                                 "ranking": str(out_dir / "ranking.csv"),
                                 "summary": str(out_dir / "summary.json")}})
    return result
