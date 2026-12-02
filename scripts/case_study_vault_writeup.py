"""report.md for the two-pool replay, composed from the artifacts rather than typed."""
from __future__ import annotations

import argparse
import json
from typing import Any

import case_study_block as C
import case_study_vault as V
from report_template import render

#: Priced by dry run on 2026-12-01 and not run: what a wider same-vault pool would cost.
WIDER_POOL_ESTIMATES = {
    "any selector, 30 x 24 h": {"logs": 92099923519, "traces": 367693447820,
                                "receipts": 4879566432},
    "any selector, 24 h": {"logs": 3958987137, "traces": 14588462986, "receipts": 229880580},
}


def _load(case, name: str) -> Any:
    path = case.out / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def verdicts(results: list[dict[str, Any]], total: int) -> list[dict[str, Any]]:
    """Each detector against length alone, on the subset all four methods scored."""
    by = {r["key"]: r for r in results}
    length = by["length_baseline"]
    out = []
    for key in ("blockscan", "defiguard", "ft_transformer"):
        r = by[key]
        d = (r["rank_on_common_subset_best"], r["rank_on_common_subset_worst"])
        l = (length["rank_on_common_subset_best"], length["rank_on_common_subset_worst"])
        if total <= 1 or r["common_subset_size"] <= 1:
            verdict = "not answerable: the pool holds the target alone"
        elif d[1] < l[0]:
            verdict = "earlier than length under every resolution of ties"
        elif d[0] > l[1]:
            verdict = "later than length under every resolution of ties"
        elif d == l and d[0] == d[1]:
            verdict = "the same rank as length"
        else:
            verdict = ("overlapping tie ranges: earlier under some resolutions of the tie, "
                       "not under all")
        out.append({"method": r["method"], "key": key, "detector_range": d, "length_range": l,
                    "detector_rank_original_tie_break": r["rank_on_common_subset"],
                    "length_rank_original_tie_break": length["rank_on_common_subset"],
                    "alerted": r["target_alerted"], "verdict": verdict})
    return out


def cmd_writeup(args: argparse.Namespace) -> int:
    case = V.configure()
    check = V.verification(case)
    frozen = V.frozen_pools(case)
    results = _load(case, "case_study_results.json")
    run = _load(case, "scoring_run.json")
    parity = _load(case, "pipeline_parity.json") or {}
    coverage = _load(case, "input_coverage.json")
    seeds = _load(case, "blockscan_seed_sensitivity.json")
    budget = json.loads((case.layout.data / "collection" / "bigquery_budget.json").read_text())
    jobs = [j for j in budget["jobs"] if str(j["label"]).startswith(f"case-{V.CASE}")]
    billed = sum(int(j["billed_bytes"]) for j in jobs)
    estimated = sum(int(j["estimated_bytes"]) for j in jobs)
    a, b = results["pools"]["pool_a_block"], results["pools"]["pool_b_vault"]
    pa, pb = frozen["pool_a"], frozen["pool_b"]
    cov = pb["coverage"]
    lookup = cov.get("log_lookup") or {}
    profile = a["target_profile"]
    dist = a["length_distribution"]
    out_flows = check["outflows"]
    models = run["pools"]["pool_a_block"]["models"]
    va, vb = verdicts(a["results"], a["transactions"]), verdicts(b["results"], b["transactions"])
    C.write_json({"pool_a_block": va, "pool_b_vault": vb}, case.out / "paired_ranks.json")

    top_selectors = sorted(pb["by_selector"].items(), key=lambda kv: -kv[1])[:4]
    entries = check["sources"].get("incident_index", {}).get("entries_named_chainflip") or []
    text = render(
        "case_study_vault_report.md", check=check, outflows=out_flows,
        primary=check["sources"].get("primary_report", {}), entry=entries[0] if entries else None,
        primary_report_url=V.PRIMARY_REPORT_URL, incident_index_url=V.INCIDENT_INDEX_URL,
        frozen=frozen, run=run, pool_a=pa, pool_b=pb, top_selectors=top_selectors,
        coverage_b=cov, lookup=lookup, models=models,
        blockscan_seed=(models["blockscan"]["scorer_settings"] or {}).get("numpy_seed_effective"),
        length_baseline=run["length_baseline_definition"], parity=parity,
        pool_a_results=a, pool_b_results=b, method_label=C.METHOD_LABEL, profile=profile,
        length=dist["length_score_masked_tokens"], at_ceiling=dist["at_ceiling_153"],
        seeds=seeds, coverage_a=coverage["pool_a_block"],
        jobs=[(j["label"], int(j["estimated_bytes"]), int(j["billed_bytes"])) for j in jobs],
        billed=billed, estimated=estimated, budget=budget,
        wider_pool_estimates=WIDER_POOL_ESTIMATES, paired=[("A", va, a), ("B", vb, b)],
        earlier=[v["method"] for v in va if v["verdict"].startswith("earlier")],
        alerted=[v["method"] for v in va if v["alerted"]], f=C._f)
    (case.out / "report.md").write_text(text, encoding="utf-8")
    print(case.out / "report.md")
    return 0
