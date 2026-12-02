"""Evaluation without labels: where a transaction ranks in a pool, and who alerts.

`extended_bench.evaluate` needs a label for every scored hash. A block window has
none, so what can be reported is narrower and is all here: coverage, each
method's alerts at an operating point frozen elsewhere, and a transaction's
rank with the full range a tie allows. Nothing here computes a false-positive
rate, precision or recall - an unlabelled transaction is unconfirmed, not benign.

Ranks use the benchmark's own rule: score descending, ties by ascending
transaction hash, never by anything that knows which transaction is of interest.
"""
from __future__ import annotations

import hashlib
from typing import Any, Iterable

import pandas as pd


def digest_of(hashes: Iterable[str]) -> str:
    """sha256 over the lower-case hashes, one per line, in manifest order."""
    return hashlib.sha256("\n".join(h.lower() for h in hashes).encode("ascii")).hexdigest()


def ordered_keys(scores: dict[str, float]) -> list[str]:
    """Score descending, ties by ascending tx_hash."""
    return sorted(scores, key=lambda k: (-float(scores[k]), k.split(":", 1)[1]))


def rank_range(scores: dict[str, float], key: str) -> tuple[int, int, int] | None:
    """(best, worst, tied-with) for `key` under every valid resolution of ties."""
    if key not in scores:
        return None
    mine = scores[key]
    above = sum(1 for v in scores.values() if v > mine)
    tied = sum(1 for v in scores.values() if v == mine)
    return above + 1, above + tied, tied - 1


def top_k(best: int | None, worst: int | None, k: int) -> str:
    if best is None:
        return "-"
    if worst <= k:
        return "yes"
    return "no" if best > k else "depends on the tie"


def oriented_scores(predictions: pd.DataFrame, methods: Iterable[str]
                    ) -> dict[str, dict[str, float]]:
    """{method: {tx_key: score}} for scored rows, oriented so higher means attack."""
    out: dict[str, dict[str, float]] = {}
    for method in methods:
        rows = predictions[(predictions.model == method) & (predictions.status == "scored")]
        sign = {r.tx_key: (-1.0 if getattr(r, "score_direction", "") == "lower_is_attack"
                           else 1.0) for r in rows.itertuples(index=False)}
        out[method] = {r.tx_key: sign[r.tx_key] * float(r.score)
                       for r in rows.itertuples(index=False)}
    return out


def pool_summary(predictions: pd.DataFrame, total: int, thresholds: dict[str, float | None],
                 *, methods: list[str], labels: dict[str, str] | None = None,
                 focus: str | None = None
                 ) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]], set[str]]:
    """One row per method: coverage, alerts and, when `focus` names a transaction,
    its score, alert decision and rank range - on the whole pool and on the subset
    every method scored."""
    labels = labels or {}
    scored = oriented_scores(predictions, methods)
    common = set.intersection(*(set(v) for v in scored.values())) if scored else set()
    results = []
    for method in methods:
        values = scored[method]
        threshold = thresholds.get(method)
        alerts = (None if threshold is None
                  else sum(1 for v in values.values() if v >= threshold))
        row: dict[str, Any] = {
            "method": labels.get(method, method), "key": method,
            "scored": len(values), "pool_total": total,
            "not_scored": total - len(values),
            "threshold": threshold,
            "comparison": "score >= threshold" if threshold is not None else "not applicable",
            "alerts": alerts, "common_subset_size": len(common)}
        if focus is not None:
            score = values.get(focus)
            order = ordered_keys(values)
            span = rank_range(values, focus)
            shared = {k: v for k, v in values.items() if k in common}
            shared_span = rank_range(shared, focus)
            row.update({
                "target_scored": score is not None, "target_score": score,
                "target_alerted": (None if threshold is None or score is None
                                   else bool(score >= threshold)),
                "target_rank": order.index(focus) + 1 if score is not None else None,
                "target_rank_best": span[0] if span else None,
                "target_rank_worst": span[1] if span else None,
                "tied_with_target": span[2] if span else None,
                "other_alerts": (None if threshold is None else sum(
                    1 for k, v in values.items() if v >= threshold and k != focus)),
                "rank_on_common_subset": (ordered_keys(shared).index(focus) + 1
                                          if focus in shared else None),
                "rank_on_common_subset_best": shared_span[0] if shared_span else None,
                "rank_on_common_subset_worst": shared_span[1] if shared_span else None})
        results.append(row)
    return results, scored, common


def ranking_table(manifest: pd.DataFrame, scored: dict[str, dict[str, float]],
                  common: set[str], *, columns: list[str]) -> pd.DataFrame:
    """Every transaction of the pool with each method's score and rank."""
    table = manifest[[c for c in columns if c in manifest.columns]].copy()
    for method, values in scored.items():
        place = {k: i + 1 for i, k in enumerate(ordered_keys(values))}
        table[f"{method}_score"] = table.tx_key.map(values)
        table[f"{method}_rank"] = table.tx_key.map(place)
    table["scored_by_all"] = table.tx_key.isin(common)
    return table
