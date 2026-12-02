"""Scoring with the primary run's saved artifacts: no training, no refitting.

The three reference detectors, loaded from what `bench train-*` and
`bench score-blockscan` left in `data/evaluation/detectors/`, and applied to
any list of normalised records - the frozen cohort or a block window alike.
Thresholds are read from the saved evaluation artifact, never typed in.

These functions were first written inside the Binance incident replay; they
live here so every workflow scores through the same code.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..errors import ExtendedBenchError

FT_VERSION = "project-impl-fttransformer+tx-receipt"
FT_CHECKPOINT = "ft_transformer_tx_receipt.pt"
DEFIGUARD_CHECKPOINT = "defiguard_gnn.pt"


def detector_dir(root: Path) -> Path:
    return Path(root) / "data" / "evaluation" / "detectors"


def evaluation_artifact(root: Path) -> Path:
    """The saved evaluation the frozen thresholds are read from."""
    return Path(root) / "data" / "evaluation" / "evaluation_exploit.json"


def frozen_thresholds(root: Path) -> dict[str, Any]:
    """`>=` is the evaluator's own comparison (`oriented_score >= threshold`)."""
    payload = json.loads(evaluation_artifact(root).read_text(encoding="utf-8"))
    out = {}
    for name, model in payload["models"].items():
        selection = model.get("threshold_selection") or {}
        out[name.split("@", 1)[0]] = {
            "model": name, "threshold": selection.get("threshold"),
            "rule": selection.get("rule"), "fitted_on": selection.get("fitted_on"),
            "comparison": "score >= threshold (extended_bench.evaluate.score_partition)",
            "score_direction": "higher_is_attack",
        }
    return out


def ft_checkpoint(root: Path):
    import torch
    return torch.load(detector_dir(root) / FT_CHECKPOINT, map_location="cpu",
                      weights_only=False)


def defiguard_checkpoint(root: Path):
    import torch
    return torch.load(detector_dir(root) / DEFIGUARD_CHECKPOINT, map_location="cpu",
                      weights_only=False)


def features_dir(root: Path) -> Path:
    from ..features import VIEW_TX_RECEIPT, view_dir
    return view_dir(Path(root) / "data" / "features", VIEW_TX_RECEIPT)


def ft_vocabulary(root: Path) -> list[str]:
    path = features_dir(root) / "vocab_temporal.json"
    return list(json.loads(path.read_text(encoding="utf-8"))["tokens"])


def file_digest(path: Path) -> str:
    from ..hashutil import sha256_bytes
    return sha256_bytes(Path(path).read_bytes())


def ft_rows(records, *, vocab_tokens, checkpoint, partition: str):
    """FT-Transformer scores for records, with the training-fitted everything."""
    from collections import Counter

    import numpy as np

    from ..extract import NS_PRECOMPILE, NS_SELECTOR, NS_TOPIC0
    from ..features import OOV_COLUMNS, VIEW_TX_RECEIPT, build_sparse_view
    from . import PredictionRow, STATUS_SCORED, STATUS_UNSUPPORTED
    from .ft_transformer import FTTransformer, MODEL_NAME, predict

    columns: list[str] = list(checkpoint["columns"])
    namespace_of = dict(zip(OOV_COLUMNS, (NS_SELECTOR, NS_TOPIC0, NS_PRECOMPILE)))
    in_vocabulary = set(vocab_tokens)
    sparse = build_sparse_view(VIEW_TX_RECEIPT, records)

    usable, vectors, skipped = [], [], []
    for row in sparse.rows:
        if not row.status.get("usable"):
            skipped.append((row.tx_key, row.status.get("unusable_reason") or "not usable"))
            continue
        out_of_vocabulary: Counter[str] = Counter()
        for token, count in row.counts.items():
            if token not in in_vocabulary:
                out_of_vocabulary[token.split(":", 1)[0]] += count
        vector = [float(out_of_vocabulary.get(namespace_of[column], 0)) if column in namespace_of
                  else float(row.counts.get(column, 0)) for column in columns]
        usable.append(row.tx_key)
        vectors.append(vector)

    scores: list[float] = []
    if usable:
        mean = np.array(checkpoint["scaler"]["mean"], dtype=np.float64)
        std = np.array(checkpoint["scaler"]["std"], dtype=np.float64)
        raw = np.array(vectors, dtype=np.float64)
        x = ((np.log1p(np.clip(raw, 0, None)) - mean) / std).astype(np.float32)
        config = checkpoint["config"]
        model = FTTransformer(len(columns), d_token=config["d_token"],
                              n_blocks=config["n_blocks"], n_heads=config["n_heads"],
                              seed=config["seed"])
        model.load_state_dict(checkpoint["state_dict"])
        scores = predict(model, x)

    rows = [PredictionRow(tx_key=key, model=MODEL_NAME, version=FT_VERSION, split=partition,
                          status=STATUS_SCORED, score=float(score),
                          score_direction="higher_is_attack")
            for key, score in zip(usable, scores)]
    rows += [PredictionRow(tx_key=key, model=MODEL_NAME, version=FT_VERSION, split=partition,
                           status=STATUS_UNSUPPORTED, note=reason) for key, reason in skipped]
    return rows


def defiguard_rows(records, *, checkpoint, partition: str):
    """DeFiGuard scores from the saved three-feature checkpoint."""
    from . import PredictionRow, STATUS_SCORED, STATUS_UNSUPPORTED
    from .defiguard_gnn import (DeFiGuardGNN, MODEL_NAME, MODEL_VERSION, build_graphs, predict,
                                standardize_apply)

    partitions = {key: partition for key, _ in records}
    graphs, excluded = build_graphs(records, partitions)
    config = checkpoint["config"]
    model = DeFiGuardGNN(hidden=config["hidden"], layers=config["layers"],
                         dropout=config["dropout"], seed=config["seed"])
    model.load_state_dict(checkpoint["state_dict"])
    scaled = standardize_apply(graphs, checkpoint["scaler"])
    scores, keys = predict(model, scaled)
    rows = [PredictionRow(tx_key=key, model=MODEL_NAME, version=MODEL_VERSION, split=partition,
                          status=STATUS_SCORED, score=float(score),
                          score_direction="higher_is_attack")
            for key, score in zip(keys, scores)]
    rows += [PredictionRow(tx_key=item.tx_key, model=MODEL_NAME, version=MODEL_VERSION,
                           split=partition, status=STATUS_UNSUPPORTED, note=item.reason)
             for item in excluded]
    return rows, excluded


def blockscan_rows(root: Path, chain_id: int, records, *, partition: str, work: Path,
                   seed: int = 42, mask_percent: int = 15, seq_len: int = 1024, top_s: int = 3):
    """BlockScan through the authors' own preprocessing, tokenizer and scorer."""
    from ..adapters.blockscan_smoke import default_repo_dir, load_entry_module
    from . import blockscan_run as B

    repo_dir = default_repo_dir(Path(root))
    assets = B.asset_report(repo_dir, checksums=True)
    if not assets["complete"]:
        raise ExtendedBenchError(f"BlockScan assets incomplete: {assets['missing']}")
    scorer_python = B.resolve_scorer_python(None)
    preprocess = load_entry_module(repo_dir)
    partitions = {key: partition for key, _ in records}

    stage_dir, pre_dir = Path(work) / "input", Path(work) / "preprocessed"
    B.clear_directory(stage_dir)
    B.clear_directory(pre_dir)
    staged, failures = B.stage_records(records, partitions, stage_dir,
                                       extract_function_calls=preprocess.extract_function_calls)
    B.run_pinned_preprocess(preprocess, input_dir=stage_dir, config_dir=repo_dir / "config",
                            output_dir=pre_dir)
    slot = staged[partition]
    payload = B.score_partition(scorer_python, repo_dir=repo_dir, data_dir=pre_dir / partition,
                                out_json=pre_dir / partition / "scores.json",
                                seq_len=seq_len, mask_percent=mask_percent, top_s=top_s,
                                seed=seed)
    rows = B.rows_from_scores(payload, chain_id=chain_id, partition=partition,
                              raw_token_counts=slot.raw_token_counts)
    _lines, order = B.read_preprocessed(pre_dir / partition)
    run = {"assets": assets, "scorer_python": str(scorer_python),
           "scorer_settings": {**(payload.get("scorer_settings") or {}),
                               "mask_percent": mask_percent, "seq_len": seq_len,
                               "top_s": top_s, "requested_seed": seed},
           "model": payload.get("model"), "tokenizer": payload.get("tokenizer"),
           "environment": payload.get("environment"),
           "transaction_order": [B.key_of_path(p, chain_id) for p in order],
           "staging_failures": failures,
           "truncation": B.truncation_summary(rows)}
    return rows, run


def length_rows(blockscan_rows_, *, partition: str):
    """The length baseline: BlockScan's masked-token count, no model."""
    from . import PredictionRow, STATUS_FAILED, STATUS_SCORED

    length = []
    for row in blockscan_rows_:
        tokens = row.extra.get("masked_tokens")
        length.append(PredictionRow(
            tx_key=row.tx_key, model="length_baseline", version="masked_tokens",
            split=partition,
            status=STATUS_SCORED if tokens is not None else STATUS_FAILED,
            score=None if tokens is None else float(tokens),
            score_direction="higher_is_attack",
            note="BlockScan's masked-token count: trace length, no model",
            extra={"masked_tokens": tokens,
                   "tokens_before_truncation": row.extra.get("tokens_before_truncation"),
                   "truncated": row.extra.get("truncated")}))
    return length
