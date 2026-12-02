#!/usr/bin/env python
"""Audit the reported FT-Transformer, then examine its inputs with a diagnostic XGBoost.

Nothing here retrains, rescales or rescores the FT-Transformer. Its checkpoint,
run report and feature matrices are only read, and their hashes are checked
before and after the run. XGBoost is a separate diagnostic model fitted on the
same 124 input columns of the same training rows; the validation partition is
used for early stopping and for the TreeSHAP explanation. The test partition's
feature matrix is never opened.

Stages
  names   look up candidate text signatures for the checkpoint's selector and
          topic tokens in the public signature database and keep every
          candidate in scripts/resources/ft_tx_receipt_signatures.json
          (network; already run once, so `run` works offline)
  run     verify the frozen artifacts, write the feature dictionary, fit
          XGBoost, compute TreeSHAP on validation, draw the figure and write
          the results note
  figure  redraw only the figure (mean |SHAP| bars) from the saved SHAP values,
          after reloading the saved booster to confirm them; nothing is refitted

    conda run -n extended_bench python scripts/ft_feature_audit.py run
    conda run -n extended_bench python scripts/ft_feature_audit.py figure
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from extended_bench.features import OOV_COLUMNS, VIEW_TX_RECEIPT, view_dir
from extended_bench.hashutil import digest_json, sha256_file
from extended_bench.models import ft_transformer as FT

from report_template import render

ROOT = Path(__file__).resolve().parents[1]
VIEW = VIEW_TX_RECEIPT
SPLIT = "temporal"
DETECTORS = ROOT / "data/evaluation/detectors"
CHECKPOINT = DETECTORS / "ft_transformer_tx_receipt.pt"
RUN_REPORT = DETECTORS / "ft_transformer_run.json"
STORED_PREDICTIONS = DETECTORS / "predictions_ft_transformer_tx_receipt.parquet"
PRIMARY_CSV = DETECTORS / "predictions_ft_transformer.csv"
VIEW_CSV = DETECTORS / "predictions_ft_transformer_tx_receipt.csv"
EVALUATION = ROOT / "data/evaluation/evaluation_exploit.json"
SEED_RERUN = ROOT / "data/evaluation/seeds/seed_42/ft_transformer/ft_transformer_tx_receipt.pt"
FEATURES = view_dir(ROOT / "data/features", VIEW)
SPLITS = ROOT / "data/splits/primary_with_validation.parquet"
SPLITS_REPORT = ROOT / "data/splits/splits_report.json"
TASKS = ROOT / "data/evaluation/tasks"
SIGNATURES = ROOT / "scripts/resources/ft_tx_receipt_signatures.json"
OUT = ROOT / "reports/ft_transformer_audit"
REPORTED_MODEL = "ft_transformer@project-impl-fttransformer+tx-receipt"
COMMAND = "conda run -n extended_bench python scripts/ft_feature_audit.py run"
SIGNATURE_DB = "https://api.4byte.sourcify.dev/signature-database/v1/lookup"

FIGURE_TITLE = "Feature contributions to XGBoost attack scores"
SCORE_UNITS = "log-odds of the XGBoost attack score (raw margin before the sigmoid)"

XGB_PARAMS: dict[str, Any] = {
    "objective": "binary:logistic", "eval_metric": "aucpr", "eta": 0.05, "max_depth": 3,
    "min_child_weight": 1.0, "subsample": 1.0, "colsample_bytree": 1.0, "lambda": 1.0,
    "alpha": 0.0, "tree_method": "exact", "seed": 42, "nthread": 1,
}
MAX_ROUNDS = 2000
EARLY_STOPPING_ROUNDS = 100
TOP_K = 10
CORRELATION_FLAG = 0.7          # |Spearman rho| on training rows
SPARSE_MIN_VALIDATION_ROWS = 10  # nonzero in fewer validation rows than this: sparse
SPARSE_MIN_TRAIN_SHARE = 0.05    # or nonzero in under 5% of training rows: sparse
DIRECTION_MIN_ROWS = 5           # fewer nonzero (or zero) validation rows: direction uncertain
FEW_INCIDENTS = 2                # training attack rows with the feature from <= this many incidents
MANIFEST = ROOT / "data/manifest/manifest.parquet"

#: Selectors with several Keccak-matching candidates where one is the standard
#: interface and the rest are vanity or collision names. Chosen by hand; each is
#: still re-hashed before use.
CHOSEN_SELECTORS = {
    "0xa9059cbb": "transfer(address,uint256)",
    "0x791ac947": ("swapExactTokensForETHSupportingFeeOnTransferTokens"
                   "(uint256,uint256,address[],address,uint256)"),
    "0x5f575529": "swap(string,address,uint256,bytes)",
}

#: Where a signature is commonly seen, keyed by the Keccak-verified text
#: signature (or, for a selector with no unique signature, by its token).
#: Curated from public protocol interfaces. A signature match says which
#: function or event the bytes hash from, never which contract was called or
#: emitted the log, so these are hints only.
#: key -> (short hint for the figure, longer note for the dictionary)
USAGE_NOTES: dict[str, tuple[str, str]] = {
    # selectors
    "transfer(address,uint256)": ("ERC-20", "ERC-20 transfer called directly by the sender"),
    "execute(bytes,bytes[],uint256)": ("Uniswap Universal Router",
                                       "Uniswap Universal Router execute"),
    "swap(address,(address,address,address,address,uint256,uint256,uint256),bytes,bytes)":
        ("1inch router", "1inch Aggregation Router v5 swap"),
    "multicall(uint256,bytes[])": ("Uniswap SwapRouter02",
                                   "Uniswap V3 SwapRouter02 multicall with deadline"),
    ("swapExactTokensForETHSupportingFeeOnTransferTokens"
     "(uint256,uint256,address[],address,uint256)"):
        ("Uniswap V2 router", "Uniswap V2 Router02 fee-on-transfer swap to ETH"),
    "swap(string,address,uint256,bytes)": ("MetaMask swaps", "MetaMask swap router entry point"),
    "sel:0x00000000": ("no unique signature",
                       "calldata starting with four zero bytes; 85 names hash to it, one of "
                       "them Seaport's fulfillBasicOrder_efficient_6GL6yc"),
    # events
    "Transfer(address,address,uint256)": ("ERC-20/721", "ERC-20 and ERC-721 Transfer share "
                                                        "this first topic"),
    "Approval(address,address,uint256)": ("ERC-20/721", "ERC-20 and ERC-721 Approval share "
                                                        "this first topic"),
    "Deposit(address,uint256)": ("WETH-style", "WETH9 Deposit (wrap); also emitted by other "
                                               "contracts"),
    "Withdrawal(address,uint256)": ("WETH-style", "WETH9 Withdrawal (unwrap)"),
    "Sync(uint112,uint112)": ("Uniswap V2-style pair", "Uniswap V2-style pair reserve update "
                                                       "after any swap, mint or burn"),
    "Swap(address,uint256,uint256,uint256,uint256,address)":
        ("Uniswap V2-style pair", "Uniswap V2-style pair swap"),
    "Mint(address,uint256,uint256)": ("V2 pair or Compound cToken",
                                      "Uniswap V2 pair Mint and Compound V2 cToken Mint share "
                                      "this signature"),
    "Burn(address,uint256,uint256,address)": ("Uniswap V2-style pair",
                                              "Uniswap V2-style pair liquidity burn"),
    "PairCreated(address,address,address,uint256)": ("Uniswap V2-style factory",
                                                     "Uniswap V2-style factory pair creation"),
    "Swap(address,address,int256,int256,uint160,uint128,int24)":
        ("Uniswap V3-style pool", "Uniswap V3-style pool swap"),
    "Swap(address,address,int256,int256,uint160,uint128,int24,uint128,uint128)":
        ("PancakeSwap V3-style pool", "Uniswap V3-style swap with two protocol-fee fields "
                                      "(PancakeSwap V3 layout)"),
    "Mint(address,address,int24,int24,uint128,uint256,uint256)":
        ("Uniswap V3-style pool", "Uniswap V3-style pool liquidity mint"),
    "Burn(address,int24,int24,uint128,uint256,uint256)":
        ("Uniswap V3-style pool", "Uniswap V3-style pool liquidity burn"),
    "Flash(address,address,uint256,uint256,uint256,uint256)":
        ("Uniswap V3-style pool", "Uniswap V3-style pool flash loan"),
    "Swap(bytes32,address,address,uint256,uint256)": ("Balancer V2 Vault",
                                                      "Balancer V2 Vault swap"),
    "FlashLoan(address,address,uint256,uint256)": ("Balancer V2 Vault",
                                                   "Balancer V2 Vault flash loan"),
    "FlashLoan(address,address,address,uint256,uint256,uint16)":
        ("Aave V2", "Aave V2 LendingPool flash loan"),
    "FlashLoan(address,address,address,uint256,uint8,uint256,uint16)":
        ("Aave V3", "Aave V3 Pool flash loan"),
    "TokenExchange(address,int128,uint256,int128,uint256)": ("Curve pool",
                                                             "Curve pool exchange"),
    "TokenExchangeUnderlying(address,int128,uint256,int128,uint256)":
        ("Curve pool", "Curve pool exchange through underlying coins"),
    "OwnershipTransferred(address,address)": ("Ownable", "OpenZeppelin Ownable ownership "
                                                         "change; common at deployment"),
    "TransferSingle(address,address,address,uint256,uint256)":
        ("ERC-1155", "ERC-1155 single-token transfer"),
    "Permit(address,address,address,uint160,uint48,uint48)":
        ("Permit2", "Uniswap Permit2 allowance permit"),
}

#: Token -> the dictionary rows below fill these in.
SOURCE = {
    "sel": "transaction (top-level calldata, the `input` field)",
    "tpc0": "receipt (`logs[].topics[0]`)",
    "oov_sel_count": "transaction (top-level calldata)",
    "oov_tpc0_count": "receipt (`logs[].topics[0]`)",
    "oov_pre_count": "transaction (`to` address of the top-level call)",
}


# --- Keccak-256 ----------------------------------------------------------------
# Ethereum's pre-NIST Keccak padding; hashlib's sha3_256 is not the same function.

_RC = [0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000,
       0x000000000000808B, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
       0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
       0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003,
       0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
       0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008]
_ROT = [[0, 36, 3, 41, 18], [1, 44, 10, 45, 2], [62, 6, 43, 15, 61], [28, 55, 25, 21, 56],
        [27, 20, 39, 8, 14]]
_MASK = (1 << 64) - 1


def _rol(x: int, n: int) -> int:
    return ((x << n) | (x >> (64 - n))) & _MASK if n else x


def _keccak_f(a: list[list[int]]) -> list[list[int]]:
    for rc in _RC:
        c = [a[x][0] ^ a[x][1] ^ a[x][2] ^ a[x][3] ^ a[x][4] for x in range(5)]
        d = [c[(x - 1) % 5] ^ _rol(c[(x + 1) % 5], 1) for x in range(5)]
        a = [[a[x][y] ^ d[x] for y in range(5)] for x in range(5)]
        b = [[0] * 5 for _ in range(5)]
        for x in range(5):
            for y in range(5):
                b[y][(2 * x + 3 * y) % 5] = _rol(a[x][y], _ROT[x][y])
        a = [[b[x][y] ^ ((~b[(x + 1) % 5][y]) & b[(x + 2) % 5][y]) for y in range(5)]
             for x in range(5)]
        a[0][0] ^= rc
    return a


def keccak256(data: bytes) -> bytes:
    rate = 136
    padded = bytearray(data) + b"\x01"
    while len(padded) % rate:
        padded += b"\x00"
    padded[-1] |= 0x80
    state = [[0] * 5 for _ in range(5)]
    for start in range(0, len(padded), rate):
        block = padded[start:start + rate]
        for j in range(rate // 8):
            state[j % 5][j // 5] ^= int.from_bytes(block[8 * j:8 * j + 8], "little")
        state = _keccak_f(state)
    return b"".join(state[j % 5][j // 5].to_bytes(8, "little") for j in range(4))


def selector_of(signature: str) -> str:
    return "0x" + keccak256(signature.encode()).hex()[:8]


def topic_of(signature: str) -> str:
    return "0x" + keccak256(signature.encode()).hex()


# --- small helpers ---------------------------------------------------------------

def rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(ROOT))


def protected_hashes() -> dict[str, str]:
    """Every detector artifact, feature artifact and saved evaluation this run must not touch."""
    paths = sorted([*DETECTORS.glob("*"), *FEATURES.glob("*"),
                    *(ROOT / "data/evaluation").glob("evaluation*.json"), SEED_RERUN])
    return {rel(p): sha256_file(p) for p in paths if p.is_file()}


def spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    if np.std(ra) == 0 or np.std(rb) == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


# --- names -----------------------------------------------------------------------

def cmd_names(_args: argparse.Namespace) -> int:
    """Fetch candidate signatures (network). Candidates are verified later, offline."""
    import torch
    columns = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["columns"]
    selectors = [c.split(":", 1)[1] for c in columns if c.startswith("sel:")]
    topics = [c.split(":", 1)[1] for c in columns if c.startswith("tpc0:")]
    lognote = sorted({t[:10] for t in topics if t[10:] == "0" * 56})

    def lookup(**query: str) -> dict[str, Any]:
        url = f"{SIGNATURE_DB}?{urllib.parse.urlencode(query, safe=',')}&filter=false"
        request = urllib.request.Request(url, headers={"User-Agent": "extended-bench-audit"})
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read())["result"]

    main = lookup(function=",".join(selectors), event=",".join(topics))
    notes = lookup(function=",".join(lognote))["function"]
    names = lambda block: {k: [c["name"] for c in (v or [])] for k, v in block.items()}  # noqa: E731
    previous = json.loads(SIGNATURES.read_text()) if SIGNATURES.is_file() else {}
    payload = {
        "about": previous.get("about", "candidate text signatures, verified by Keccak-256 "
                                       "before use"),
        "source": f"{SIGNATURE_DB} (filter=false)",
        "retrieved": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d"),
        "function": names(main["function"]), "event": names(main["event"]),
        "lognote_function": names(notes),
    }
    SIGNATURES.parent.mkdir(parents=True, exist_ok=True)
    SIGNATURES.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    print(f"wrote {rel(SIGNATURES)}: {len(selectors)} selectors, {len(topics)} topics, "
          f"{len(lognote)} LogNote prefixes")
    return 0


def name_token(token: str, signatures: dict[str, Any]) -> dict[str, Any]:
    """Readable name for one input column, from Keccak-verified signatures only."""
    if token in OOV_COLUMNS:
        readable = {"oov_sel_count": "Unseen top-level selector",
                    "oov_tpc0_count": "Unseen log topics",
                    "oov_pre_count": "Unseen precompile calls"}[token]
        return {"kind": "out-of-vocabulary count", "raw_id": "", "signature": "",
                "signature_match": "not applicable", "readable_name": readable,
                "short_name": readable}
    namespace, raw = token.split(":", 1)
    if namespace == "sel":
        candidates = signatures["function"].get(raw, [])
        matches = [c for c in candidates if selector_of(c) == raw]
        kind = "top-level selector"
    elif raw[10:] == "0" * 56:
        candidates = signatures["lognote_function"].get(raw[:10], [])
        matches = [c for c in candidates if selector_of(c) == raw[:10]]
        kind = "receipt log topic0 (LogNote-style)"
    else:
        candidates = signatures["event"].get(raw, [])
        matches = [c for c in candidates if topic_of(c) == raw]
        kind = "receipt log topic0"
    unverified = len(candidates) - len(matches)
    if len(matches) == 1:
        signature, basis = matches[0], "unique Keccak-256 match"
    elif matches and CHOSEN_SELECTORS.get(raw) in matches:
        signature = CHOSEN_SELECTORS[raw]
        basis = (f"chosen by hand among {len(matches)} Keccak-256 matches: the standard "
                 "interface; the others are vanity or collision names")
    elif matches:
        signature, basis = "", f"ambiguous: {len(matches)} Keccak-256 matches, none chosen"
    else:
        signature, basis = "", "no candidate in the signature database"
    if unverified:
        basis += f"; {unverified} candidate(s) failed the hash check and were ignored"
    function = signature.split("(", 1)[0]
    if kind == "top-level selector":
        readable = (f"Top-level {function}() call" if signature
                    else f"Top-level selector {raw}")
        short = readable
    elif kind.endswith("(LogNote-style)"):
        readable = (f"LogNote {function}() logs" if signature
                    else f"LogNote logs {raw[:10]}")
        short = readable
    else:
        readable = f"{function} logs" if signature else f"Logs with topic0 {raw[:10]}…"
        short = readable
    return {"kind": kind, "raw_id": raw, "signature": signature, "signature_match": basis,
            "readable_name": readable, "short_name": short}


# --- frozen artifacts ------------------------------------------------------------

def load_frozen() -> dict[str, Any]:
    import torch
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    run = json.loads(RUN_REPORT.read_text())
    vocabulary = json.loads((FEATURES / f"vocab_{SPLIT}.json").read_text())
    partitions = pd.read_parquet(SPLITS).set_index("tx_key")["partition"]
    roles = {t: pd.read_parquet(TASKS / f"task_{t}.parquet").set_index("tx_key")["role"]
             for t in ("exploit", "key_compromise")}
    # Only the training and validation matrices are opened. The test matrix is not.
    matrices = {p: pd.read_parquet(FEATURES / f"matrix_{SPLIT}_{p}.parquet")
                for p in ("train", "validation")}
    # Incident groups are read only to describe how concentrated a feature is.
    incidents = pd.read_parquet(MANIFEST, columns=["tx_key", "group_incident"]).set_index(
        "tx_key")["group_incident"]
    return {"checkpoint": checkpoint, "run": run, "view_run": run["views"][VIEW],
            "incidents": incidents,
            "vocabulary": vocabulary, "partitions": partitions, "roles": roles,
            "matrices": matrices, "evaluation": json.loads(EVALUATION.read_text()),
            "splits_report": json.loads(SPLITS_REPORT.read_text())}


def model_rows(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """The original rule: a row not usable in the view is left out, and kept as a key."""
    usable = frame[frame["usable"] == True]                     # noqa: E712
    unusable = frame.loc[frame["usable"] != True, "tx_key"].tolist()   # noqa: E712
    if usable["label"].isna().any():
        raise SystemExit("a usable row has no label")
    return usable, unusable


def model_input(frame: pd.DataFrame, columns: list[str], scaler: dict[str, Any]) -> np.ndarray:
    """Exactly `ft_transformer.load_view`'s transform, with the checkpoint's own scaler."""
    values = frame[columns].to_numpy(dtype=np.float64)
    x = (np.log1p(np.clip(values, 0, None)) - np.asarray(scaler["mean"])) / np.asarray(scaler["std"])
    return x.astype(np.float32)


def verify(frozen: dict[str, Any]) -> dict[str, Any]:
    """Check the checkpoint against every artifact it should agree with."""
    import torch
    ck, view_run, vocab = frozen["checkpoint"], frozen["view_run"], frozen["vocabulary"]
    columns: list[str] = list(ck["columns"])
    selection = view_run["selection"]
    checks: dict[str, Any] = {}

    checks["reported_model_is_tx_receipt_view"] = (
        frozen["run"]["primary_view"] == VIEW and REPORTED_MODEL in frozen["evaluation"]["models"])
    min_df = selection["min_document_frequency"]
    kept = sorted(t for t, n in vocab["document_frequency"].items() if n >= min_df)
    checks["column_order_recomputed_from_vocabulary"] = [*kept, *OOV_COLUMNS] == columns
    checks["input_dimension"] = {"checkpoint_columns": len(columns),
                                 "config_features": ck["config"]["features"],
                                 "tokenizer_rows": int(ck["state_dict"]["tokenizer_weight"].shape[0]),
                                 "run_report_features_used": selection["features_used"]}
    checks["input_dimension_consistent"] = len(set(checks["input_dimension"].values())) == 1

    train_keys = sorted(k for k, p in frozen["partitions"].items() if p == "train")
    checks["vocabulary_fitted_on_training_keys"] = (
        digest_json(train_keys) == vocab["fitted_on_keys_sha256"])
    for part, frame in frozen["matrices"].items():
        declared = sorted(k for k, p in frozen["partitions"].items() if p == part)
        checks[f"{part}_matrix_keys_match_split_file"] = sorted(frame["tx_key"]) == declared

    usable_train, _ = model_rows(frozen["matrices"]["train"])
    logged = np.log1p(np.clip(usable_train[columns].to_numpy(dtype=np.float64), 0, None))
    std = logged.std(axis=0)
    refit = {"mean": logged.mean(axis=0), "std": np.where(std > 0, std, 1.0)}
    checks["scaler_refit_on_train_max_abs_diff"] = float(max(
        np.abs(refit[k] - np.asarray(ck["scaler"][k])).max() for k in ("mean", "std")))
    checks["scaler_checkpoint_equals_run_report"] = all(
        np.array_equal(np.asarray(ck["scaler"][k]), np.asarray(view_run["scaler"][k]))
        for k in ("mean", "std"))
    checks["constant_on_train_columns"] = [c for c, s in zip(columns, std) if s == 0]

    config = ck["config"]
    model = FT.FTTransformer(len(columns), d_token=config["d_token"],
                             n_blocks=config["n_blocks"], n_heads=config["n_heads"],
                             seed=config["seed"])
    fresh = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(ck["state_dict"])
    checks["parameter_count"] = {"recomputed": model.parameter_count(),
                                 "config": config["parameters"]}

    stored = pd.read_parquet(STORED_PREDICTIONS).set_index("tx_key")["score"]
    reproduced: dict[str, float] = {}
    for part, frame in frozen["matrices"].items():
        usable, _ = model_rows(frame)
        scores = np.asarray(FT.predict(model, model_input(usable, columns, ck["scaler"])))
        reproduced[part] = float(np.abs(scores - stored.loc[usable["tx_key"]].to_numpy()).max())
    checks["ft_scores_reproduced_max_abs_diff"] = reproduced
    checks["primary_csv_identical_to_view_csv"] = sha256_file(PRIMARY_CSV) == sha256_file(VIEW_CSV)

    rerun = torch.load(SEED_RERUN, map_location="cpu", weights_only=False)
    checks["seed_42_rerun_weights_max_abs_diff"] = float(max(
        (rerun["state_dict"][k] - v).abs().max() for k, v in ck["state_dict"].items()))
    checks["seed_42_rerun_same_config_and_columns"] = (
        rerun["config"] == ck["config"] and rerun["columns"] == ck["columns"])

    oov = [columns.index(c) for c in OOV_COLUMNS]
    trained = ck["state_dict"]["tokenizer_weight"]
    initial = fresh["tokenizer_weight"]
    ratio = (trained / initial).numpy()
    others = [i for i in range(len(columns)) if i not in oov]
    checks["oov_tokenizer_weights_vs_initialisation"] = {
        "max_abs_relative_change_oov_rows": float(np.abs(ratio[oov] - 1).max()),
        "median_abs_relative_change_other_rows": float(np.median(np.abs(ratio[others] - 1))),
    }

    exploit, key = frozen["roles"]["exploit"], frozen["roles"]["key_compromise"]
    key_positive = set(key[key == "positive"].index)
    checks["key_compromise_rows_by_partition"] = {
        p: int(sum(1 for k in key_positive if frozen["partitions"].get(k) == p))
        for p in ("train", "validation", "test")}
    for part, frame in frozen["matrices"].items():
        positives = set(frame.loc[frame["label"] == 1, "tx_key"])
        controls = set(frame.loc[frame["label"] == 0, "tx_key"])
        checks[f"{part}_labels_match_exploit_task"] = (
            positives <= set(exploit[exploit == "positive"].index)
            and controls <= set(exploit[exploit == "control"].index)
            and not positives & key_positive)

    must_hold = ["reported_model_is_tx_receipt_view", "column_order_recomputed_from_vocabulary",
                 "input_dimension_consistent", "vocabulary_fitted_on_training_keys",
                 "train_matrix_keys_match_split_file", "validation_matrix_keys_match_split_file",
                 "scaler_checkpoint_equals_run_report", "primary_csv_identical_to_view_csv",
                 "seed_42_rerun_same_config_and_columns", "train_labels_match_exploit_task",
                 "validation_labels_match_exploit_task"]
    failed = [name for name in must_hold if checks[name] is not True]
    if checks["scaler_refit_on_train_max_abs_diff"] > 1e-12:
        failed.append("scaler_refit_on_train_max_abs_diff")
    if max(reproduced.values()) > 1e-6:
        failed.append("ft_scores_reproduced_max_abs_diff")
    if checks["parameter_count"]["recomputed"] != checks["parameter_count"]["config"]:
        failed.append("parameter_count")
    checks["failed"] = failed
    return checks


# --- feature dictionary ------------------------------------------------------------

def feature_dictionary(frozen: dict[str, Any], signatures: dict[str, Any]) -> pd.DataFrame:
    ck = frozen["checkpoint"]
    columns: list[str] = list(ck["columns"])
    train, _ = model_rows(frozen["matrices"]["train"])
    validation, _ = model_rows(frozen["matrices"]["validation"])
    frequency = frozen["vocabulary"]["document_frequency"]
    min_df = frozen["view_run"]["selection"]["min_document_frequency"]
    rows = []
    for position, column in enumerate(columns, 1):
        named = name_token(column, signatures)
        namespace = column.split(":", 1)[0] if ":" in column else column
        hint = USAGE_NOTES.get(column) or USAGE_NOTES.get(named["signature"])
        signature_text = f" (`{named['signature']}`)" if named["signature"] else ""
        if namespace == "sel":
            meaning = (f"1 if the transaction's own top-level calldata starts with the 4-byte "
                       f"selector {named['raw_id']}{signature_text}, else 0. Only the outer "
                       "call is read: plain ETH transfers, contract creations and calls with "
                       "any other selector are 0, so at most one selector column is 1 per "
                       "transaction.")
            counted = "top-level calldata whose first four bytes equal this selector (0 or 1)"
            value_type = "binary 0/1"
        elif named["kind"].endswith("(LogNote-style)"):
            meaning = (f"Number of receipt logs whose first topic is {named['raw_id'][:10]} "
                       f"followed by 28 zero bytes: the selector of {named['signature'] or 'an unresolved function'} "
                       "placed in topic0 by an anonymous LogNote-style event (one log per "
                       "noted call, the pattern of MakerDAO's DSNote).")
            counted = "receipt logs with exactly this topic0, from any emitting contract"
            value_type = "count"
        elif namespace == "tpc0":
            meaning = (f"Number of logs in the transaction receipt whose first topic is "
                       f"{named['raw_id'][:10]}…{signature_text}. Logs from every contract that "
                       "emitted one during the transaction count, at any call depth; a "
                       "reverted transaction has no logs and counts 0.")
            counted = "receipt logs with exactly this topic0, from any emitting contract"
            value_type = "count"
        elif column == "oov_sel_count":
            meaning = ("1 if the top-level selector is one that no training row had, else 0. "
                       "Zero on every training row by construction, because the vocabulary "
                       "was fitted on those rows.")
            counted = "top-level selector tokens absent from the 690-token training vocabulary"
            value_type = "count (0 or 1 in this view)"
        elif column == "oov_tpc0_count":
            meaning = ("Number of receipt logs whose first topic no training row had. Zero on "
                       "every training row by construction.")
            counted = "receipt logs whose topic0 is absent from the 690-token training vocabulary"
            value_type = "count"
        else:
            meaning = ("1 if the top-level call targets a precompile address (0x01-0x11) not "
                       "seen in training. No training row made such a call, so this is zero "
                       "on every training row; it is also zero on every validation row.")
            counted = "top-level calls to a precompile address absent from the training vocabulary"
            value_type = "count (0 or 1 in this view)"
        if column in OOV_COLUMNS:
            selection_rule = ("always included; counts only tokens never seen in training "
                              "(tokens seen in 1-4 training rows are dropped, not counted here)")
        else:
            selection_rule = f"in >= {min_df} training rows (document frequency {frequency[column]})"
        mean, std = ck["scaler"]["mean"][position - 1], ck["scaler"]["std"][position - 1]
        transformation = (f"x -> (log1p(max(x, 0)) - {mean:.6g}) / {std:.6g}"
                          + ("  [std 0 on training rows; replaced by 1]" if column in OOV_COLUMNS else ""))
        train_values = train[column].astype(float)
        validation_values = validation[column].astype(float)
        rows.append({
            "position": position, "column": column, "kind": named["kind"],
            "raw_id": named["raw_id"], "readable_name": named["readable_name"],
            "short_name": named["short_name"],
            "signature": named["signature"], "signature_match": named["signature_match"],
            "usage_hint": hint[1] if hint else "",
            "usage_hint_short": hint[0] if hint else "",
            "meaning": meaning, "what_is_counted": counted,
            "source": SOURCE.get(namespace, SOURCE.get(column, "")),
            "value_type": value_type, "selection": selection_rule,
            "transformation": transformation, "scaler_mean": mean, "scaler_std": std,
            "train_rows_nonzero": int((train_values > 0).sum()),
            "train_attack_rows_nonzero": int(((train_values > 0) & (train["label"] == 1)).sum()),
            "train_control_rows_nonzero": int(((train_values > 0) & (train["label"] == 0)).sum()),
            "train_attack_incidents_nonzero": int(frozen["incidents"].loc[
                train.loc[(train_values > 0) & (train["label"] == 1), "tx_key"]].nunique()),
            "train_max_value": float(train_values.max()),
            "validation_rows_nonzero": int((validation_values > 0).sum()),
        })
    table = pd.DataFrame(rows)
    names = table["readable_name"]
    duplicated = names[names.duplicated(keep=False)].unique()
    for name in duplicated:   # same name, different parameter lists: show the signature
        index = table["readable_name"] == name
        table.loc[index, "readable_name"] = [
            f"Top-level {sig} call" if kind == "top-level selector"
            else f"LogNote {sig} logs" if kind.endswith("(LogNote-style)") else f"{sig} logs"
            for sig, kind in zip(table.loc[index, "signature"], table.loc[index, "kind"])]
    table["figure_label"] = [
        f"{short} ({hint})" if hint else readable
        for short, hint, readable in zip(table["short_name"], table["usage_hint_short"],
                                         table["readable_name"])]
    return table


# --- XGBoost and TreeSHAP ------------------------------------------------------------

def fit_xgboost(frozen: dict[str, Any]) -> dict[str, Any]:
    import xgboost as xgb
    from sklearn.metrics import average_precision_score, roc_auc_score

    ck = frozen["checkpoint"]
    columns: list[str] = list(ck["columns"])
    train, train_unusable = model_rows(frozen["matrices"]["train"])
    validation, validation_unusable = model_rows(frozen["matrices"]["validation"])
    x_train = model_input(train, columns, ck["scaler"])
    x_validation = model_input(validation, columns, ck["scaler"])
    y_train = train["label"].to_numpy(dtype=np.float64)
    y_validation = validation["label"].to_numpy(dtype=np.float64)
    names = [f"f{i:03d}" for i in range(len(columns))]
    positives, negatives = int(y_train.sum()), int(len(y_train) - y_train.sum())
    params = {**XGB_PARAMS, "scale_pos_weight": negatives / positives}
    dtrain = xgb.DMatrix(x_train, label=y_train, feature_names=names)
    dvalidation = xgb.DMatrix(x_validation, label=y_validation, feature_names=names)
    history: dict[str, Any] = {}
    booster = xgb.train(params, dtrain, num_boost_round=MAX_ROUNDS,
                        evals=[(dtrain, "train"), (dvalidation, "validation")],
                        early_stopping_rounds=EARLY_STOPPING_ROUNDS, evals_result=history,
                        verbose_eval=False)
    best = int(booster.best_iteration)
    window = (0, best + 1)
    margin = booster.predict(dvalidation, output_margin=True, iteration_range=window)
    score = booster.predict(dvalidation, iteration_range=window)
    contributions = booster.predict(dvalidation, pred_contribs=True, iteration_range=window)
    additivity = float(np.abs(contributions.sum(axis=1) - margin).max())
    kept = booster[0:best + 1]          # the trees early stopping kept
    used = kept.get_score(importance_type="weight")
    return {
        "booster": kept, "params": params, "best_iteration": best,
        "rounds_trained": int(booster.num_boosted_rounds()),
        "trees_kept": int(kept.num_boosted_rounds()),
        "validation_keys": validation["tx_key"].tolist(), "y_validation": y_validation,
        "margin": margin, "score": score, "shap": contributions[:, :-1],
        "base_value": float(contributions[0, -1]), "additivity_max_abs_error": additivity,
        "features_used_by_trees": len(used),
        "validation_average_precision": float(average_precision_score(y_validation, score)),
        "validation_roc_auc": float(roc_auc_score(y_validation, score)),
        "validation_aucpr_xgboost_metric": float(history["validation"]["aucpr"][best]),
        "counts": {
            "train": {"rows_used": len(train), "attacks": positives, "controls": negatives,
                      "unusable_rows_excluded": len(train_unusable)},
            "validation": {"rows_used": len(validation), "attacks": int(y_validation.sum()),
                           "controls": int(len(y_validation) - y_validation.sum()),
                           "unusable_rows_excluded": len(validation_unusable)},
        },
    }


def summarise(frozen: dict[str, Any], fitted: dict[str, Any], table: pd.DataFrame) -> pd.DataFrame:
    """Per-feature contribution summary over validation, with sparsity and correlation flags."""
    columns = list(frozen["checkpoint"]["columns"])
    train, _ = model_rows(frozen["matrices"]["train"])
    validation, _ = model_rows(frozen["matrices"]["validation"])
    raw_train = train[columns].to_numpy(dtype=np.float64)
    raw_validation = validation.set_index("tx_key").loc[fitted["validation_keys"], columns]
    raw_validation = raw_validation.to_numpy(dtype=np.float64)
    shap = fitted["shap"]
    labels = fitted["y_validation"]

    ranks = pd.DataFrame(raw_train).rank().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.corrcoef(ranks, rowvar=False)
    label_of = dict(zip(table["column"], table["figure_label"]))
    rows = []
    for j, column in enumerate(columns):
        values, contribution = raw_validation[:, j], shap[:, j]
        present = values > 0
        n_present, n_absent = int(present.sum()), int((~present).sum())
        delta = (float(contribution[present].mean() - contribution[~present].mean())
                 if n_present and n_absent else None)
        r = spearman(values, contribution)
        if np.abs(contribution).max() == 0:
            direction = "no contribution (feature not used by the trees)"
        elif np.ptp(contribution) < 1e-6:
            direction = ("constant on validation: the same shift for every row, so no effect "
                         "on the validation ranking")
        elif n_present == 0:
            direction = (f"not observable: zero on every validation row; being absent "
                         f"contributes {contribution.min():+.2f} to {contribution.max():+.2f}")
        elif n_present < DIRECTION_MIN_ROWS or n_absent < DIRECTION_MIN_ROWS:
            direction = (f"uncertain: nonzero in {n_present} of {len(values)} validation rows")
        elif delta is not None and r is not None and np.sign(delta) != np.sign(r):
            direction = "mixed"
        else:
            direction = "higher raises the score" if (delta or r or 0) > 0 else \
                        "higher lowers the score"
        partners = []
        if not np.isnan(rho[j]).all():
            for k in np.argsort(-np.abs(np.nan_to_num(rho[j]))):
                if k != j and not np.isnan(rho[j, k]) and abs(rho[j, k]) >= CORRELATION_FLAG:
                    partners.append(f"{label_of[columns[k]]} [{columns[k]}] rho={rho[j, k]:+.2f}")
        train_share = float((raw_train[:, j] > 0).mean())
        rows.append({
            "column": column, "mean_abs_shap": float(np.abs(contribution).mean()),
            "mean_shap": float(contribution.mean()),
            "mean_shap_when_nonzero": float(contribution[present].mean()) if n_present else None,
            "mean_shap_when_zero": float(contribution[~present].mean()) if n_absent else None,
            "spearman_value_vs_shap": r, "direction": direction,
            "validation_rows_nonzero": n_present,
            "validation_attack_rows_nonzero": int((present & (labels == 1)).sum()),
            "train_share_nonzero": train_share,
            "sparse": bool(n_present < SPARSE_MIN_VALIDATION_ROWS
                           or train_share < SPARSE_MIN_TRAIN_SHARE),
            "correlated_with": "; ".join(partners),
            "max_abs_rho_with_other_feature": (float(np.nanmax(np.abs(np.delete(rho[j], j))))
                                               if not np.isnan(np.delete(rho[j], j)).all()
                                               else None),
        })
    summary = pd.DataFrame(rows).merge(
        table[["column", "position", "figure_label", "readable_name", "kind", "raw_id",
               "signature", "signature_match", "usage_hint", "train_rows_nonzero",
               "train_attack_rows_nonzero", "train_attack_incidents_nonzero"]], on="column")
    summary["concentrated"] = (
        (summary["train_attack_rows_nonzero"] > 0)
        & (2 * summary["train_attack_rows_nonzero"] >= summary["train_rows_nonzero"])
        & (summary["train_attack_incidents_nonzero"] <= FEW_INCIDENTS))
    summary = summary.sort_values(["mean_abs_shap", "position"], ascending=[False, True])
    summary.insert(0, "rank", range(1, len(summary) + 1))
    return summary.reset_index(drop=True)


# --- figure ----------------------------------------------------------------------

TEXT, TEXT_SECONDARY, RULE, GRID = "#191919", "#666666", "#9c9c9c", "#ececec"
BAR = "#257de0"                 # the reference palette's first categorical blue
COLUMN_WIDTH_IN = 3.35          # one column of a two-column paper (ACM 3.33 in, IEEE 3.5 in)
FIGURE_HEIGHT_IN = 3.3
FIGURE_STEM = "xgboost_shap_bar"
#: Outputs earlier versions wrote; removed so the folder matches what this script makes.
RETIRED_FILES = ("xgboost_shap_beeswarm.pdf", "xgboost_shap_beeswarm.png", "architecture.md")
X_LABEL = "Mean absolute SHAP value (log-odds)"
LABEL_WRAP = 24                 # characters per label line when a name has no hint


def saved_contributions(frozen: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Top features by mean |SHAP|, recomputed from the saved per-transaction values.

    The saved booster is reloaded only to confirm those values. Nothing is refitted.
    """
    import xgboost as xgb

    columns = list(frozen["checkpoint"]["columns"])
    per_row = pd.read_csv(OUT / "shap_values_validation.csv")
    ranked = pd.read_csv(OUT / "shap_all_features.csv")
    names = pd.read_csv(OUT / "feature_dictionary.csv", keep_default_na=False)
    mean_abs = per_row[columns].abs().mean()
    order = sorted(columns, key=lambda c: (-mean_abs[c], columns.index(c)))
    top_columns = order[:TOP_K]
    if top_columns != ranked["column"].head(TOP_K).tolist():
        raise SystemExit("top features from shap_values_validation.csv disagree with "
                         "shap_all_features.csv")

    validation, _ = model_rows(frozen["matrices"]["validation"])
    validation = validation.set_index("tx_key").loc[per_row["tx_key"]].reset_index()
    booster = xgb.Booster()
    booster.load_model(OUT / "xgboost_diagnostic.json")
    matrix = xgb.DMatrix(model_input(validation, columns, frozen["checkpoint"]["scaler"]),
                         feature_names=[f"f{i:03d}" for i in range(len(columns))])
    contributions = booster.predict(matrix, pred_contribs=True)
    checks = {
        "rows": int(len(per_row)), "attacks": int(per_row["label"].sum()),
        "values_source": rel(OUT / "shap_values_validation.csv"),
        "mean_abs_shap_vs_shap_all_features_max_abs_diff": float(
            (mean_abs[columns] - ranked.set_index("column")["mean_abs_shap"][columns]).abs().max()),
        "saved_booster_reproduces_saved_shap_max_abs_diff": float(
            np.abs(contributions[:, :-1] - per_row[columns].to_numpy()).max()),
        "saved_booster_reproduces_saved_scores_max_abs_diff": float(
            np.abs(booster.predict(matrix) - per_row["xgboost_attack_score"].to_numpy()).max()),
        "saved_booster_trees": int(booster.num_boosted_rounds()),
    }
    if (checks["saved_booster_reproduces_saved_shap_max_abs_diff"] > 1e-5
            or checks["saved_booster_reproduces_saved_scores_max_abs_diff"] > 1e-6
            or checks["mean_abs_shap_vs_shap_all_features_max_abs_diff"] > 1e-6):
        raise SystemExit(f"saved model, values and summary disagree: {checks}")
    top = (pd.DataFrame({"column": top_columns, "mean_abs_shap": mean_abs[top_columns].to_numpy()})
           .merge(names[["column", "short_name", "usage_hint_short", "raw_id"]], on="column"))
    return top, checks


def label_lines(name: str, hint: str) -> tuple[str, str]:
    """Two short lines: the feature, then its protocol hint (or the rest of a long name)."""
    if hint:
        return name, f"({hint})"
    if len(name) <= LABEL_WRAP:
        return name, ""
    head, _, tail = name.rpartition(" ")
    return head, tail


def draw_figure(top: pd.DataFrame, checks: dict[str, Any]) -> list[Path]:
    """Horizontal bars of mean |SHAP|, largest at the top, sized for one paper column."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from matplotlib.transforms import blended_transform_factory, offset_copy

    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.edgecolor": RULE, "axes.labelcolor": TEXT,
                         "figure.facecolor": "white", "axes.facecolor": "white",
                         "savefig.facecolor": "white"})
    width, height = COLUMN_WIDTH_IN, FIGURE_HEIGHT_IN
    fig = plt.figure(figsize=(width, height), dpi=600)   # lay out at the PNG resolution
    ax = fig.add_axes((0.5, 0.15, 0.45, 0.7))        # placed properly once labels are measured
    values = top["mean_abs_shap"].to_numpy()
    rows = np.arange(len(top))[::-1]                  # rank 1 at the top
    ax.barh(rows, values, height=0.62, color=BAR, zorder=2)
    value_texts = [ax.text(value + values.max() * 0.015, row, f"{value:.2f}", va="center",
                           ha="left", fontsize=6.5, color=TEXT)
                   for row, value in zip(rows, values)]
    # end the axis on a tick, leaving room for the largest bar's value label
    locator = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10])
    room = values.max() * 1.17
    ticks = locator.tick_values(0, room)
    ax.set_xlim(0, float(ticks[ticks >= room][0]) if (ticks >= room).any() else room)
    ax.set_ylim(-0.6, len(top) - 0.4)
    ax.set_yticks([])
    ax.xaxis.set_major_locator(locator)
    ax.tick_params(axis="x", length=2, width=0.5, labelsize=6.5, colors=TEXT_SECONDARY, pad=2)
    ax.grid(axis="x", color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.set_xlabel(X_LABEL, fontsize=7, color=TEXT, labelpad=3)

    # Feature names right-aligned against the bars: name in text ink, hint in secondary ink.
    anchor = offset_copy(blended_transform_factory(ax.transAxes, ax.transData), fig=fig,
                         x=-4, y=0, units="points")
    texts = []
    for row, item in zip(rows, top.itertuples()):
        first, second = label_lines(item.short_name, item.usage_hint_short)
        if second:
            texts.append(ax.text(0, row + 0.2, first, transform=anchor, ha="right", va="center",
                                 fontsize=7, color=TEXT))
            texts.append(ax.text(0, row - 0.24, second, transform=anchor, ha="right",
                                 va="center", fontsize=6.3, color=TEXT_SECONDARY))
        else:
            texts.append(ax.text(0, row, first, transform=anchor, ha="right", va="center",
                                 fontsize=7, color=TEXT))
    # one header, centred on the page; the counts go in brackets on its second line
    title = fig.text(0.5, 1 - 0.04 / height,
                     f"{FIGURE_TITLE}\n({checks['rows']} validation transactions with "
                     f"{checks['attacks']} exploits)",
                     fontsize=8, color=TEXT, ha="center", va="top", linespacing=1.3)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bottom, top_margin, margin = 0.36, 0.44, 0.08

    def place(left_in: float, axes_in: float) -> None:
        ax.set_position((left_in / width, bottom / height, axes_in / width,
                         (height - bottom - top_margin) / height))
        ax.xaxis.label.set_x((width / 2 - left_in) / axes_in)   # centred on the page
        fig.canvas.draw()

    # First pass: names against the left margin, the axis out to the right margin.
    label_in = max(t.get_window_extent(renderer).width for t in texts) / fig.dpi
    left = margin + label_in + 4 / 72
    axes_in = width - left - margin
    place(left, axes_in)
    # Second pass: shift the whole block so its left and right margins are equal.
    boxes = [a.get_window_extent(renderer)
             for a in [*texts, *value_texts, *ax.get_xticklabels(), ax.spines["bottom"]]]
    ink_left = min(b.x0 for b in boxes) - fig.bbox.x0
    ink_right = fig.bbox.x1 - max(b.x1 for b in boxes)
    place(left - (ink_left - ink_right) / 2 / fig.dpi, axes_in)
    centre = fig.bbox.x0 + fig.bbox.width / 2
    for item in (title, ax.xaxis.label):
        box = item.get_window_extent(renderer)
        if abs((box.x0 + box.x1) / 2 - centre) > 1:
            raise SystemExit(f"{item.get_text()!r} is not centred")
    page = fig.bbox
    for item in [*texts, title, ax.xaxis.label, *ax.get_xticklabels()]:
        box = item.get_window_extent(renderer)
        if box.x0 < page.x0 + 1 or box.x1 > page.x1 - 1 or box.y0 < page.y0 + 1:
            raise SystemExit(f"figure text runs off the page: {item.get_text()!r}")
    written = []
    # exact physical size (no tight bbox) so 7 pt stays 7 pt at column width;
    # no creation date in the PDF, so a rerun is byte-identical
    for suffix, extra in (("pdf", {"metadata": {"CreationDate": None}}),
                          ("png", {"dpi": 600})):
        path = OUT / f"{FIGURE_STEM}.{suffix}"
        fig.savefig(path, **extra)
        written.append(path)
    plt.close(fig)
    return written


def figure_manifest(files: list[Path], checks: dict[str, Any]) -> dict[str, Any]:
    return {"title": FIGURE_TITLE, "type": "horizontal bar chart, largest bar at the top",
            "x_label": X_LABEL, "files": [rel(p) for p in files],
            "values": (f"mean |SHAP| of each feature over the {checks['rows']} validation "
                       f"transactions in {checks['values_source']}"),
            "size_inches": [COLUMN_WIDTH_IN, FIGURE_HEIGHT_IN], "checks": checks}


def cmd_figure(_args: argparse.Namespace) -> int:
    """Redraw the figure from the saved SHAP values and the saved model; no refitting."""
    before = protected_hashes()
    frozen = load_frozen()
    top, checks = saved_contributions(frozen)
    files = draw_figure(top, checks)
    for name in RETIRED_FILES:
        (OUT / name).unlink(missing_ok=True)
    manifest_path = OUT / "run.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["figure"] = figure_manifest(files, checks)
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True, default=str) + "\n")
    if protected_hashes() != before:
        raise SystemExit("protected artifacts changed")
    print(json.dumps({"files": [rel(p) for p in files], "checks": checks,
                      "bars": top[["short_name", "mean_abs_shap"]].round(3).to_dict("records")},
                     indent=1))
    return 0


# --- documents ---------------------------------------------------------------------

def short_id(item: Any) -> str:
    raw = item.raw_id if isinstance(item.raw_id, str) and item.raw_id else item.column
    return raw if len(raw) <= 12 else raw[:10] + "…"


def signed(value: Any) -> str:
    return "n/a" if value is None or pd.isna(value) else f"{value:+.2f}"


def results_note(fitted: dict[str, Any], summary: pd.DataFrame, frozen: dict[str, Any],
                 checks: dict[str, Any]) -> str:
    """Fill templates/ft_feature_audit_note.md from the computed table."""
    counts = fitted["counts"]
    top = [item._asdict() | {"short_id": short_id(item),
                             "partners": re.sub(r" \[[^\]]*\]", "", item.correlated_with)}
           for item in summary.head(TOP_K).itertuples()]
    return render(
        "ft_feature_audit_note.md", counts=counts, fitted=fitted, top=top,
        raised=[i["figure_label"] for i in top if i["direction"].startswith("higher raises")],
        lowered=[i["figure_label"] for i in top if i["direction"].startswith("higher lowers")],
        unreadable=[(i["figure_label"], i["direction"].split(":")[0]) for i in top
                    if not i["direction"].startswith("higher")],
        prevalence=counts["validation"]["attacks"] / counts["validation"]["rows_used"],
        ft_average_precision=frozen["view_run"]["training"]["validation_ap"],
        key_compromise=checks["key_compromise_rows_by_partition"],
        unused=int((summary["mean_abs_shap"] == 0).sum()),
        sparse_columns=int((summary["train_share_nonzero"] < SPARSE_MIN_TRAIN_SHARE).sum()),
        score_units=SCORE_UNITS, correlation_flag=CORRELATION_FLAG, command=COMMAND,
        signed=signed)


# --- run -----------------------------------------------------------------------------

def cmd_run(_args: argparse.Namespace) -> int:
    import matplotlib
    import sklearn
    import torch
    import xgboost

    before = protected_hashes()
    OUT.mkdir(parents=True, exist_ok=True)
    signatures = json.loads(SIGNATURES.read_text())
    frozen = load_frozen()
    checks = verify(frozen)
    if checks["failed"]:
        print(json.dumps({k: v for k, v in checks.items()}, indent=1, default=str))
        raise SystemExit(f"verification failed: {checks['failed']}")

    table = feature_dictionary(frozen, signatures)
    table.to_csv(OUT / "feature_dictionary.csv", index=False)

    fitted = fit_xgboost(frozen)
    if fitted["additivity_max_abs_error"] > 1e-3:
        raise SystemExit(f"TreeSHAP values do not sum to the margin "
                         f"({fitted['additivity_max_abs_error']})")
    fitted["booster"].save_model(OUT / "xgboost_diagnostic.json")
    summary = summarise(frozen, fitted, table)
    summary.to_csv(OUT / "shap_all_features.csv", index=False)
    summary.head(TOP_K).to_csv(OUT / "shap_top10.csv", index=False)
    columns = list(frozen["checkpoint"]["columns"])
    per_row = pd.DataFrame(fitted["shap"], columns=columns)
    per_row.insert(0, "xgboost_attack_score", fitted["score"])
    per_row.insert(0, "xgboost_margin", fitted["margin"])
    per_row.insert(0, "label", fitted["y_validation"].astype(int))
    per_row.insert(0, "tx_key", fitted["validation_keys"])
    per_row["base_value"] = fitted["base_value"]
    per_row.to_csv(OUT / "shap_values_validation.csv", index=False)
    top, figure_checks = saved_contributions(frozen)
    figures = draw_figure(top, figure_checks)
    for name in RETIRED_FILES:
        (OUT / name).unlink(missing_ok=True)
    (OUT / "results_note.md").write_text(results_note(fitted, summary, frozen, checks))

    after = protected_hashes()
    if after != before:
        changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
        raise SystemExit(f"protected artifacts changed: {changed}")
    manifest = {
        "command": COMMAND,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "xgboost": xgboost.__version__,
                     "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__,
                     "torch": torch.__version__},
        "frozen_model": REPORTED_MODEL, "checkpoint": rel(CHECKPOINT),
        "checks": checks,
        "xgboost": {"params": fitted["params"], "max_rounds": MAX_ROUNDS,
                    "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
                    "early_stopping_metric": "aucpr on validation",
                    "best_iteration": fitted["best_iteration"],
                    "rounds_trained": fitted["rounds_trained"],
                    "trees_kept": fitted["trees_kept"],
                    "features_used_by_trees": fitted["features_used_by_trees"],
                    "input": "the FT-Transformer's own 124 columns after its training-fitted "
                             "log1p + standardisation"},
        "counts": fitted["counts"],
        "validation": {"average_precision": fitted["validation_average_precision"],
                       "roc_auc": fitted["validation_roc_auc"],
                       "aucpr_xgboost_metric": fitted["validation_aucpr_xgboost_metric"],
                       "attack_prevalence": fitted["counts"]["validation"]["attacks"]
                       / fitted["counts"]["validation"]["rows_used"],
                       "ft_transformer_average_precision":
                           frozen["view_run"]["training"]["validation_ap"]},
        "shap": {"method": "TreeSHAP (xgboost Booster.predict pred_contribs=True)",
                 "units": SCORE_UNITS, "rows": "validation", "base_value": fitted["base_value"],
                 "additivity_max_abs_error": fitted["additivity_max_abs_error"],
                 "top_k": TOP_K, "ranking": "mean absolute SHAP over validation rows"},
        "figure": figure_manifest(figures, figure_checks),
        "signatures": {"file": rel(SIGNATURES), "retrieved": signatures.get("retrieved"),
                       "rule": "a name is used only when Keccak-256 of the text signature "
                               "reproduces the token's bytes"},
        "test_partition": "not opened",
        "protected_artifacts_unchanged": True,
        "protected_artifact_sha256": after,
    }
    (OUT / "run.json").write_text(json.dumps(manifest, indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps({"out": rel(OUT), "validation_average_precision":
                      round(fitted["validation_average_precision"], 4),
                      "prevalence": round(manifest["validation"]["attack_prevalence"], 4),
                      "best_iteration": fitted["best_iteration"],
                      "top10": summary.head(TOP_K)[["figure_label", "mean_abs_shap",
                                                    "direction"]].to_dict("records")},
                     indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("names", help="fetch candidate signatures (network)").set_defaults(func=cmd_names)
    sub.add_parser("run", help="audit, fit XGBoost, explain, draw").set_defaults(func=cmd_run)
    sub.add_parser("figure", help="redraw the figure from the saved SHAP values and model "
                                  "(no refitting)").set_defaults(func=cmd_figure)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
