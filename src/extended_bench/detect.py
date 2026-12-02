"""The detector interface: one contract for every method, on every pool.

A detector is handed normalised transaction records and returns one
`PredictionRow` per record - a continuous score, or a stated reason it could
not score. It never sees a label, a pool role or an incident note, and it never
touches the collector or the metrics: `run_detectors` is the only caller, and
what it returns goes to `extended_bench.evaluate` (labelled pools) or `extended_bench.rank`
(unlabelled pools) unchanged.

To add a detector, subclass `Detector` in a file of your own and name it on the
command line as `path/to/file.py:ClassName`. Nothing in this package is edited:

    class MyDetector(Detector):
        name = "my_detector"
        version = "v1"
        requires = (INPUT_RECEIPT, INPUT_LOGS)
        score_direction = HIGHER_IS_ATTACK

        def score_one(self, tx, ctx):
            if tx.receipt_status != 1:
                raise Unsupported("the transaction reverted")
            return float(len(tx.logs))

See `examples/detectors/transfer_fanout.py` for a complete one.
"""
from __future__ import annotations

import importlib
import importlib.util
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from .errors import ExtendedBenchError
from .models import (PredictionRow, STATUS_FAILED, STATUS_SCORED, STATUS_UNSUPPORTED)
from .trace_model import NormalizedTx, TREE_UNAVAILABLE

HIGHER_IS_ATTACK = "higher_is_attack"
LOWER_IS_ATTACK = "lower_is_attack"

#: What a detector may declare it needs. `run_detectors` checks each record for
#: these before the detector is called, and reports a record that lacks one as
#: `unsupported_input` with the reason below.
INPUT_ENVELOPE = "envelope"      # from, to, value, calldata
INPUT_RECEIPT = "receipt"        # a receipt with a status
INPUT_LOGS = "logs"              # the receipt's event logs
INPUT_CALL_TREE = "call_tree"    # internal call frames
INPUTS = (INPUT_ENVELOPE, INPUT_RECEIPT, INPUT_LOGS, INPUT_CALL_TREE)

Record = tuple[str, NormalizedTx | None]


class Unsupported(Exception):
    """Raise from `score_one` when this transaction cannot be scored; the message
    becomes the row's note and the row stays in the denominator."""


def missing_input(tx: NormalizedTx | None, requires: Iterable[str]) -> str | None:
    """Why `tx` lacks one of the declared inputs, or None when it has them all."""
    if tx is None:
        return "no normalised record was built for this transaction"
    for name in requires:
        if name == INPUT_ENVELOPE and tx.input_hex is None and tx.to_address is None \
                and not tx.is_contract_creation:
            return "required input missing: envelope"
        if name == INPUT_RECEIPT and tx.receipt_status is None:
            return f"required input missing: receipt ({tx.receipt_status_source})"
        if name == INPUT_LOGS and not tx.logs_available:
            return "required input missing: logs"
        if name == INPUT_CALL_TREE and (not tx.frames
                                        or tx.call_tree_status == TREE_UNAVAILABLE):
            return f"required input missing: call_tree ({tx.call_tree_status})"
        if name not in INPUTS:
            raise ExtendedBenchError(f"unknown required input {name!r}; choose from {list(INPUTS)}")
    return None


@dataclass
class RunContext:
    """Everything a detector is told about the run. No labels, no pool roles."""
    root: Path
    chain_id: int
    partition: str
    work_dir: Path
    seed: int = 42
    #: Rows of detectors that already ran in this call, for a derived detector.
    results: dict[str, list[PredictionRow]] = field(default_factory=dict)


class Detector:
    """Subclass, set the class attributes, implement `score_one` (or `score`)."""
    name: str = ""
    version: str = ""
    score_direction: str = HIGHER_IS_ATTACK
    #: Inputs each record must have; checked by `run_detectors`.
    requires: tuple[str, ...] = ()
    #: Another detector whose rows this one is computed from (run first).
    derives_from: str | None = None
    #: True only for adapters that report their own unsupported rows, with their
    #: own reasons; `requires` is then documentation and is not enforced twice.
    reports_own_unsupported: bool = False

    def score_one(self, tx: NormalizedTx, ctx: RunContext) -> float:
        raise NotImplementedError(f"{type(self).__name__} implements neither score_one nor score")

    def score(self, records: Sequence[Record], ctx: RunContext) -> list[PredictionRow]:
        """Default: one transaction at a time through `score_one`."""
        rows = []
        for key, tx in records:
            try:
                rows.append(self.scored(key, self.score_one(tx, ctx), ctx))
            except Unsupported as reason:
                rows.append(self.unsupported(key, str(reason), ctx))
        return rows

    def frozen_threshold(self, ctx: RunContext) -> float | None:
        """An operating point fixed before this pool was seen, if one exists."""
        return None

    def describe(self, ctx: RunContext) -> dict[str, Any]:
        """Artifact identifiers for the run record."""
        return {"version": self.version}

    # helpers for subclasses
    def scored(self, tx_key: str, score: float, ctx: RunContext, **extra: Any) -> PredictionRow:
        return PredictionRow(tx_key=tx_key, model=self.name, version=self.version,
                             split=ctx.partition, status=STATUS_SCORED, score=float(score),
                             score_direction=self.score_direction, extra=dict(extra))

    def unsupported(self, tx_key: str, reason: str, ctx: RunContext) -> PredictionRow:
        return PredictionRow(tx_key=tx_key, model=self.name, version=self.version,
                             split=ctx.partition, status=STATUS_UNSUPPORTED,
                             score_direction=self.score_direction, note=reason)

    def declaration(self) -> dict[str, Any]:
        return {"name": self.name, "version": self.version,
                "score_direction": self.score_direction, "requires": list(self.requires),
                "derives_from": self.derives_from,
                "implemented_in": f"{type(self).__module__}:{type(self).__name__}"}


# --------------------------------------------------------------------------- #
# the reference detectors, scoring from the primary run's saved artifacts
# --------------------------------------------------------------------------- #

class FTTransformerDetector(Detector):
    name = "ft_transformer"
    version = "project-impl-fttransformer+tx-receipt"
    requires = (INPUT_ENVELOPE, INPUT_RECEIPT, INPUT_LOGS)
    reports_own_unsupported = True

    def score(self, records, ctx):
        from .models import frozen as F
        self._checkpoint = F.ft_checkpoint(ctx.root)
        self._rows = F.ft_rows(records, vocab_tokens=F.ft_vocabulary(ctx.root),
                               checkpoint=self._checkpoint, partition=ctx.partition)
        return self._rows

    def frozen_threshold(self, ctx):
        from .models import frozen as F
        return F.frozen_thresholds(ctx.root)[self.name]["threshold"]

    def describe(self, ctx):
        from .models import frozen as F
        checkpoint = self._checkpoint
        path = F.detector_dir(ctx.root) / F.FT_CHECKPOINT
        vocabulary = F.features_dir(ctx.root) / "vocab_temporal.json"
        return {"version": self.version, "checkpoint": str(path),
                "checkpoint_sha256": F.file_digest(path),
                "feature_view": "tx-receipt", "features": len(checkpoint["columns"]),
                "vocabulary": str(vocabulary), "vocabulary_sha256": F.file_digest(vocabulary),
                "transform": checkpoint["scaler"]["transform"],
                "transform_fitted_on": checkpoint["scaler"]["fitted_on"],
                "config": checkpoint["config"]}


class DeFiGuardDetector(Detector):
    name = "defiguard"
    version = "paper-reimpl-gnn-3feat"
    requires = (INPUT_ENVELOPE, INPUT_RECEIPT, INPUT_CALL_TREE)
    reports_own_unsupported = True

    def score(self, records, ctx):
        from .models import frozen as F
        self._checkpoint = F.defiguard_checkpoint(ctx.root)
        rows, self._excluded = F.defiguard_rows(records, checkpoint=self._checkpoint,
                                                partition=ctx.partition)
        return rows

    def frozen_threshold(self, ctx):
        from .models import frozen as F
        return F.frozen_thresholds(ctx.root)[self.name]["threshold"]

    def describe(self, ctx):
        from collections import Counter

        from .models import frozen as F
        checkpoint = self._checkpoint
        path = F.detector_dir(ctx.root) / F.DEFIGUARD_CHECKPOINT
        reasons = Counter(str(e.reason) for e in self._excluded)
        return {"version": self.version, "checkpoint": str(path),
                "checkpoint_sha256": F.file_digest(path),
                "node_features": checkpoint["scaler"]["node_features"],
                "graph_features": checkpoint["scaler"]["graph_features"],
                "omitted_node_features": ["node_type"],
                "standardisation_fitted_on": checkpoint["scaler"]["fitted_on"],
                "config": checkpoint["config"],
                "excluded_reasons": {reason: int(count)
                                     for reason, count in reasons.most_common()}}


class BlockScanDetector(Detector):
    name = "blockscan"
    version = "pinned-rope-roberta-mlm"
    requires = (INPUT_ENVELOPE, INPUT_CALL_TREE)
    reports_own_unsupported = True

    def score(self, records, ctx):
        from .models import frozen as F
        rows, self._run = F.blockscan_rows(ctx.root, ctx.chain_id, records,
                                           partition=ctx.partition, work=ctx.work_dir,
                                           seed=ctx.seed)
        return rows

    def frozen_threshold(self, ctx):
        from .models import frozen as F
        return F.frozen_thresholds(ctx.root)[self.name]["threshold"]

    def describe(self, ctx):
        return {"version": self.version, **self._run}


class LengthBaseline(Detector):
    """BlockScan's masked-token count: trace length, no model. Rank only."""
    name = "length_baseline"
    version = "masked_tokens"
    derives_from = "blockscan"
    reports_own_unsupported = True

    def score(self, records, ctx):
        from .models import frozen as F
        if "blockscan" not in ctx.results:
            raise ExtendedBenchError("the length baseline is BlockScan's masked-token count; run "
                                     "blockscan in the same call")
        return F.length_rows(ctx.results["blockscan"], partition=ctx.partition)

    def describe(self, ctx):
        return {"version": self.version,
                "signal": "the masked-token count of BlockScan's own padded sequence",
                "threshold": None,
                "threshold_note": "no frozen operating point exists for this signal: rank only"}


BUILTIN: dict[str, type[Detector]] = {
    "blockscan": BlockScanDetector, "defiguard": DeFiGuardDetector,
    "ft_transformer": FTTransformerDetector, "length_baseline": LengthBaseline}
#: The order the reference run uses; the artifacts were written in it.
REFERENCE_ORDER = ("ft_transformer", "defiguard", "blockscan", "length_baseline")


def load_detector(spec: str, *, root: Path | None = None) -> Detector:
    """A built-in name, `path/to/file.py:ClassName`, or `package.module:ClassName`."""
    if spec in BUILTIN:
        return BUILTIN[spec]()
    if ":" not in spec:
        raise ExtendedBenchError(f"unknown detector {spec!r}. Built in: {sorted(BUILTIN)}; or give "
                                 "`path/to/file.py:ClassName`")
    location, class_name = spec.rsplit(":", 1)
    if location.endswith(".py"):
        path = Path(location)
        if not path.is_absolute() and root is not None and not path.is_file():
            path = Path(root) / path
        if not path.is_file():
            raise ExtendedBenchError(f"no detector file at {path}")
        module_spec = importlib.util.spec_from_file_location(f"extended_bench_external_{path.stem}",
                                                             path)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        try:
            module = importlib.import_module(location)
        except ImportError as exc:
            raise ExtendedBenchError(f"{spec}: cannot import {location!r} ({exc})") from exc
    cls = getattr(module, class_name, None)
    if cls is None or not (isinstance(cls, type) and issubclass(cls, Detector)):
        raise ExtendedBenchError(
            f"{spec}: {class_name} is not an extended_bench.detect.Detector subclass")
    detector = cls()
    if not detector.name or not detector.version:
        raise ExtendedBenchError(f"{spec}: a detector must set `name` and `version`")
    if detector.name in BUILTIN:
        raise ExtendedBenchError(
            f"{spec}: the name {detector.name!r} belongs to a reference detector")
    if detector.score_direction not in (HIGHER_IS_ATTACK, LOWER_IS_ATTACK):
        raise ExtendedBenchError(f"{spec}: score_direction must be {HIGHER_IS_ATTACK!r} or "
                                 f"{LOWER_IS_ATTACK!r}")
    return detector


def _ordered(detectors: Sequence[Detector]) -> list[Detector]:
    names = {d.name for d in detectors}
    out, seen = [], set()
    for d in detectors:
        if d.name in seen:
            raise ExtendedBenchError(f"detector {d.name!r} was named twice")
        if d.derives_from and d.derives_from not in names:
            raise ExtendedBenchError(f"{d.name} is computed from {d.derives_from}; name both")
        seen.add(d.name)
    for d in detectors:                                # sources before what derives from them
        if not d.derives_from:
            out.append(d)
    out += [d for d in detectors if d.derives_from]
    return out


def run_detectors(detectors: Sequence[Detector], records: Sequence[Record], ctx: RunContext
                  ) -> tuple[list[PredictionRow], dict[str, dict[str, Any]]]:
    """Every detector over the same records. One row per detector per record, always.

    A record a detector cannot use is a row with a reason, never a gap: a missing
    declared input, an `Unsupported` raised by the detector, a non-finite score
    and a record the detector silently skipped are all recorded as such.
    """
    keys = [key for key, _ in records]
    if len(set(keys)) != len(keys):
        raise ExtendedBenchError("the same transaction appears twice in the records")
    all_rows: list[PredictionRow] = []
    described: dict[str, dict[str, Any]] = {}
    for detector in _ordered(detectors):
        if detector.reports_own_unsupported:
            usable, withheld = list(records), []
        else:
            usable, withheld = [], []
            for key, tx in records:
                reason = missing_input(tx, detector.requires)
                if reason is None:
                    usable.append((key, tx))
                else:
                    withheld.append(detector.unsupported(key, reason, ctx))
        returned = list(detector.score(usable, ctx)) if usable or detector.derives_from else []
        rows, answered = [], set()
        allowed = set(keys) if detector.reports_own_unsupported else {k for k, _ in usable}
        for row in returned:
            if row.tx_key not in allowed or row.tx_key in answered:
                raise ExtendedBenchError(f"{detector.name} returned an unexpected or repeated row "
                                         f"for {row.tx_key}")
            answered.add(row.tx_key)
            if row.model != detector.name or row.version != detector.version:
                raise ExtendedBenchError(f"{detector.name} returned a row labelled "
                                         f"{row.model}@{row.version}")
            if row.status == STATUS_SCORED and (row.score is None
                                                or not math.isfinite(float(row.score))):
                row = PredictionRow(tx_key=row.tx_key, model=row.model, version=row.version,
                                    split=row.split, status=STATUS_FAILED,
                                    score_direction=row.score_direction,
                                    note=f"the detector returned a non-finite score "
                                         f"({row.score!r})")
            rows.append(row)
        silent = [k for k in keys if k not in answered
                  and k not in {w.tx_key for w in withheld}]
        rows += withheld
        rows += [PredictionRow(tx_key=k, model=detector.name, version=detector.version,
                               split=ctx.partition, status=STATUS_FAILED,
                               score_direction=detector.score_direction,
                               note="the detector returned no row for this transaction")
                 for k in silent]
        ctx.results[detector.name] = rows
        all_rows += rows
        info = dict(detector.describe(ctx))
        info["scored"] = sum(1 for r in rows if r.status == STATUS_SCORED)
        if detector.name != "length_baseline":
            info["not_scored"] = sum(1 for r in rows if r.status != STATUS_SCORED)
        info["declaration"] = detector.declaration()
        described[detector.name] = info
    return all_rows, described


def reference_run(root: Path, chain_id: int, records: Sequence[Record], *, partition: str,
                  work: Path, seed: int) -> tuple[list[PredictionRow], dict[str, Any]]:
    """The three reference detectors and the length baseline, in the order and with
    the run record the primary case studies were written with."""
    ctx = RunContext(root=Path(root), chain_id=chain_id, partition=partition,
                     work_dir=Path(work), seed=seed)
    detectors = [BUILTIN[name]() for name in REFERENCE_ORDER]
    _rows, described = run_detectors(detectors, records, ctx)
    rows = [row for name in REFERENCE_ORDER for row in ctx.results[name]]
    models = {}
    for name in REFERENCE_ORDER:
        info = dict(described[name])
        info.pop("declaration")
        models[name] = info
    return rows, models
