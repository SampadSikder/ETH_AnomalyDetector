"""The detector interface: one row per detector per transaction, whatever the detector does."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from extended_bench import detect as D
from extended_bench import rank as R
from extended_bench import warehouse as W
from extended_bench import window as S
from extended_bench.cache import CacheStore
from extended_bench.errors import ExtendedBenchError
from extended_bench.trace_model import NormalizedTx, ReceiptLog

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = "examples/detectors/transfer_fanout.py:TransferFanout"
TRANSFER = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"


def tx(n: int, *, status=1, logs=0, logs_available=True, value=0):
    h = "0x" + f"{n:064x}"
    record = NormalizedTx(chain_id=1, tx_hash=h, from_address="0x" + "aa" * 20,
                          to_address="0x" + "bb" * 20, value_wei=value, input_hex="0x",
                          receipt_status=status, receipt_status_source="ok",
                          logs_available=logs_available,
                          logs=[ReceiptLog(log_index=i, address="0x" + "cc" * 20,
                                           topics=[TRANSFER, "0x" + "00" * 32,
                                                   "0x" + f"{i + 1:064x}"])
                                for i in range(logs)])
    return f"1:{h}", record


def ctx(tmp_path):
    return D.RunContext(root=ROOT, chain_id=1, partition="test", work_dir=tmp_path)


def test_an_external_detector_loads_from_a_file_and_declares_what_it_needs():
    detector = D.load_detector(EXAMPLE, root=ROOT)
    declared = detector.declaration()
    assert declared["name"] == "transfer_fanout"
    assert declared["requires"] == ["envelope", "receipt", "logs"]
    assert declared["score_direction"] == D.HIGHER_IS_ATTACK


def test_every_record_gets_a_row_and_an_unsupported_one_keeps_its_reason(tmp_path):
    records = [tx(1, logs=3), tx(2, logs_available=False), tx(3, status=0, logs=1),
               ("1:0x" + "09" * 32, None), tx(5, logs=1, value=7)]
    rows, described = D.run_detectors([D.load_detector(EXAMPLE, root=ROOT)], records,
                                      ctx(tmp_path))
    by_key = {r.tx_key: r for r in rows}
    assert len(rows) == len(records) == len(by_key)
    assert by_key[records[0][0]].score == 3.0 and by_key[records[4][0]].score == 2.0
    assert by_key[records[1][0]].status == "unsupported_input"
    assert "logs" in by_key[records[1][0]].note
    assert "reverted" in by_key[records[2][0]].note          # the detector's own reason
    assert "no normalised record" in by_key[records[3][0]].note
    assert described["transfer_fanout"]["scored"] == 2
    assert described["transfer_fanout"]["not_scored"] == 3


def test_a_detector_cannot_drop_a_transaction_or_return_a_non_finite_score(tmp_path):
    class Careless(D.Detector):
        name, version = "careless", "v0"

        def score(self, records, ctx):
            return [self.scored(records[0][0], float("nan"), ctx)]      # and skips the rest

    records = [tx(1), tx(2)]
    rows, _ = D.run_detectors([Careless()], records, ctx(tmp_path))
    assert [r.status for r in rows] == ["failed", "failed"]
    assert "non-finite" in rows[0].note and "returned no row" in rows[1].note


def test_a_detector_cannot_answer_for_another_detector_or_twice(tmp_path):
    class Impostor(D.Detector):
        name, version = "impostor", "v0"

        def score(self, records, ctx):
            row = self.scored(records[0][0], 1.0, ctx)
            row.model = "defiguard"
            return [row]

    with pytest.raises(ExtendedBenchError):
        D.run_detectors([Impostor()], [tx(1)], ctx(tmp_path))
    with pytest.raises(ExtendedBenchError):
        D.load_detector("blockscan:Nope")
    with pytest.raises(ExtendedBenchError):
        D.run_detectors([D.LengthBaseline()], [tx(1)], ctx(tmp_path))   # needs blockscan


def test_unlabelled_summary_orients_scores_and_reports_the_tie_range():
    keys = [f"1:0x{n:064x}" for n in range(1, 6)]
    rows = [{"tx_key": k, "model": "m", "status": "scored", "score": s,
             "score_direction": "higher_is_attack"}
            for k, s in zip(keys, [9.0, 5.0, 5.0, 5.0, 1.0])]
    rows += [{"tx_key": k, "model": "low", "status": "scored", "score": s,
              "score_direction": "lower_is_attack"}
             for k, s in zip(keys[:4], [0.1, 0.9, 0.5, 0.7])]
    rows.append({"tx_key": keys[4], "model": "low", "status": "unsupported_input",
                 "score": None, "score_direction": "lower_is_attack"})
    summary, scored, common = R.pool_summary(pd.DataFrame(rows), 5, {"m": 5.0, "low": None},
                                             methods=["m", "low"], focus=keys[2])
    m, low = summary
    assert (m["target_rank_best"], m["target_rank_worst"], m["alerts"]) == (2, 4, 4)
    assert m["other_alerts"] == 3 and m["target_alerted"] is True
    assert (low["scored"], low["not_scored"], low["alerts"]) == (4, 1, None)
    assert low["target_rank"] == 2                    # 0.5 is the second lowest score
    assert len(common) == 4 and m["rank_on_common_subset_worst"] == 4


def _header(number, count, ts="2026-11-21 07:10:59+00"):
    return {"block_hash": "0x" + f"{number:064x}", "block_number": number,
            "block_timestamp": ts, "parent_hash": "0x00", "gas_used": 1,
            "transaction_count": count}


def _envelope(number, index):
    return {"block_hash": "0x" + f"{number:064x}", "block_number": number,
            "block_timestamp": "2026-11-21 07:10:59+00",
            "transaction_hash": "0x" + f"{number * 1000 + index:064x}",
            "transaction_index": index, "input": "0x"}


class FakeWarehouse:
    dry = False

    def __init__(self, answers):
        self.answers, self.jobs = answers, []

    def run(self, name, query):
        self.jobs.append({"query": name, "result": "executed"})
        return self.answers[name]


def test_a_window_is_listed_from_the_cache_when_the_cache_holds_the_whole_block(tmp_path):
    store = CacheStore(tmp_path / "cache", tmp_path / "cache" / "index.sqlite")
    wh = FakeWarehouse({"window-headers": [_header(100, 2), _header(101, 1)],
                        "window-transactions": [_envelope(101, 0)]})
    for index in (1, 0):                                   # block 100 is already cached
        row = _envelope(100, index)
        W.store_view_rows(store, 1, row["transaction_hash"], "transactions", [row],
                          block_number=100)
    manifest, meta = S.select_window(store, 1, wh, start_block=100, blocks=2)
    assert [j["query"] for j in wh.jobs] == ["window-headers", "window-transactions"]
    assert manifest.transaction_index.tolist() == [0, 1, 0]            # canonical order
    assert [b["listed_from"] for b in meta["blocks"]] == ["cache", "bigquery"]
    assert meta["sha256"] == R.digest_of(manifest.tx_hash)
    # a second selection needs no warehouse at all
    again, meta2 = S.select_window(store, 1, None, start_block=100, blocks=2)
    assert again.tx_hash.tolist() == manifest.tx_hash.tolist()
    assert meta2["header_source"] == "cache"


def test_a_window_refuses_a_block_whose_listing_disagrees_with_its_header(tmp_path):
    store = CacheStore(tmp_path / "cache", tmp_path / "cache" / "index.sqlite")
    wh = FakeWarehouse({"window-headers": [_header(100, 3)],
                        "window-transactions": [_envelope(100, 0)]})
    with pytest.raises(ExtendedBenchError):
        S.select_window(store, 1, wh, start_block=100, blocks=1)
    with pytest.raises(ExtendedBenchError):
        S.select_window(store, 1, wh, start_block=100, start_utc=5, blocks=1)
    assert S.parse_utc("2026-11-21T07:10:59Z") == S.parse_utc("2026-11-21 07:10:59") == 1795245059


def test_a_job_above_a_limit_is_stopped_before_it_is_submitted():
    class Ledger:
        remaining = 10_000

        def snapshot(self):
            return {}

    wh = object.__new__(W.Warehouse)
    wh.dry, wh.job_ceiling, wh.collection_cap, wh.collection_billed = False, 500, 600, 200
    wh.budget, wh.jobs, wh.label = Ledger(), [], "t"
    wh.bq = None                                            # execute must never be reached
    for estimate, reason in ((20_000, "cumulative byte budget"), (501, "per-job ceiling"),
                             (450, "collection's cap")):
        wh.price = lambda query, e=estimate: e
        assert wh.run("job", W.Query("SELECT 1")) is None
        assert reason in wh.jobs[-1]["result"]
