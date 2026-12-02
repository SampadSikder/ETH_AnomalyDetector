"""The two-pool incident replay's pure helpers: no network, no warehouse, no model."""
from __future__ import annotations

import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import case_study_vault as V  # noqa: E402
import case_study_vault_writeup as W  # noqa: E402

VAULT = "0x" + "aa" * 20
CALLER = "0x" + "bb" * 20
TOKEN = "0x" + "cc" * 20
PAYEE = "0x" + "dd" * 20


def _trace(error=None, outer_error=None):
    payout = {"type": "CALL", "from": CALLER, "to": VAULT, "value": "0x0",
              "input": "0xdf5ed9ea" + "00" * 32, "error": error,
              "calls": [{"type": "CALL", "from": VAULT, "to": PAYEE, "value": hex(5 * 10 ** 18),
                         "input": "0x"},
                        {"type": "CALL", "from": VAULT, "to": TOKEN, "value": "0x0",
                         "input": "0xa9059cbb" + "00" * 64}]}
    return payout if outer_error is None else {
        "type": "CALL", "from": PAYEE, "to": CALLER, "value": "0x0", "input": "0x12345678",
        "error": outer_error, "calls": [payout]}


def test_payout_call_is_read_from_the_trace():
    frames = V.flatten_calltracer(_trace())
    payout = V.identify_payout(frames, {VAULT})
    assert payout["identified"] and payout["vault"] == VAULT
    assert payout["selector"] == "0xdf5ed9ea" and payout["top_level"]
    assert payout["outflow_frames"] == 2 and not payout["proxy_indirection_in_this_call"]


def test_frames_under_a_reverted_ancestor_are_marked_and_ignored():
    frames = V.flatten_calltracer(_trace(outer_error="execution reverted"))
    assert [f["under_reverted_ancestor"] for f in frames] == [False, True, True, True]
    assert not V.identify_payout(frames, set())["identified"]


def test_two_paying_addresses_are_not_guessed_between():
    frames = V.flatten_calltracer(_trace())
    assert not V.identify_payout(frames, {VAULT, PAYEE})["identified"]


def test_reported_amounts_match_at_the_reports_own_precision():
    assert V.matches_reported(Decimal("520.224339903097753695"), "520.2243399")
    assert V.matches_reported(Decimal("3249631.410561"), "3249631.41")
    assert not V.matches_reported(Decimal("3249631.416"), "3249631.41")


def test_rank_range_covers_every_resolution_of_a_tie():
    scores = {"1:0xa": 9.0, "1:0xb": 5.0, "1:0xc": 5.0, "1:0xd": 5.0, "1:0xe": 1.0}
    assert V.rank_range(scores, "1:0xa") == (1, 1, 0)
    assert V.rank_range(scores, "1:0xc") == (2, 4, 2)
    assert V.rank_range(scores, "1:0xe") == (5, 5, 0)
    assert V.rank_range(scores, "1:0xf") is None


def test_digest_depends_on_order_and_not_on_case():
    assert V.digest_of(["0xAB", "0xcd"]) == V.digest_of(["0xab", "0xCD"])
    assert V.digest_of(["0xab", "0xcd"]) != V.digest_of(["0xcd", "0xab"])


def test_internal_match_excludes_reverted_calls_and_reverted_ancestors():
    def row(path, to=VAULT, sel="0xdf5ed9ea", error=None, kind="call"):
        return {"call_path": path, "to_address": to, "input": sel + "00", "error": error,
                "call_type": kind}
    assert V.live_internal_match([row([]), row([0])], VAULT, "0xdf5ed9ea") == [[0]]
    assert V.live_internal_match([row([]), row([0], error="Reverted")], VAULT, "0xdf5ed9ea") == []
    assert V.live_internal_match([row([], error="Reverted"), row([0])], VAULT, "0xdf5ed9ea") == []
    assert V.live_internal_match([row([]), row([0], error="Reverted", to=CALLER), row([0, 1])],
                                 VAULT, "0xdf5ed9ea") == []
    assert V.live_internal_match([row([]), row([0], sel="0x5f8c0f9a")], VAULT, "0xdf5ed9ea") == []
    assert V.live_internal_match([row([]), row([0], kind="delegatecall")], VAULT,
                                 "0xdf5ed9ea") == []
    # the top-level call itself is not an internal invocation
    assert V.live_internal_match([row([])], VAULT, "0xdf5ed9ea") == []


def _result(key, best, worst, rank, alerted=None, size=10):
    return {"key": key, "method": key, "rank_on_common_subset_best": best,
            "rank_on_common_subset_worst": worst, "rank_on_common_subset": rank,
            "target_alerted": alerted, "common_subset_size": size}


def test_verdict_needs_the_whole_tie_range_to_be_earlier():
    results = [_result("blockscan", 3, 3, 3, False), _result("defiguard", 1, 1, 1, True),
               _result("ft_transformer", 4, 6, 4, False), _result("length_baseline", 4, 9, 5)]
    by = {v["key"]: v["verdict"] for v in W.verdicts(results, 10)}
    assert by["blockscan"].startswith("earlier") and by["defiguard"].startswith("earlier")
    assert by["ft_transformer"].startswith("overlapping")


def test_verdict_is_withheld_for_a_pool_of_one():
    results = [_result(k, 1, 1, 1, True, size=1) for k in
               ("blockscan", "defiguard", "ft_transformer", "length_baseline")]
    assert all(v["verdict"].startswith("not answerable") for v in W.verdicts(results, 1))


def test_top_k_membership_is_declared_when_a_tie_straddles_the_cutoff():
    import case_study_vault_pool_c as P
    assert P.top_k(3, 5, 5) == "yes"
    assert P.top_k(6, 9, 5) == "no"
    assert P.top_k(4, 7, 5) == "depends on the tie"
    assert P.top_k(None, None, 5) == "-"


def test_side_by_side_counts_the_transactions_ahead_of_the_target():
    import case_study_vault_pool_c as P
    row = {"method": "m", "scored": 20, "target_score": 1.0, "threshold": 2.0,
           "target_alerted": False, "other_alerts": 3, "target_rank": 8,
           "target_rank_best": 7, "target_rank_worst": 9, "common_subset_size": 18,
           "rank_on_common_subset": 7, "rank_on_common_subset_best": 6,
           "rank_on_common_subset_worst": 8}
    out = P.side_by_side("C", 20, [row])[0]
    assert (out["ranked_ahead_of_target_min"], out["ranked_ahead_of_target_max"]) == (6, 8)
    assert (out["top_5"], out["top_10"], out["top_15"]) == ("no", "yes", "yes")


def test_a_jobs_ceiling_is_the_smaller_of_the_lifetime_remainder_and_the_local_limit():
    class Ledger:
        charged = []

        def ceiling_for(self, estimate):
            return 100

        def charge(self, **kwargs):
            self.charged.append(kwargs)

    ledger = Ledger()
    assert V._CappedBudget(ledger, 40).ceiling_for(10) == 40
    assert V._CappedBudget(ledger, 400).ceiling_for(10) == 100
    V._CappedBudget(ledger, 40).charge(billed=7, estimated=10, label="x", job_id=None)
    assert ledger.charged == [{"billed": 7, "estimated": 10, "label": "x", "job_id": None}]
