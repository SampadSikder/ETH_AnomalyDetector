"""A fourth detector, written without touching the benchmark's own code.

It is deliberately simple - a heuristic, not a model - so the file shows the
interface and nothing else. The score is how many distinct addresses received
value in the transaction: ERC-20 `Transfer` recipients from the receipt logs,
plus the transaction's own recipient when it carried ether.

Run it beside the reference detectors on the frozen cohort:

    conda run -n extended_bench bench run-detectors \
        --detector examples/detectors/transfer_fanout.py:TransferFanout \
        --partition validation,test --out-dir data/evaluation/runs/transfer_fanout
"""
from extended_bench.detect import (Detector, HIGHER_IS_ATTACK, INPUT_ENVELOPE, INPUT_LOGS,
                                   INPUT_RECEIPT, Unsupported)

#: keccak256("Transfer(address,address,uint256)")
TRANSFER_TOPIC = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"


class TransferFanout(Detector):
    name = "transfer_fanout"
    version = "example-v1"
    #: A transaction without these is reported as unsupported before `score_one` runs.
    requires = (INPUT_ENVELOPE, INPUT_RECEIPT, INPUT_LOGS)
    #: More recipients means more suspicious.
    score_direction = HIGHER_IS_ATTACK

    def score_one(self, tx, ctx):
        if tx.receipt_status != 1:
            # A reason of this detector's own: the row is kept, with this note.
            raise Unsupported("the transaction reverted, so its logs were discarded")
        recipients = set()
        for log in tx.logs:
            topics = [str(t).lower() for t in (log.topics or [])]
            if len(topics) == 3 and topics[0] == TRANSFER_TOPIC:
                recipients.add("0x" + topics[2][-40:])
        if (tx.value_wei or 0) > 0 and tx.to_address:
            recipients.add(tx.to_address.lower())
        return float(len(recipients))
