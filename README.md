# ETH_AnomalyDetector

A benchmark of transaction-level anomaly detectors on **real historical Ethereum
mainnet transactions**. It runs the same detectors, through one interface, on
two kinds of transaction pool and reports what each kind can support.

## 1. Project overview

**What it collects.** For every transaction: the envelope (sender, recipient,
value, calldata), the receipt and its event logs, and the full internal call
tree. The frozen cohort comes from the TxBench v1.0.1 release, with call nesting
recovered from the public BigQuery Ethereum traces view. A custom block window
is read from the same BigQuery dataset. Everything lands in one local cache, so
nothing is fetched twice.

**Which detectors are included.**

| detector | what it is | needs |
|---|---|---|
| `blockscan` | BlockScan, the authors' pretrained checkpoint, zero-shot | envelope, call tree |
| `defiguard` | DeFiGuard, reimplemented from the paper (three node features) | envelope, receipt, call tree |
| `ft_transformer` | this project's FT-Transformer baseline (`tx-receipt` view) | envelope, receipt, logs |
| `length_baseline` | BlockScan's masked-token count: trace length, no model | derived from `blockscan` |

**What can be evaluated.**

| pool | labels | what is reported | module |
|---|---|---|---|
| frozen TxBench cohort (1,632 transactions) | attack / negative, per transaction | recall, precision, average precision, false positives per 1,000 negatives, top-k, at a threshold chosen on validation | `extended_bench.evaluate` |
| custom block window | none | coverage, alerts at thresholds frozen on the cohort, and a transaction's rank with its tie range | `extended_bench.rank` |

An unlabelled transaction is unconfirmed, not benign, so a window never yields a
false-positive rate, precision or recall.

## What exists today

| | |
|---|---|
| Transaction set | **1,632** Ethereum mainnet transactions: **544 attacks** (386 exploit, 158 key compromise) and **1,088** evidence-backed negatives |
| Source | [TxBench v1.0.1](https://doi.org/10.5281/zenodo.23758032), md5-verified, CC BY 4.0 ([paper](https://arxiv.org/abs/2611.04411v1)) |
| Transaction-list fingerprint | `b07e892a606422dff1fd280bcd940c60f400fcba67f6eb3231084c02f4d81fcf` (sorted `tx_key`, `label`) |
| Quarantined | 0 rows — and an unknown label, an RPC failure or a revert is never read as benign |
| RPC calls needed | **0** for the base dataset; the release already supplies every envelope, receipt and call tree |
| Feature views | two, both at 100 % coverage: `tx-receipt` (690 tokens) and `full-calls-receipt` (2,096 tokens) |
| Splits | all five upstream splits preserved and audited clean; validation carved out of training (586 / 147 / 899) |
| Detector inputs | FT-Transformer 1,632 usable; BlockScan 1,632 partial; DeFiGuard 1,631 partial / 1 blocked; BlockGPT and BlockLens blocked on opcode-level data, each with a named missing field |
| Call nesting | **recovered for 1,632/1,632** from the public BigQuery Ethereum traces view, with `action.init` backfilled for every creation frame; 231.4 GB billed in four priced jobs |
| Detectors run | **three**, on the upstream temporal split: DeFiGuard AP **0.703**, FT-Transformer AP **0.682**, BlockScan (zero-shot) AP **0.388** on 129 exploit attacks against 612 labeled negatives |
| Key compromise | **0 of 158 detected by any of the three** at its frozen threshold — reported separately, never folded into the main number |
| Upstream evaluator | parity **verified** against the release's own `evaluate.py` across 16 metrics, zero differences |
| Tests | 282 offline tests, no credentials required |

The headline finding: **the base dataset costs nothing to rebuild.** Because the
release ships enriched traces, the collector's inventory step reduces the first
pass from the budgeted 3,264 calls / 65,280 CU to zero. That budget is still
priced, as the cross-check scenario, in `reports/status.md`.

The limitation that was binding: the release's `internal_transactions` is an
**ordered flat frame list with no trace address, parent pointer or depth**, so
call nesting was unavailable and BlockScan could not run at all. It is now
recovered from the public BigQuery traces view — the only admissible evidence,
`trace_address`, never frame order or a depth heuristic — which is what made the
detector run possible. What remains binding is opcode-level data: ordered state
access for BlockGPT, an instruction stream for BlockLens, and `node_type` for
DeFiGuard's fourth node feature. See [docs/DETECTORS.md](docs/DETECTORS.md) for
the exact missing profile per detector and [docs/COLLECTION.md](docs/COLLECTION.md)
for how the nesting was priced and fetched.

## 2. Repository map

| path | what it does | main inputs | main outputs |
|---|---|---|---|
| [src/extended_bench/window.py](src/extended_bench/window.py) | **selects** transactions: cohort partitions, or a block window by start block / UTC time and block count | frozen split, block headers | a manifest (`tx_key`, `tx_hash`, block fields) and its sha256 digest |
| [src/extended_bench/importer.py](src/extended_bench/importer.py), [splits.py](src/extended_bench/splits.py), [tasks.py](src/extended_bench/tasks.py) | import the release, freeze the cohort, its splits and tasks | the TxBench release | `data/manifest/`, `data/splits/` |
| [src/extended_bench/collect.py](src/extended_bench/collect.py), [rpc.py](src/extended_bench/rpc.py) | **collects** cohort data over JSON-RPC, cache first, under a call budget | manifest, `.env` keys | cache records |
| [src/extended_bench/enrich.py](src/extended_bench/enrich.py), [bq.py](src/extended_bench/bq.py) | recovers call trees from BigQuery; byte budget ledger | hashes, dates | cached trace rows, `data/collection/bigquery_budget.json` |
| [src/extended_bench/warehouse.py](src/extended_bench/warehouse.py) | **collects** block-window data from BigQuery: dry run first, per-job ceiling, collection cap, lifetime budget | manifest | cached envelope, receipt, log and trace rows |
| [src/extended_bench/cache.py](src/extended_bench/cache.py) | the **cache**: one record per transaction per source, indexed in SQLite | any fetched payload | `data/cache/` |
| [src/extended_bench/assemble.py](src/extended_bench/assemble.py), [inputs.py](src/extended_bench/inputs.py), [trace_model.py](src/extended_bench/trace_model.py) | **builds detector inputs**: one `NormalizedTx` per transaction, cohort or window alike | cache records, release traces | records, `input_coverage.csv` |
| [src/extended_bench/features.py](src/extended_bench/features.py), [extract.py](src/extended_bench/extract.py) | **feature preparation** for the FT-Transformer: token counts, vocabulary | records | `data/features/` |
| [src/extended_bench/detect.py](src/extended_bench/detect.py) | the **detector interface**, the four reference detectors behind it, the loader for external ones | records | prediction rows |
| [src/extended_bench/models/](src/extended_bench/models/) | the model code: training (`defiguard_gnn.py`, `ft_transformer.py`), BlockScan's pinned pipeline, scoring from saved artifacts (`frozen.py`) | records, checkpoints | scores, `data/evaluation/detectors/` |
| [src/extended_bench/adapters/](src/extended_bench/adapters/) | per-detector field contracts: which inputs each published detector needs and whether our data supplies them | records | `data/adapters/` coverage tables |
| [src/extended_bench/evaluate.py](src/extended_bench/evaluate.py), [topk.py](src/extended_bench/topk.py), [seedsweep.py](src/extended_bench/seedsweep.py), [concentration.py](src/extended_bench/concentration.py) | **evaluation with labels**: intake checks, threshold selection, metrics, top-k, seed sweep | prediction CSVs, labels | `data/evaluation/*.json` |
| [src/extended_bench/rank.py](src/extended_bench/rank.py) | **evaluation without labels**: alerts, ranks, tie ranges | prediction rows | `ranking.csv`, `summary.json` |
| [src/extended_bench/workflows.py](src/extended_bench/workflows.py), [cli.py](src/extended_bench/cli.py) | connect the steps; the CLI only parses arguments and calls them | – | – |
| [scripts/](scripts/) | **case studies**: incident-specific settings, evidence and write-ups for the Binance and Chainflip replays; shared logic is imported from the package | block or vault, incident sources | `data/evaluation/case_studies/` |
| [examples/detectors/](examples/detectors/) | a working external detector | – | – |
| [tests/](tests/) | 282 offline tests, no credentials | fixtures | – |
| `config/benchmark.toml` | overridable limits, logged with every run | – | – |

`data/` and `reports/` are git-ignored: a fresh clone has code and fixtures only.

## 3. Quick start

Everything runs in a dedicated Miniconda environment; system Python and Conda's
`base` are not supported.

```sh
conda env create -n extended_bench -f environment.yml
conda run -n extended_bench python -m pip install -e '.[models,bigquery]'
conda run -n extended_bench python -m pytest -q            # 282 tests, offline, no credentials
conda run -n extended_bench bench detectors                # the detectors and what each declares
```

**A small cached run.** Once `data/` holds the frozen cohort (see "Rebuild"
below), this scores the 899 test transactions with two reference detectors from
the cache, compares the scores with the primary run's saved ones, and exits 0
only if they are identical. It needs no credentials and takes seconds:

```sh
conda run -n extended_bench bench run-detectors --partition test --check-stored \
    --out-dir data/evaluation/runs/quickstart
```

**Credentials** go in a git-ignored `.env` at the repository root
(`cp .env.example .env`). Keys never reach a log, report, cache record or error
message ([src/extended_bench/credentials.py](src/extended_bench/credentials.py)).

| variable | needed for |
|---|---|
| none | tests, `run-detectors` and `evaluate` on a cached cohort, `window` on blocks already cached |
| `GOOGLE_CLOUD_PROJECT` (plus `gcloud auth application-default login`) | `enrich-traces`, `backfill-init`, `window` on blocks not yet cached, the case-study scripts |
| `ALCHEMY_API_KEY`, optional `DRPC_API_KEY` | `bench collect` only; the base cohort needs 0 RPC calls |
| `BLOCKSCAN_PYTHON` | the `blockscan` detector, which runs in its own pinned interpreter ([docs/EVALUATION.md](docs/EVALUATION.md)) |

## 4. Run an evaluation

### The frozen TxBench cohort (labelled)

Pick split partitions with `--partition` (`train`, `validation`, `test`):

```sh
conda run -n extended_bench bench run-detectors --partition validation,test \
    --detector ft_transformer --detector defiguard \
    --out-dir data/evaluation/runs/reference
conda run -n extended_bench bench evaluate \
    --predictions data/evaluation/runs/reference/predictions_ft_transformer.csv \
    --predictions data/evaluation/runs/reference/predictions_defiguard.csv \
    --task exploit --no-parity \
    --out data/evaluation/runs/reference/evaluation_exploit.json \
    --merged-out data/evaluation/runs/reference/predictions_merged.csv
```

| what | where |
|---|---|
| manifest and split | `data/manifest/manifest.parquet`, `data/splits/primary_with_validation.parquet` |
| scores | `<out-dir>/predictions_<detector>.csv` (the evaluator's intake format) and `predictions.parquet` |
| coverage | unsupported rows stay in the prediction files with a `note`; counts are in `<out-dir>/run.json` and under `completeness` in the evaluation artifact |
| metrics | the file given to `--out` |

The primary run's own artifacts are in `data/evaluation/detectors/` and
`data/evaluation/evaluation_exploit.json`; `run-detectors` never writes there.

### A custom block window (unlabelled)

Give a starting block, or a UTC timestamp (the first block at or after it), and
a block count. Price it first:

```sh
conda run -n extended_bench bench window --start-block 26461896 --blocks 1 --dry-run
conda run -n extended_bench bench window --start-block 26461896 --blocks 1
conda run -n extended_bench bench window --start-utc 2026-11-21T07:10:59Z --blocks 1 --dry-run
```

`--dry-run` selects and prices and submits no collection query. Without it, every
job is still dry-run first and is stopped before submission if it is above the
5 GiB per-job ceiling (`--job-ceiling-bytes`), the optional
`--collection-cap-bytes`, or the lifetime budget. Inputs already cached are not
fetched again: block 26,461,896 above is fully cached on the reference machine
and bills 0 bytes. The UTC form was tested with `--dry-run` only; its start-block
lookup is priced at about 0.42 GB.

Results go to `data/evaluation/windows/<name>/` (default name
`blocks_<start>_<count>`):

| what | file |
|---|---|
| manifest, digest | `manifest.csv`, `window.json` |
| collection estimate and bytes billed | `collection_plan.json`, `collection.json` |
| coverage | `input_coverage.csv`, `input_coverage.json`, `unscored.csv` |
| scores | `predictions_<detector>.csv`, `predictions.parquet`, `run.json` |
| alerts and ranks | `summary.json`, `ranking.csv` |

Add `--focus <tx_hash>` to report one transaction's score, alert decision and
rank range in `summary.json`.

## 5. Add your own detector

The working example is
[examples/detectors/transfer_fanout.py](examples/detectors/transfer_fanout.py):
it scores a transaction by how many distinct addresses received value. Adding a
detector means creating one file like it. The collector, the record builder and
the metric code are not edited.

**1. Create a file** anywhere (here `examples/detectors/transfer_fanout.py`) with
a `extended_bench.detect.Detector` subclass:

```python
from extended_bench.detect import (Detector, HIGHER_IS_ATTACK, INPUT_ENVELOPE, INPUT_LOGS,
                            INPUT_RECEIPT, Unsupported)

class TransferFanout(Detector):
    name = "transfer_fanout"
    version = "example-v1"
    requires = (INPUT_ENVELOPE, INPUT_RECEIPT, INPUT_LOGS)   # declared inputs
    score_direction = HIGHER_IS_ATTACK                       # or LOWER_IS_ATTACK

    def score_one(self, tx, ctx):
        if tx.receipt_status != 1:
            raise Unsupported("the transaction reverted, so its logs were discarded")
        ...
        return float(len(recipients))
```

**2. Declare required inputs** in `requires`, from `envelope`, `receipt`, `logs`
and `call_tree`. A transaction lacking one never reaches `score_one`: it gets an
`unsupported_input` row naming the missing input.

**3. Declare the score direction** in `score_direction`. The evaluator orients
scores with it; nothing else needs to know.

**4. Report an unsupported transaction** by raising `Unsupported("reason")` from
`score_one`. The row is kept, with the reason as its note, and stays in every
denominator. A detector that skips a transaction or returns a non-finite score
gets a `failed` row for it; it cannot shrink its own denominator.

**5. Run it and compare it with the reference detectors:**

```sh
conda run -n extended_bench bench detectors --detector examples/detectors/transfer_fanout.py:TransferFanout
conda run -n extended_bench bench run-detectors \
    --detector examples/detectors/transfer_fanout.py:TransferFanout \
    --partition train,validation,test --out-dir data/evaluation/runs/transfer_fanout
conda run -n extended_bench bench evaluate \
    --predictions data/evaluation/predictions/predictions_all.csv \
    --predictions data/evaluation/runs/transfer_fanout/predictions_transfer_fanout.csv \
    --task exploit --no-parity \
    --out data/evaluation/runs/transfer_fanout/evaluation_exploit.json \
    --merged-out data/evaluation/runs/transfer_fanout/predictions_merged.csv
```

The last command is the comparison: it puts the new detector beside BlockScan,
DeFiGuard and the FT-Transformer on the same task, chooses its threshold on the
validation partition by the same rule, and writes per-model and paired metrics
to the `--out` file. Its predictions are in
`data/evaluation/runs/transfer_fanout/predictions_transfer_fanout.csv`.

The same detector runs on a block window, with its threshold carried from that
evaluation rather than chosen on the window:

```sh
conda run -n extended_bench bench window --start-block 26461896 --blocks 1 \
    --detector ft_transformer --detector defiguard \
    --detector examples/detectors/transfer_fanout.py:TransferFanout \
    --thresholds-from data/evaluation/runs/transfer_fanout/evaluation_exploit.json \
    --name blocks_26461896_1_fanout
```

### Planned, not implemented

- **Training through the interface.** `Detector` covers scoring. The two trained
  reference models are still trained by `bench train-defiguard` and
  `bench train-ft-transformer`; an external detector trains however it likes and
  loads its own weights.
- **RPC collection for block windows.** A window is collected from BigQuery
  only; `ALCHEMY_API_KEY` and `DRPC_API_KEY` are used by `bench collect` for the
  cohort, not by `bench window`.
- **Windows longer than 500 blocks.**
- **Vault-style pools** (every call to one contract over a period) exist only in
  the Chainflip case-study script, not as a CLI command.

## Rebuild the frozen cohort

```sh
conda run -n extended_bench bench fetch-release                      # optional: pull + verify the release
conda run -n extended_bench bench import-txbench --release-dir data/upstream/txbench --chain-id 1
# optional, for BlockScan's preprocessing smoke test:
git clone https://github.com/nuwuxian/BlockScan.git data/upstream/detectors/blockscan
git -C data/upstream/detectors/blockscan checkout 4556cd209c968ed60e8d15b245f8d53e3f725534
conda run -n extended_bench bench collect --dry-run
conda run -n extended_bench bench collect --pilot 20 --seed 42 --provider alchemy --fallback drpc
conda run -n extended_bench bench audit-inputs --pilot
conda run -n extended_bench bench collect --resume --provider alchemy --fallback drpc
conda run -n extended_bench bench verify-splits
conda run -n extended_bench bench build-features --view tx-receipt
conda run -n extended_bench bench build-features --view full-calls-receipt
conda run -n extended_bench bench build-tasks
conda run -n extended_bench bench enrich-traces --select all --expect 1632 --dry-run
conda run -n extended_bench bench enrich-traces --select all --expect 1632 --budget-bytes 428403999502
conda run -n extended_bench bench backfill-init --dry-run && conda run -n extended_bench bench backfill-init
conda run -n extended_bench bench validate-adapters
conda run -n extended_bench bench evaluate --predictions fixtures/example_predictions.csv --fixture-mode
# the three detectors, then one aligned comparison (see docs/EVALUATION.md)
conda run -n extended_bench bench score-blockscan --smoke-only
conda run -n extended_bench bench score-blockscan
conda run -n extended_bench bench train-defiguard
conda run -n extended_bench bench train-ft-transformer --epochs 250 --patience 30
conda run -n extended_bench bench compare-detectors
conda run -n extended_bench bench evaluate --predictions data/evaluation/predictions/predictions_all.csv \
  --task exploit --out data/evaluation/evaluation_exploit.json
conda run -n extended_bench bench report
```

The two trained models need the optional `models` extra
(`pip install -e '.[models]'`, CPU torch is enough); BlockScan needs the authors'
own assets and their pinned dependency set in a separate interpreter, both
documented in [docs/EVALUATION.md](docs/EVALUATION.md).

`conda run -n extended_bench bench rebuild` prints that sequence. Tests:
`conda run -n extended_bench python -m pytest`.

## Documentation

- [docs/DATASET.md](docs/DATASET.md) — the transaction set, its provenance, the schema mapping, licensing
- [docs/COLLECTION.md](docs/COLLECTION.md) — the cache-first collector, budgets, providers, enrichment routes
- [docs/FEATURES.md](docs/FEATURES.md) — the two feature views and their exact definitions
- [docs/DETECTORS.md](docs/DETECTORS.md) — per-detector field contracts, evidence levels, coverage
- [docs/EVALUATION.md](docs/EVALUATION.md) — tasks, splits, metrics, the prediction format, upstream parity, and the historical run of the three detectors
- `reports/status.md` — the generated status report, with every artifact path

## Case studies

Two retrospective incident replays use the package's shared modules and keep
only their incident-specific settings and evidence in `scripts/`:

- `scripts/case_study_block.py`, `scripts/case_study_audit.py`: the Binance
  outflow of 29 October 2026, block 26,300,770.
- `scripts/case_study_vault.py`, `scripts/case_study_vault_pool_c.py`,
  `scripts/case_study_vault_writeup.py`: the Chainflip vault outflow of
  21 November 2026, three comparison pools.

Their outputs are in `data/evaluation/case_studies/`.

Upstream data is treated as read-only evidence: it is never modified, never mixed
with model features, and every file read is recorded with its checksum. This
repository redistributes none of it — see "Licensing" in
[docs/DATASET.md](docs/DATASET.md).
