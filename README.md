# ETH_AnomalyDetector

A benchmark for transaction-level anomaly detectors on **real historical
Ethereum mainnet transactions**. It gives every detector the same transactions
through one interface, so their scores can be compared directly.

You can use it to:

- **compare detectors on labelled transactions**: 1,632 transactions from
  TxBench v1.0.1 (544 attacks, 1,088 legitimate), with the full call tree of
  each one;
- **score any block you choose**: name a start block or a UTC time, and the
  benchmark collects those blocks from BigQuery and ranks every transaction;
- **plug in your own detector**: one Python file, with no change to the
  collector, the record builder or the metric code.

The Python package is `extended_bench` and its command line is `bench`.

## Contents

1. [How the benchmark is built](#1-how-the-benchmark-is-built)
2. [Install](#2-install)
3. [Get the data](#3-get-the-data)
4. [Use the tools in the project](#4-use-the-tools-in-the-project)
5. [Add your own detector](#5-add-your-own-detector)
6. [Rebuild everything from scratch](#6-rebuild-everything-from-scratch)
7. [Documentation](#7-documentation)

## 1. How the benchmark is built

![Block diagram of the benchmark: five steps from selecting transactions to evaluating scores, with the detector interface as the plug-in point](docs/architecture.svg)

Every run goes through the same five steps, whichever transactions it uses:

| step | what happens | modules |
| --- | --- | --- |
| **1. Select** | Choose the transactions: a part of the labelled transaction set, or a block window you name. | [window.py](src/extended_bench/window.py), [importer.py](src/extended_bench/importer.py), [splits.py](src/extended_bench/splits.py), [tasks.py](src/extended_bench/tasks.py) |
| **2. Collect** | Fetch what the local cache lacks. The TxBench release supplies transactions, receipts and logs. BigQuery supplies call trees and whole blocks. JSON-RPC is optional. | [warehouse.py](src/extended_bench/warehouse.py), [enrich.py](src/extended_bench/enrich.py), [bq.py](src/extended_bench/bq.py), [collect.py](src/extended_bench/collect.py), [rpc.py](src/extended_bench/rpc.py), [cache.py](src/extended_bench/cache.py) |
| **3. Build** | Turn the cached data into one normalised record per transaction, holding four inputs: `envelope`, `receipt`, `logs` and `call_tree`. | [assemble.py](src/extended_bench/assemble.py), [inputs.py](src/extended_bench/inputs.py), [calltree.py](src/extended_bench/calltree.py), [trace_model.py](src/extended_bench/trace_model.py), [features.py](src/extended_bench/features.py), [flows.py](src/extended_bench/flows.py) |
| **4. Detect** | Hand the records to each detector through the `Detector` interface. Each returns a score, or a stated reason it could not score. | [detect.py](src/extended_bench/detect.py), [models/](src/extended_bench/models/), [adapters/](src/extended_bench/adapters/) |
| **5. Evaluate** | With labels: choose a threshold on validation, then report precision, recall, F1, average precision and top-k. Without labels: report alerts and each transaction's rank. | [evaluate.py](src/extended_bench/evaluate.py), [topk.py](src/extended_bench/topk.py), [seedsweep.py](src/extended_bench/seedsweep.py), [rank.py](src/extended_bench/rank.py) |

[workflows.py](src/extended_bench/workflows.py) runs these steps in order, and
[cli.py](src/extended_bench/cli.py) only parses arguments and calls it.

**The plug-in point is step 4.** A detector is a class that declares which of
the four inputs it needs and returns one score per transaction. The benchmark
checks the declared inputs, calls the detector, and passes its scores to the
evaluator unchanged. A detector never sees a label. The four detectors that
ship with the project use the same interface as one you add yourself:

| detector | what it is | inputs it declares |
| --- | --- | --- |
| `blockscan` | BlockScan, the authors' published checkpoint, not fine-tuned | envelope, call tree |
| `defiguard` | DeFiGuard, reimplemented from the paper with three of its four node features | envelope, receipt, call tree |
| `ft_transformer` | this project's FT-Transformer baseline on selector and event-topic counts | envelope, receipt, logs |
| `length_baseline` | trace length alone (BlockScan's masked-token count), no model | derived from `blockscan` |

To redraw the diagram after changing the modules:

```sh
conda run -n extended_bench python scripts/architecture_diagram.py
```

## 2. Install

Everything runs in a dedicated Miniconda environment. System Python and Conda's
`base` environment are not supported.

```sh
conda env create -n extended_bench -f environment.yml
conda run -n extended_bench python -m pip install -e '.[models,bigquery]'
conda run -n extended_bench python -m pytest -q      # offline, no credentials needed
conda run -n extended_bench bench detectors          # lists the detectors and their inputs
```

Add the `diagnostics` extra (`'.[models,bigquery,diagnostics]'`) if you want to
run the scripts under [scripts/](scripts/).

**Credentials** go in a git-ignored `.env` file at the repository root
(`cp .env.example .env`). Keys never reach a log, report, cache record or error
message.

| variable | needed for |
| --- | --- |
| none | tests, and every command that reads data already in the cache |
| `GOOGLE_CLOUD_PROJECT`, plus `gcloud auth application-default login` | collecting from BigQuery: `bench window` on new blocks, `bench enrich-traces`, `bench backfill-init`, the incident replay scripts |
| `ALCHEMY_API_KEY`, optional `DRPC_API_KEY` | `bench collect` only. The labelled transaction set needs no RPC call. |
| `BLOCKSCAN_PYTHON` | the `blockscan` detector, which runs in its own pinned interpreter (see [docs/EVALUATION.md](docs/EVALUATION.md)) |

`data/` and `reports/` are git-ignored, so a fresh clone holds code and test
fixtures only. Section 3 fills `data/`.

## 3. Get the data

There are two ways to get transactions into the benchmark. Both end in the same
local cache, and nothing in the cache is fetched twice.

### 3.1 The labelled transaction set

This downloads the [TxBench v1.0.1](https://doi.org/10.5281/zenodo.23758032)
release (CC BY 4.0, [paper](https://arxiv.org/abs/2611.04411v1)), verifies
its checksums, and freezes the 1,632 Ethereum transactions with their labels
and splits:

```sh
conda run -n extended_bench bench fetch-release
conda run -n extended_bench bench import-txbench --release-dir data/upstream/txbench --chain-id 1
conda run -n extended_bench bench verify-splits
conda run -n extended_bench bench build-tasks
```

The release has no call nesting, so the call trees come from the public
BigQuery Ethereum dataset. Price the query first with `--dry-run`:

```sh
conda run -n extended_bench bench enrich-traces --select all --expect 1632 --dry-run
conda run -n extended_bench bench enrich-traces --select all --expect 1632 --budget-bytes 428403999502
conda run -n extended_bench bench backfill-init --dry-run && conda run -n extended_bench bench backfill-init
```

On the reference machine this step billed 231.4 GB (about 1.32 USD at
6.25 USD per TiB). Section 6 lists the full sequence, including training.

### 3.2 Any block window

Give a start block, or a UTC time (the first block at or after it), and a block
count. Always price the window first:

```sh
conda run -n extended_bench bench window --start-block 26461896 --blocks 1 --dry-run
conda run -n extended_bench bench window --start-utc 2026-11-21T07:10:59Z --blocks 1 --dry-run
```

`--dry-run` lists the window and estimates the bytes each query would scan. It
submits no collection query and scores nothing. Remove it to collect the
blocks, build the records, run the detectors and rank the transactions:

```sh
conda run -n extended_bench bench window --start-block 26461896 --blocks 1
```

Three limits protect your BigQuery bill. A job is stopped before submission if
it exceeds any of them:

| limit | default | how to change it |
| --- | --- | --- |
| bytes for one job | 5 GiB | `--job-ceiling-bytes` |
| bytes for this window in total | none | `--collection-cap-bytes` |
| lifetime budget across all commands | set when the call trees were collected | recorded in `data/collection/bigquery_budget.json` |

A window can hold at most 500 blocks. Inputs already cached are not fetched
again: block 26,461,896 above is fully cached on the reference machine, so it
bills 0 bytes. The UTC form has been tested with `--dry-run` only; its
start-block lookup is priced at about 0.42 GB.

Results go to `data/evaluation/windows/<name>/`. The default name is
`blocks_<start>_<count>`; set another with `--name`.

| what | file |
| --- | --- |
| the transactions selected | `manifest.csv`, `window.json` |
| the price estimate and the bytes billed | `collection_plan.json`, `collection.json` |
| which inputs each transaction has | `input_coverage.csv`, `unscored.csv` |
| scores | `predictions_<detector>.csv`, `predictions.parquet` |
| alerts and ranks | `summary.json`, `ranking.csv` |

Add `--focus <transaction hash>` to report one transaction's score, alert
decision and rank range in `summary.json`.

These transactions have no labels. An unlabelled transaction is unconfirmed,
not benign, so a window never yields a false-positive rate, precision or
recall.

### 3.3 What a query has cost

Every billed BigQuery job is recorded, with its label and bytes, in
`data/collection/bigquery_budget.json`. All collection for this project so far
(the call trees, two incident blocks and one 24-hour vault history) billed
290 GB, about 1.65 USD.

### 3.4 Where the data is saved

Everything is saved as Parquet, CSV or JSON under `data/`. Tables with one row
per transaction are Parquet, tables meant to be opened directly also have a CSV
copy, and run records, settings and metrics are JSON.

| what is saved | format | where |
| --- | --- | --- |
| collected records: transaction, receipt, logs and call tree, one file per transaction per source | JSON (gzip) | `data/cache/chain=1/<source>/…/<transaction hash>.json.gz` |
| the labelled transactions with their labels | Parquet | `data/manifest/manifest.parquet` |
| the train, validation and test parts | Parquet | `data/splits/primary_with_validation.parquet` |
| the transactions of each task | Parquet, JSON | `data/evaluation/tasks/task_<task>.parquet`, `data/evaluation/tasks/tasks.json` |
| feature matrices, one per part | Parquet | `data/features/<view>/matrix_temporal_<part>.parquet` |
| feature names, vocabulary and scalers | JSON | `feature_dictionary.json`, `vocab_temporal.json` and `scalers_temporal.json` in `data/features/<view>/` |
| scores of one detector | CSV, Parquet | `data/evaluation/detectors/predictions_<detector>.csv` |
| scores of all detectors in one table | CSV | `data/evaluation/predictions/predictions_all.csv` |
| the record of a detector run | JSON | `data/evaluation/detectors/<detector>_run.json` |
| metrics | JSON | `data/evaluation/evaluation_<task>.json`, `data/evaluation/topk/topk_metrics.json`, `data/evaluation/seeds/seed_sweep.json` |
| a block window: transactions, scores and ranks | CSV, Parquet, JSON | `data/evaluation/windows/<name>/` (section 3.2) |
| BigQuery jobs and the bytes each billed | JSON | `data/collection/bigquery_budget.json` |

`tx_key`, the join column of the Parquet tables, is the chain id and the
transaction hash joined by a colon, for example `1:0x53bd…e2f3`.

## 4. Use the tools in the project

`conda run -n extended_bench bench --help` lists every command, and each command
has its own `--help`. The ones you will use most:

| task | command |
| --- | --- |
| list the detectors and the inputs each declares | `bench detectors` |
| score labelled transactions with chosen detectors | `bench run-detectors` |
| turn saved scores into metrics | `bench evaluate` |
| count the attacks among the top-k scores | `bench topk` |
| repeat the benchmark over several random seeds | `bench seed-sweep` |
| study one attack class the detectors miss | `bench analyze-misses` |
| collect, score and rank a block window | `bench window` |
| write the status report | `bench report` |

### 4.1 Check the installation against the saved scores

Once `data/` holds the labelled transaction set, this scores the 899 test
transactions with two detectors from the cache, compares the result with the
primary run's saved scores, and exits 0 only if they are identical. It needs no
credentials and takes about half a minute:

```sh
conda run -n extended_bench bench run-detectors --partition test --check-stored \
    --out-dir data/evaluation/runs/quickstart
```

### 4.2 Score and evaluate the labelled transactions

Choose the parts with `--partition` and the detectors with `--detector`:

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

`bench evaluate` chooses each detector's threshold on the validation part (the
one with the highest F1), freezes it, and reports the test metrics. The tasks
are `exploit` (the main one: 386 exploits against 1,088 legitimate
transactions) and `key_compromise` (158 transactions, always reported
separately).

| what | where |
| --- | --- |
| scores | `<out-dir>/predictions_<detector>.csv` and `predictions.parquet` |
| transactions a detector could not score | kept in the prediction files with a `note`; counted in `<out-dir>/run.json` |
| metrics | the file given to `--out` |

The primary run's own files are in `data/evaluation/detectors/` and
`data/evaluation/evaluation_exploit.json`. `bench run-detectors` never writes
there.

### 4.3 Top-k, seed sweep and missed attacks

```sh
# attacks among the 5, 10 and 15 highest scores; tied scores are reported as a range
conda run -n extended_bench bench topk --k 5 10 15 --out-dir data/evaluation/runs/topk

# retrain and rescore over seeds 42 to 51
conda run -n extended_bench bench seed-sweep --seeds 42-51

# why no detector alerts on the key-compromise transactions
conda run -n extended_bench bench analyze-misses --attack-class key_compromise \
    --out data/evaluation/runs/miss_analysis_key_compromise.json
```

### 4.4 Retrain the reference detectors

```sh
conda run -n extended_bench bench score-blockscan          # needs BLOCKSCAN_PYTHON
conda run -n extended_bench bench train-defiguard
conda run -n extended_bench bench train-ft-transformer --epochs 250 --patience 30
conda run -n extended_bench bench compare-detectors
```

These write the primary files in `data/evaluation/detectors/`.

### 4.5 Scripts

The scripts in [scripts/](scripts/) import the package's modules and keep only
their own settings. Run each with `--help` to see its steps.

| script | what it does |
| --- | --- |
| `case_study_block.py`, `case_study_audit.py` | replay of the Binance outflow of 29 October 2026 (block 26,300,770) |
| `case_study_vault.py`, `case_study_vault_pool_c.py`, `case_study_vault_writeup.py` | replay of the Chainflip vault outflow of 21 November 2026, against three comparison pools |
| `ft_feature_audit.py` | checks the FT-Transformer's inputs with a diagnostic XGBoost model and SHAP values |
| `architecture_diagram.py` | draws the diagram in section 1 |

The replay results are in `data/evaluation/case_studies/`.

## 5. Add your own detector

The working example is
[examples/detectors/transfer_fanout.py](examples/detectors/transfer_fanout.py).
It scores a transaction by how many distinct addresses received value. Adding a
detector means writing one file like it.

**1. Create a file** anywhere, with a `extended_bench.detect.Detector` subclass:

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

**2. Declare the inputs it needs** in `requires`, chosen from `envelope`,
`receipt`, `logs` and `call_tree`. A transaction that lacks one never reaches
`score_one`. It gets an `unsupported_input` row that names the missing input.

**3. Declare the score direction** in `score_direction`. The evaluator uses it
to orient the scores.

**4. Report a transaction you cannot score** by raising `Unsupported("reason")`
from `score_one`. The row is kept, with the reason as its note, and still
counts in every total. A detector that skips a transaction or returns a
non-finite score gets a `failed` row for it, so a detector cannot improve its
numbers by scoring fewer transactions.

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

The last command is the comparison. It puts the new detector beside BlockScan,
DeFiGuard and the FT-Transformer on the same task, chooses its threshold on the
validation part by the same rule, and writes the metrics for each detector to
the `--out` file.

The same detector runs on a block window. Its threshold is carried over from
that evaluation and is not chosen again on the window:

```sh
conda run -n extended_bench bench window --start-block 26461896 --blocks 1 \
    --detector ft_transformer --detector defiguard \
    --detector examples/detectors/transfer_fanout.py:TransferFanout \
    --thresholds-from data/evaluation/runs/transfer_fanout/evaluation_exploit.json \
    --name blocks_26461896_1_fanout
```

### Not implemented yet

- **Training through the interface.** `Detector` covers scoring. The two trained
  reference models are trained by `bench train-defiguard` and
  `bench train-ft-transformer`. An external detector trains however it likes and
  loads its own weights.
- **Live collection.** A window is a set of historical blocks. Nothing follows
  the chain as new blocks arrive.
- **RPC collection for block windows.** A window is collected from BigQuery
  only.
- **Windows longer than 500 blocks.**
- **Pools of every call to one contract over a period.** These exist only in the
  Chainflip replay script, not as a `bench` command.
- **Detectors that need opcode-level data.** BlockGPT needs ordered storage
  access and BlockLens needs an instruction stream. Neither is collected, so
  neither detector is included. [docs/DETECTORS.md](docs/DETECTORS.md) names the
  missing field for each.

## 6. Rebuild everything from scratch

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

`conda run -n extended_bench bench rebuild` prints this sequence.

The two trained models need the `models` extra (CPU torch is enough). BlockScan
needs the authors' own assets and their pinned dependencies in a separate
interpreter. Both are described in [docs/EVALUATION.md](docs/EVALUATION.md).

## 7. Documentation

- [docs/DATASET.md](docs/DATASET.md): the transaction set, where it comes from, the schema mapping, licensing
- [docs/COLLECTION.md](docs/COLLECTION.md): the cache-first collector, budgets, providers, how the call trees were recovered
- [docs/FEATURES.md](docs/FEATURES.md): the two feature views and their exact definitions
- [docs/DETECTORS.md](docs/DETECTORS.md): the inputs each published detector needs and whether this data supplies them
- [docs/EVALUATION.md](docs/EVALUATION.md): tasks, splits, metrics, the prediction file format, and the run of the three detectors
- `reports/status.md`: the generated status report

Upstream data is treated as read-only evidence. It is never modified, and every
file read is recorded with its checksum. This repository redistributes none of
it; see "Licensing" in [docs/DATASET.md](docs/DATASET.md).
