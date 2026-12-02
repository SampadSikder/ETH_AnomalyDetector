# Evaluation

Three detectors have been run and scored on the frozen transaction set:
**BlockScan** through the authors' own tokenizer and pretrained checkpoint,
**DeFiGuard** as a paper-based reimplementation over this project's cash-flow
graphs, and the **FT-Transformer** baseline over this project's feature views.
What each one needed as input is in [DETECTORS](DETECTORS.md); what they did is
under [the historical run](#the-historical-run) below, after the rules that run
had to obey.

## Splits

Every upstream split column is preserved verbatim. Each one is audited against
**the promise it actually makes**: overlap in a group a split never claimed to
hold apart is by design, not a leak — a temporal split cuts by date, so the same
protocol or sender appears on both sides, which is precisely why the protocol and
address splits exist. Overlap is reported for every group column either way; only
a broken promise counts as a conflict.

| split | promises to keep whole | result on this transaction set |
|---|---|---|
| `split_temporal` | `group_incident`, plus chronology | **clean** — 0 incidents straddle; train ends 2024-12-29, test starts 2025-01-01 |
| `split_incident` | `group_incident` | **clean** — 0 straddle |
| `split_protocol` | `group_protocol` | **clean** — 0 straddle |
| `split_address` | `group_address` | **clean** — 0 straddle |
| `split_cross_chain` | — | metadata only: on an Ethereum-only transaction set its test side is empty by construction |

No duplicate hashes in any split. **No corrected split was needed**, so none was
published; had one been, it would have appeared under a new name
(`split_<name>_corrected`) alongside the original, never replacing it. The
upstream column is never modified.

**The temporal split is primary.** The protocol hold-out is reported separately.
The cross-chain split is kept as metadata.

### Validation partition

Carved out of **training rows only**, by whole incident groups and by time, so no
group straddles a boundary and validation stays earlier than test:

| partition | rows | attacks | negatives | time range |
|---|---|---|---|---|
| train | 586 | 227 | 359 | ≤ 2024-08-22 |
| validation | 147 | 30 | 117 | 2024-08-22 → 2024-12-29 |
| test | 899 | 287 | 612 | from 2025-01-01 |

`data/splits/primary_with_validation.parquet` is authoritative — `verify-splits`
builds it on top of a corrected assignment whenever one is needed, so training
always reads one file. Note the validation attack count is small (30): that is
the honest consequence of keeping incidents whole and validation in the past, and
it limits how finely a threshold can be tuned.

## Tasks

| task | positives | controls | ambiguous (left unresolved) | detectors |
|---|---|---|---|---|
| `exploit` *(main)* | 386 | 1,088 | — | BlockGPT, BlockScan, BlockLens, FT-Transformer |
| `key_compromise` | 158 | 1,088 | — | the same four |
| `price_manipulation` | 35 | 1,088 (frozen) | 40 | all five, DeFiGuard included |

Key compromises are excluded from the main task's positives, because a stolen key
leaves no contract-level weakness to detect, and are **reported separately rather
than merged into the main number**. BlockGPT, BlockScan, BlockLens and the
FT-Transformer can also be evaluated across general exploit families.

### The price-manipulation mapping

Reproducible and documented, over the release's own
`step3_oracle/output/attack_txs_accepted.csv` fields `vuln_type` and
`scwe_titles`. Patterns live in `PRICE_MANIPULATION_RULES`
(`src/extended_bench/tasks.py`) and every per-transaction decision, with the patterns it
matched, is written to `price_manipulation_decisions.parquet`.

- **included**: `vuln/oracle/price-manipulation`, `vuln/oracle/spot-price`,
  `vuln/oracle/stale-price`, `vuln/logic/price-calculation`,
  `Vulnerable Price Dependency`; or an SCWE title containing
  "Price Oracle Manipulation" or "Reliance on Low-Liquidity Spot Prices".
- **ambiguous, left unresolved**: `vuln/defi/sandwich-attack` and
  `vuln/defi/slippage` (ordering and missing guards, not a manipulated price
  read), `vuln/arithmetic/rounding`, and the SCWE titles
  "Missing Slippage Protection", "Extractable Value from Predictable Transaction
  Ordering", "ERC4626 Share Inflation via Donations", "Inconsistent Rounding
  Direction".
- **conflict rule**: a record matching any ambiguous pattern **stays ambiguous**
  even if it also matches an include pattern — the conflict *is* the ambiguity.
- Ambiguous records enter neither the positives nor the controls; all 40 are
  listed.
- Every one of the 544 attacks had a source record, so nothing was dropped for
  want of a mapping input.

The **legitimate control hashes are frozen** with the task: the hash list is
written to `task_price_manipulation.parquet` and its digest into `tasks.json`
(`control_keys_sha256`), so a later run cannot quietly redefine the controls.
`tests/test_real_release.py` asserts the identifiers line up across the five
eligible detectors.

## The prediction format

A CSV with `chain_id, tx_hash, model, version, split, status` required and
`score, score_direction, verdict, note` optional. Intake **refuses** rather than
warns:

- a duplicate row for one `(model, version, tx_key)`;
- a row claiming a **test hash was in training** ("test hashes must not appear in
  training");
- a declared split that disagrees with the frozen partition;
- `status: scored` with neither a score nor a binary verdict;
- an undeclared or unknown `score_direction` (`higher_is_attack` /
  `lower_is_attack`; scores are normalised so higher always means attack);
- a malformed hash or chain id, or a non-binary verdict.

Exactly **one prediction or one explicit failure per eligible hash** is required;
`status` may be `scored`, `failed`, `skipped` or `unsupported_input`. A hash with
no row at all is reported as missing and is **not** scored as a negative. Attack
labels never enter a detector's input at scoring time: this module reads the
predictions and the frozen manifest, and the two meet only here.

## Metrics

- The **operating threshold is selected on the validation partition only**
  (`max_f1` by default, or `target_fp_per_1k`), and the selection record states
  what it was fitted on and how many rows it saw. With no scored validation rows,
  no thresholded test metric is reported.
- Test results carry recall, precision, F1, average precision, **realised** false
  positives per 1,000 labeled negatives *and the raw count against its own
  denominator* (`false_positives` out of `negatives_scored`), incident-weighted
  recall, **recall per attack class** with its eligible and scored counts, and
  eligible/scored counts by class. A class whose transactions were not all
  scored reports both `recall` (over what was scored) and `recall_over_eligible`
  (over everything it should have scored), so coverage cannot flatter it.
- A threshold can be **carried** from another task's selection rather than
  chosen again (`--thresholds-from`), and the record says which file it came
  from. That is what the key-compromise task does: its positives are absent from
  the validation partition, so choosing a threshold there would be choosing on
  nothing.
- A **binary-only detector** is reported at its actual operating point and gets
  no ranking metric, with that stated.
- A **paired comparison** runs on the hashes every model actually scored, next to
  each model's coverage of the full transaction set.
- Sampled negatives support historical comparison. **Alerts per day would require
  traffic observation and are not reported.** External pretraining and possible
  test overlap must be documented when a model is added.

## The historical run

Scored from the assembled records - the same ones the detector-input audit
judges, with the call nesting recovered from the public BigQuery traces view and
the creation frames' `action.init` backfilled. **No blockchain data was collected
for this experiment.**

Two facts about the split shape every number below:

- **every key compromise is in the test partition** (158 of them; train and
  validation hold only `exploit` attacks). No model saw one during training or
  threshold selection, so key-compromise recall measures transfer to an unseen
  attack class, not fit;
- the test partition carries **612 labeled negatives**, which is the denominator
  behind every false-positive count here.

### BlockScan: the authors' model, end to end

The pinned revision ships code and nothing else. Four assets it needs, and what
each decides:

| asset | what it decides | source |
|---|---|---|
| `config/top_20k_address.txt` (7,330 entries) | which addresses survive; everything else becomes `[OOV]` and is then deleted | the authors' Drive release |
| `config/top_20k_hash.txt` (67 entries) | the same, for function selectors | the authors' Drive release |
| `config/tokenizer` | their WordPiece tokenizer (`BertTokenizerFast`, 30,000 tokens) | the authors' Drive release |
| `model/rope_roberta` | the checkpoint: `RobertaForMaskedLM`, 12 layers, 768 hidden, 124,303,449 parameters | the authors' Drive release (`model.zip`, 439.7 MB) |

The README distributes all four through a Google Drive link - the authors' public
release - and `bench score-blockscan` records each file's SHA-256 in its run
artifact, so the numbers are pinned to the exact copy that produced them. The
checkpoint was read with `weights_only=True` and re-saved as `model.safetensors`
before any model code touched it, and it fills the patched architecture exactly:
**0 missing, 0 unexpected, 0 mismatched keys**.

**What had to be worked around, and why it is not a substitution.** The authors'
code assumes an NVIDIA GPU and their own dependency set. Three shims stand
between it and this machine, and each is declared in the run artifact:

1. `replace_roberta_attn()` calls `torch.cuda.get_device_capability()`
   unconditionally - only to switch flash attention off on pre-A100 cards. Flash
   attention is already off on this path (`_use_flash_attn=False`), so the probe
   reports `(0, 0)` and the function proceeds to do its real work: installing the
   authors' rotary-embedding attention. The artifact records
   `attention_module = src_eth.foundation_model`, which is the proof that their
   attention, not Hugging Face's, is what ran.
2. The scorer moves the model and every tensor with `.cuda()`. With no CUDA
   device those become identity and the same arithmetic runs on the CPU.
3. `foundation_model.py` imports `xformers` at module scope but calls it only
   when flash attention is on. The stub installed in its place **raises** on any
   attribute access, so the inference path cannot quietly use something else. It
   never fired.

Their pinned set (torch 2.1.0, transformers 4.32.0) needs numpy 1 and this
project needs numpy 2, so the scorer runs in a separate interpreter and the
project shells out to it; the path is configurable (`BLOCKSCAN_PYTHON`) and
recorded.

**The smoke test gates the rest.** Before anything is scored, one *training*
transaction goes through the whole pinned chain - `extract_function_calls` ->
`write_all_traces` -> their tokenizer -> their checkpoint ->
`compute_abnormal_score` - and two things must hold, or the run stops:

- the score is finite: **5.0** for subject `1:0x19d3c588...`;
- a recovered nested call is present in the ids the model was **actually fed**.
  The check is made on the decoded input, not on the conversion: the child frame
  (`CALL` -> `0xc02aaa39...`, parent frame 0, depth 1) appears in the decoded
  sequence, and one nested-call block survives beyond the root call and the logs.
  Without the trace recovery there would be no such block at all.

**What the authors' pipeline does to our traces.** Both effects are theirs, and
both are reported rather than worked around:

| | train | validation | test |
|---|---|---|---|
| transactions scored | 586 | 147 | 899 |
| truncated at their 1024-token limit | 196 (33.4 %) | 25 (17.0 %) | 183 (20.4 %) |
| median model tokens before truncation | 490 | 219 | 98 |
| longest trace, in model tokens | 78,634 | 29,256 | 119,408 |
| trace tokens deleted as `[OOV]` | 24.4 % | 21.4 % | 20.7 % |

`write_all_traces` replaces every address or selector outside the two allow-lists
with `[OOV]` and then **removes** it (`remove_oov=True`, their default), so about
a fifth of each trace is sequence the model never sees. And because the score
counts wrongly predicted masked tokens while the number of masked tokens is 15 %
of the padded length, the score's **scale depends on how much of a trace survived
truncation**. That is a property of the published scorer, and it is visible in
the results below.

Scoring is deterministic: `detection.py` seeds numpy at import, masking is drawn
per transaction in a fixed file order, and a rerun of the validation partition
reproduced **147 of 147** scores exactly.

That import-time seeding has a consequence worth stating plainly, because it
initially defeated the seed sweep. `detection.py:41` calls `np.random.seed(42)`
when it is imported, which runs *after* this project's scorer applies its own
`--seed`. Every seed therefore produced byte-identical scores until the scorer
was changed to reseed after the import. The primary run is unaffected - it asked
for 42 and `detection.py` also imposes 42 - but any other seed was silently
ignored. Each run now reads the seed back out of `numpy.random.get_state()`
inside the scoring process and records it as `effective_numpy_seed`, and the
sweep refuses a run whose effective seed is not the one requested.

### DeFiGuard: three node features, `node_type` omitted

The graph is this project's own (`extended_bench.flows`): native value moves taken only
from frames that committed - with reverted ancestry resolved through the
recovered call trees - and token transfers from receipt logs, with the
ERC-20 / ERC-721 shapes separated where the standards separate them and left
`ambiguous` where they do not.

The paper's Table I lists four node features. Three are computable here and go
in, as five directional scalars: `frequency_in`, `frequency_out`,
`diversity_in`, `diversity_out`, `profit_score`. `node_type` - account kind
**and** source-code transparency - needs one `eth_getCode` per address plus an
external source-verification index, so it is **left out of the input dimension**
rather than defaulted to zero. A zero there would be a claim about every address
in the set.

Three graph-level indicators are appended at the readout: `log_nodes`,
`log_edges` and `no_transfers_observed`. The last one matters: 95 transactions
genuinely move nothing, which is a real outcome rather than a missing graph, so
they are scored with the fact stated instead of as an all-zero vector.

**The excluded transaction.** One *training* transaction is not scored at all:

```
1:0xeef10fc5170f669b86c4cd0444882a96087221325f8bf2f55d6188633aa7be7c
reason: receipt status unavailable (absent_pre_byzantium): cannot tell which
        frames committed
```

Its receipt predates EIP-658 and carries no status, so nobody can say which
frames committed and its native-flow side cannot be enumerated. It is reported
as `unsupported_input` with that reason rather than scored on a graph this
project does not have. Every other transaction keeps its nodes, edges, label and
partition exactly as the flow graph and the frozen split define them. A forward
pass on a **real** graph runs before training starts, and the run fails if it
does not produce a finite value.

### FT-Transformer: this project's baseline

The architecture is the paper's (arXiv:2106.11959): one token per feature from a
learned per-feature weight and bias, a `[CLS]` token, pre-norm Transformer blocks
with ReGLU feed-forwards, and a head that reads the `[CLS]` token alone.

Inputs come from `bench build-features`, unchanged. Everything learned is
learned on training rows only: the vocabulary was fitted on training rows by the
feature pipeline; the document-frequency cutoff applied here (a token must appear
in at least **5** training rows) reads that training-fitted frequency table;
`log1p` followed by standardisation uses training means and deviations, written
into the run artifact; and the epoch is chosen on validation average precision.

`tx_key`, `partition`, `label`, `usable` and `unusable_reason` are excluded by
name, and nothing else about a transaction - its incident, protocol, attack
class, label tier, source file, block timestamp or collection path - is in a
feature matrix at all. `features.NON_FEATURE_COLUMNS` is the list the pipeline
enforces, and a test asserts it.

Both documented views are trained and reported. The submitted model is the one
with the higher **validation** average precision, chosen before any test row was
scored.

### How all three were scored

Identically, and in this order: one continuous score per transaction with its
direction declared; the operating threshold chosen on the **validation**
partition only, by the same rule for every model (the threshold that maximises
validation F1); then **frozen** before the test partition was read. The
key-compromise task carries that same frozen threshold instead of choosing a new
one, because its positives are absent from validation.

The main task is `exploit`. Key compromises are scored and reported
**separately**, never folded into the main number.

### Results

The `exploit` task, test partition: **129 exploit attacks and 612 labeled
negatives** (741 rows, base rate 0.174). Every threshold was chosen on the
validation partition by the same rule - maximum validation F1 - and frozen
before a single test row was read.

| model | threshold | AP | precision | recall | F1 | false positives | incident-weighted recall | coverage |
|---|---|---|---|---|---|---|---|---|
| **DeFiGuard** (paper reimpl., 3 features) | 0.6156 | **0.703** | 0.551 | **0.760** | 0.638 | 80 / 612 | **0.748** | 741 / 741 |
| **FT-Transformer** (tx-receipt view) | 0.3740 | 0.682 | **0.586** | 0.736 | **0.653** | **67 / 612** | 0.697 | 741 / 741 |
| **BlockScan** (authors' checkpoint, zero-shot) | 85 tokens | 0.388 | 0.444 | 0.713 | 0.548 | 115 / 612 | 0.672 | 741 / 741 |

Every model scored every eligible test transaction, so the paired comparison
runs on all 741 rows and the table above *is* the paired comparison. The single
transaction no model-independent graph exists for
(`1:0xeef10fc5...`, pre-Byzantium receipt) is a **training** row, which is why
DeFiGuard's test coverage is still complete; it is reported as
`unsupported_input` and stays in its own cohort-wide denominator
(1,631 of 1,632 scored).

Validation-to-test movement is worth reading next to those numbers: DeFiGuard
went from validation F1 0.893 to test 0.638, the FT-Transformer from 0.772 to
0.653. The validation partition holds 30 attacks, so a threshold chosen there
is chosen on very little, and the test partition is a later, harder period.

### Recall by attack class

| model | `exploit` (129) | `key_compromise` (158) |
|---|---|---|
| DeFiGuard | 0.760 | **0.000** (AP 0.265) |
| FT-Transformer | 0.736 | **0.000** (AP 0.202) |
| BlockScan | 0.713 | **0.000** (AP 0.197) |

**No model flagged a single key compromise** at its frozen threshold - 0 of 158,
for all three. The ranking metric is barely better: against a base rate of
0.205 on that task's 770 test rows, DeFiGuard's AP is 0.265, the FT-Transformer's
0.202 and BlockScan's 0.197, so two of the three rank key compromises *no better
than chance*.

The denominator is misleading, though: those 158 transactions come from only
**two** incidents, one of which supplies 96.8 % of them. Counted per incident the
result is 0 of 2. See [Why the key-compromise recall is zero](#why-the-key-compromise-recall-is-zero).

This is the expected shape of the result rather than a bug, and the task
definition says why: a stolen key produces a transaction that is valid in every
on-chain respect. Nothing in a call tree, a flow graph or a selector histogram
distinguishes "the owner moved the funds" from "someone with the owner's key
moved the funds". It is also a pure transfer test - every key compromise sits in
the test partition, so no model saw the class during training or threshold
selection.

### Pooled top-k, as BlockScan Table 2 reports it

Every number above depends on a threshold. The top-k view does not: rank all
741 test transactions by one score, take the top *k*, count the attacks. That
is the only comparison a method with no fitted operating point can enter, so
the raw `masked_tokens` length signal competes here on equal terms with the
three detectors. `bench topk` runs it over the saved predictions.

Ties are broken by **ascending `tx_hash`** - fixed by the data, never by the
label. Where the score at rank *k* repeats past rank *k*, the realised count is
reported with the range reachable by any valid ordering of that tied block, and
with the count expected if the block were shuffled at random.

| method | k | attacks | false alerts | P@k | R@k | FPR | tie range | E[tie] |
|---|---|---|---|---|---|---|---|---|
| BlockScan | 5 | 0 | 5 | 0.000 | 0.000 | 0.0082 | - | - |
| BlockScan | 10 | 1 | 9 | 0.100 | 0.008 | 0.0147 | 1-1 | 1.0 |
| BlockScan | 15 | 1 | 14 | 0.067 | 0.008 | 0.0229 | - | - |
| DeFiGuard | 5 | **5** | 0 | **1.000** | 0.039 | 0.0000 | - | - |
| DeFiGuard | 10 | **10** | 0 | **1.000** | 0.078 | 0.0000 | - | - |
| DeFiGuard | 15 | 13 | 2 | 0.867 | 0.101 | 0.0033 | - | - |
| FT-Transformer | 5 | 4 | 1 | 0.800 | 0.031 | 0.0016 | - | - |
| FT-Transformer | 10 | 9 | 1 | 0.900 | 0.070 | 0.0016 | - | - |
| FT-Transformer | 15 | 13 | 2 | 0.867 | 0.101 | 0.0033 | - | - |
| length alone * | 5 | 2 | 3 | 0.400 | 0.016 | 0.0049 | **0-5** | 2.6 |
| length alone * | 10 | 5 | 5 | 0.500 | 0.039 | 0.0082 | **0-10** | 5.2 |
| length alone * | 15 | 7 | 8 | 0.467 | 0.054 | 0.0131 | **0-15** | 7.9 |

`P@k` = attacks / k. `R@k` = attacks / 129, so it is bounded by k/129 and
should be read as the share of attacks surfaced. `FPR` = false alerts / 612.
`attacks + false alerts == k` is asserted in every row, not assumed.

**DeFiGuard's queue is clean at the top**: its first ten alerts are ten
attacks, and the first false alert appears at rank 12. The FT-Transformer is
close behind at 9 of 10. Both beat their own AP ranking would suggest, because
AP integrates over the whole list while an analyst only ever works the head of
it.

**BlockScan inverts.** Its top five are all negatives, and the first exploit
appears at rank 8. The transactions it ranks highest are contract deployments
and complex DeFi traffic with scores of 136, 129, 128 - above the highest
exploit in the partition. For a fixed alert budget it is worse than useless
here, and this is the same length artifact seen from the operational end: the
longest traces in this set are benign.

**`*` the length baseline's top-k is not a measurement.** `masked_tokens`
saturates: a truncated trace is padded to 1024 tokens and 15 % of that is
exactly 153, so **185 of 741 transactions (25 %) share the single score 153**,
97 of them attacks. Every k below 185 therefore falls entirely inside one tie,
the hash order alone picks the members, and the reachable range is the whole
0-k. That the realised counts (2, 5, 7) land almost exactly on the random-order
expectation (2.6, 5.2, 7.9) is the confirmation. Its AP of 0.492 is real, but
its top-k is a lottery and must not be read as a ranking.

#### Top 10: BlockScan against length alone

| | attacks | false alerts | P@10 |
|---|---|---|---|
| BlockScan | 1 | 9 | 0.100 |
| length alone | 5 | 5 | 0.500 |

Their top-10 hashes overlap in **0 of 10**, which looks like disagreement and
is not. Length cannot order inside its 185-member tie, so its top 10 is an
arbitrary sample of that block - while **8 of BlockScan's top 10 fall inside the
same block**. Over all 741 transactions the two rankings correlate at
Spearman **0.964**. The methods agree almost entirely on *which* transactions
are the longest; they differ only in ordering within the saturated group, and
only BlockScan can order there at all. The zero overlap is an artifact of the
tie, and reporting it without the block comparison would be misleading.

### How much of the top-k result is the seed?

One top-k table is one draw. Three of the four methods depend on a random seed -
BlockScan's scorer masks a random 15 % of each padded sequence, and both trained
models have seeded initialisation and batch order - so a one- or two-attack gap
in a ten-alert queue could be nothing but the seed. `bench seed-sweep` re-runs
the benchmark over seeds 42-51 and reports every run.

Four rules make the sweep usable as evidence:

- **every seed is kept.** No filtering, no best-of, no dropping an unfavourable
  draw. A sweep that discards its bad runs measures nothing;
- **seed 42 is verified before the rest are launched.** It is re-run and checked
  against the existing primary artifacts, and a mismatch stops the sweep rather
  than averaging a different configuration with the published one. All three
  reproduced: BlockScan 899 of 899 test scores identical, DeFiGuard the same
  selected epoch 13 of 44, the FT-Transformer the same epoch 153 of 184 and the
  same validation AP to every digit;
- **the primary artifacts are never touched.** Each run writes to
  `data/evaluation/seeds/seed_NN/<method>/`, and `data/evaluation/detectors` is
  read for comparison only;
- **the effective seed is read back from inside each process** - BlockScan from
  `numpy.random.get_state()`, the trained models from `torch.initial_seed()` -
  and a run whose effective seed is not the one requested is an error, not a row.

Only the seed varies. The FT-Transformer's view stays `tx-receipt`, the one
selected on validation at seed 42; re-selecting it per seed would vary two
things at once.

#### The ten runs

Attacks found at each cutoff, with average precision and the number of distinct
attack incidents behind the top ten. All 30 runs ranked the same 741 hashes and
recorded an effective seed equal to the one requested.

| seed | BlockScan @5/@10/@15 | AP | inc@10 | DeFiGuard @5/@10/@15 | AP | inc@10 | FT-Transformer @5/@10/@15 | AP | inc@10 |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 0 / 1 / 1 | 0.388 | 1 | 5 / 10 / 13 | 0.703 | 9 | 4 / 9 / 13 | 0.682 | 6 |
| 43 | 0 / 0 / 1 | 0.372 | 0 | 4 / 7 / 12 | 0.629 | 7 | 2 / 6 / 10 | 0.649 | 6 |
| 44 | 0 / 2 / 3 | 0.396 | 2 | 5 / 9 / 13 | 0.692 | 8 | 5 / 10 / 12 | 0.628 | 7 |
| 45 | 0 / 1 / 2 | 0.391 | 1 | 5 / 8 / 12 | 0.667 | 7 | 5 / 9 / 14 | 0.728 | 6 |
| 46 | 0 / 1 / 4 | 0.406 | 1 | 4 / 9 / 14 | 0.706 | 9 | 4 / 9 / 14 | 0.670 | 6 |
| 47 | 0 / 1 / 3 | 0.384 | 1 | 4 / 7 / 12 | 0.677 | 6 | 4 / 8 / 13 | 0.647 | 6 |
| 48 | 0 / 2 / 5 | 0.388 | 2 | 5 / 7 / 12 | 0.647 | 6 | 4 / 8 / 11 | 0.689 | 8 |
| 49 | 0 / 2 / 3 | 0.390 | 2 | 5 / 9 / 13 | 0.688 | 7 | 3 / 6 / 10 | 0.609 | 6 |
| 50 | 0 / 1 / 3 | 0.384 | 1 | 4 / 8 / 11 | 0.669 | 7 | 5 / 8 / 12 | 0.636 | 8 |
| 51 | 0 / 0 / 2 | 0.388 | 0 | 5 / 9 / 13 | 0.659 | 9 | 5 / 9 / 13 | 0.685 | 8 |

#### Top ten across all ten seeds

| method | the ten counts | mean | range | sd | AP mean [min-max] |
|---|---|---|---|---|---|
| BlockScan | 1, 0, 2, 1, 1, 1, 2, 2, 1, 0 | **1.1** | 0-2 | 0.74 | 0.389 [0.372-0.406] |
| DeFiGuard | 10, 7, 9, 8, 9, 7, 7, 9, 8, 9 | **8.3** | 7-10 | 1.06 | 0.674 [0.629-0.706] |
| FT-Transformer | 9, 6, 10, 9, 9, 8, 8, 6, 8, 9 | **8.2** | 6-10 | 1.32 | 0.662 [0.609-0.728] |

Each model's own spread is about two to four attacks wide, so a single-seed gap
of one or two means nothing. The seed-42 run was a *favourable* draw for both
trained models: DeFiGuard's 10 was its best of ten and the FT-Transformer's 9 is
above its mean. Reporting seed 42 alone would overstate both by roughly one
attack.

#### Head to head, per seed

| comparison | W / T / L | win rate | mean margin | margin range |
|---|---|---|---|---|
| DeFiGuard vs BlockScan | **10 / 0 / 0** | 100 % | +7.2 | +5 to +9 |
| FT-Transformer vs BlockScan | **10 / 0 / 0** | 100 % | +7.1 | +4 to +9 |

Both trained models beat BlockScan on **every** seed, and the worst margin of
any run (+4) is larger than the whole spread of any model. The gap is not a
seed artifact. DeFiGuard against the FT-Transformer is the opposite case: means
of 8.3 and 8.2 with ranges that almost coincide, so these ten runs do not
separate them and no ordering between the two should be claimed.

The incident counts say the queues are not one incident repeated: DeFiGuard's
top ten trace to 6-9 distinct incidents and the FT-Transformer's to 6-8, while
BlockScan's one or two attacks come from 0-2.

#### Ties crossing a cutoff

Twenty of the ninety (method, seed, k) cells had the score at rank k repeat past
rank k; each is listed in `seed_sweep.json` with the reachable range. They do not
change the picture - the widest is DeFiGuard at seed 45, k=5, where 11
transactions share a score of 1.0 for five slots and the realised 5 could have
been as low as 2 - and no tie range for a trained model reaches BlockScan's
counts. BlockScan's own ties are narrow (2-5 transactions, ranges of at most one
attack).

### Why the key-compromise recall is zero

A recall of 0.000 over 158 transactions sounds like 158 independent failures. It
is not. `bench analyze-misses` asks two questions about any such miss, and
writes the answers to `data/evaluation/miss_analysis_key_compromise.json`.

**How many events produced those transactions?** Two.

| incident | protocol | transactions | share | when |
|---|---|---|---|---|
| 260 | BtcTurk | 153 | **96.8 %** | 2025-08-14, blocks 23138828-23140155 |
| 256 | WOO X | 5 | 3.2 % | 2025-07-24, blocks 22989074-22989614 |

The Herfindahl index of the per-incident shares is 0.939 against a minimum of
0.500 for two incidents: one event supplies almost everything. Counted per
incident rather than per transaction, the result is **0 of 2** for all three
models - one exchange hot-wallet drain, swept over about 1,300 blocks of a
single afternoon, missed 153 times. That is one miss repeated, and the 158-row
denominator overstates how much independent evidence sits behind it.

Reported both ways, because the per-transaction figure is the one that inflates:

| model | transactions detected | incidents detected |
|---|---|---|
| DeFiGuard | 0 / 158 | 0 / 2 |
| FT-Transformer | 0 / 158 | 0 / 2 |
| BlockScan | 0 / 158 | 0 / 2 |

**What do the scores look like against a fair control?** 148 of the 158 are a
single ERC-20 `transfer(address,uint256)` emitting one `Transfer` event; the
five WOO X transactions carry no calldata and no logs at all. So the class is
the most ordinary shape on the chain, and comparing it against a negative pool
that is mostly multi-call DeFi traffic would flatter any detector that merely
separates simple from complex. The contrast is therefore run inside one shape,
with every threshold left exactly as frozen:

| model | key compromises (148) | benign, same shape (36) | AUC |
|---|---|---|---|
| BlockScan | median 7, range 3-20 | median 7, range 5-99 | **0.506** |
| DeFiGuard | median 0.1268, range 0.1268-0.3161 | median 0.1268, range 0.1268-0.9829 | **0.465** |
| FT-Transformer | median 0.07743, range 0.07743-0.07762 | median 0.07743, range 0.07743-0.9209 | **0.442** |

All three sit at chance. DeFiGuard assigns 148 transactions **two distinct score
values**, the FT-Transformer three, and its whole range spans 0.0002 - the models
are not weakly separating these from ordinary transfers, they are returning
their prior for "a plain transfer" and cannot see the label at all.

Against the set's own negative categories the same picture holds, and shows the
confound the matched contrast removes. Flag rate at the frozen threshold, with
AUC for the class over that group:

| negatives | n | BlockScan | DeFiGuard | FT-Transformer |
|---|---|---|---|---|
| `ordinary` | 98 | 0.0 %, AUC 0.799 | 0.0 %, AUC 0.536 | 0.0 %, AUC 0.131 |
| `financial_hard` | 147 | 0.0 %, AUC 0.674 | 0.7 %, AUC 0.543 | 0.0 %, AUC 0.238 |
| `behavioral_hard` | 245 | 44.1 %, AUC **0.000** | 27.8 %, AUC 0.309 | 26.1 %, AUC 0.047 |
| `deployment` | 122 | 5.7 %, AUC 0.647 | 9.0 %, AUC 0.662 | 2.5 %, AUC 0.035 |
| key compromises | 158 | 0.0 % | 0.0 % | 0.0 % |

Two readings, and the second is the real one. Against the *ordinary* and
*financial_hard* negatives - mostly plain and high-value transfers - key
compromises are at or barely above chance, and under the FT-Transformer they
rank *below* them. Against `behavioral_hard` - the multi-call DeFi traffic -
BlockScan's AUC is **0.000**: every one of the 158 scores below every one of the
245, and that pool draws a 44.1 % flag rate while the attacks draw 0 %. The
detector is not ranking malice, it is ranking trace complexity, and these
attacks are the simplest transactions in the partition.

**What this means.** The zero is not evidence that these detectors fail against
many kinds of compromise; this set contains two, and the models are untested
against the rest. It is evidence of something narrower and firmer: at the
feature level all three operate on, a hot-wallet drain by a stolen key is
indistinguishable from a legitimate transfer, so no threshold on these scores
can separate them. Catching this class needs evidence none of the three
consumes - account history, counterparty novelty, withdrawal cadence, the
destination's prior - not a lower threshold on these.

### What the scores are actually made of

The BlockScan number deserves one more layer of scrutiny, because its published
scorer counts *wrongly predicted masked tokens* and masks 15 % of the padded
sequence. On this transaction set, measured on the same 741 test rows:

| signal | AP |
|---|---|
| sequence length alone (`masked_tokens`) | **0.492** |
| the pinned score (count of wrong predictions) | 0.388 |
| the length-normalised rate (`score / masked_tokens`) | 0.125 |

The pinned score correlates **0.976** with the masked-token count, exploit
attacks carry far longer traces than negatives (mean 135 masked tokens against
51), and **75.2 % of exploit attacks were truncated at 1024 tokens against
14.1 % of negatives**. Divide the length out and the signal drops below the
0.174 base rate.

So on this set the authors' score behaves largely as a trace-length statistic.
Two things must be said with that, and both limit how far it generalises:

- the model is being run **well outside its distribution**. Its OOV allow-lists
  hold 7,330 addresses and 67 selectors, which deletes about a fifth of every
  trace here, and a fifth to a third of traces are cut at 1024 tokens. The
  authors' own evaluation was on data their allow-lists were built from;
- it is **zero-shot**: the checkpoint is used as published, with no fine-tuning
  on this transaction set, while DeFiGuard and the FT-Transformer were fitted on
  its training partition. The comparison is between a pretrained detector used
  as shipped and two models trained here, and the table should be read that way.

**Pretraining and overlap.** The checkpoint is dated 2024-01-25 in the authors'
README and the archive was built on 2024-02-07, both earlier than the test
partition, which starts 2025-01-01: the pretraining corpus cannot contain a test
transaction of this set. It may overlap this set's train and validation
partitions, which only matters for the smoke test and for the threshold chosen
on validation, and it is recorded here because an added model must document its
external pretraining.


## Parity with the pinned upstream evaluator

`bench evaluate` runs the release's own `step4_benign/evaluate.py` as a
subprocess, against an Ethereum-only copy of `combined.csv` written into a
working directory (the upstream file is never modified), and compares it with a
local replica on a fixed prediction fixture.

**Status: verified.** 16 shared keys compared — `rows`, `attacks`, `negatives`,
`incidents`, `without_prediction`, `tp`, `fp`, `fn`, `tn`, `precision`, `recall`,
`f1`, `false_positive_rate`, `recall_incidents_equal`, `split`, `track` — with
**zero differences** at tolerance 1e-9. That covers track membership (a track
keeps every negative and filters attacks by category), incident weighting (the
mean over incidents of the share of their attacks flagged) and the shared
metrics. The weight and negative-handling rules were read out of the upstream
script itself, not assumed. Without the evaluator, parity is marked
`unverified` instead.

One convention differs on purpose, and is recorded with the result: **upstream
counts a benchmark row with no prediction as not flagged**, while this project's
own metrics require an explicit row per eligible hash. On the fixture run the
upstream recall is 0.6124 over 129 attacks (2 unpredicted rows counted as
not-flagged) and the project recall is 0.6172 over the 128 attacks that carried a
prediction, with the failures reported separately. Project-specific metrics and
Ethereum-only results are identified as such.

## Artifacts of the historical run

| what | where |
|---|---|
| per-transaction predictions, every model, with each one's extra columns | `data/evaluation/predictions/per_transaction.parquet` |
| the same, one score column per model, aligned by transaction | `data/evaluation/predictions/per_transaction_scores.parquet` |
| the evaluator's intake file | `data/evaluation/predictions/predictions_all.csv` |
| coverage, plus each model's variant, config and seed in one place | `data/evaluation/predictions/comparison.json` |
| BlockScan run: asset SHA-256s, truncation and OOV figures, smoke test | `data/evaluation/detectors/blockscan_run.json` |
| DeFiGuard run and checkpoint | `data/evaluation/detectors/defiguard_run.json`, `defiguard_gnn.pt` |
| FT-Transformer run (both views) and checkpoints | `data/evaluation/detectors/ft_transformer_run.json`, `ft_transformer_*.pt` |
| the exploit-task evaluation | `data/evaluation/evaluation_exploit.json` |
| the key-compromise evaluation | `data/evaluation/evaluation_key_compromise.json` |
| why that recall is zero | `data/evaluation/miss_analysis_key_compromise.json` |
| the pooled top-k table | `data/evaluation/topk/topk_metrics.json` |
| the top-k selected hashes | `data/evaluation/topk/topk_selections.{csv,parquet}` |
| the seed sweep | `data/evaluation/seeds/seed_sweep.json` |
| per-hash scores for every sweep run | `data/evaluation/seeds/seed_sweep_scores.{csv,parquet}` |
| each sweep run's own artifacts | `data/evaluation/seeds/seed_NN/<method>/` |

## Reproducing the historical run

```sh
conda run -n extended_bench bench score-blockscan --smoke-only    # the gate
conda run -n extended_bench bench score-blockscan
conda run -n extended_bench bench train-defiguard
conda run -n extended_bench bench train-ft-transformer --epochs 250 --patience 30
conda run -n extended_bench bench compare-detectors
conda run -n extended_bench bench evaluate \
  --predictions data/evaluation/predictions/predictions_all.csv \
  --task exploit --out data/evaluation/evaluation_exploit.json
conda run -n extended_bench bench evaluate \
  --predictions data/evaluation/predictions/predictions_all.csv \
  --task key_compromise --out data/evaluation/evaluation_key_compromise.json \
  --thresholds-from data/evaluation/evaluation_exploit.json --track key_compromise
conda run -n extended_bench bench analyze-misses --attack-class key_compromise
conda run -n extended_bench bench topk --task exploit
conda run -n extended_bench bench seed-sweep --seeds 42-51
```

BlockScan additionally needs the authors' assets under
`data/upstream/detectors/blockscan/{config,model}` and an interpreter holding
their pinned dependency set:

```sh
conda create -n blockscan python=3.11
conda run -n blockscan python -m pip install torch==2.1.0 transformers==4.32.0 \
  "numpy<2" "datasets==2.14.5" "pyarrow==15.0.2" tqdm safetensors
```

Training configurations are recorded in each run artifact. In short: DeFiGuard -
two directional message-passing layers, hidden 64, dropout 0.2, Adam at 1e-3
with weight decay 1e-4, batch 32, `BCEWithLogitsLoss` weighted by
negatives/positives, epoch chosen on validation AP (best at 13, stopped at 44);
FT-Transformer - `d_token` 16, 2 blocks, 4 heads, ReGLU, AdamW at 1e-4 with
weight decay 1e-5, batch 32, same loss, best epoch 153 of 184 on `tx-receipt`
and 121 of 152 on `full-calls-receipt`. Seeds are **42** everywhere: the masking
draw in BlockScan's scorer, and the initialisation and batch order of both
trained models.
## The fixture run

`fixtures/example_predictions.csv` is a deterministic pseudo-score over the 1,474
eligible hashes of the exploit task (1,471 scored, 3 explicit failures). It
exists to exercise intake, thresholding, metrics and parity end to end.

**It is not a detector, and no accuracy claim follows from it.** `--fixture-mode`
stamps that warning into the results file.
