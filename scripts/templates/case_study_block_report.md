# Retrospective incident replay: Ethereum block {{ meta['block_number']|fmt(",") }}

One block, every transaction in it, scored by four frozen detectors that were
fitted and thresholded before this block existed. Nothing here was retrained,
re-tokenised, re-thresholded or re-selected.

## 1. What was frozen

| | |
|---|---|
| chain | {{ meta['chain_id'] }} (Ethereum mainnet) |
| block | {{ meta['block_number']|fmt(",") }} |
| block hash | `{{ meta['block_hash'] }}` |
| timestamp (UTC) | {{ meta['block_timestamp_utc'] }} |
| transactions | {{ meta['transactions_in_block'] }} read, {{ meta['distinct_transaction_hashes'] }} distinct, block header declares {{ meta['declared_transaction_count'] }} |
| documented outflow | `{{ meta['documented_outflow_hash'] }}` |
| its position | transaction index {{ meta['documented_outflow_transaction_index'] }}, appearing {{ meta['documented_outflow_occurrences'] }} time in the block |

{{ meta['verification'] }}.

## 2. Evidence for the attribution

{{ evidence['attributed_count'] }} transactions are independently attributed to the incident, in
`incident_evidence.csv`; **one** of them is inside the scored block. Every on-chain check
agrees with its source: **{{ f(all_checks_agree) }}**.

| hash | block | UTC | role | in scored block | how the hash is tied to the incident |
|---|---|---|---|---|---|
{% for r in attributed %}
| `{{ r['tx_hash'] }}` | {{ r['block_number']|fmt(",") }} | {{ r['block_timestamp_utc'] }} | {{ r['incident_role'] }} | {{ 'yes' if r['in_scored_block'] else 'no' }} | {{ r['attribution_level'] }}: {{ r['match_basis'] }} |
{% endfor %}

The scored transaction's attribution does not rest on a wallet label. Binance's own
report establishes the incident and its mechanism; TRM and Range, independently, describe
one sweep precisely enough to be unique - 3 min 24 s after a 50-authorization EIP-7702
delegation at 20:20:59 UTC, moving 167,464 ETH and 63 tokens including about 1.615 billion
USDT - and the chain holds exactly one transaction that fits. The delegation is
`{{ delegation['hash'] }}` in block {{ delegation['block']|fmt(",") }} ({{ delegation['timestamp_utc'] }},
{{ delegation['authorizations'] }} authorizations); the documented hash follows it by
{{ documented['seconds_after_delegation'] }} seconds from the same
sender and moves {{ documented['usdt_transferred']|fmt(",.2f") }} USDT,
{{ documented['erc20_transfer_events'] }} ERC-20 transfers and
167,464.2479 ETH. Etherscan's page for the hash, read separately, names the same parties.

Sources, each with how much of it was actually read:

{% for s in evidence['sources'] %}
- **{{ s['id'] }}** ({{ s['kind'] }}; {{ s['retrieved'] }}): <{{ s['url'] }}>
  
  {{ s['claim'] }}
{% endfor %}

{{ evidence['attribution_rule']|capitalize }}.

## 3. Inputs

No RPC provider credential is configured, so the envelopes, receipts, logs and call
frames were read from the public BigQuery mainnet dataset instead of the collector's
Alchemy path, each query bounded to this block's own UTC day and block number. The
assembly, call-tree reconstruction, flow graphs and detector adapters are the
project's own, unchanged.

| | |
|---|---|
| records built | {{ coverage['records_built'] }} / {{ coverage['transactions'] }} |
| receipt status present | {{ coverage['with_receipt_status'] }} |
| transactions with logs | {{ coverage['with_logs'] }} |
| call trees reconstructed complete | {{ coverage['call_trees_complete'] }} |
| call frames recovered | {{ coverage['frames_total']|fmt(",") }} |
| flow graphs complete | {{ coverage['flow_graphs_complete'] }} |
| root cross-check disagreements | {{ coverage['root_cross_check_disagreements'] }} |

The {{ without_flow_graph }} transactions without a
complete flow graph are the block's reverted transactions (receipt status 0), kept as
rows with the reason recorded rather than dropped.

**A second source, checked afterwards.** Because the warehouse is not the source the
benchmark's collector would have used, the block was fetched again from keyless public
JSON-RPC nodes (`eth_getBlockByNumber` and `eth_getBlockReceipts`), every record was
rebuilt through the benchmark's own `from_rpc`, and what each detector would be handed was
compared with the warehouse-derived records (`rpc_crosscheck.json`):

| check | result |
|---|---|
| block hash, parent hash, timestamp | {{ 'agree' if header_agrees else 'DIFFER' }} |
| transaction hashes in index order | {{ crosscheck['header']['transactions_rpc'] }} from the node, order {{ 'identical' if crosscheck['header']['hash_order_agrees'] else 'DIFFERS' }} |
| FT-Transformer token counts | {{ crosscheck['ft_transformer_token_counts']['transactions_differing'] }} of {{ crosscheck['records_compared'] }} transactions differ |
| DeFiGuard graphs | {{ crosscheck['defiguard_graphs']['transactions_differing'] }} differ; {{ crosscheck['defiguard_graphs']['graphs_rpc'] }} built and {{ crosscheck['defiguard_graphs']['excluded_rpc'] }} excluded from either source |
| BlockScan staged extractor inputs | {{ crosscheck['blockscan_staged_inputs']['files_differing'] }} of {{ crosscheck['blockscan_staged_inputs']['files_rpc'] }} files differ |

The call frames come from the warehouse's traces view in both cases, which is also where
the benchmark's own recovered call trees came from.

## 4. Pipeline parity, before anything new was scored

The same code path was first run against benchmark fixtures and compared with the
primary run's stored artifacts:

| check | result |
|---|---|
| feature matrix, {{ parity['feature_matrix']['rows_compared'] }} benchmark rows x {{ parity['feature_matrix']['token_columns_compared'] }} token columns | {{ 'identical' if parity['feature_matrix']['identical'] else 'DIFFERS' }} |
| FT-Transformer scores, {{ parity['ft_transformer_scores']['rows_compared'] }} rows | max abs difference {{ parity['ft_transformer_scores']['max_abs_difference'] }} |
| DeFiGuard scores, {{ parity['defiguard_scores']['rows_compared'] }} rows | max abs difference {{ parity['defiguard_scores']['max_abs_difference'] }} |
| BlockScan smoke subject, the authors' pinned chain | score {{ parity['blockscan']['rescored'] }} against stored {{ parity['blockscan']['stored_score'] }}; token counts identical: {{ f(parity['blockscan']['tokens_identical']) }} |

## 5. The result

Thresholds and the comparison operator were read from `evaluation_exploit.json`
(`score >= threshold`, the evaluator's own comparison in
`extended_bench.evaluate.score_partition`; scores oriented so higher means attack). Ranks are score
descending, ties broken by ascending transaction hash - the benchmark's own rule,
which never consults a label.

| method | scored / block | target score | frozen threshold | alerted | other transactions at or above the threshold | top 5 / 10 / 15 |
|---|---|---|---|---|---|---|
{% for row in rows %}
| **{{ row['method'] }}** | {{ row['scored'] }} / {{ row['block_total'] }} | {{ f(row['target_score'], 4) }} | {{ f(row['threshold'], 5) }} | {{ f(row['target_alerted']) }} | {{ '-' if row['others_above_threshold'] is none else row['others_above_threshold'] ~ ' (unconfirmed)' }} | {{ f(row['in_top_5']) }} / {{ f(row['in_top_10']) }} / {{ f(row['in_top_15']) }} |
{% endfor %}

Ranks on the subset every method scored:

| method | rank on the 233 transactions every method scored |
|---|---|
{% for row in rows %}
| {{ row['method'] }} | {{ row['rank_on_common_subset'] }} / {{ row['common_subset_size'] }} |
{% endfor %}

### BlockScan against length alone

| | |
|---|---|
| hashes scored by both | {{ comparison['hashes_scored_by_both'] }} |
| Spearman rank correlation | {{ comparison['spearman_rank_correlation']|fmt(".3f") }} |
| top-10 overlap | {{ comparison['top_10_overlap'] }} / 10 |
| target rank, BlockScan | {{ comparison['target_rank_blockscan'] }} |
| target rank, length alone | {{ comparison['target_rank_length'] }} |

### What the target looks like to the tokenizer

| | |
|---|---|
| model tokens before truncation | {{ profile['model_tokens_before_truncation']|fmt(",") }} |
| model tokens actually scored | {{ profile['model_tokens_scored']|fmt(",") }} |
| masked tokens | {{ profile['masked_tokens'] }} |
| truncated at the authors' 1024-token limit | {{ f(profile['truncated_at_1024']) }} |
| trace tokens before / after OOV removal | {{ profile['trace_tokens_before_oov_removal']|fmt(",") }} / {{ profile['trace_tokens_after_oov_removal']|fmt(",") }} |
| receipt log events | {{ profile['receipt_log_events'] }} |
| call frames | {{ profile['call_frames'] }} |

{{ profile['note']|capitalize }}. BlockScan was shown the first
{{ profile['model_tokens_scored']|fmt(",") }} of {{ profile['model_tokens_before_truncation']|fmt(",") }} model tokens
({{ (100 * profile['model_tokens_scored'] / profile['model_tokens_before_truncation'])|fmt(".0f") }} %) - the
authors' own truncation - so most of the sweep never reached the model.

### Is BlockScan's verdict on the target a matter of the mask draw? (supplementary)

The primary result is seed 42 and stays seed 42. But BlockScan's score counts wrong
predictions over a *random* 15 % of positions, and the target sits
{{ (sensitivity['threshold'] - sensitivity['runs'][0]['target_score'])|fmt(".0f") }} below the threshold, so
the same staged block was rescored under seeds {{ sensitivity['seeds']|first }}-{{ sensitivity['seeds']|last }}
with nothing else changed (`blockscan_seed_sensitivity.json`; the effective seed was read
back inside each scoring process):

| seed | target score | alerted | target rank | other transactions at or above 85 |
|---|---|---|---|---|
{% for r in sensitivity['runs'] %}
| {{ r['seed'] }} | {{ r['target_score']|fmt(".0f") }} | {{ 'yes' if r['target_alerted'] else 'no' }} | {{ r['target_rank'] }} / {{ r['scored'] }} | {{ r['others_at_or_above_threshold'] }} |
{% endfor %}

The target crossed the frozen threshold on **{{ sensitivity['seeds_alerting_on_target'] }} of
{{ sensitivity['seeds']|length }}** seeds; its score ranged {{ sensitivity['target_score_min']|fmt(".0f") }}-{{ sensitivity['target_score_max']|fmt(".0f") }}
(mean {{ sensitivity['target_score_mean']|fmt(".1f") }}) and its rank {{ sensitivity['target_ranks']|min }}-{{ sensitivity['target_ranks']|max }}.
The seed-42 miss is not a draw.

## 6. The wallet-flow timeline, outside the ranking pool

Inside the scored transaction - one hash - {{ inside['token_transfer_events'] }} ERC-20 transfer
events across {{ inside['distinct_token_contracts'] }} distinct token contracts and one native
move of {{ inside['native_value_moves'][0]['ether']|fmt(",.6f") }} ETH, every one of them from
`{{ inside['token_transfer_senders'][0] }}` to `{{ inside['token_transfer_destinations'][0] }}`.
That is convergence **within a single transaction**.

Afterwards, and as **separate transaction hashes in later blocks**, that destination
originated {{ moves['outgoing_transactions'] }} transactions between {{ moves['first_utc'][:16].replace('T', ' ') }}
and {{ moves['last_utc'][:16].replace('T', ' ') }} UTC (blocks {{ later['first_block']|fmt(",") }}-{{ later['last_block']|fmt(",") }}).
Most of them are not transfers to anyone: {{ swap_calls }}
are swap calls addressed to DEX routers and {{ approvals }} are token
approvals, so the {{ later['distinct_destinations'] }} distinct `to` addresses of those transactions
are not {{ later['distinct_destinations'] }} wallets. What did move value out directly:

| | |
|---|---|
| plain native-value transfers | {{ moves['native_value_transfers'] }} transactions to {{ moves['native_value_distinct_recipients'] }} distinct addresses, {{ moves['native_value_total_ether']|fmt(",.0f") }} ETH in total |
| ERC-20 `transfer` calls | {{ moves['erc20_transfer_calls'] }} transactions, {{ moves['erc20_transfer_distinct_token_contracts'] }} token contracts, {{ moves['erc20_transfer_distinct_recipients'] }} distinct recipients |
| distinct direct recipients, either kind | {{ moves['distinct_value_recipients_native_or_erc20'] }} |

The largest native outflows went to
{% for d in moves['native_value_top_recipients'][:2] %}`{{ d['address'] }}` ({{ d['ether']|fmt(",.0f") }} ETH in {{ d['transactions'] }} tx, from {{ d['first_utc'][:16].replace('T', ' ') }} UTC){% if not loop.last %}, {% endif %}{% endfor %}.
The total leaving exceeds the 167,464 ETH of the scored transaction because the hot wallet
was swept again afterwards (TRM lists re-sweeps at 20:41, 20:59, 21:04, 21:44, 22:39 and
23:56 UTC); those are other hashes and are not scored here.

Independent corroboration of the split is partial. Range reports "the collection wallet
funding 15 fresh wallets, one of which received 17,260 ETH at 05:15 UTC on October 30",
and the chain shows exactly one such transfer
(`{{ range_match['hash'] }}`, block
{{ range_match['block']|fmt(",") }},
{{ range_match['timestamp_utc'][:19].replace('T', ' ') }} UTC), recorded
in the evidence table as a later movement. Fireblocks reports that "one receiving address
collected an estimated $3.52B within 40 minutes". Neither source gives an address or a
hash, so the convergence on *this* address is tied to them by that one matched transfer
and by the scored transaction itself, and the other recipients stay unconfirmed.

**Was the common destination a contract?** No, and the evidence is direct:
`eth_getCode` for `{{ code['destination']['address'] }}` returns `{{ code['destination']['code_at_block'] }}`
(no code) both at block {{ meta['block_number']|fmt(",") }} and at the latest block, and the address
originates transactions. Etherscan shows it as "Address (EOA)". The warehouse's `accounts`
view reports `is_contract = true` for it and for every other address involved, including
ones with the empty-code hash, so that flag is not usable evidence and is not relied on.

**The hot wallet was not a contract either, but it was running one.** At block
{{ meta['block_number']|fmt(",") }} `eth_getCode` for Binance 14 returns
`{{ code['hot_wallet']['code_at_block'] }}` - the 23-byte EIP-7702 delegation designator `0xef0100`
followed by `{{ code['hot_wallet']['delegate_at_block'] }}`, the address the 50 authorizations of
the delegation transaction name. At the latest block it returns `{{ code['hot_wallet']['code_latest'] }}`,
consistent with Binance's statement that it cleared the delegation at 00:10 UTC on
30 October. The scored transaction is an ordinary type-2 call *to* the hot wallet, which is
why a single transaction could move 63 tokens out of an externally owned account.

No detector is credited for any of these later movements: credit is given only for a
scored hash inside the block that crossed a frozen threshold.

## 7. What the run cost

| | |
|---|---|
| credentialed RPC calls made | 0: no provider credential is configured in `.env` |
| keyless public-node calls (audit only) | about 30: the block and its receipts for the cross-check, `eth_getCode` for three addresses, and five neighbouring blocks to locate the delegation; no scored input came from them |
| RPC calls the collector planned | {{ planned_calls }} ({% for method, n in planned_by_method %}{{ n }} x {{ method }}{% if not loop.last %}, {% endif %}{% endfor %}), priced at {{ alchemy_units }} Alchemy CU |
| BigQuery jobs | {{ job_count }} |
| bytes billed | {{ billed|fmt(",") }} ({{ (billed / 1024 ** 3)|fmt(".2f") }} GiB) |
| cumulative cap (unchanged) | {{ budget['total_bytes']|fmt(",") }} |
| spent after this run | {{ budget['spent_bytes']|fmt(",") }} |
| remaining | {{ budget['remaining_bytes']|fmt(",") }} |

Every query was dry-run first and refused if it exceeded the remaining cap; the
per-job estimates and the billed bytes are in `warehouse_sources_report.json`,
`trace_backfill_report.json` and `wallet_flow_timeline.json`.

## 8. Coverage failures and limits

- **No DeFiHackLabs entry exists for this incident.** The request expected an
  incident-level entry there. The index (213,090 bytes) and the `src/test/2026-10`
  directory (24 PoCs) were read on 2026-11-29, the day of the repository's latest commit:
  there is no 2026-10-29 entry, no Binance entry and no mention of the hash. That
  corroboration is unavailable; Binance's own report, TRM, Range and Fireblocks stand in
  for it at the incident level.
- **No independent source prints the hash.** Binance, TRM, Range and Fireblocks give no
  transaction hash and no address. The hash-level source is Etherscan, whose labels are
  explorer tags; the attribution therefore rests on the unique match between the sources'
  description of the sweep and the chain, set out in section 2.
- **Binance's X posts could not be read** (HTTP 402). The same report on binance.com was
  read in full. One further mirror returned HTTP 403 and is not cited.
- **No credentialed RPC path.** The scored inputs come from the public warehouse. The
  cross-check in section 3 rebuilt every record from public-node JSON-RPC payloads and
  found no difference in any detector's input, which closes the gap for envelopes,
  receipts and logs; call frames come from the warehouse in both cases.
- **{{ without_flow_graph }} transactions have no DeFiGuard graph** (reverted; native moves undone), so
  that method's denominator is {{ rows[1]['scored'] }}, not {{ meta['transactions_in_block'] }}. The target is not among them, and its rank
  on the {{ rows[1]['common_subset_size'] }} transactions every method scored is reported beside the full one.
- **No false-positive rate, precision or recall is computed.** One transaction in this
  block is attributed; every other is unconfirmed, and counting unconfirmed transactions
  as false alarms would be an unsupported claim in either direction.
- **One block is one draw.** The trained models are deterministic at inference, so their
  scores do not depend on a seed here; BlockScan's does, and section 5 shows its verdict
  holds across ten seeds. Nothing here says how these detectors would do on another block.
- **The length baseline is tied at its ceiling.** The target shares 153 masked tokens with
  {{ rows[3]['target_rank_worst'] - 1 }} other truncated transactions, so its rank by length is {{ rows[3]['target_rank_best'] }}-{{ rows[3]['target_rank_worst'] }}; the
  reported {{ rows[3]['target_rank'] }} is the hash tie-break, not a measurement.

## 9. Paper-ready paragraph

> As a retrospective incident replay, we scored the first Ethereum sweep of the
> 29 October 2026 Binance hot-wallet compromise with the benchmark's frozen detectors.
> Block {{ meta['block_number']|fmt(",") }} ({{ meta['block_timestamp_utc'] }}) was frozen with all
> {{ meta['transactions_in_block'] }} of its transactions; the documented outflow
> (`{{ meta['documented_outflow_hash'][:10] }}…`, transaction index
> {{ meta['documented_outflow_transaction_index'] }}) occurs exactly once in it and was tied to the incident
> by matching independent reports of the sweep (Binance, TRM Labs, Range) against its
> on-chain receipt, not by a wallet label. Every transaction in the block was scored at
> the operating points fixed on the benchmark's validation partition - no retraining, no
> refitted vocabulary, no new threshold, seed 42 - after the feature and masking pipelines
> reproduced the benchmark's stored outputs on all {{ parity['ft_transformer_scores']['rows_compared'] }} test transactions and after
> records rebuilt from a second data source gave identical detector inputs. DeFiGuard and
> the FT-Transformer each ranked the outflow **first** of the transactions they scored
> ({{ rows[1]['scored'] }} and {{ rows[2]['scored'] }}) and alerted on it ({{ f(rows[1]['target_score'], 4) }} against a frozen {{ f(rows[1]['threshold'], 4) }}, and
> {{ f(rows[2]['target_score'], 4) }} against {{ f(rows[2]['threshold'], 4) }}), alongside {{ rows[1]['others_above_threshold'] }} and {{ rows[2]['others_above_threshold'] }} further alerts on
> transactions whose status we do not attribute. BlockScan **did not alert**: it scored the
> outflow {{ f(rows[0]['target_score'], 0) }} against its frozen {{ f(rows[0]['threshold'], 0) }} and ranked it {{ rows[0]['target_rank'] }}th of {{ rows[0]['scored'] }}, below
> {{ rows[0]['target_rank'] - 1 }} unattributed transactions, and the miss held on all {{ sensitivity['seeds']|length }} masking seeds we tried
> (scores {{ sensitivity['target_score_min']|fmt(".0f") }}-{{ sensitivity['target_score_max']|fmt(".0f") }}). The transaction is {{ profile['call_frames'] }} call frames and {{ profile['receipt_log_events'] }} log
> events, {{ profile['model_tokens_before_truncation']|fmt(",") }} model tokens of which BlockScan's 1,024-token limit admits the first
> quarter; trace length alone places it in a {{ rows[3]['target_rank_worst'] }}-way tie for first. This is one transaction
> in one block: it shows that both trained detectors would have surfaced this outflow at
> the top of the block's queue, and supports no precision, false-positive or recall claim.

---

Artifacts: `block_manifest.csv`, `block_meta.json`, `incident_evidence.csv`,
`input_coverage.csv`, `pipeline_parity.json`, `rpc_crosscheck.json`,
`onchain_context.json`, `predictions_case_study.csv`, `ranking_full.csv`,
`results_table.csv`, `case_study_results.json`, `blockscan_seed_sensitivity.json`,
`wallet_flow_timeline.json`, `scoring_run.json`.

Reproduce: `scripts/case_study_block.py` (freeze, collect, sources, traces, assemble,
parity --sample 899, score, flows, evidence, report, writeup) and
`scripts/case_study_audit.py` (rpc-crosscheck, onchain-context, seed-sensitivity).
