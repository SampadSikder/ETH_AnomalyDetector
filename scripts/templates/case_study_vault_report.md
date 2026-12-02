# Retrospective incident replay: the Chainflip Ethereum vault outflow of 21 November 2026

Frozen detectors, frozen thresholds, seed 42, no retraining. Built on the Binance replay (`scripts/case_study_block.py`); this case adds a second comparison pool (`scripts/case_study_vault.py`). Nothing here is committed.

## 1. The target, verified before anything was scored

- Transaction `{{ check['tx_hash'] }}`, chain 1.
- Block {{ check['block']['number']|fmt(",") }} (resolved from the receipt), hash `{{ check['block']['hash'] }}`, {{ check['block']['timestamp_utc'] }}, position {{ check['transaction_index'] }} of {{ check['block']['transactions'] }}, receipt status 1.
- Payout call: `{{ check['payout_call']['caller'] }}` called the vault `{{ check['payout_call']['vault'] }}` with selector `{{ check['payout_call']['selector'] }}`. It is the top-level call (depth {{ check['payout_call']['depth'] }}), and the vault ran its own code: the trace shows no DELEGATECALL out of it.

| asset | on-chain amount | read from | Chainflip's report | match |
|---|---|---|---|---|
{% for symbol in ("ETH", "USDC", "USDT") %}
| {{ symbol }} | {{ outflows[symbol]['amount'] }} | {{ outflows[symbol]['source'] }} | {{ outflows[symbol]['reported'] }} | {{ f(outflows[symbol]['matches_report']) }} |
{% endfor %}

All three went to `{{ outflows['ETH']['recipients'][0] }}`. The ETH figure is the same in both trace formats (callTracer and Parity-style). All {{ check['checks']|length }} verification checks pass (`target_verification.json`).

Evidence:
- Primary, hash-level: <{{ primary_report_url }}>. The report prints this hash ({{ f(primary.get('prints_the_target_hash')) }}) and the three amounts, and its timeline gives 21 Nov 07:10:59 UTC, the block's own timestamp.
{% if entry %}
- Incident index, incident-level: <{{ incident_index_url }}>. Entry: date {{ entry.get('date') }}, {{ entry.get('name') }}, {{ entry.get('chain') }}, type "{{ entry.get('type') }}", loss {{ entry.get('Lost')|fmt(",.0f") }} {{ entry.get('lossType') }}. It carries no transaction hash.
- The index's loss figure ({{ entry.get('Lost')|fmt(",.0f") }} {{ entry.get('lossType') }}) is not the report's total (about $12.6 million across both chains); the two were not reconciled here.
{% endif %}
- RPC: no provider credential was configured in `.env` (neither ALCHEMY_API_KEY nor DRPC_API_KEY is set), so the transaction, receipt, block and both traces were read from keyless public nodes; block hash and receipt agree across two.

None of this enters feature construction or scoring. The target hash is read back only when ranks are reported.

## 2. The two pools, frozen before scoring

Frozen at {{ frozen['frozen_at_utc'] }}; first score written at {{ run['scored_at_utc'] }}. Digest rule: {{ frozen['digest_rule'] }}. Every later stage re-checks the digest.

| pool | definition | transactions | target occurrences | sha256 of the hash list |
|---|---|---|---|---|
{% for name, pool in (("A", pool_a), ("B", pool_b)) %}
| {{ name }} | {{ pool['definition'] }} | {{ pool['transactions'] }} | {{ pool['target_occurrences'] }} | `{{ pool['sha256'] }}` |
{% endfor %}

**Pool B holds the target alone.** In {{ pool_b['interval_utc'][0] }} to {{ pool_b['interval_utc'][1] }} (half-open), {{ pool_b['transactions_addressed_to_vault_in_window']|fmt(",") }} transactions were addressed to the vault under {{ pool_b['by_selector']|length }} selectors, and none used `{{ pool_b['selector'] }}`. The frequent ones were {% for selector, n in top_selectors %}`{{ selector }}` ({{ n|fmt(",") }}){% if not loop.last %}, {% endif %}{% endfor %}.

How Pool B was looked up:
- Source: {{ pool_b['lookup_source'] }}; bound `{{ pool_b['query_bounds'] }}`; no pagination.
- Selector matches {{ pool_b['selector_matches'] }}, reverted and excluded {{ pool_b['excluded_reverted'] }}, successful {{ pool_b['successful_matches_in_window'] }}.
- Internal calls: the vault's signature verifier `{{ coverage_b.get('verifier_contract') }}` emits one log per accepted vault signature. All {{ lookup.get('logs', 0)|fmt(",") }} such logs in blocks {{ lookup.get('first_block')|fmt(",") }} to {{ lookup.get('last_block')|fmt(",") }} were read by `eth_getLogs`. {{ coverage_b.get('transactions_with_signature_log_not_addressed_to_vault') }} of those transactions were not addressed to the vault; their call trees were read and {{ coverage_b.get('internal_invocations_found') }} contain a live internal call to the vault with this selector.
- Limit of that check: it rests on the selector always consuming a signature at the verifier, which the target's own trace shows but no second example could confirm. A direct scan of the traces table was priced at 321,087,418,896 bytes and not run.

## 3. Frozen experiment reused

| item | artifact | identifier |
|---|---|---|
| FT-Transformer checkpoint (tx-receipt view) | `{{ models['ft_transformer']['checkpoint'] }}` | sha256 `{{ models['ft_transformer']['checkpoint_sha256'] }}` |
| FT vocabulary | `{{ models['ft_transformer']['vocabulary'] }}` | sha256 `{{ models['ft_transformer']['vocabulary_sha256'] }}` |
| DeFiGuard checkpoint (three features) | `{{ models['defiguard']['checkpoint'] }}` | sha256 `{{ models['defiguard']['checkpoint_sha256'] }}` |
| BlockScan | pinned upstream checkpoint and tokenizer, scorer `{{ models['blockscan']['scorer_python'] }}` | version `{{ models['blockscan']['version'] }}`; effective numpy seed {{ blockscan_seed }} |
| thresholds | `{{ run['threshold_artifact'] }}` | sha256 `{{ run['threshold_artifact_sha256'] }}` |

- Thresholds (comparison `score >= threshold`): BlockScan {{ f(run['thresholds']['blockscan']['threshold'], 5) }}, DeFiGuard {{ f(run['thresholds']['defiguard']['threshold'], 5) }}, FT-Transformer {{ f(run['thresholds']['ft_transformer']['threshold'], 5) }}.
- Length baseline: {{ length_baseline['signal'] }}. {{ length_baseline['formula'] }}. Direction: {{ length_baseline['direction'] }}. Tie rule: {{ length_baseline['tie_rule'] }}. Ceiling {{ length_baseline['ceiling'] }}; no threshold.
- Seed {{ run['seed'] }}: {{ run['seed_note'] }}.
{% if parity %}
- Parity on the benchmark before scoring: feature matrix identical on {{ parity['feature_matrix']['rows_compared'] }} test rows, FT-Transformer max difference {{ parity['ft_transformer_scores']['max_abs_difference'] }}, DeFiGuard {{ parity['defiguard_scores']['max_abs_difference'] }}, BlockScan smoke subject {{ parity.get('blockscan', {}).get('rescored') }} against stored {{ parity.get('blockscan', {}).get('stored_score') }}. Verdict: {{ f(parity.get('verdict')) }}.
{% endif %}

## 4. Results

### Pool A: the whole block ({{ pool_a_results['transactions'] }} transactions)

{% with results = pool_a_results['results'] %}
{% include "case_study_vault_results_table.md" %}
{% endwith %}

Scored by method: {% for key, n in pool_a_results['scored_by_method'].items() %}{{ method_label[key] }} {{ n }}{% if not loop.last %}, {% endif %}{% endfor %}; scored by all four: {{ pool_a_results['scored_by_all_four'] }}.
{% if pool_a_results['unscored'] %}

Unscored, with the adapter's reason:
{% for reason, count in pool_a_results['unscored'].items() %}
- {{ count }} x {{ reason }}
{% endfor %}
{% endif %}

### Pool B: same vault and selector, preceding 30 x 24 h ({{ pool_b_results['transactions'] }} transaction)

{% with results = pool_b_results['results'] %}
{% include "case_study_vault_results_table.md" %}
{% endwith %}

With one transaction in the pool every rank is 1 of 1. The scores and alert decisions stand; the ranks compare nothing.

### The target in tokens

| quantity | value |
|---|---|
| tokenizer wordpieces before truncation | {{ profile['wordpieces_before_truncation'] }} |
| tokens BlockScan consumed (limit 1,024) | {{ profile['tokens_consumed_by_blockscan'] }} |
| length-baseline score (masked tokens) | {{ profile['length_baseline_score_masked_tokens'] }} |
| truncated | {{ f(profile['truncated_at_1024']) }} |
| call frames / receipt logs | {{ profile['call_frames'] }} / {{ profile['receipt_log_events'] }} |

Length distribution, Pool A: the target's length score of {{ length['target']|fmt(".0f") }} sits below {{ length['strictly_longer_than_target'] }} transactions, level with {{ length['equal_to_target_including_it'] - 1 }} others, and above {{ length['strictly_shorter_than_target'] }} (median {{ length['median']|fmt(".0f") }}, p90 {{ length['p90']|fmt(".0f") }}, max {{ length['max']|fmt(".0f") }}); {{ at_ceiling }} transactions sit at the 153 ceiling.
Length distribution, Pool B: one transaction, so there is no distribution to place the target in.

{% if seeds %}
### BlockScan masking seeds 42-51 (supplementary, cached inputs)

| pool | target scores, seeds 42-51 | mean | seeds alerting | target ranks | other alerts |
|---|---|---|---|---|---|
{% for name, label in (("pool_a_block", "A"), ("pool_b_vault", "B")) %}
{% set s = seeds['pools'][name] %}
| {{ label }} | {{ s['target_scores']|map('int')|join(', ') }} | {{ s['target_score_mean']|fmt(".1f") }} | {{ s['seeds_alerting_on_target'] }} of {{ s['seeds']|length }} | {{ s['target_ranks']|join(', ') }} | {{ s['other_alerts']|join(', ') }} |
{% endfor %}

Frozen threshold {{ f(seeds['threshold'], 5) }}. The primary result is seed 42 alone; no seed was selected on this incident. BlockScan's mask draw depends on a transaction's position in the scoring order, so the target's score differs between the pools under the same seed.

{% endif %}
## 5. Coverage and cost

- Pool A inputs: {{ coverage_a['records_built'] }} of {{ coverage_a['transactions'] }} records, {{ coverage_a['call_trees_complete'] }} complete call trees, {{ coverage_a['flow_graphs_complete'] }} flow graphs, {{ coverage_a['root_cross_check_disagreements'] }} root cross-check disagreements.
- Warehouse: {{ jobs|length }} jobs, {{ billed|fmt(",") }} bytes billed against {{ estimated|fmt(",") }} estimated. Cap {{ budget['total_bytes']|fmt(",") }} unchanged; {{ budget['remaining_bytes']|fmt(",") }} remain.
{% for label, job_estimated, job_billed in jobs %}
  - `{{ label }}`: estimated {{ job_estimated|fmt(",") }}, billed {{ job_billed|fmt(",") }}
{% endfor %}
- RPC: 0 credentialed calls (no key configured). Keyless public-node calls: the target's transaction, receipt, block and two traces, the window-boundary bisection, and {{ lookup.get('chunks_read') }} `eth_getLogs` chunks.
- Not run, priced by dry run only (a wider same-vault pool, any selector):
{% for label, parts in wider_pool_estimates.items() %}
  - {{ label }}: {{ parts.values()|sum|fmt(",") }} bytes ({% for table, n in parts.items() %}{{ table }} {{ n|fmt(",") }}{% if not loop.last %}, {% endif %}{% endfor %})
{% endfor %}

## 6. Would any frozen detector have brought the Chainflip outflow to an analyst's attention earlier in the ranking than trace length alone?

Paired ranks on the transactions all four methods scored (detector rank range against length rank range; original tie-break in brackets).

| pool | detector | detector rank | length rank | alerted | verdict |
|---|---|---|---|---|---|
{% for label, rows, pool in paired %}
{% for v in rows %}
| {{ label }} ({{ pool['scored_by_all_four'] }} common) | {{ v['method'] }} | {{ span(v['detector_range'][0], v['detector_range'][1]) }} [{{ v['detector_rank_original_tie_break'] }}] | {{ span(v['length_range'][0], v['length_range'][1]) }} [{{ v['length_rank_original_tie_break'] }}] | {{ f(v['alerted']) }} | {{ v['verdict'] }} |
{% endfor %}
{% endfor %}

**Whole block (Pool A):** {% if earlier %}{{ earlier|join(', ') }} ranked the outflow earlier than length alone under every resolution of ties.{% else %}no detector ranked the outflow earlier than length alone under every resolution of ties.{% endif %}{% if alerted %} Alerted at the frozen threshold: {{ alerted|join(', ') }}.{% else %} No detector alerted on it at its frozen threshold.{% endif +%}

**Same-vault payouts (Pool B):** not answerable. The pool as defined contains only the target, because no other transaction used this selector on the vault in the preceding 30 days. That absence is a finding about the transaction, not a detector result: no detector here is given the selector's rarity as a feature of the pool.

This is one transaction, one block and one seed-42 run. Every other transaction is unconfirmed, so no false-positive rate, precision or recall follows from it.

