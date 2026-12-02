# Chainflip replay, Pool C: {{ label }}

Frozen artifacts, frozen thresholds, seed 42, no retraining. Nothing is committed.

## 1. The pool, frozen before scoring

- Window: [{{ frozen['interval_utc'][0] }}, {{ frozen['interval_utc'][1] }}), half-open.
- Vault: `{{ frozen['vault'] }}` (from `target_verification.json`). Direct only: {{ frozen['direct_only'] }}.
- Addressed to the vault in the window: {{ frozen['transactions_addressed_to_vault_in_window']|fmt(",") }}; reverted and excluded: {{ frozen['excluded_reverted'] }}.
- **Historical transactions: {{ frozen['historical_transactions']|fmt(",") }}. With the documented outflow appended once: {{ frozen['transactions']|fmt(",") }}.**
- Manifest digest (sha256, {{ digest_scope }}): `{{ frozen['sha256'] }}`.
- Frozen {{ frozen['frozen_at_utc'] }}; first Pool C score {{ run['scored_at_utc'] }}.

| selector | successful historical transactions | reverted (excluded) |
|---|---|---|
{% for selector, successful, reverted in selector_rows %}
| `{{ selector }}` | {{ successful|fmt(",") }} | {{ reverted }} |
{% endfor %}

The target's selector `{{ frozen['target_selector'] }}` appears {{ frozen['target_selector_among_historical'] }} times among the historical transactions.

## 2. Scoring

- {{ run['scored_in_this_run']|fmt(",") }} transactions were scored in this run. The documented outflow already had scores under the same models, artifacts and seed, and keeps them.
{% for model, r in rechecks %}
- Re-check, {{ model }}: stored {{ r['carried'] }}, rescored {{ r['rescored'] }}, identical {{ f(r['identical']) }}.
{% endfor %}
{% if masking_order %}
- BlockScan draws one random mask per transaction in scoring order, so a transaction's score depends on what was scored before it (`blockscan_masking_order.json`). The outflow's stored score is held fixed.
{% endif %}

## 3. Results

| method | scored / pool | target score | frozen threshold | alerted | other alerts | target rank | tie range | rank on common subset (range) |
|---|---|---|---|---|---|---|---|---|
{% for r in results %}
| **{{ r['method'] }}** | {{ r['scored']|fmt(",") }} / {{ pool_size|fmt(",") }} | {{ f(r['target_score'], 4) }} | {{ 'n/a' if r['threshold'] is none else f(r['threshold'], 5) }} | {{ 'n/a' if r['target_alerted'] is none else f(r['target_alerted']) }} | {{ 'n/a' if r['other_alerts'] is none else r['other_alerts'] ~ ' (unconfirmed)' }} | {{ r['target_rank']|fmt(",") }} | {{ span(r['target_rank_best'], r['target_rank_worst']) }} | {{ r['rank_on_common_subset']|fmt(",") }} / {{ r['common_subset_size']|fmt(",") }} ({{ span(r['rank_on_common_subset_best'], r['rank_on_common_subset_worst']) }}) |
{% endfor %}

{% if unscored %}
Unscored rows, kept with the adapter's reason:
{% for reason, count in unscored.items() %}
- {{ count }} x {{ reason }}
{% endfor %}
{% else %}
No unscored rows: every method scored every transaction.
{% endif %}

Target in the top 5 / 10 / 15: {% for r in results %}{{ r['method'] }} {{ top_k(r['target_rank_best'], r['target_rank_worst'], 5) }} / {{ top_k(r['target_rank_best'], r['target_rank_worst'], 10) }} / {{ top_k(r['target_rank_best'], r['target_rank_worst'], 15) }}{% if not loop.last %}; {% endif %}{% endfor %}.

Transactions ranked strictly ahead of the target, by selector:
{% for method in methods %}
- {{ method_label[method] }}: {% for selector, n in ahead[method].items() %}`{{ selector }}` {{ n|fmt(",") }}{% if not loop.last %}, {% endif %}{% else %}none{% endfor +%}
{% endfor %}

Length (case-study diagnostic): the target's length score of {{ length['target']|fmt(".0f") }} has {{ length['strictly_longer_than_target']|fmt(",") }} transactions above it, {{ (length['equal_to_target_including_it'] - 1)|fmt(",") }} level with it and {{ length['strictly_shorter_than_target']|fmt(",") }} below (median {{ length['median']|fmt(".0f") }}, max {{ length['max']|fmt(".0f") }}).

## 4. Cost

{% for label, estimated, billed in jobs %}
- `{{ label }}`: estimated {{ estimated|fmt(",") }}, billed {{ billed|fmt(",") }}
{% endfor %}
- Pool C total billed: {{ billed_total|fmt(",") }} bytes. Lifetime cap {{ budget['total_bytes']|fmt(",") }} unchanged; {{ budget['remaining_bytes']|fmt(",") }} remain.

## 5. Two answers

**Did any frozen detector alert on the outflow?** {% if alerted %}Yes: {{ alerted|join(', ') }}.{% else %}No. BlockScan, DeFiGuard and FT-Transformer each scored it below their frozen threshold.{% endif +%}

**How early would an analyst have reached it when reviewing that vault's activity from the preceding day?**
{% for r in results %}
- {{ r['method'] }}: after {{ span(r['target_rank_best'] - 1, r['target_rank_worst'] - 1) }} of {{ (r['scored'] - 1)|fmt(",") }} other transactions (rank {{ span(r['target_rank_best'], r['target_rank_worst']) }} of {{ r['scored']|fmt(",") }}).
{% endfor %}

One transaction, one day of one vault, one seed-42 run. Every other transaction is unconfirmed, so no false-positive rate, precision or recall follows.

