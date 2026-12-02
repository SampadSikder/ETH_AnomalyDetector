| method | target score | frozen threshold | alerted | target rank / scored | rank range under ties | other alerts | rank on common subset (range) |
|---|---|---|---|---|---|---|---|
{% for r in results %}
| **{{ r['method'] }}** | {{ f(r['target_score'], 4) }} | {{ 'n/a' if r['threshold'] is none else f(r['threshold'], 5) }} | {{ 'n/a' if r['target_alerted'] is none else f(r['target_alerted']) }} | {{ r['target_rank'] }} / {{ r['scored'] }} | {{ span(r['target_rank_best'], r['target_rank_worst']) }} | {{ 'n/a' if r['other_alerts'] is none else r['other_alerts'] ~ ' (unconfirmed)' }} | {{ r['rank_on_common_subset'] }} / {{ r['common_subset_size'] }} ({{ span(r['rank_on_common_subset_best'], r['rank_on_common_subset_worst']) }}) |
{% endfor %}
