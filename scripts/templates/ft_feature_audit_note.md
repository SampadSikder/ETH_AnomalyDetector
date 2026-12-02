{% macro cautions(item, rows_used) %}
{% set sep = joiner("; ") %}
{% if item['sparse'] %}{{ sep() }}sparse: nonzero in {{ item['validation_rows_nonzero'] }} of {{ rows_used }} validation rows and {{ item['train_share_nonzero']|fmt(".1%") }} of training rows{% endif %}
{% if item['concentrated'] %}{{ sep() }}concentrated: {{ item['train_attack_rows_nonzero'] }} of its {{ item['train_rows_nonzero'] }} training rows are attacks from {% if item['train_attack_incidents_nonzero'] == 1 %}one incident{% else %}{{ item['train_attack_incidents_nonzero'] }} incidents{% endif %}{% endif %}
{% if item['correlated_with'] %}{{ sep() }}correlated on training rows with {{ item['partners'] }}{% endif %}
{% if not (item['sparse'] or item['concentrated'] or item['correlated_with']) %}-{% endif %}
{% endmacro %}
# XGBoost diagnostic on the FT-Transformer's inputs: results note

XGBoost is used only to examine how the FT-Transformer's 124 input features relate to
the attack label. The FT-Transformer is frozen and untouched; no ablation was run;
the test partition was not opened.

## Summary

{{ top[0]['figure_label'] }} dominates (mean |SHAP| {{ top[0]['mean_abs_shap']|fmt(".2f") }}, {{ (top[0]['mean_abs_shap'] / top[1]['mean_abs_shap'])|fmt(".1f") }}x the next feature). Higher values raised the XGBoost attack score for {{ raised|join(", ") }}; they lowered it for {{ lowered|join(", ") }}.{% if unreadable %} Direction is not readable for {% for label, why in unreadable %}{{ label }} ({{ why }}){% if not loop.last %}, {% endif %}{% endfor %}.{% endif %} The table gives the raw identifiers and the caution for each.

## Data used

| partition | rows used | exploit attacks | controls | unusable rows excluded |
|---|---|---|---|---|
| train (fit) | {{ counts['train']['rows_used'] }} | {{ counts['train']['attacks'] }} | {{ counts['train']['controls'] }} | {{ counts['train']['unusable_rows_excluded'] }} |
| validation (early stopping, SHAP) | {{ counts['validation']['rows_used'] }} | {{ counts['validation']['attacks'] }} | {{ counts['validation']['controls'] }} | {{ counts['validation']['unusable_rows_excluded'] }} |
| test | not used | | | |

Same 124 columns, labels and frozen temporal split as the FT-Transformer, with its
training-fitted `log1p` + standardisation. The {{ key_compromise['test'] }} key-compromise transactions are all
in test ({{ key_compromise['train'] }} in train, {{ key_compromise['validation'] }} in validation), so they play no part here and stay out
of the exploit comparison.

## How informative the diagnostic model is

| | validation |
|---|---|
| attack prevalence | {{ counts['validation']['attacks'] }}/{{ counts['validation']['rows_used'] }} = {{ prevalence|fmt(".3f") }} (AP of a random ranking) |
| XGBoost average precision | {{ fitted['validation_average_precision']|fmt(".3f") }} |
| XGBoost ROC AUC | {{ fitted['validation_roc_auc']|fmt(".3f") }} |
| FT-Transformer average precision (frozen, for reference) | {{ ft_average_precision|fmt(".3f") }} |

XGBoost kept {{ fitted['trees_kept'] }} trees (best validation AUCPR; training ran to {{ fitted['rounds_trained'] }} before
early stopping), which split on {{ fitted['features_used_by_trees'] }} of the 124 features. Validation chose the stopping point and is also the set explained, so its
AP is optimistic, as is the FT-Transformer's (validation chose its epoch).

## Most influential features (validation TreeSHAP)

SHAP units: {{ score_units }}. Positive values push a transaction toward "attack"; a
transaction's values sum with the base value ({{ fitted['base_value']|fmt("+.3f") }}) to its margin (checked to
{{ fitted['additivity_max_abs_error']|fmt(".1e") }}). Direction compares contributions when the feature is nonzero
vs zero, and the Spearman correlation of feature value with its contribution.

| rank | feature | raw id | mean abs SHAP | mean SHAP when zero -> nonzero | direction | rho(value, SHAP) | validation rows nonzero (attacks) | caution |
|---|---|---|---|---|---|---|---|---|
{% for item in top %}
| {{ item['rank'] }} | {{ item['figure_label'] }} | `{{ item['short_id'] }}` | {{ item['mean_abs_shap']|fmt(".3f") }} | {{ signed(item['mean_shap_when_zero']) }} -> {{ signed(item['mean_shap_when_nonzero']) }} | {{ item['direction'] }} | {{ signed(item['spearman_value_vs_shap']) }} | {{ item['validation_rows_nonzero'] }} ({{ item['validation_attack_rows_nonzero'] }}) | {{ cautions(item, counts['validation']['rows_used']) }} |
{% endfor %}

{{ unused }} of 124 features have zero contribution on every validation row because the kept trees
never split on them. That includes all three out-of-vocabulary columns, which are constant
on training rows, so no tree can split on them.

## Interpretation cautions

- {{ sparse_columns }} of the 124 columns are nonzero in under 5% of training rows. A sparse feature's
  contribution comes from a handful of transactions; its direction can reflect a few
  incidents rather than a general pattern.
- Correlated columns (|Spearman rho| >= {{ correlation_flag }} on training rows) share credit
  unpredictably: the trees may use one and ignore its partner, so a low rank does not mean
  a feature is uninformative.
- Signature names come from Keccak-256 matches of public text signatures. They say which
  function or event the bytes hash from, not which contract was called or emitted the
  log. Protocol hints in brackets are curated and not checked per transaction.
- These are XGBoost's contributions. They show what in these inputs separates the
  classes, not how the FT-Transformer weights them.

## Files

- `xgboost_shap_bar.pdf`, `xgboost_shap_bar.png`: the figure, mean |SHAP| of the top 10 features over the validation transactions
- `shap_top10.csv`: the plotted features with raw selectors and topic IDs
- `shap_all_features.csv`: all 124 features, ranked
- `shap_values_validation.csv`: one row per validation transaction, every contribution
- `feature_dictionary.csv`: the FT-Transformer's 124 input features, in model-input order
- `xgboost_diagnostic.json`: the kept trees; `run.json`: settings, checks, hashes

Reproduce: `{{ command }}`
