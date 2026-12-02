# The collector

## Order of operations

The collector's first job is not to fetch. It is:

1. **inventory** what the upstream release already supplies, per transaction
   (`src/extended_bench/inventory.py`);
2. **consult the cache**;
3. only then **plan** provider calls, and **price the plan before making it**;
4. **fetch** under per-provider limits, bounded retries and a budget fuse;
5. **reconcile** every fetched record against the upstream one, and store it with
   provenance.

## What this cost on the real transaction set

| scenario | transactions | calls | Alchemy CU | share of the 30M monthly free allowance |
|---|---|---|---|---|
| **base** — fetch only what upstream lacks | 1,632 | **0** | **0** | 0 |
| cross-check — re-read envelope + receipt for every row | 1,632 | 3,264 | 65,280 | 0.22 % |

The release supplies a complete envelope, a receipt and a complete call tree for
all 1,632 transactions, so the base pass needs no provider at all. The
cross-check scenario reproduces the budgeted figure exactly — one transaction
lookup and one receipt lookup each at 20 CU — and is available with
`bench collect --dry-run --verify-upstream`. It excludes headers, capability
probes, retries and richer traces, as the budget note says.

Unique block headers needed: 0 — the release carries `block_hash` and
`block_timestamp` on every record. A header would otherwise be fetched once and
shared across every transaction in that block.

## What is genuinely missing, and where it would come from

| data | status on this transaction set | route |
|---|---|---|
| envelope, top-level calldata | supplied for 1,632/1,632 | upstream; else `eth_getTransactionByHash` |
| receipt, outcome, emitting addresses, ordered topics, log data | supplied for 1,632/1,632 | upstream; else `eth_getTransactionReceipt` |
| block time and canonical block identity | supplied for 1,632/1,632 | upstream; else one header per block, shared |
| internal calls, nested calldata, return bytes | **frames supplied, nesting absent** | a call-tracer export, a Parity-style trace with `trace_address`, or the BigQuery traces table |
| ordered EVM steps, state reads/writes, stack/memory operands | absent | a struct-log trace from an archive node, or an explicitly authorised trace-capable provider |

**The nesting gap.** `internal_transactions` is an ordered flat list whose frames
carry `type`, `from`, `to`, `value`, `gas`, `gas_used`, `input`, `output` and
`error` — and no `trace_address`, parent pointer or depth. Depth is not
recoverable from a flat list, because one address can appear in many frames.
This project records the gap (`field_gaps["call_tree_nesting"]`) instead of
inventing a tree, and `tests/test_real_release.py` asserts it on real data.

## The BigQuery call-trace backfill

`bench enrich-traces` recovers the missing nesting from the public BigQuery
table `bigquery-public-data.goog_blockchain_ethereum_mainnet_us.traces`, which
Google documents as Parity-style action traces — those carry a trace address.
Opcode steps are a different source and are not addressed here.

The command runs in five ordered stages and will not skip one:

1. **Select.** The pilot is read from the coverage output
   (`data/adapters/<scope>/compatibility_table.parquet`), not from a written-down
   list, and joined to the frozen manifest for block numbers and UTC dates.
   `--expect N` states the count you believe is blocked; a difference is
   explained and **nothing is queried**. The selection is written to
   `data/collection/trace_backfill_pilot.parquet` before anything that can fail.
2. **Inspect.** The object's real type, schema, partition column and
   granularity are read with `get_table`, and the roles the reconstruction
   needs are matched against the actual columns, nested ones included
   (`data/collection/bigquery_schema.json`). A source with no call-path column
   is reported and the run stops **before any data is scanned**.
3. **Price.** One parameterized query covers the pilot: only the mapped
   columns, one clause per scan span so a shared span is scanned once, each
   span narrowed to the exact block numbers it holds, and the hash list as an
   `ARRAY<STRING>` parameter. It is dry-run and the estimate reported — or
   reported as *unknown* if BigQuery returns none, which is not the same as
   zero. Spans come from validated `YYYY-MM-DD` literals, because pruning on a
   parameter is not guaranteed; the hashes stay parameters.
4. **Execute, only with a budget.** `maximum_bytes_billed` is set on every job
   from the budget that remains, so BigQuery fails a runaway job instead of
   billing it. With no budget configured the command prints the exact next
   command and stops. The ledger `data/collection/bigquery_budget.json` carries
   spending across runs.
5. **Reconstruct and rebuild.** See [FEATURES](FEATURES.md) and
   [DETECTORS](DETECTORS.md); results land in
   `data/collection/trace_backfill_coverage.parquet` (one row per requested
   hash, matched or not) and `trace_backfill_report.json`.

### What the source actually is

`goog_blockchain_ethereum_mainnet_us.traces` is a **view**, not a table. Every
object in that dataset is, its definition is not exposed, and `get_table`
reports `num_rows: 0`, `num_bytes: 0` and no partitioning — because the view
has none of its own. That says nothing about the storage underneath, so the
absence is recorded as `unadvertised` rather than `none`, and a view is never
treated as an unpartitioned table. What is refused is an *unbounded* scan, not
an object whose partitioning is merely undeclared: the range is written out
explicitly against `block_timestamp` and the dry run reports what it costs.

Dry runs settle what the predicate is worth, measured on this view:

| Predicate (full column set) | Estimated scan |
| --- | --- |
| hash list only, no time bound | 1.58 TiB |
| 34 one-day UTC ranges | 223.6 GiB |
| 34 one-day ranges **+ exact block numbers** | 7.86 GiB |

So day-level bounds do prune through the view, and the exact block numbers from
the frozen manifest cut a further 28×. Each transaction sits in one block and
the manifest records which, so that filter is exact, not a heuristic; were a
manifest block number ever wrong, the hash would return no rows and be reported
as unmatched, never matched to someone else's data. Month-wide spans are
implemented for a source that *declares* monthly partitioning, where a day
predicate costs a whole month anyway — this view is not one, as the table above
shows.

The call path is `trace_address`, an `ARRAY<INT64>`: the root is the empty
array. The caller, callee, value and input live inside the `action` RECORD, and
the output inside `result`, so roles resolve to dotted paths such as
`action.from_address`. Value is read from `action.value_lossless`, the STRING
form, because wei does not survive a float. There is **no status column**: a
frame's failure is `error` being non-null.

Rows are cached in the same content-addressed store as RPC responses, keyed by
chain, hash, method `bigquery_traces` and a neutral tracer-config string, so a
completed pilot re-runs with **no query at all**. An empty result is cached too:
an answered "no rows" is a hit, not a miss.

```bash
# one-off: the client is an optional extra, deliberately not installed by default
conda run -n extended_bench python -m pip install -e '.[bigquery]'
gcloud auth application-default login          # Application Default Credentials
# GOOGLE_CLOUD_PROJECT=<billing project> in .env — a public dataset still bills one

conda run -n extended_bench bench enrich-traces --expect 42 --dry-run
conda run -n extended_bench bench enrich-traces --expect 42 --budget-bytes 16878496572
conda run -n extended_bench bench enrich-traces --expect 42        # again: 0 bytes, all cached
```

`--select` chooses what is enriched. The default, `blocked`, is the pilot: only
the transactions the detector cannot use. `--select all` takes every
transaction in the frozen set whatever its verdict, and the 42 already cached
are skipped, so only the remainder is priced or fetched:

```bash
conda run -n extended_bench bench enrich-traces --select all --expect 1632 --dry-run
```

Priced on the frozen set: 1,632 transactions, 42 already cached, **1,590 to
fetch** across 649 UTC days and 1,230 distinct blocks (up to four
transactions share a block), estimated at **214.20 GB / 199.49 GiB** — about
25× the 42-hash pilot for 38× the transactions, because days and blocks are
shared.

BigQuery authenticates with Application Default Credentials, so **no API key is
involved**; `.env` carries only the billing project name and, optionally, the
*path* to a service-account key file. Neither is written to logs or reports.

## Providers and limits

Configured in `config/benchmark.toml`; the effective settings are logged on every
run and written into the cost report.

| | Alchemy (primary) | dRPC (fallback) |
|---|---|---|
| unit | CU | request |
| documented free allowance | 30M CU/month, 300 CU/s | ~10M equivalent multichain requests |
| configured rate limit | 300 CU/s | 30 req/s (conservative; the vendor's comparison assigns 100 RPS to PAYG) |
| per-run fuse | 400,000 CU | 20,000 requests |
| Debug / Trace methods | **disabled** (excluded from the Free plan) | **disabled** (paid on Ethereum) |

No paid plan is ever activated: methods a plan excludes are configured off rather
than attempted. Account plans differ, so every limit is overridable and whatever
is set is what gets logged and reported.

Behaviour under stress, all covered by `tests/test_rpc.py`:

- **429 / throttling** — retried with exponential backoff plus jitter, honouring
  `Retry-After`, bounded by `max_retries`;
- **"method not supported"** — a *permanent* answer: the method is disabled for
  the rest of the run rather than retried, and the attempt is recorded as
  `unsupported`, not as a failure to retry;
- **partial or malformed replies** — a reply with neither `result` nor `error` is
  rejected; a truncated body fails loudly;
- **batches** — members are counted and charged individually;
- **budget fuses** — reaching the call cap or a per-provider unit budget raises
  and stops the run cleanly, naming the setting to raise;
- **fallback** — a provider is tried for a method only after the primary fails or
  would exceed its budget, and only for methods it is allowed to serve.

A capability probe assesses each provider on the same small set of historical
hashes — including a `eth_chainId` check against the expected chain — before it
is trusted with a full pass (`data/collection/provider_probe.json`).

## The cache

`data/cache/` with a SQLite index at `data/cache/index.sqlite`.

- Paths are **neutral**: `chain=1/<method>/tracer=<cfg>/v<schema>/<shard>/<hash>.json.gz`.
  A cache path cannot leak a class, and this is asserted in `tests/test_cache.py`.
- Keyed by chain, target, method, tracer configuration and cache schema version.
- Every entry records provider, content SHA-256, byte count, completeness, block
  number, block hash, transaction index, units charged, attempts and collection
  time.
- Payloads are gzip-compressed with `mtime=0` so the bytes are reproducible, and
  written atomically (temp file + rename). A payload that fails its recorded
  checksum on read is refused.
- Retryable failures, permanently unsupported methods and over-cap payloads are
  persisted **separately**, so a resumed run retries only what is worth retrying
  and re-requests nothing that already succeeded. A payload over
  `max_stored_payload_bytes` is recorded with its size and marked
  `truncated_not_stored` rather than silently clipped.
- A resumed run reuses every completed request and preserves all manifest rows;
  a second completed run makes zero data calls.

Fetched records are cross-checked before they are stored: the reply must be for
the requested transaction or block, and the chain id, hash, block and
transaction index are reconciled against the upstream record field by field,
with any mismatch reported in the collection report.

## The pilot

`bench collect --pilot 20 --seed 42` selects deterministically: strata over
`(label, block year, trace-size band)`, round-robin across strata, with a seeded
shuffle inside each. The same manifest, size and seed always give the same
hashes, and both classes, several periods and both short and long traces appear
before any stratum repeats. The chosen keys are written to
`data/collection/pilot_keys.json`, and `bench audit-inputs --pilot` reuses them.
Pilot records are reused by the full run through the same cache.
