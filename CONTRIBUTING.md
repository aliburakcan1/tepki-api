# Testing

Install `requirements.txt` and `requirements-dev.txt` in a Python 3.13 virtual
environment. For offline tests, set `APP_ENV=dev`, `ATLAS_DATABASE=reaction-dev`,
`ATLAS_CLUSTER_ADDRESS=cluster.invalid`, and dummy `ATLAS_USERNAME` and
`ATLAS_PASSWORD` values.
Do not use production credentials.

On Linux, run `python -m pytest --disable-socket --allow-unix-socket` and
`python -m compileall -q app`. On Windows, asyncio uses a loopback socket pair;
run `python -m pytest --allow-hosts=127.0.0.1,::1 --allow-unix-socket` instead
to restrict ordinary socket connections to loopback. Unlike the Linux guard,
this does not block DNS lookups or every socket operation. Real MongoDB
integration checks are skipped unless their explicit environment variables
are set; they must be run separately without the socket guard and only against
an authorized test environment.

Pull requests and pushes to `main` run Service CI with dummy settings. A green
CI run is required before merge, even where branch protection is unavailable.

## Read-only search evaluation

Service #23 supplies a fixed **77-query / 30-source dev metadata-proxy dataset**
and a recorded Qdrant baseline. These are not human relevance judgments. Exact
title/label membership and similar-video label overlap supply graded proxies;
natural-language prompts are templates. The similar report includes judged
coverage: unjudged results contribute zero gain, not confirmed irrelevance.
Do not change ranking/cutoffs from this proxy alone; owner-reviewed judgments
are still needed to complete the human baseline acceptance criterion.

With authorized dev credentials configured locally, explicitly set `APP_ENV=dev`,
`ATLAS_DATABASE=reaction-dev`, `QDRANT_COLLECTION=tepki-videos-dev`,
`QDRANT_SYNC_ENABLED=false`, and `TWEET_DELETION_CHECKER_ENABLED=false`.
The CLI refuses prod/writer settings. It reads only active public annotations
joined to active tweets and never starts the app, creates indexes, publishes
aliases, initializes a writer, re-embeds, or touches private contributions/users.

```powershell
python -m app.search_evaluation dataset --output search-evaluation-dataset.json
python -m app.search_evaluation evaluate --dataset search-evaluation-dataset.json --backend qdrant --output search-evaluation-baseline.json
python -m app.search_evaluation replay --dataset search-evaluation-dataset.json --results search-evaluation-baseline.json --output replay.json
```

`evaluate` verifies the catalog fingerprint before measuring. It uses the actual
repository's 90/5/5 relevance ranking, sort candidate pool, name aliases and
similar-video logic. A Qdrant run refuses silent keyword fallback. An explicit
`--backend mongodb` measures the existing keyword paths without any Qdrant calls.
The JSON records every result ID, backend, fallback and latency for deterministic
offline metric replay. Both text and JSON include Recall@10, nDCG@5, zero-result
rate, similar Precision@6 and p50/p95 latency per sort. Percentiles use linear
interpolation; recall includes all positive proxy labels and Precision@6 divides
by six even if fewer videos return. Latencies are environment observations, not
deterministic quality values or production thresholds.

The committed dev Qdrant relevance proxy is Recall@10 **0.8396**, nDCG@5
**0.8499**, zero-result rate **0**, p50/p95 **291/336 ms**; similar
Precision@6 and judged coverage are both **0.6389**. Newest/Popular intentionally
sort by their requested metric rather than relevance; their low relevance
metrics are recorded, not treated as implementation failures.

## Transcript and summary search

MongoDB `overview` (`summary`, `transcript`) is joined to each video by `tweet_id`
and appended to the annotation text, so the same dense and BM25 vectors cover both.
E5 truncates input at 512 tokens, so annotation and summary come first. Bracketed
transcript notes (`[Müzik]`) and punctuation-only transcripts are ignored. Videos
without an overview keep their text and are not re-embedded. Similar videos and
annotation suggestions also search this index; the similar-video query text and the
MongoDB keyword fallback remain annotation-only. Inserts, updates and deletes in
`overview` are indexed through the change stream.

The service's MongoDB user needs read access to `overview`, which needs an index
on `tweet_id`. To test in dev, copy overviews for the existing dev videos only
(this keeps the evaluation catalog unchanged):

```powershell
python -m app.dev_snapshot overviews --yes
```

No new collection or alias switch is needed. Existing overview rows produce no
change events, so after deployment the writer indexes them at its next periodic
full reconcile (`QDRANT_FULL_RECONCILE_INTERVAL_SECONDS`, 24 hours by default).
To do it immediately, pause the service writer and run
`python -m app.qdrant_admin reconcile` (`--confirm-prod` for prod), then check
`with_overview` in the result. To roll back, deploy the previous code and reconcile.

## Public search filters

Service #24 adds optional `filters` to `POST /api/videos`:

```json
{"query": "", "page": 1, "limit": 12, "sort": "newest", "filters": {"people": ["Ada"], "program": ["Show"], "sport": ["Football"]}}
```

Values within one field are OR-ed; fields are AND-ed. Only `people`, `program`
and `sport` are accepted, with at most five nonblank values per field and 100
characters per value. Matching is exact after NFC/whitespace normalization and
case-folding, not a substring search. People use existing approved name aliases
in both directions. Empty queries require an active filter. Legacy scalar and
list metadata are both readable; public card metadata is returned as lists.
No MongoDB schema migration is required for these reads.

`GET /api/filter-vocabulary?field=people&q=Ad&page=1&limit=20` returns
`field`, `items` (`value`, unique-public-video `count`), `total` and `has_more`.
The page size is bounded to 50. Suggestions use normalized prefix matching;
alias prefixes find canonical people labels with union counts. Public vocabulary
is cached for five minutes. Filtered searches do not cache their matching-ID
scan, so vocabulary counts can lag current search results.

Qdrant applies the same normalized keyword payload conditions to both dense and
sparse prefetches and the final query. Missing/wrong indexes or incomplete active
point coverage explicitly trigger the existing MongoDB fallback, never an
unfiltered search. Filter-only browsing uses MongoDB directly without an empty
embedding request. This legacy-compatible MongoDB path reads all active public
metadata to compute exact matching IDs before count/sort/page; it is intentionally
more expensive than unfiltered search. Returned videos are rechecked against
current labels after hydration. Pagination is not a frozen catalog snapshot.

### Operator rollout (not performed by this change)

`SEARCH_FILTERS_ENABLED=false` is the default: filtered requests and vocabulary
are unavailable, and ordinary writers do not change filter metadata or indexes.
Unfiltered browsing/ranking remains unchanged. Prepare the companion web #36
only after enabling and verifying the service.

With the correct environment/database/alias configured, preview the additive
payload-only backfill:

```powershell
python -m app.qdrant_admin filters-backfill
```

The default preview does not initialize a writer or create indexes, acquire a
lease, publish an alias, or write payloads. It checks missing/stale/extra active
points against public source hashes. For an approved rollout, pause the normal
writer, configure `QDRANT_SYNC_ENABLED=true`, and run:

```powershell
python -m app.qdrant_admin filters-backfill --apply
# Production writes additionally require --confirm-prod.
```

Apply requires the existing writer lease and refuses missing/stale/extra points;
resolve those through the separately approved reconciliation workflow first.
It creates keyword `filter_people`, `filter_program`, `filter_sport` indexes and
an integer `filter_schema_version` index, writes payloads only, and verifies
coverage. It does not upsert vectors or re-embed. There is no force bypass.
Enable `SEARCH_FILTERS_ENABLED=true` on all serving/writing processes before
resuming the normal writer, verify filtered sorts/paging/fallback and latency,
then deploy the UI. Legacy multivalue migration remains a separate operational
decision; no real backfill, migration or production enablement ran in this batch.
