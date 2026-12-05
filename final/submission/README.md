# Team 5 · final FAR-Trans submission

## Model

`repeat_ppr_cap10` uses eligible historical buys. The first slots are filled by the user's own assets, ordered by buy count times exponential last-buy decay with a 45-day half-life, up to 10 assets. The remaining slots use personalized PageRank on the binary user–asset Buy graph, with restart 0.4 and six iterations. PageRank excludes the user's own Buy assets from its tail. If the result is short, eligible assets are added by the number of distinct historical buyers. Ties are broken by ISIN. The parameters are loaded from the checksummed lock file selected on VAL. [Frozen configuration](frozen_config.json) · [SHA-256](frozen_config.sha256) · [Selection commit](https://github.com/alinadmitrakova10/far-trans-llm4rec/blob/259a20b4a5869f130d5d33d5a8063282abd0aa51/final/results/TEAM_DECISION_V2.md)

An ID without an as-of customer profile or an eligible historical Buy receives all ten items from global popularity, in its original position in the user list. `run_meta.json` reports `cold_start_users`, `users_with_popularity_fill` and `popularity_slots`. The latter two also include fills for warm users. The supplied list is authoritative and all its IDs are preserved.

## Run from the repository root

The pipeline was tested on Python 3.13.9 with the pinned CPU dependencies below. The input directory should contain the four original FAR-Trans CSV files. Keep the package files and output directory separate.

```sh
python -m pip install -r final/submission/requirements.txt
python -B final/submission/make_predictions.py --data-dir "<FAR-Trans>" --protocol "<package>/protocol.json" --users "<package>/users.txt" --out "final/submission/release/predictions.csv"
python -B final/scripts/validate_predictions.py external "final/submission/release/predictions.csv" --data-dir "<FAR-Trans>" --protocol "<package>/protocol.json" --users "<package>/users.txt" --method repeat_ppr_cap10
```

The flat protocol schema follows the supplied FKN package as a format example. It requires `cutoff`, `horizon_days`, `cohort`, `k` and `repeat_allowed`. The script checks any declared `end_exclusive`, user count, eligible asset count, user-list digest and `source_sha256` entries. It also accepts the checked-in team `DEV_PROTOCOL.json` with either `users_val.txt` or `users_dev.txt`. The user-list SHA-256 selects the matching window in that schema. Unrecognized fields or incompatible rules raise an error. Check the actual AVITO schema against the package before the release run.

The pinned starter filters asset and customer information, close prices and transaction history strictly before cutoff. Eligibility requires metadata and at least one positive close price before cutoff. Exact duplicate transactions and negative transaction IDs are excluded. Generation does not load truth or compute nDCG. The CSV is written with one method, ten distinct eligible ISINs per user and ranks 1–10. It is validated before publication. An existing destination or sibling `run_meta.json` requires explicit `--force`.

## Timing and run metadata

`run_meta.json` records the protocol, input and output SHA-256 digests, dependency versions, Git commit, validation status, fallback counts and timings. Data loading includes verification and reading the raw CSV inputs. Preprocessing builds the sparse graph, historical recency and popularity. Fit builds the repeat scores and PageRank operators. Recommendation time measures in-memory ranking. The final timed stage writes, validates and hashes the staged CSV. End-to-end runs from output preparation to CSV publication, including all those stages. Python process startup, metadata-file serialization and any evaluator time are outside that interval.

No persistent application cache is used. Graph operators and intermediate data stay in memory during each run. Optional OS file caching can affect I/O measurements.

## Official evaluator

Use the evaluator and exact command from the released AVITO package. Run its `--help` first to confirm the script name and arguments. If it follows the FKN argument format, the invocation is:

```sh
python "<package>/<official-evaluator>.py" --data-dir "<FAR-Trans>" --predictions "final/submission/release/predictions.csv" --method repeat_ppr_cap10
```

Keep the package's `protocol.json` and `users.txt` next to its evaluator when instructed by the package. Report the returned metric for the submitted CSV. The model lock stays fixed.

## Reproduce the dry runs

```sh
python -B final/submission/dry_run.py --data-dir "<FAR-Trans>" --work-dir "<new-output-directory>"
```

The checker compares sorted user/rank/ISIN rows to the frozen team output after the CSV method label changes from `repeat_ppr_cap` to `repeat_ppr_cap10`. It scores only the two team windows with the starter. The synthetic flat protocol uses a different cutoff and a seeded sample of 500 warm users for an independent validator check.

| Dry run | Cutoff | Users | Eligible assets | Result | nDCG@10 all / nonempty | End-to-end |
| --- | --- | ---: | ---: | --- | --- | ---: |
| DEV | 2021-07-01 | 2,000 | 774 | All 20,000 user/rank/ISIN rows match | 0.085828 / 0.553732 | 6.662 s |
| VAL | 2021-05-01 | 2,000 | 764 | All 20,000 user/rank/ISIN rows match | 0.117985 / 0.553918 | 6.976 s |
| Synthetic | 2021-08-01 | 500 | 780 | All 5,000 rows passed the external validator | — | 7.136 s |

Expect roughly 7 seconds on the tested machine and dataset. For DEV, loading took 6.334 s, preprocessing 0.057 s, fit 0.014 s, recommendation 0.149 s and CSV write, validation and hashing 0.065 s. All three runs had zero cold-start users. DEV and VAL each used 27 popularity slots across three warm users. The synthetic run used zero popularity slots.

A separate two-user check confirmed that an ID absent from customer history receives the exact popularity top ten. A wrong dataset digest and a renamed required field were rejected. A second write was rejected without `--force` and succeeded with it.
