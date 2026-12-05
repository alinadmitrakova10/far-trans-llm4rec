# Team 5 AVITO user-history encoder

The matched comparison uses one exact-cosine user-kNN scorer with k=20, the same as in HW9. Both methods build the same pre-cutoff profiles and use the same D2 popularity fill after up to 20 positive-score recommendations. The only change is the encoding, TF-IDF or the pinned Qwen3-Embedding-0.6B. The cutoff, user lists and asset eligibility come from the team development protocol. The three DEV shuffles reassign Qwen vectors within purchase-activity groups.

Run from the repository root. Pass the four public FAR-Trans CSVs and the starter matching the SHA-256 in final/DEV_PROTOCOL.json. The completed CUDA run used the standard Colab T4 runtime and the libraries recorded in aggregate_results.json. The vendored HW8/HW9 requirements describe the historical environment. Choose a fresh output directory outside tracked files.

```sh
python -B final/team_members/alina/run_encoder.py june --starter /path/to/starter.py --data-dir /path/to/FAR-Trans --output-dir /path/to/results
python -B final/team_members/alina/run_encoder.py val --starter /path/to/starter.py --data-dir /path/to/FAR-Trans --output-dir /path/to/results
python -B final/team_members/alina/run_encoder.py dev --starter /path/to/starter.py --data-dir /path/to/FAR-Trans --output-dir /path/to/results
```

The June gate can also use --june-archive pointing to verified HW9 output and --tokenizer-dir pointing to the pinned local tokenizer. The fresh VAL and DEV stages always calculate new vectors. Each successful stage writes separate single-method predictions.csv and per_user.csv files plus a summary.json with checks and timing. DEV additionally records paired 95% intervals and recall for new and repeated purchases.

## Reproduction status

June reranking on archived Qwen vectors reproduced 0.04496771682946821 for rebuilt TF-IDF and 0.04139595854488241 for Qwen over all 100 clients. Both Top-10 lists passed validation and matched the June archive. Local VAL TF-IDF + D2 reproduced 0.08874711931348436 over 2,000 users and passed validation on all 20,000 rows. Fresh Qwen inference subsequently completed all three stages on Colab T4. See [RESULTS.md](RESULTS.md) and [aggregate_results.json](aggregate_results.json) for values, provenance, and archive checksum.
