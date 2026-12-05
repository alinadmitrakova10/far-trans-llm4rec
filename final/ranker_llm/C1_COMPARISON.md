# C1 · Rankers on the same frozen Top-20

The comparison uses the 10+ eligible-asset history segment and the same `repeat_ppr_cap10` candidate lists. VAL has 199 users and 120 buyers. DEV has 215 users and 125 buyers. nDCG@10 uses the starter's full ground truth, with zero for empty truth in the all-user mean. Confidence intervals are paired percentile bootstrap intervals over users (1,000 draws, seed 42).

**Status.** LLMRank VAL is audited and scored. LLMRank DEV was still generating at the time of this import. Qwen DEV was stopped by the preregistered Qwen gate.

| Method | Valid responses, VAL / DEV | VAL nDCG@10 all / nonempty | VAL Δ all vs control [95% CI] | DEV nDCG@10 all / nonempty | DEV Δ all vs control [95% CI] | Seconds per user, VAL / DEV |
| --- | --- | --- | --- | --- | --- | --- |
| Matched control | N/A | 0.276018 / 0.457730 | Reference | 0.275879 / 0.474512 | Reference | No reranking step |
| Frozen LambdaMART | N/A | 0.295994 / 0.490857 | +0.019976 [+0.005132, +0.034713] | 0.270475 / 0.465217 | −0.005404 [−0.019660, +0.009083] | 0.0154 / 0.0177 |
| Our Qwen, with fallback | 162/199 (81.4%) / gate stopped | 0.260518 / 0.432026 | −0.015499 [−0.031650, −0.001332] | — | — | 3.552 / — |
| Supplied LLMRank, with fallback | 122/199 (61.3%) / pending | 0.268581 / 0.445397 | −0.007437 [−0.020189, +0.004744] | Pending | Pending | 6.808 / pending |

LLMRank uses the supplied prompt and parser. Its accepted count includes repaired responses. On VAL, 112 answers parsed directly, 10 were accepted after extracting a fenced JSON array, and 77 fell back to the original order. Repaired answers still had to pass the same length, uniqueness and candidate membership checks.

## VAL diagnostic comparisons

Each row compares the methods on exactly the users shown. Win/loss/tie counts refer to buyers. The both-valid subset depends on the model responses, so it is diagnostic.

| Comparison | Users / buyers | Reference all / nonempty | Comparison all / nonempty | Δ all [95% CI] | Δ nonempty [95% CI] | Wins / losses / ties |
| --- | --- | --- | --- | --- | --- | --- |
| LLMRank vs control, full segment | 199 / 120 | 0.276018 / 0.457730 | 0.268581 / 0.445397 | −0.007437 [−0.020189, +0.004744] | −0.012332 [−0.033415, +0.008149] | 16 / 26 / 78 |
| LLMRank vs control, LLMRank-valid | 122 / 68 | 0.278686 / 0.499996 | 0.266556 / 0.478233 | −0.012130 [−0.032988, +0.008298] | −0.021763 [−0.058397, +0.016230] | 16 / 26 / 26 |
| LLMRank vs Qwen, both valid | 109 / 59 | 0.251984 / 0.465529 | 0.263797 / 0.487353 | +0.011813 [−0.015303, +0.043922] | +0.021824 [−0.029676, +0.075128] | 21 / 24 / 14 |
| LLMRank vs control, both valid | 109 / 59 | 0.278222 / 0.514004 | 0.263797 / 0.487353 | −0.014426 [−0.036319, +0.006584] | −0.026651 [−0.065673, +0.010402] | 14 / 24 / 21 |
| Qwen vs control, both valid | 109 / 59 | 0.278222 / 0.514004 | 0.251984 / 0.465529 | −0.026238 [−0.053066, −0.003335] | −0.048474 [−0.095677, −0.008128] | 12 / 19 / 28 |
| Team method with LLMRank at 10+ vs unmodified team method | 2,000 / 426 | 0.117985 / 0.553918 | 0.117245 / 0.550444 | −0.000740 [−0.002098, +0.000515] | −0.003474 [−0.010002, +0.002373] | 16 / 26 / 384 |

## LLMRank parser diagnostics

The fallback rows are grouped by the first error raised by the supplied parser. None of the 87 fallback or repaired rows on VAL reached the output token cap.

| First error or accepted extraction | VAL count | Response excerpts, up to 300 characters |
| --- | ---: | --- |
| ISIN outside candidate set | 60 | `VAL0001: ["GRS014003032", "GRS003003035", "GRS015003007", "GRS191213008", "GRS346003007", "GRS372003004", "GRS314003005", "GRS426003000", "GRS298343005", "GRS419003009"]` |
| Duplicate ISINs | 17 | `VAL0012: ["GRS434003000", "GRS323003012", "GRS015003007", "GRS003003035", "GRS475003018", "GRS281003004", "GRS087003000", "GRS014003032", "GRS434003000", "GRS343313003"]` |
| Accepted after extracting fenced JSON | 10 | VAL0002 returned a Markdown JSON fence containing `["GRS316003003", "GRS426003000", "GRS298343005", "GRS343313003", "GRS393503008", "GRS419003009", "GRS314003005", "GRS001003037", "GRS004013009", "GRS395363005"]`. |
| Other parser errors or accepted extraction from surrounding text | 0 | — |

## Cost and run identity

| Method and split | Mean seconds per user | Median seconds | Mean input / output tokens | Median input / output tokens |
| --- | ---: | ---: | ---: | ---: |
| Supplied LLMRank VAL | 6.808 | 6.729 | 3,980.36 / 143.22 | 3,762 / 143 |
| Our Qwen VAL | 3.552 | 2.881 | 2,173.43 / 76.23 | 2,149 / 63 |
| Frozen LambdaMART VAL | 0.0154 | — | N/A | N/A |
| Frozen LambdaMART DEV | 0.0177 | — | N/A | N/A |

LLMRank VAL spent 1,354.70 seconds generating 199 responses from 792,092 input and 28,501 output tokens. Model load took 28.94 seconds. LambdaMART time covers features plus prediction on a CPU batch. The LLM rows measure generation on T4 and include fallback calls. On VAL, LLMRank used approximately 1.92 times the generation time of Qwen.

The VAL import verified the original A1 ZIP fingerprint, all five prompt file digests, the prompt hash and order for every VAL row, zero duplicated users, and the fp16 model files for revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` on Tesla T4. The source Drive ZIP snapshot has SHA-256 `6de74d35b62695f925bde01dfabfef9c1fe7d8af22941ea9dd564d3e3c2d5491`. Its partial DEV journal was excluded from import and scoring. [VAL audit](runs/run2_llmrank/audit.json) · [Raw VAL journal](runs/run2_llmrank/llmrank_val/raw_generations.jsonl) · [Qwen](A3_VAL.md) · [LambdaMART](A3_DEV_LAMBDAMART.md)

## VAL takeaways

- Supplied LLMRank scored 0.268581 on the full VAL segment versus 0.276018 for the matched control and 0.260518 for Qwen with fallback.
- The matched both-valid subset also favored LLMRank over Qwen by +0.011813, with a paired interval spanning zero. Both methods scored below the original order on that subset.
- LLMRank fell back in 77 out of 199 cases. Sixty failures included an ISIN outside the user's pool.
- The C1 DEV conclusion awaits all 215 responses from the independent LLMRank run.
