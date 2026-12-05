# C1 · Rankers on the same frozen Top-20

The comparison uses the 10+ eligible-asset history segment and the same `repeat_ppr_cap10` candidate lists. VAL has 199 users and 120 buyers. DEV has 215 users and 125 buyers. nDCG@10 uses the starter's full ground truth, with zero for empty truth in the all-user mean. Confidence intervals are paired percentile bootstrap intervals over users (1,000 draws, seed 42).

LLMRank completed both splits as the independent C1 comparator. Qwen DEV was stopped by the preregistered Qwen gate.

| Method | Valid responses, VAL / DEV | VAL nDCG@10 all / nonempty | VAL Δ all vs control [95% CI] | DEV nDCG@10 all / nonempty | DEV Δ all vs control [95% CI] | Seconds per user, VAL / DEV |
| --- | --- | --- | --- | --- | --- | --- |
| Matched control | N/A | 0.276018 / 0.457730 | Reference | 0.275879 / 0.474512 | Reference | No reranking step |
| Frozen LambdaMART | N/A | 0.295994 / 0.490857 | +0.019976 [+0.005132, +0.034713] | 0.270475 / 0.465217 | −0.005404 [−0.019660, +0.009083] | 0.0154 / 0.0177 |
| Our Qwen, with fallback | 162/199 (81.4%) / gate stopped | 0.260518 / 0.432026 | −0.015499 [−0.031650, −0.001332] | — | — | 3.552 / — |
| Supplied LLMRank, with fallback | 122/199 (61.3%) / 132/215 (61.4%) | 0.268581 / 0.445397 | −0.007437 [−0.020189, +0.004744] | 0.272728 / 0.469092 | −0.003151 [−0.013367, +0.006111] | 6.808 / 6.887 |

LLMRank uses the supplied prompt and parser. Its accepted count includes repaired responses. On VAL, 112 answers parsed directly, 10 were accepted after extracting a fenced JSON array, and 77 fell back to the original order. On DEV, the counts were 119, 13 and 83. Repaired answers passed the same length, uniqueness and candidate membership checks.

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

## DEV diagnostic comparisons

| Comparison | Users / buyers | Reference all / nonempty | Comparison all / nonempty | Δ all [95% CI] | Δ nonempty [95% CI] | Wins / losses / ties |
| --- | --- | --- | --- | --- | --- | --- |
| LLMRank vs control, full segment | 215 / 125 | 0.275879 / 0.474512 | 0.272728 / 0.469092 | −0.003151 [−0.013367, +0.006111] | −0.005420 [−0.022226, +0.011533] | 18 / 20 / 87 |
| LLMRank vs control, LLMRank-valid | 132 / 72 | 0.242380 / 0.444363 | 0.237248 / 0.434954 | −0.005132 [−0.021377, +0.009551] | −0.009409 [−0.036541, +0.020455] | 18 / 20 / 34 |
| Team method with LLMRank at 10+ vs unmodified team method | 2,000 / 310 | 0.085828 / 0.553732 | 0.085490 / 0.551547 | −0.000339 [−0.001392, +0.000645] | −0.002185 [−0.008820, +0.004423] | 18 / 20 / 272 |

## LLMRank parser diagnostics

Fallback rows are grouped by the first error raised by the supplied parser. No fallback or repaired response reached the output token cap in either split.

| First error or accepted extraction | VAL | DEV | Example response excerpts |
| --- | ---: | ---: | --- |
| ISIN outside candidate set | 60 | 72 | `VAL0001: ["GRS014003032", "GRS003003035", "GRS015003007", "GRS191213008", "GRS346003007", "GRS372003004", "GRS314003005", "GRS426003000", "GRS298343005", "GRS419003009"]` · `DEV0003: ["GRS014003032", "GRS003003035", "GRS345503007", "GRS384003000", "GRS372003004", "GRS374003002", "GRS395363005", "GRS426003000", "GRS393503008", "GRS298343005"]` |
| Duplicate ISINs | 17 | 11 | `VAL0012: ["GRS434003000", "GRS323003012", "GRS015003007", "GRS003003035", "GRS475003018", "GRS281003004", "GRS087003000", "GRS014003032", "GRS434003000", "GRS343313003"]` · `DEV0019: ["GRS298343005", "GRS426003000", "GRS084003011", "GRS343313003", "GRS364253005", "GRS003003035", "GRS298343005", "GRS496003005", "GRS087003000", "GRS323003012"]` |
| Accepted after extracting fenced JSON | 10 | 13 | VAL0002 and DEV0002 returned Markdown JSON fences containing arrays that start with `["GRS316003003", "GRS426003000", "GRS298343005"`. |
| Other parser errors or accepted extraction from surrounding text | 0 | 0 | — |

## Cost and run identity

| Method and split | Mean seconds per user | Median seconds | Mean input / output tokens | Median input / output tokens |
| --- | ---: | ---: | ---: | ---: |
| Supplied LLMRank VAL | 6.808 | 6.729 | 3,980.36 / 143.22 | 3,762 / 143 |
| Supplied LLMRank DEV | 6.887 | 6.929 | 4,011.77 / 143.26 | 3,765 / 143 |
| Our Qwen VAL | 3.552 | 2.881 | 2,173.43 / 76.23 | 2,149 / 63 |
| Frozen LambdaMART VAL | 0.0154 | — | N/A | N/A |
| Frozen LambdaMART DEV | 0.0177 | — | N/A | N/A |

LLMRank spent 1,354.70 seconds on VAL and 1,480.74 seconds on DEV, excluding the 28.94-second model load. Input/output totals were 792,092/28,501 on VAL and 862,530/30,800 on DEV. LambdaMART time covers features plus prediction on a CPU batch. The LLM rows measure generation on T4 and include fallback calls. On VAL, LLMRank used approximately 1.92 times the generation time of Qwen.

The complete import verified the A1 ZIP fingerprint, all five prompt file digests, the prompt hash and order for all 414 responses, zero duplicated users within each split, and the fp16 model files for revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` on Tesla T4. The complete Drive ZIP has SHA-256 `3cfad4eff9ae57a8d83c2c7ae885c2b7761340f408e78a7b814ee925dd9840fa`. The VAL journal is byte-identical to its first import. [RUN‑2 audit](runs/run2_llmrank/audit.json) · [Raw VAL journal](runs/run2_llmrank/llmrank_val/raw_generations.jsonl) · [Raw DEV journal](runs/run2_llmrank/llmrank_dev/raw_generations.jsonl) · [Qwen](A3_VAL.md) · [LambdaMART](A3_DEV_LAMBDAMART.md)

## Takeaways

- Supplied LLMRank scored 0.268581 on the full VAL segment versus 0.276018 for the matched control and 0.260518 for Qwen with fallback.
- The matched both-valid subset also favored LLMRank over Qwen by +0.011813, with a paired interval spanning zero. Both methods scored below the original order on that subset.
- On DEV, LLMRank scored 0.272728 versus 0.275879 for the control. The full-cohort change was −0.000339, with a paired interval spanning zero.
- Out-of-pool ISINs were the leading error on both splits. LLMRank outcomes support keeping the original team order.
