# Choosing between complete readings

[Training commands](../../TRAINING.md#choosing-among-readings) · [Inputs and earlier scores](../joint/README.md) · [Model digests](SHA256SUMS)

On Persian Seraji the pairwise selector corrects 29 complete readings
and loses 17. That brings the joint score from **93.58% to 93.69%**.
It needs another 136 correct readings on this panel to exceed 95%.
Keep the existing Latin and PerDT configurations. The revised PerDT
ranker gains one joint reading while losing 13 correct feature bundles.

## Matched development results

Each count requires the predicted span, UPOS, explicit lemma and whole
feature bundle to match on an eligible surface word with marked features.
Unaligned words and abstentions are errors. The earlier recommendation
was full joint replacement on Seraji and retag mode on the other two
fits. Both new models choose among complete readings. The pairwise
selector can only retain the pre-joint reading or accept the Viterbi
winner. The ranker can additionally select another listed reading.

| Training → evaluation | Targets | Prior correct | Pairwise | Fixes / losses | Ranker | Fixes / losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LLCT → LLCT | 16,258 | 15,225 | [15,221](la_llct.tsv) | 44 / 48 | [15,210](la_llct.rank.tsv) | 42 / 57 |
| Seraji → Seraji | 10,356 | 9,691 | [9,703](fa_seraji.tsv) | 29 / 17 | [9,694](fa_seraji.rank.tsv) | 25 / 22 |
| PerDT → PerDT | 13,213 | 12,145 | [12,133](fa_perdt.tsv) | 68 / 80 | [12,146](fa_perdt.rank.tsv) | 85 / 84 |
| Seraji → PerDT | 13,213 | 7,798 | [7,798](fa_seraji.on-fa_perdt.tsv) | 14 / 14 | [7,785](fa_seraji.rank.on-fa_perdt.tsv) | 11 / 24 |
| PerDT → Seraji | 10,356 | 5,063 | [5,058](fa_perdt.on-fa_seraji.tsv) | 38 / 43 | [5,057](fa_perdt.rank.on-fa_seraji.tsv) | 51 / 57 |

On Seraji, the pairwise selector gets 13,765 of 14,320 POS tags right
(96.12%), 14,062 lemmas (98.20%) and 9,887 of 10,356 marked feature
bundles (95.47%). Its net gains come from retaining earlier predictions.
The ranker chose a different listed reading on six marked words. Two
improved and three regressed. Neither method resolves the Persian
transfer problem. See the [experiment history](../../HISTORY.md) for
the earlier ranker's cross-platform failure.

## Where additional answers could help

These ceilings use the reference answer to check whether a correct
reading was available. They measure opportunity only. The first
combines the pre-joint prediction and the Viterbi winner. The second
also includes every reading the joint model considered for that form.
The last three columns partition the errors that remain even then.

| Panel | Either prediction | Additional listed answers | All candidates | Missing reading on known form | Fallback error | Boundary error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [LLCT](la_llct.inventory.tsv) | 15,358 (94.46%) | 410 | 15,768 (96.99%) | 145 | 345 | 0 |
| [Seraji](fa_seraji.inventory.tsv) | 9,768 (94.32%) | 117 | 9,885 (95.45%) | 125 | 346 | 0 |
| [PerDT](fa_perdt.inventory.tsv) | 12,319 (93.23%) | 427 | 12,746 (96.47%) | 216 | 248 | 3 |

The inventory reports split each gold tag into disjoint outcomes.
Add `both`, `earlier_only` and `joint_only` for the first ceiling, then
`other_candidate` for the second. A correct fallback counts under
`both` because both pipelines keep it. Fallback errors include unseen
forms and protected tokens. In the paired audits `path_ranked` denotes
an alternative to the Viterbi choice. `path_unchanged` also includes
retained predictions and positions without candidates.

## Limits

The [screened files](../joint/SHA256SUMS) are unchanged. The two
training halves share no normalized sentence signatures. LLCT's 422
training charters fall into 93 connected groups after duplicates are
linked. The halves have 4,940 and 1,895 sentences. Neither shares a
charter with the 48 development charters. Seraji has 2,396 and 2,395
sentences and PerDT has 13,097 per half. These Persian files lack
document identifiers, so sentence separation cannot establish
publication independence. The same pretrained GGUF is used throughout.
Development data informed model selection. No blind evaluation or
new Stanza supervision was used. Follow the [independent acceptance
criteria](../../PLAN.md#acceptance-criteria) before making a quality claim.
