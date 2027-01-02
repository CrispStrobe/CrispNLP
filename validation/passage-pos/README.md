# Do the Arabic options transfer to classical and modern passages?

The [PUD comparison](../pud-tags/README.md) measured agreement with the annotation conventions that informed the rules. Here the same general Arabic Q8 analyzes raw passages from Rayhana Al-Ansari's [Arabic segmentation, POS and lemma evaluation corpus, version 2.0](https://doi.org/10.5281/zenodo.25401656). No fitting or calibration uses those labels. Earlier [CrispEmbed experiments](https://github.com/CrispStrobe/CrispEmbed/blob/08a5bf2d41664a0e26011eaa4ff0c1a7dbe673d6/docs/validation/nlp/arabic-morph-rerank/README.md#independent-classical-and-modern-passage-audit) have inspected this collection.

## Results

The [complete report](paired-passages.json) includes the totals and all ten text IDs. The 37 classical and 26 modern passages supplied 13,589 aligned reference labels. Component output matched 12,737 of their intervals. Written output matched 8,542.

| Matched span POS | Matched / aligned | General | Names | Names with ORG | PUD tags | Names and PUD tags | First network | Pair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical components | 6,266 / 6,694 | 79.60% | 80.15% | 80.15% | 78.02% | 78.57% | 80.07% | 81.10% |
| Modern components | 6,471 / 6,895 | 84.38% | 84.78% | 84.81% | 83.45% | 83.85% | 84.84% | 84.87% |
| Classical words | 3,914 / 6,694 | 73.22% | 74.09% | 74.09% | 71.26% | 72.13% | 73.94% | 75.60% |
| Modern words | 4,628 / 6,895 | 82.04% | 82.56% | 82.61% | 80.86% | 81.37% | 82.67% | 82.71% |

**Leave PUD tags off for this reference.** Adding them to built-in names lost 99 net correct classical components and 60 modern ones. In contrast, the [paired model](../name-pair/README.md) with PUD tags off gained 65 classical and two modern components over the first network. The classical gain included 29 in hadith and 24 in history. Both modern gains came from the technology text. Across modern component spans the pair changed 23 tags relative to the first network, leaving 21 still incorrect. The small modern gain needs replication.

## Scoring

The [pinned alignment code](https://github.com/CrispStrobe/CrispEmbed/blob/08a5bf2d41664a0e26011eaa4ff0c1a7dbe673d6/tools/nlp/arabic_passage_audit.py) uses the manually assessed cases from the Stanza part of the archive. It takes the reviewed reference, including corrections. A case must have a supported single POS label and align to a contiguous source interval in both matching directions. The labels follow the publisher's tokenization. Both coordinating and subordinating conjunctions map to CONJ.

The [scorer](../../scripts/check_passage_pos.py) reports **POS accuracy on common spans** and the number of matching spans. It uses every aligned passage, without the prior POS replay overlap filter. The training history of the underlying GGUF can include related text. Keep this panel separate from the screened results and from joint span and POS F1. The written and component views have different denominators. Only compare options within a row.

Each view uses the same seven settings. In the report, `native` is the general model by itself, `names` adds `--resolve-names`, `pud` adds `--pud-tags` alone, and `both` enables both flags. The effects for `names` and `pud` are relative to the general model. The effects for `both` are relative to `names`. The `org` and `first` columns add the built-in ORG option or first network to `names`. The `pair` column replaces `first` with the paired network. All three leave PUD tags off. Every option must preserve all byte intervals and spellings. The written comparison also requires identical native JSON.

## Reproduce

Use [0ef7fd9](https://github.com/CrispStrobe/CrispNLP/tree/0ef7fd9f6b53794015eef2d6f521ed174ef60c01) to match the archived source checksums. Follow the [build instructions](../../README.md#get-started) and the [pinned evaluation checkout and Python environment](../name-net/README.md#reproduce). The UD downloads and name training steps are unnecessary for this audit. The publisher's case tables are CC BY 4.0. Third-party passages retain separate terms. The report includes only aggregate counts, text IDs and checksums.

```sh
curl -fsSL --retry 4 https://zenodo.org/records/25401656/files/arabic-seg-pos-lemma-eval-corpus-v2.0.zip -o arabic-audit.zip
python3 scripts/check_passage_pos.py arabic-audit.zip passages.json
```

To reproduce all seven columns, first build the [paired model](../name-pair/README.md#reproduce) and then supply both files in order.

```sh
python3 scripts/check_passage_pos.py arabic-audit.zip paired-passages.json --pair out/name-net/ar.names out/name-pair/ar.pair.names
```

The general model and the first three flag combinations were also checked in a separate build before adding either new name option. Every matched count and POS total for those four settings reproduced for each text ID.
