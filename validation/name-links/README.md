# Can nearby entities recover more Arabic names?

**Retain the existing single-GGUF name settings.** None of the additional policies in the [validation report](links.json) satisfied the existing neural model's selection rule. No new promotion runs in the standalone decoder. The [neural calibration experiment](../projectable-names/README.md) tests the other path, improving the evidence available with an optional classifier.

## Evidence

A candidate must be a written word with no more than one native segment, at least three Arabic letters and no other characters. A noun needs an exact native person or location prediction. An unknown word must have no exact native entity prediction and at least one immediately adjacent native entity within the same sentence. All spans use UTF-8 bytes.

| Candidate | Inside a mention | Outside | Inside / scored |
| --- | ---: | ---: | ---: |
| NOUN with exact PER or LOC | 73 | 24 | 75.26% |
| NOUN with adjacent entity | 38 | 8 | 82.61% |
| NOUN with adjacent entity of the same type | 38 | 7 | 84.44% |
| X with adjacent entity | 22 | 21 | 51.16% |
| X with adjacent PER | 17 | 14 | 54.84% |
| X followed by PER, no initial ال | 10 | 5 | 66.67% |

The [selector](../../scripts/calibrate_name_links.py) also checks narrower entity types, position, and the absence of an initial ال. The policies overlap. The table excludes masked tokens. Each policy must cover at least 20 labeled validation proposals and place at least 85% of them inside annotated mentions. A policy is selected separately for each native tag by maximizing the number inside, breaking ties by fewer outside and then by key. Both selections were empty. The report hashes the validation decision before opening the test split and records no test predictions for rejected policies.

## Data and reproduction

The annotations come from the Israeli Association of Human Language Technologies [Arabic NER corpus](https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER/tree/f3b43f40dcef6ea30c46aee455ede12f8333601a) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [paired classifier](../name-pair/README.md) supplies the training and validation checksums. The 12,528 validation words come from 549 sentences in 299 documents after the same overlap exclusions. NOUN uses person, geopolitical entity and location mentions. X also admits organization and facility mentions. Mention membership is only a proxy for proper noun POS. Native entity calibration previously used IAHLT validation labels.

After building the current revision, follow the first shell block in the [Arabic name recipe](../name-net/README.md#reproduce) for the references and environment.

```sh
python3 scripts/calibrate_name_links.py links.json
cmp links.json validation/name-links/links.json
```
