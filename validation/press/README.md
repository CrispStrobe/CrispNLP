# Blind review of Arabic news in CrispFolio

The [restore script](../../scripts/restore_press.py) recovers the exact [Arabic Parallel Global Voices packet](https://github.com/CrispStrobe/CrispEmbed/blob/b603cdfd385356720dc9262f78fc7b5d9bdb167e/docs/validation/nlp/arabic-joint-review/press-inventory.json) from the published archive and the original selection inventory. It reuses the recorded overlap decisions. Rerunning the sampler or obtaining the earlier training replay is unnecessary for restoring this packet.

| Partition | Passages | Bylines | Written tokens |
| --- | ---: | ---: | ---: |
| Training | 80 | 59 | 1,514 |
| Development | 24 | 17 | 491 |
| Test | 24 | 19 | 498 |

Each directory contains a blank `review.conllu`, a `tokens.tsv` mapping the zero-based CrispFolio token number to the passage and original UTF-8 byte interval, and a `review.json` sidecar for source checks and clitic annotation. The top-level `arabic-press-review.json` is the frozen packet. Keep that file unchanged. The [receipt](receipt.json) gives the checksums of the packet and all nine review files.

## Review a partition

Use a separate copy for each reviewer. Give each reviewer only the assigned partition and keep model predictions and other reviews separate. Use a CrispFolio build with [token correction support](https://github.com/CrispStrobe/CrispFolio/tree/c70a1d91855c0636407cf4d352cf9ea0f0bb135f). From the root of a fresh review copy, for example, import the training partition.

```sh
folio import train/review.conllu --id=ar.press.train.a --title="Arabic news POS review" --language=ar --licence=CC-BY-4.0 --attribution="Global Voices contributors"
```

Open **Word details → Edit UD treebank** to annotate written POS. Leave a missing decision blank. Use X only for an affirmative X decision. Keep the written article attached for this review. Export your annotation to a new file.

```sh
folio export ar.press.train.a --format=conllu --out=train/returned.conllu
```

Fill in the reviewer ID in the sidecar. Before confirming each passage, verify the original byline, translator credit where supplied, source URL and terms. Exclude imported text and unmarked quotations. Preserve the [archive credit](https://nlp.ilsp.gr/pgv/), [CC BY 4.0 notice](https://creativecommons.org/licenses/by/4.0/) and [Global Voices attribution information](https://globalvoices.org/about/global-voices-attribution-policy/). Follow the [CrispFolio collection and comparison instructions](https://github.com/CrispStrobe/CrispEmbed/blob/b603cdfd385356720dc9262f78fc7b5d9bdb167e/docs/validation/nlp/arabic-joint-review/README.md#written-pos-review-in-crispfolio) to annotate components, compare reviews and resolve differences. Keep drafts and unconfirmed sources out of training. Reserve development and test for evaluation.

## Restore from public inputs

Use Python 3.11+ and a fresh output directory. The tool verifies the archive, passage identifiers, per-passage text, credits, contributor partitions and final packet checksum before writing. It then verifies the blank labels, original byte slices and token numbers against the packet. It refuses to overwrite a review.

```sh
set -eu
mkdir -p out
git init -q out/press-tools
git -C out/press-tools remote add origin https://github.com/CrispStrobe/CrispEmbed.git
git -C out/press-tools sparse-checkout init --cone
git -C out/press-tools sparse-checkout set tools/nlp docs/validation/nlp/arabic-joint-review
git -C out/press-tools fetch --filter=blob:none --depth=1 origin b603cdfd385356720dc9262f78fc7b5d9bdb167e
git -C out/press-tools checkout --detach b603cdfd385356720dc9262f78fc7b5d9bdb167e
export PYTHONPATH="$PWD/out/press-tools/tools/nlp"
curl -fsSL --retry 3 https://nlp.ilsp.gr/pgv/archives/ara.zip -o out/ara.zip
python3 scripts/restore_press.py out/ara.zip out/press
cmp out/press/receipt.json validation/press/receipt.json
```

The hosted CPU check reproduced the packet checksum and rejected an incorrect archive and a second export to the same directory. This check covers the blank files. See the [original CrispFolio round-trip results](https://github.com/CrispStrobe/CrispEmbed/blob/b603cdfd385356720dc9262f78fc7b5d9bdb167e/docs/validation/nlp/arabic-joint-review/press-folio-roundtrip.json) for the editor import and export.
