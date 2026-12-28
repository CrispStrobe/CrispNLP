# Latin, Persian and Arabic inflections

[Recipe](../../TRAINING.md#latin-persian-and-arabic-inflections) · [Digests](SHA256SUMS) · [Arabic news](../padt/README.md) · [Greek and Hebrew](../paradigm/README.md)

These are paired development comparisons. A complete reading needs the
correct predicted span, POS, explicit lemma and entire feature bundle on
a surface word with annotated features. Boundary misses and abstentions
remain errors. Multiword components are excluded. Both modes keep token
alignment, POS and lemma fixed. The unseen mode changes only spellings
absent from supervised training targets. All mode also permits updates
on known spellings.

| Source | Targets | Prior joint | Unseen | Fixed / lost | All | Fixed / lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Persian Seraji](../selector/fa_seraji.tsv) | 10,356 | 93.69% | [93.86%](fa_seraji.tsv) | 21 / 4 | [93.81%](fa_seraji.all.tsv) | 25 / 13 |
| [Persian PerDT](../joint/fa_perdt.retag.tsv) | 13,213 | 91.92% | [92.04%](fa_perdt.tsv) | 19 / 3 | [92.20%](fa_perdt.all.tsv) | 73 / 36 |
| [Latin LLCT](../joint/la_llct.retag.tsv) | 16,258 | 93.65% | [93.67%](la_llct.tsv) | 7 / 3 | [93.58%](la_llct.all.tsv) | 120 / 131 |
| [Arabic UniMorph](../corpora/ar_ara.pos.tsv) | 12,835 | 53.00% | [53.91%](ar_ara.tsv) | 120 / 4 | [53.91%](ar_ara.all.tsv) | 120 / 4 |

## Which models to use

- Seraji uses the pairwise selector and the unseen setting. PerDT uses
  joint retagging and all eligible forms. Correct feature bundles rise
  by 9 and 24 respectively, to 95.56% and 95.41%. The complete readings
  still need 119 and 371 more correct answers to exceed 95%. Even perfect
  features with the present POS and lemma predictions would reach only
  94.12% and 94.23%. The [transfer results](../selector/README.md)
  argue for keeping the two annotation schemes separate.
- Keep the Latin wide context model and joint retagging. The small
  improvement on unseen spellings costs 23 exact bundles, taking that
  metric below 95%. We verify the fit but omit it from the download.
- All Arabic UniMorph spellings here are unseen. The two runs match.
  Exact feature bundles drop from 7,903 to 7,749 (61.57% to 60.37%).
  The complete reading count rises from 6,803 to 6,919 because many
  feature losses occur where POS or lemma was already wrong. Case
  recall loses 170 correct values and voice gains 17. This model is
  optional for isolated inflections. Identical spellings can have
  multiple correct analyses without sentence context.

These results informed the choices above. They do not establish blind
accuracy on new works or genres. See the [acceptance criteria](../../PLAN.md#acceptance-criteria).
