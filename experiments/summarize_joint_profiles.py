"""Summarize paired Arabic word counts, weighting by words and by work."""
import json
from pathlib import Path
import sys


def summarize(model, mode, comparison):
    rows = [v for panel in model[mode].values() for v in panel[comparison]["works"].values()]
    sizes = [v["previous"]["words"] for v in rows]
    deltas = [v["standalone"]["exact"]-v["previous"]["exact"] for v in rows]
    words = sum(sizes)
    before = sum(v["previous"]["exact"] for v in rows)
    change = sum(deltas)
    rates = [100*d/n for d, n in zip(deltas, sizes, strict=True)]
    omitted = [100*(change-d)/(words-n) for d, n in zip(deltas, sizes, strict=True)]
    return dict(words=words, before=before, after=before+change, change=change,
                positive=sum(v > 0 for v in deltas), negative=sum(v < 0 for v in deltas),
                tied=deltas.count(0), delta_pp=round(100*change/words, 4),
                mean_work_pp=round(sum(rates)/len(rates), 4),
                omit_one_range_pp=[round(min(omitted), 4), round(max(omitted), 4)])


def totals(report):
    return {name: {key: summarize(model, phase, key)
                   for phase, keys in (("frozen", ("raw", "base")),
                                       ("panels", ("fixed_to_edited", "reference_to_edited", "raw_to_edited")))
                   for key in keys}
            for name, model in report["models"].items()}


if __name__ == "__main__":
    print(json.dumps(totals(json.loads(Path(sys.argv[1]).read_text())), indent=2))
