"""Fit one portable Q8 from two development works without labels from the scored works."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import gguf
import numpy as np
import torch

from cache_joint_panels import PANELS
from dual_fit import shrink
from evaluate_expanded import replay
from evaluate_joint_letters import exact
from evaluate_output import correction, project, read
from evaluate_reading_votes import BOOK, by_work
from fit_gru_edition import TARGET, fit, load_reader
from output_model import export
from standalone import inputs
from test_mixed import compare_reports, verify
from train_beam_context import digest
from transfer_data import eligible

# The first row is the unmodified reader. Prefer a smaller change when the totals tie.
OPTIONS = [(False, 0, 0.), (True, 0, 0.)]+[
    (emb, penalty, fraction)
    for emb in (False, True) for penalty in (1024, 256, 64, 16, 4) for fraction in (.5, 1.)]


def evaluate(runtime, executable, source, pair, extra, hidden, trained, reference, archived, out):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    torch.set_num_threads(2)
    binary = str(executable.resolve())
    meta = json.loads(reference.read_text())
    for name, key in [("gru.pt", "checkpoint"), ("gru-fit.json", "fit")]:
        verify(trained/name, meta[key])
    verify(archived/"embeddings.json", digest(reference))
    verify(archived/"fixed.gguf", meta["editions"]["fixed"]["model"])
    original = load_reader(trained)
    groups = read(source, pair, extra, hidden)
    shared = groups["calibration"]
    dev = dict(by_work(shared))
    books = {k: v for tag in (*PANELS[1:], "extra") for k, v in by_work(groups[tag])}
    if len(dev) != 2 or len(books) != 9 or set(dev) & set(books):
        raise ValueError("unexpected work list")
    out.mkdir(exist_ok=True, parents=True)
    stats = dict(embeddings=digest(reference), hidden=digest(hidden/"output-cache.json"),
                 options=OPTIONS, selection={}, results={})

    def embed(sample, held, folder, final=False):
        model, fit_info = fit(original, sample[0], folder)
        if final:
            # Keep the original folded embedding for the comparison, even if a
            # fresh CPU training run differs in its last few bits.
            reader = gguf.GGUFReader(str(archived/"fixed.gguf"))
            tensor, = [t for t in reader.tensors if t.name == "embed.weight"]
            frozen = torch.from_numpy(tensor.data.copy())
            fresh = model.embed.weight + model.source.weight[TARGET]
            stats["embedding_drift"] = dict(maximum=float((fresh-frozen).abs().max()), panels={})
            model.embed.weight.copy_(frozen)
            model.source.weight[TARGET].zero_()
            torch.save(model.state_dict(), folder/"gru.pt")
        probe = folder/"probe.gguf"
        model.export(probe, folder/"gru.pt", "q8_0", probe=True)

        def apply(key, panel):
            raw = subprocess.check_output([binary, "probe-output", probe], input=inputs(panel[0]).encode())
            values = np.frombuffer(raw, "<f4").reshape(-1, 207)
            if len(values) != panel[2][-1] or not np.isfinite(values).all():
                raise ValueError("invalid native features")
            if final:
                prior = archived/("fixed-"+key)
                verify(prior, meta["editions"]["fixed"]["scores"][key])
                baseline = np.fromfile(prior, "<f4").reshape(-1, 15)
                fresh = subprocess.check_output([binary, "probe-marks", folder/"gru-q8_0.gguf"],
                                                input=inputs(panel[0]).encode())
                scores = np.frombuffer(fresh, "<f4").reshape(baseline.shape)

                def difference(x):
                    if not np.isfinite(x).all():
                        raise ValueError("nonfinite scores")
                    return dict(maximum=float(np.abs(baseline-x).max()),
                                changed=int((baseline.argmax(1) != x.argmax(1)).sum()),
                                lines=sum(a != b for a, b in zip(decode(baseline, panel[0]),
                                                                 decode(x, panel[0]), strict=True)))

                drift = dict(fresh=difference(scores), restored=difference(values[:, :15]))
                stats["embedding_drift"]["panels"][key] = drift
                print("drift", key, drift, flush=True)
                if drift["restored"]["maximum"] > .001 or drift["restored"]["lines"]:
                    raise ValueError("archived model failed to reproduce saved decodes")
            return (*panel[:3], dict(hidden=values))

        return (model, fit_info["words"], apply("calibration", sample),
                {key: apply(key, panel) for key, panel in held.items()})

    def decode(scores, rows):
        return replay(binary, scores, rows, [], dict(raw=False))

    def predict(sample, held, penalty, fraction, updates):
        if not penalty:
            return held[3]["hidden"][:, :15], None
        if penalty not in updates:
            updates[penalty] = correction(binary, sample, penalty)
        delta = shrink(updates[penalty], fraction)
        return project(held, delta), delta

    for key, held in dev.items():
        other = next(k for k in dev if k != key)
        with tempfile.TemporaryDirectory() as work:
            _, count, sample, panels = embed(dev[other], {key: held}, Path(work))
            updates = {False: {}, True: {}}
            counts = []
            for emb, penalty, strength in OPTIONS:
                data = (sample, panels[key]) if emb else (dev[other], held)
                scores, _ = predict(*data, penalty, strength, updates[emb])
                counts.append(exact(held[0], decode(scores, held[0])))
            stats["selection"][key] = dict(train=other, labels=count, words=sum(eligible(r) for _, r in held[0]),
                                           counts=counts)
            print(key, counts, flush=True)
    totals = [sum(v["counts"][i] for v in stats["selection"].values()) for i in range(len(OPTIONS))]
    # Also retain the two ablations, using only development results within each family.
    chosen = {name: max((i for i, (emb, p, _) in enumerate(OPTIONS) if p and emb == use), key=totals.__getitem__)
              for name, use in [("output", False), ("dual", True)]}
    stats["winner"] = totals.index(max(totals))
    stats["selected"] = dict(original=0, embedding=1, **chosen)
    print("sealed", stats["selected"], stats["winner"], flush=True)
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        adapted, count, sample, panels = embed(shared, books, folder, True)
        stats["labels"] = count
        combined = {"eight": ([], defaultdict(list)), "extra": ([], defaultdict(list))}
        stats["models"] = {}
        for key, panel in books.items():
            rows = panel[0]
            text = inputs(rows)
            held, lines = combined["extra" if key == BOOK else "eight"]
            held.extend(rows)
            lines["ichkil"].extend(r.split("\t")[0] for r in panel[1])
            for name, i in stats["selected"].items():
                emb, p, strength = OPTIONS[i]
                data = (sample, panels[key]) if emb else (shared, panel)
                model = folder/(name+".gguf")
                if name in ("embedding", "original"):
                    scores = data[1][3]["hidden"][:, :15]
                    model = archived/"fixed.gguf" if emb else trained/"gru-q8_0.gguf"
                else:
                    if name not in stats["models"]:
                        _, delta = predict(*data, p, strength, {})
                        (folder/(name+".bin")).write_bytes(delta)
                        export(adapted if emb else original, delta, model)
                    delta = (folder/(name+".bin")).read_bytes()
                    scores = project(data[1], delta)
                live = subprocess.check_output([binary, "--vowel-spelling", "--final-tanwin", "--base", model],
                                               input=text, text=True).splitlines()
                if live != decode(scores, rows):
                    raise ValueError("live and replayed streams disagree")
                lines[name].extend(live)
                record = stats["models"].setdefault(name, dict(sha256=digest(model), bytes=model.stat().st_size))
                verify(model, record["sha256"])
                if p:
                    record["correction"] = sha256(delta).hexdigest()
        for group, (rows, lines) in combined.items():
            stats["results"][group] = {name: {ref: compare_reports(rows, lines[ref], lines[name])
                                             for ref in ("original", "embedding", "ichkil")}
                                        for name in chosen}
            print(group, {k: exact(rows, lines[k]) for k in lines}, flush=True)
    (out/"fixed-fit.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
