"""Compare a source-conditioned GRU against the earlier independent and Ichkil readers."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

from cache_joint_panels import PANELS
from evaluate_expanded import replay, settings
from evaluate_joint_letters import combine, exact
from evaluate_joint_profiles import GRID, edited_reference, measure, read_panel, take
from probe_recurrent import native
from standalone import inputs
from test_mixed import compare_reports, verify
from train_beam_context import digest


def difference(left, right):
    delta = np.abs(left-right)
    if left.shape != right.shape or not np.isfinite(delta).all():
        raise ValueError("invalid score probe")
    return dict(letters=int(np.prod(left.shape[:-1])), max_abs=float(delta.max()),
                mean_abs=float(delta.mean()), changed=int((left.argmax(-1) != right.argmax(-1)).sum()))


def check_profiles(binary, model, network):
    # Exercise both formats on the same weights, including a one-letter word.
    text = "و كتب محمد\n"
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/"profile"
        args = [binary, "--joint-profile", path, network, model]

        def run(header):
            path.write_text(header+"\ncrisp-edition-1 0 0\n")
            return subprocess.run(args, input=text, capture_output=True, text=True)

        for suffix in ("", "-raw"):
            old = run(f"crisp-joint{suffix}-1 t 0 1 0.25")
            new = run(f"crisp-joint-split{suffix}-1 t 0 1 0.25 1 0.25")
            if old.returncode or new.returncode or not old.stdout.strip() or old.stdout != new.stdout:
                raise ValueError("equivalent profiles disagree")
        for fields in ("0 1 1 5 1", "0 1 1 1", "0 1 1 0 -1", "2 1 1 1 1"):
            if run("crisp-joint-split-1 t "+fields).returncode <= 0:
                raise ValueError("accepted invalid profile")
        result = subprocess.run([binary, "fit-joint-split", network, model], input=text,
                                capture_output=True, text=True)
        if result.returncode <= 0:
            raise ValueError("accepted empty calibration labels")
    print("profile checks passed", flush=True)


def evaluate(runtime, executable, library, cache, previous, source, trained, out):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True, parents=True)
    lib = ctypes.CDLL(str(library.resolve()))
    binary = str(executable.resolve())
    meta = json.loads((cache/"joint-cache.json").read_text())
    receipt = source/"sequence-eval.json"
    old = json.loads(receipt.read_text())
    prior = old["models"]["independent"]
    fit = json.loads((trained/"gru-fit.json").read_text())
    network = source/"combined.bin"
    verify(network, old["networks"]["combined"]["sha256"])
    verify(previous/"model.gguf", meta["independent"]["model"])
    verify(trained/"gru-probe.npz", fit["probe"])
    probe = np.load(trained/"gru-probe.npz")
    info = dict(fit=digest(trained/"gru-fit.json"), prior=digest(receipt),
                cache=digest(cache/"joint-cache.json"), probe={}, works={})
    for kind in ("f32", "q8_0"):
        path = trained/("gru-"+kind+".gguf")
        verify(path, fit[kind]["sha256"])
        scores = native(lib, path, probe["ids"], 15)
        info["probe"][kind] = difference(probe["scores"], scores)
    print("native", info["probe"], flush=True)
    if info["probe"]["f32"]["max_abs"] >= .002:
        raise ValueError("F32 native score mismatch")
    model = out/"model.gguf"
    shutil.copyfile(trained/"gru-q8_0.gguf", model)

    check_profiles(binary, model, network)

    def predict(rows, *args):
        data = subprocess.check_output([binary, *args], input=inputs(rows).encode())
        return np.frombuffer(data, "<f4").reshape(-1, 15)

    panels = {k: read_panel(cache, meta["panels"][k], k) for k in PANELS}
    for rows, _, offsets, arrays in panels.values():
        arrays["network"] = predict(rows, "joint-scores", network)
        arrays["previous"] = arrays["independent"]
        arrays["independent"] = predict(rows, "probe-marks", model)
        arrays["pair"] = (arrays["independent"]+arrays["previous"])*.5
        if any(len(x) != offsets[-1] or not np.isfinite(x).all() for x in arrays.values()):
            raise ValueError("misaligned input")
    cal = panels["calibration"]
    f32 = predict(cal[0], "probe-marks", trained/"gru-f32.gguf")
    q8 = cal[3]["independent"]
    info["quantization"] = difference(f32, q8)
    info["raw_exact"] = {k: exact(cal[0], replay(binary, scores, cal[0], [], dict(raw=True)))
                         for k, scores in (("f32", f32), ("q8_0", q8))}
    shared = measure(binary, out, network, "independent", None, cal, cal[0], out/"shared.profile", True)
    second = previous/"model.gguf"
    paired = measure(binary, out, network, "pair", None, cal, cal[0], out/"pair.profile", True, second)
    print("pair", max(paired["votes"]), paired["strengths"], flush=True)
    layout = (out/"pair.profile").read_text().splitlines()[0]
    (out/"fixed-pair.profile").write_text(layout+"\ncrisp-edition-1 0 0\n")
    info["pair_profile"] = paired
    info["profile"] = shared
    settings(out/"fixed.profile", shared, False)
    info["single_raw"] = single_raw = shared["votes"][len(GRID)**2] > shared["votes"][0]
    print("calibration", info["raw_exact"], max(shared["votes"]), shared["strengths"], single_raw, flush=True)

    def fixed(panel):
        rows, refs, _, arrays = panel
        prior_profile = prior["profiles"]["combined"]
        before = combine(arrays["previous"], arrays["network"], *prior_profile["strengths"])
        scores = combine(arrays["independent"], arrays["network"], *shared["strengths"])
        actual = subprocess.check_output([binary, "--joint-profile", out/"fixed.profile", network, model],
                                         input=inputs(rows), text=True).splitlines()
        if actual != replay(binary, scores, rows, [], shared):
            raise ValueError("GRU joint replay mismatch")
        paired_scores = combine(arrays["pair"], arrays["network"], *paired["strengths"])
        two = subprocess.check_output([binary, "--joint-pair", out/"fixed-pair.profile", network, model, second],
                                      input=inputs(rows), text=True).splitlines()
        if two != replay(binary, paired_scores, rows, [], paired):
            raise ValueError("two-reader replay mismatch")
        return dict(pair=two, base=replay(binary, arrays["previous"], rows, [], dict(raw=False)),
                    previous=replay(binary, before, rows, [], prior_profile),
                    single=replay(binary, arrays["independent"], rows, [], dict(raw=single_raw)),
                    ichkil=[r.split("\t")[0] for r in refs], joint=actual)

    def local(book, sample, panel, tmp):
        rows, refs, offsets, arrays = panel
        baseline = (rows, refs, offsets, dict(arrays, independent=arrays["previous"]))
        old_profile, before = measure(binary, previous, network, "independent", prior["profiles"]["combined"],
                                      baseline, sample[0], tmp/"before", True)
        old_profile["strengths"] = list(old_profile["strengths"])
        if old_profile != prior["works"][book]["combined"]:
            raise ValueError("changed original profile")
        fitted, lines = measure(binary, out, network, "independent", shared, panel, sample[0], tmp/"after", True)
        reference, _ = edited_reference(sample[0], sample[1], refs)
        fitted_pair, two = measure(binary, out, network, "pair", paired, panel, sample[0], tmp/"pair", True, second)
        return fitted, fitted_pair, rows, dict(previous=before["edited"], joint=lines["edited"],
                                               pair=two["edited"], ichkil=reference)

    with ThreadPoolExecutor(max_workers=3) as pool, tempfile.TemporaryDirectory() as tmp:
        tasks, jobs = {}, {}
        for k in PANELS[1:]:
            panel = panels[k]
            tasks[k] = pool.submit(fixed, panel)
            groups = defaultdict(list)
            for i, (book, _) in enumerate(panel[0]):
                groups[book].append(i)
            for book, ids in groups.items():
                if ids != list(range(ids[0], ids[-1]+1)):
                    raise ValueError("unexpected work partitions")
                cut = ids[0]+len(ids)//5
                root = Path(tmp)/book
                root.mkdir()
                jobs[book] = pool.submit(local, book, take(panel, ids[0], cut),
                                         take(panel, cut, ids[-1]+1), root)
        rows, lines = [], defaultdict(list)
        for k, task in tasks.items():
            rows.extend(panels[k][0])
            for name, outputs in task.result().items():
                lines[name].extend(outputs)
        info["fixed"] = {a+"_to_"+b: compare_reports(rows, lines[a], lines[b])
                         for a, b in (("base", "single"), ("previous", "single"), ("ichkil", "single"), ("previous", "joint"),
                                      ("ichkil", "joint"), ("single", "joint"), ("previous", "pair"),
                                      ("ichkil", "pair"), ("joint", "pair"))}
        rows, lines = [], defaultdict(list)
        info["pair_works"] = {}
        for book, task in jobs.items():
            info["works"][book], info["pair_works"][book], test, predictions = task.result()
            rows.extend(test)
            for name, outputs in predictions.items():
                lines[name].extend(outputs)
        info["local"] = {a+"_to_"+b: compare_reports(rows, lines[a], lines[b])
                         for a, b in (("previous", "joint"), ("ichkil", "joint"), ("previous", "pair"),
                                      ("ichkil", "pair"), ("joint", "pair"))}
    (out/"gru-eval.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
