"""Select one joint scorer per decoder on shared calibration text only."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from cache_joint_panels import PANELS
from evaluate_joint_letters import combine
from evaluate_joint_profiles import GRID, edited_reference, measure, read_panel, take
from standalone import inputs
from pack_joint import package
from test_joint_letters import compare
from test_mixed import compare_reports, verify
from train_joint_letters import Joint, digest


def replay(binary, scores, rows, ranker, settings):
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/"scores"
        scores.tofile(path)
        mode = "beam-replay-raw" if settings["raw"] else "beam-replay"
        return subprocess.check_output([binary, mode, *ranker, path], input=inputs(rows), text=True).splitlines()


def settings(path, choice, ranker):
    kind = "crisp-joint-raw-1" if choice["raw"] else "crisp-joint-1"
    p, c = choice["strengths"]
    path.write_text(f"{kind} t {2 if ranker else 0} {p} {c}\ncrisp-edition-1 0 0\n")


def apply_panel(binary, folder, name, panel, networks, profiles, targets):
    rows, refs, _, arrays = panel
    ranker = [folder/"full.bin"] if name == "adapted" else []
    output = {"ichkil": [line.split("\t")[0] for line in refs]}
    for key, choice in profiles.items():
        scores = combine(arrays[name], arrays[key], *choice["strengths"])
        output[key] = replay(binary, scores, rows, ranker, choice)
    for key, target in targets.items():
        native = subprocess.check_output([binary, "--joint-profile", target, networks[key], *ranker,
                                          folder/"model.gguf"], input=inputs(rows), text=True).splitlines()
        if native != output[key]:
            raise ValueError(f"{name} {key} differs from score replay")
    return output


def evaluate(runtime, executable, cache, source, independent, adapted, prior, mixed, special, out):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    torch.set_num_threads(2)
    binary = str(executable.resolve())
    meta = json.loads((cache/"joint-cache.json").read_text())
    old = json.loads(prior.read_text())
    verify(cache/"joint-cache.json", old["cache"])
    verify(source/"tashkeela.bin", meta["joint"])
    out.mkdir(exist_ok=True)
    data = {k: read_panel(cache, meta["panels"][k], k) for k in PANELS}
    info = dict(prior=digest(prior), grid=GRID, networks={}, models={})
    networks = {"network": source/"tashkeela.bin"}
    scorers = {}
    for key, root, filename in (("expanded", mixed, "joint"), ("specialist", special, "special")):
        fit_path = root/(filename+"-fit.json")
        path = out/(key+".bin")
        path.write_bytes(package(root/(filename+".bin")))
        networks[key] = path
        scorers[key] = net = Joint().load(root/(filename+".bin"))
        checks = {}
        for panel, (rows, _, _, arrays) in data.items():
            arrays[key], delta = compare(binary, path, net, inputs(rows), "t")
            checks[panel] = dict(letters=len(arrays[key]), max_error=delta)
        info["networks"][key] = dict(fit=digest(fit_path), sha256=digest(path), probe=checks)

    path = networks["average"] = out/"average.bin"
    path.write_bytes(package(mixed/"joint.bin", special/"special.bin"))
    checks = {}

    def mean(x):
        return (scorers["expanded"](x)+scorers["specialist"](x))/2

    for panel, (rows, _, _, arrays) in data.items():
        arrays["average"], delta = compare(binary, path, mean, inputs(rows), "t")
        np.testing.assert_array_equal(arrays["average"], (arrays["expanded"]+arrays["specialist"])/2)
        checks[panel] = dict(letters=len(arrays["average"]), max_error=delta)
    info["networks"]["average"] = dict(sha256=digest(path), bytes=path.stat().st_size, probe=checks)

    evaluate_candidates(binary, independent, adapted, meta, old, networks, info, data, out)
    (out/"expanded-eval.json").write_text(json.dumps(info, indent=2)+"\n")


def evaluate_candidates(binary, independent, adapted, meta, old, networks, info, data, out):
    """Run the same selection, native verification and work splits for each scorer family."""
    def with_aux(panel, key):
        rows, refs, offsets, arrays = panel
        return rows, refs, offsets, dict(arrays, network=arrays[key])

    def local_pair(folder, name, profiles, tested, sample, test, tmp):
        values = {}
        local = {}
        for key in ("network", tested):
            local[key], lines = measure(binary, folder, networks[key], name, profiles[key],
                                        with_aux(test, key), sample[0], tmp/key, True)
            values[key] = lines["edited"]
        values["reference"], _ = edited_reference(sample[0], sample[1], test[1])
        return local, values

    with ThreadPoolExecutor(max_workers=3) as pool, tempfile.TemporaryDirectory() as tmp:
        fits = {}
        for name, folder in (("independent", independent), ("adapted", adapted)):
            verify(folder/"model.gguf", meta[name]["model"])
            verify(folder/"full.bin", meta[name]["table"])
            fits[name] = {key: pool.submit(measure, binary, folder, networks[key], name, None,
                                           with_aux(data["calibration"], key), data["calibration"][0],
                                           Path(tmp)/(name+key), True)
                          for key in info["networks"]}
        for name, folder in (("independent", independent), ("adapted", adapted)):
            profiles = {"network": old["models"][name]["fixed"]}
            profiles.update({key: task.result() for key, task in fits[name].items()})
            scores = {key: max(value["votes"]) for key, value in profiles.items()}
            selected = max(scores, key=scores.get)
            # If the old scorer wins, still compare the stronger new one for diagnosis.
            tested = max(fits[name], key=scores.get)
            print(name, scores, selected, tested, flush=True)
            result = info["models"][name] = dict(profiles=profiles, selected=selected, tested=tested,
                                                fixed={}, local={}, works={})
            targets = {key: out/(name+"-"+key+".profile") for key in info["networks"]}
            for key, target in targets.items():
                settings(target, profiles[key], name == "adapted")
            tasks = [pool.submit(apply_panel, binary, folder, name, data[p], networks, profiles,
                                 targets) for p in PANELS[1:]]
            jobs = []
            for p in PANELS[1:]:
                panel = data[p]
                groups = defaultdict(list)
                for i, (book, _) in enumerate(panel[0]):
                    groups[book].append(i)
                for book, ids in groups.items():
                    spec = old["reports"][book]
                    if ids != list(range(ids[0], ids[-1]+1)) or len(ids) != spec["fit"]+spec["test"]:
                        raise ValueError("unexpected work partitions")
                    cut = ids[0]+spec["fit"]
                    sample, test = take(panel, ids[0], cut), take(panel, cut, ids[-1]+1)
                    subdir = Path(tmp)/book
                    subdir.mkdir(exist_ok=True)
                    jobs.append((book, test[0], pool.submit(local_pair, folder, name, profiles, tested,
                                                            sample, test, subdir)))
            rows, lines = [], defaultdict(list)
            for panel, task in zip(PANELS[1:], tasks, strict=True):
                rows.extend(data[panel][0])
                for key, values in task.result().items():
                    lines[key].extend(values)
            for key in info["networks"]:
                result["fixed"][key] = compare_reports(rows, lines["network"], lines[key])
            result["fixed"]["ichkil"] = compare_reports(rows, lines["ichkil"], lines[tested])
            rows, lines = [], defaultdict(list)
            for book, test, job in jobs:
                result["works"][book], values = job.result()
                rows.extend(test)
                for key, output in values.items():
                    lines[key].extend(output)
            for key in ("network", "reference"):
                result["local"][key] = compare_reports(rows, lines[key], lines[tested])


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
