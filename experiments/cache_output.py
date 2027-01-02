"""Cache the native inputs of the independent GRU mark classifier for offline fitting."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from cache_joint_panels import PANELS
from evaluate_calibration import read_scores
from evaluate_reading_votes import read_extra
from fit_gru_edition import load_reader
from standalone import inputs
from test_mixed import verify
from train_beam_context import digest


def cache(runtime, executable, source, cache, extra, trained, out):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    torch.set_num_threads(1)
    binary = str(executable.resolve())
    meta = json.loads((source/"joint-cache.json").read_text())
    manifest = json.loads((cache/"pair-cache.json").read_text())
    verify(source/"joint-cache.json", manifest["cache"])
    verify(trained/"gru-q8_0.gguf", manifest["model"])
    model = load_reader(trained)
    panels = read_scores(source, cache, meta, manifest)
    panels["extra"] = read_extra(extra, manifest, meta)
    out.mkdir(exist_ok=True, parents=True)
    stats = dict(pair=digest(cache/"pair-cache.json"), extra=digest(extra/"ilam.json"),
                 fit=digest(trained/"gru-fit.json"), model=manifest["model"])
    weight = model.head.marks.weight.numpy()
    bias = model.head.marks.bias.numpy()
    with tempfile.TemporaryDirectory() as work:
        probe = Path(work)/"training.gguf"
        model.export(probe, trained/"gru.pt", "q8_0", probe=True)
        for command, path in (("probe-marks", probe), ("probe-output", trained/"gru-q8_0.gguf")):
            if subprocess.run([binary, command, path], text=True, input="و\n", capture_output=True).returncode <= 0:
                raise ValueError("unexpected projection accepted")

        def run(tag):
            rows, _, offsets, arrays = panels[tag]
            data = subprocess.check_output([binary, "probe-output", probe], input=inputs(rows).encode())
            scores = np.frombuffer(data, "<f4").reshape(-1, 207)
            if len(scores) != offsets[-1] or not np.isfinite(scores).all():
                raise ValueError("invalid output cache")
            if not np.array_equal(scores[:, :15], arrays["gru"]):
                raise ValueError("training output changed original logits")
            rebuilt = scores[:, 15:] @ weight.T + bias
            delta = np.abs(rebuilt-scores[:, :15])
            if not np.isfinite(delta).all() or delta.max() > .001:
                raise ValueError("wrong projection")
            target = out/(tag+".bin")
            target.write_bytes(data)
            print(tag, len(scores), float(delta.max()), flush=True)
            return dict(sha256=digest(target), letters=len(scores), maximum=float(delta.max()),
                        mean=float(delta.mean()), changed=int((rebuilt.argmax(1) != scores[:, :15].argmax(1)).sum()))

        with ThreadPoolExecutor(max_workers=3) as pool:
            stats["panels"] = dict(zip((*PANELS, "extra"), pool.map(run, panels), strict=True))
    (out/"output-cache.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    cache(*map(Path, sys.argv[1:]))
