"""Cache independent and reader scores for paired edition calibration experiments."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from ichkil_model import DIGESTS, original
from standalone import inputs, records
from test_mixed import verify
from train_beam_context import digest

PANELS = ("calibration", "unseen", "transfer", "additional")


def cache(binary, independent, adapted, source, folder):
    binary = str(binary.resolve())
    baseline = original(Path("."), "q8_0")
    prior = json.loads((source/"joint-source.json").read_text())
    joint = source/"tashkeela.bin"
    verify(joint, prior["sha256"])
    info = dict(joint=prior["sha256"], ichkil=DIGESTS["q8_0"], panels={})
    commands = {"ichkil": ["compare-spelling", baseline], "network": ["joint-scores", joint]}
    for name, root in (("independent", independent), ("adapted", adapted)):
        meta = json.loads((root/"penalties.json").read_text())
        model, table = root/"model.gguf", root/"full.bin"
        verify(model, meta["model"])
        verify(table, meta["variants"]["full"]["sha256"])
        info[name] = dict(model=digest(model), table=digest(table))
        commands[name] = ["beam-scores", table, model]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for panel in PANELS:
            text = inputs(list(records(folder/(panel+".txt")))).encode()
            jobs = {k: pool.submit(subprocess.check_output, [binary, *args], input=text)
                    for k, args in commands.items()}
            paths = {}
            for name, job in jobs.items():
                path = folder/(panel+"-"+name)
                path.write_bytes(job.result())
                paths[name] = digest(path)
            info["panels"][panel] = dict(paths, input=hashlib.sha256(text).hexdigest(),
                                          labels=digest(folder/(panel+".txt")))
            print(panel, flush=True)
    (folder/"joint-cache.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    cache(*map(Path, sys.argv[1:]))
