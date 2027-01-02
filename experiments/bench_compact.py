"""Measure Linux process time and peak RSS for two standalone Arabic decoders."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time



def measure(binary, args, data):
    # Avoid a shell pipeline. wait4 measures just this invocation of the C++ executable.
    with tempfile.TemporaryFile() as source, tempfile.TemporaryFile() as output:
        source.write(data)
        source.seek(0)
        start = time.perf_counter()
        with subprocess.Popen([binary, *args], stdin=source, stdout=output) as child:
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(status)
            elapsed = time.perf_counter()-start
            if child.returncode:
                raise RuntimeError("decoder failed")
        output.seek(0)
        text = output.read().splitlines()
        if len(text) != len(data.splitlines()):
            raise ValueError("report count changed")
        lines = [line.split(b"\t")[-1] for line in text]
        if any(len(a.split()) != len(b.split()) for a, b in zip(lines, data.splitlines(), strict=True)):
            raise ValueError("word count changed")
        return dict(seconds=round(elapsed, 4), peak_kib=usage.ru_maxrss,
                    digest=hashlib.sha256(b"\n".join(lines)).hexdigest())


def benchmark(binary, commands, data):
    output = dict(reports=len(data.splitlines()), words=len(data.split()), letters=sum(map(len, data.decode().split())),
                  input_sha256=hashlib.sha256(data).hexdigest())
    for name, args in commands.items():
        trial = measure(binary, args, data)
        output[name] = dict(bytes=sum(x.stat().st_size for x in args if isinstance(x, Path)),
                            digest=trial["digest"], runs=[])
    for i in range(3):
        for name in (list(commands) if i % 2 == 0 else list(reversed(commands))):
            trial = measure(binary, commands[name], data)
            if trial.pop("digest") != output[name]["digest"]:
                raise ValueError("output changed across repeats")
            output[name]["runs"].append(trial)
    for name in commands:
        result = output[name]
        result["median_seconds"] = statistics.median(x["seconds"] for x in result["runs"])
        result["max_peak_kib"] = max(x["peak_kib"] for x in result["runs"])
    return output


def main():
    runtime, compact, ranked, binary, target = sys.argv[1:]
    if runtime == "--input":
        from paired_arabic import panel
        sys.path.insert(0, str(Path(compact)/"tools/diacritics/train"))
        lines = [" ".join(w for w, _ in row) for _, _, _, row in panel(Path("arabic-cache"), True)]
        Path(target).write_text("\n".join(lines[:8])+"\n")
        return
    root, other = Path(compact), Path(ranked)
    with tempfile.TemporaryDirectory() as work:
        sample = Path(work)/"input"
        subprocess.run([sys.executable, __file__, "--input", runtime, "-", "-", sample], check=True)
        data = sample.read_bytes()
    commands = {
        "compact": ["--vowel-spelling", "--compact", root/"pilot.gguf", root/"reviser.gguf"],
        "ranked": ["--rank", other/"rank.txt", other/"pilot.gguf", other/"readings.txt",
                   other/"words-weights.txt", other/"patterns.bin", other/"network.bin", other/"words.bin"]
    }
    output = benchmark(binary, commands, data)
    Path(target).write_text(json.dumps(output, indent=2)+"\n")


if __name__ == "__main__":
    main()
