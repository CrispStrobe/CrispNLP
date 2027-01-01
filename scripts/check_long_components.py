"""Reproduce the IAHLT sentence overflow and check the C++ component recovery."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


def main():
    report = json.loads(Path("validation/names/names.json").read_text())
    source = Path(sys.argv[1]).read_bytes()
    model = Path("inputs/ar.gguf")
    if sha256(source).hexdigest() != report["test"]["sha256"] or sha256(model.read_bytes()).hexdigest() != report["model"]:
        raise ValueError("use the pinned IAHLT test file and general Q8")
    cli = ["build/crispnlp", "analyze", "ar", "--lines"]
    records = [json.loads(line)["text"].replace("\n", " ").replace("\r", " ") for line in source.splitlines()]
    long = [record for record in records if len(record) > 512]
    payload = ("\n".join(long)+"\n").encode()
    tokenized = subprocess.check_output([*cli, "--format", "native"], input=payload)
    checked = 0
    for text, line in zip(long, tokenized.splitlines(), strict=True):
        doc = json.loads(line)
        splits = [i for a, b in doc["sentences"] if b - a > 512 for i in range(a + 480, b, 480)]
        if not splits:
            continue
        checked += 1
        raw = text.encode()
        args = cli + ["--model", model, "--format"]
        native = subprocess.run([*args, "native"], input=raw, capture_output=True)
        if not native.returncode or b"expected 1..512 tokens" not in native.stderr:
            raise ValueError("expected native sentence limit")
        offsets = [doc["tokens"][i]["start"] for i in splits]
        windows = [raw[a:b] for a, b in zip([0]+offsets, offsets+[len(raw)], strict=True)]
        for flags in ([], ["--resolve-names"], ["--split-articles", "--resolve-names"]):
            data = subprocess.check_output([*args, "components", *flags], input=b"\n".join([raw]+windows))
            full, *separate = map(json.loads, data.splitlines())
            expected = []
            for parts, token, offset in zip(separate, [0]+splits, [0]+offsets, strict=True):
                for part in parts:
                    part["token"] += token
                    part["start_byte"] += offset
                    part["end_byte"] += offset
                    expected.append(part)
            if not full or full != expected:
                raise ValueError("component views disagree")
            print("IAHLT", len(doc["tokens"]), "tokens", len(windows), "windows", len(full), "components", flags)
    if checked != report["test"]["windowed_records"]:
        raise ValueError("unexpected number of long records")


if __name__ == "__main__":
    main()
