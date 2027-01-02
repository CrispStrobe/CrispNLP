"""Recreate and check an opt-in single-file Arabic news model against the separate classifier."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from gguf import GGUFReader

from check_news_pos import BINARY, MODEL, SHA, check, component_rows, digest, prepare, read, source_rows, ud


def section(path, offset):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        stream.seek(offset)
        for block in iter(lambda: stream.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def inspect(base, packed, classifier):
    original, combined = GGUFReader(str(base)), GGUFReader(str(packed))
    key = "crispnlp.ar.news_pos"
    check(set(original.fields) | {key} == set(combined.fields), "wrong metadata keys")
    for name, field in original.fields.items():
        if name != "GGUF.kv_count":
            check([p.tobytes() for p in field.parts] == [p.tobytes() for p in combined.fields[name].parts],
                  "changed metadata "+name)
    entry = combined.fields[key]
    check(entry.parts[entry.data[-1]].tobytes() == classifier.read_bytes(), "changed embedded model")

    def layout(reader):
        return [(t.name, t.shape.tolist(), int(t.tensor_type), t.n_bytes, t.data_offset-reader.data_offset)
                for t in reader.tensors]

    check(layout(original) == layout(combined), "tensor layout changed")
    payload = section(base, original.data_offset)
    check(payload == section(packed, combined.data_offset), "tensor bytes changed")
    return dict(tensors=len(original.tensors), payload=payload, base_size=base.stat().st_size,
                packed_size=packed.stat().st_size, packed=digest(packed))


def analyze(model, fmt, lines, flags, env=None):
    cmd = [BINARY, "analyze", "ar", "--model", model, "--format", fmt, "--lines", *flags]
    return subprocess.check_output(cmd, input=lines, env=env)


def main(args):
    prior = read(Path("validation/news-pos/news.json"))
    pins = read(Path("validation/names/names.json"))
    check(digest(MODEL) == pins["model"] == prior["gguf"] and digest(args.archive) == SHA, "changed input")
    tests = {k: ud.read_pinned(Path("data"), pins[k]["reference"])[".conllu"] for k in ("ar_pud", "padt")}
    passages, _ = source_rows(args.archive)
    dest = args.dest
    dest.mkdir(exist_ok=True, parents=True)
    panels, sources = prepare(dest, tests, passages)
    check(sources == prior["sources"], "different fit inputs")
    model = dest/"ar.news-pos"
    packed = dest/"ar.news.gguf"
    check(not packed.exists(), "use a fresh directory for the single-file export")
    with model.open("wb") as stream:
        subprocess.run([BINARY, "train-news-pos", "ar", MODEL, dest/"train.tsv", dest/"dev.tsv"],
                       stdout=stream, check=True)
    check(digest(model) == prior["model"], "classifier differs from archive")
    pack = [BINARY, "pack-news-pos", "ar"]
    subprocess.run([*pack, MODEL, model, packed], check=True)
    output = dest/"pack.json"
    report = dict(gguf=prior["gguf"], model=prior["model"], scorer=digest(Path(__file__)),
                  runtime=digest(Path("src/news_pack.cpp")), **inspect(MODEL, packed, model))
    output.write_text(json.dumps(report, indent=2)+"\n")
    for cmd in ([*pack, MODEL, model, packed], [*pack, packed, model, dest/"nested.gguf"],
                [*pack, MODEL, dest/"train.tsv", dest/"bad.gguf"]):
        check(subprocess.run(cmd, capture_output=True).returncode, "accepted invalid export")
    check(digest(packed) == report["packed"] and not any((dest/f).exists() for f in ("nested.gguf", "bad.gguf")),
          "failed export changed files")
    sample = panels["test"][0][1]
    embedded = "--news-pos=embedded"
    for base, opts in ((MODEL, [embedded]), (packed, [embedded, "--news-pos", model])):
        cmd = [BINARY, "analyze", "ar", "--model", base, "--format", "components", *opts, sample]
        check(subprocess.run(cmd, capture_output=True).returncode, "missing or conflicting classifier accepted")
    lines = (sample+"\n").encode()
    off = analyze(packed, "components", lines, [embedded], dict(os.environ, CRISPNLP_EXTENSIONS="0"))
    check(off == analyze(MODEL, "components", lines, []), "disabled extensions changed predictions")
    for key, texts in (("iahlt", [text for _,text,_ in panels["test"]]),
                       ("ar_pud", [r.text for r,_,_ in component_rows(tests["ar_pud"])])):
        lines = ("\n".join(texts)+"\n").encode()
        record = report[key] = dict(sentences=len(texts))
        for mode, fmt, flags in (("native", "native", []), ("default", "components", []),
                                 ("news", "components", ["--news-pos", model]),
                                 ("context", "components", ["--resolve-names=per-loc-org",
                                                            "--pud-tags=context", "--news-pos", model])):
            expected = analyze(MODEL, fmt, lines, flags)
            actual = analyze(packed, fmt, lines, [*flags[:-2], embedded] if flags else [])
            check(expected == actual and len(actual.splitlines()) == len(texts), "output changed "+key+" "+mode)
            record[mode] = hashlib.sha256(actual).hexdigest()
            print(key, mode, "identical", flush=True)
            output.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--archive", type=Path, default=Path("arabic-audit.zip"))
    main(parser.parse_args())
