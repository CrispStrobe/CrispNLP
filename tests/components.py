"""Check source bytes, parent indices and native component tags on five languages."""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT/"build/crispnlp"
ARABIC = "📜 وكتب محمد بالقلم. فقرأ عمر الكتاب؟"


def check(lang, sample):
    model = ROOT/"inputs"/(lang+".gguf")
    args = [CLI, "analyze", lang, "--model", model, "--format"]
    native = json.loads(subprocess.check_output([*args, "native", sample]))
    data = subprocess.check_output([*args, "components", "--lines"], input=(sample+"\n"+sample+"\n").encode())
    first, second = data.splitlines()
    assert first == second
    parts = json.loads(first)
    source = sample.encode()
    expected = []
    for i, token in enumerate(native["tokens"]):
        start, end = token["start"], token["end"]
        assert source[start:end].decode() == token["text"]
        texts, tags = token.get("segments", []), token.get("segment_pos", [])
        if len(texts) < 2 or "".join(texts) != token["text"] or not tags:
            texts, tags = [token["text"]], [token["pos"]]
        for text, tag in zip(texts, tags, strict=True):
            stop = start + len(text.encode())
            assert source[start:stop].decode() == text
            expected.append(dict(token=i, start_byte=start, end_byte=stop, text=text, upos=tag))
            start = stop
        assert start == end
    assert parts == expected and parts
    if lang == "ar":
        evaluator = ROOT/"build/runtime/eval-crisp-ar"
        raw = subprocess.check_output([evaluator, model, lang, "--component-spans"], input=(sample+"\n").encode())
        spans = [f'{p["start_byte"]}:{p["end_byte"]}:{p["upos"]}' for p in parts]
        assert len(parts) > len(native["tokens"]) and spans == raw.decode().split()
        split = json.loads(subprocess.check_output([*args, "components", "--split-articles", sample]))
        assert any(p["text"] == "ال" and p["upos"] == "DET" for p in split)
        for i, token in enumerate(native["tokens"]):
            pieces = [p for p in split if p["token"] == i]
            assert "".join(p["text"] for p in pieces) == token["text"]
            assert all(source[p["start_byte"]:p["end_byte"]].decode() == p["text"] for p in pieces)
        invalid = [*args, "native", "--split-articles", sample]
    else:
        invalid = [*args, "components", "--split-articles", sample]
    result = subprocess.run(invalid, capture_output=True)
    assert result.returncode and b"--split-articles requires" in result.stderr
    result = subprocess.run(["--resolve-names" if x == "--split-articles" else x for x in invalid],
                            capture_output=True)
    assert result.returncode and b"--resolve-names requires" in result.stderr
    # One overlong sentence between two regular ones. Keep document offsets
    # across multiple cuts and reset them on the next input line.
    word = {"la": "horto", "ar": "بالقلم", "he": "שָׁלוֹם", "grc": "λόγος", "fa": "کتاب"}[lang]
    count = 968 if lang == "ar" else 513
    text = "📜.  " + "\t".join([word] * count) + ".  " + word
    flags = ["--split-articles", "--resolve-names"] if lang == "ar" else []
    output = subprocess.check_output([*args, "components", "--lines", *flags],
                                     input=(text+"\n"+sample+"\n").encode())
    records, next_line = map(json.loads, output.splitlines())
    assert next_line == json.loads(subprocess.check_output([*args, "components", *flags, sample]))
    source = text.encode()
    forms = ["📜", "."] + [word] * count + [".", word]
    rebuilt = [""] * len(forms)
    previous = 0
    for part in records:
        i = part["token"]
        start, end = part["start_byte"], part["end_byte"]
        assert 0 <= i < len(forms) and previous <= start < end
        assert source[start:end].decode() == part["text"] and not source[previous:start].strip()
        rebuilt[i] += part["text"]
        previous = end
    assert rebuilt == forms and previous == len(source)
    if lang == "ar":
        assert any(p["token"] >= 962 and p["upos"] == "DET" for p in records)
        invalid = subprocess.run([*args, "components", "ب" * 513], capture_output=True)
        assert invalid.returncode and b"POS word exceeds 512 characters" in invalid.stderr
    print(lang, len(native["tokens"]), "tokens,", len(parts), "components")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    for line in (ROOT/"data/samples.tsv").read_text().splitlines():
        lang, text = line.split("\t")
        check(lang, ARABIC if lang == "ar" else text)
