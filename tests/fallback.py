"""Exercise primary and fallback CrispFolio lookups with Arabic name readings enabled."""
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "build/crispnlp"
ARGS = [CLI, "analyze", "ar", "--model", ROOT / "inputs/ar.gguf", "--format", "json"]
NEWS = "سافر محمد من دمشق إلى بغداد. زار أحمد باريس ولندن ونيويورك وواشنطن."


def pack(path, lemma, forms):
    """Write one inflection entry with the given surface forms."""
    body = bytearray()
    sections = {}

    def add(name, data):
        body.extend(bytes(-len(body) % 4))
        sections[name] = [len(body), len(data)]
        body.extend(data)

    for name, words in (("refs", [lemma]), ("text", forms)):
        strings = bytearray()
        offsets = [0]
        for word in words:
            strings.extend(word.encode())
            offsets.append(len(strings))
        add(name + ".o", struct.pack(f"<{len(offsets)}I", *offsets))
        add(name + ".s", strings)
    add("starts", struct.pack("<II", 0, len(forms)))
    add("text.c", struct.pack(f"<{len(forms)}H", *range(len(forms))))
    info = dict(id="inflection-ar", language="ar")
    header = json.dumps(dict(info=info, sections=sections, tokens=len(forms))).encode()
    path.write_bytes(b"FOLIO1\n\n" + struct.pack("<I", len(header)) + header + bytes(-len(header) % 4) + body)


def analyze(*args):
    return json.loads(subprocess.check_output([*ARGS, *args, NEWS]))


with TemporaryDirectory() as folder:
    first, second = Path(folder) / "main.folio", Path(folder) / "extra.folio"
    names = analyze("--resolve-names")
    tokens = names["native"]["tokens"]
    changed = [i for i, t in enumerate(tokens)
               if t["pos"] == "X" and names["readings"][i].get("upos") == "PROPN"]
    assert changed
    forms = [tokens[i]["text"] for i in changed]
    pack(first, "primary", ["سافر"])
    pack(second, "fallback", ["سافر", *forms])
    fallback = ["--fallback-inflections", second]
    invalid = subprocess.run([*ARGS, *fallback, NEWS], capture_output=True)
    assert invalid.returncode and b"require a primary pack" in invalid.stderr
    options = ["--inflections", first, *fallback]
    plain = analyze(*options)
    both = analyze(*options, "--resolve-names")
    assert plain["native"] == both["native"] == names["native"]
    assert tokens[0]["text"] == "سافر" and both["readings"][0]["candidates"] == ["primary"]
    for i in changed:
        assert plain["readings"][i].get("upos", "X") == "X"
        assert both["readings"][i]["upos"] == "PROPN"
        assert both["readings"][i]["candidates"] == plain["readings"][i]["candidates"] == ["fallback"]
    print("CrispFolio fallback and name readings passed", len(changed))
