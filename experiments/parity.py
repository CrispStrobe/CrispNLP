"""Compare the C++ encoder, full decoded reports and end-to-end accuracy against torch."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import torch

from train_marks import Marks, tensors, export
from paired_arabic import panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("binary")
    parser.add_argument("--quantize", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.runtime / "tools/diacritics/train"))
    from arabic import IDS, LABELS, words
    from eval_arabic import compare
    from folio import lexicon
    torch.set_num_threads(2)
    root = args.directory
    stats = json.loads((root / "metrics.json").read_text())
    model = Marks(stats["width"], 2*len(IDS)+1, len(LABELS), stats["attention"])
    model.load_state_dict(torch.load(root / "marks.pt", weights_only=True, map_location="cpu"))
    model.eval()
    lex = set()
    if stats["lexical_forms"]:
        for entries in lexicon("ar").values():
            for _, form in entries:
                parts = list(words(form))
                if len(parts) == 1:
                    lex.add(parts[0][0])
    if len(lex) != stats["lexical_forms"]:
        raise ValueError("dictionary mismatch")
    cmd = [args.binary, str(root / "marks.gguf")]
    probe = subprocess.check_output(cmd + [str(root / "probe.tsv")], text=True)
    records = list(panel(Path("arabic-cache")))
    native = subprocess.check_output(cmd, input="".join(r[2] + "\n" for r in records), text=True)
    total = Counter()
    changes = 0
    compressed = {}
    text = "".join(r[2] + "\n" for r in records)
    if args.quantize:
        for kind in ("f16", "q8"):
            export(model, root, IDS, LABELS, lex, kind)
            path = root / f"marks-{kind}.gguf"
            decoded = subprocess.check_output([args.binary, str(path)], input=text, text=True)
            counts = Counter()
            changed = 0
            for record, ref, trial in zip(records, native.splitlines(), decoded.splitlines(), strict=True):
                aligned = list(words(trial))
                compare(record[-1], aligned, counts)
                changed += sum(a != b for a, b in zip(words(ref), aligned, strict=True))
            compressed[kind] = dict(bytes=path.stat().st_size, words_changed=changed, scores=counts)
    for (_, ref, plain, row), annotated in zip(records, native.splitlines(), strict=True):
        guess = list(words(annotated))
        compare(row, guess, total)
        x, _, end = tensors([row], lex, IDS, "cpu")
        with torch.no_grad():
            pred = model(x, end).argmax(-1)
        actual = sum((labels for _, labels in guess), [])
        expected = pred[x > 1].tolist()
        changes += sum(a != b for a, b in zip(actual, expected, strict=True))
    result = dict(probe=probe.strip(), reports=len(records), changes=changes, scores=total)
    if compressed:
        result.update(compressed=compressed, bytes=(root / "marks.gguf").stat().st_size)
    print(result)
    if changes or total != stats["total"]:
        raise ValueError("native decoding mismatch")
    (root / "parity.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
