"""Small offline CPU tests for both native sentence architectures."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import torch

from train_marks import Marks, export
from train_words import Words, TASKS
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("build", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.runtime / "tools/diacritics/train"))
    from arabic import IDS, LABELS
    torch.manual_seed(7)
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        index = root / "lemmas.tsv"
        index.write_text("crispnlp-lemmas-1\tla\namat\tVERB\tamo\n")
        cmd = [args.build / "crispnlp-restore", "la", index]
        raw = "1\tamat\tamat\tVERB\t_\t_\t0\troot\t_\t_\n\n"
        assert subprocess.check_output(cmd, input=raw, text=True) == raw.replace("amat\tVERB", "amo\tVERB")
        assert subprocess.run([cmd[0], "fa", index], capture_output=True).returncode
        index.write_text(index.read_text() + "amat\tVERB\tbad\n")
        assert subprocess.run(cmd, capture_output=True).returncode
        for layers in (0, 2):
            model = Marks(32, 2*len(IDS)+1, len(LABELS), layers).eval()
            export(model, root, IDS, LABELS, {"قال"})
            cmd = [args.build / "crispnlp-marks", root / "marks.gguf"]
            x = torch.zeros(1, 176, dtype=torch.long)
            end = torch.zeros_like(x, dtype=torch.bool)
            x[0, :3] = torch.tensor([IDS[c]+len(IDS) for c in "قال"])
            end[0, 2] = True
            pred = model(x, end)[0, :3].argmax(-1)
            gold = "".join(c + LABELS[j] for c, j in zip("قال", pred))
            assert subprocess.check_output(cmd, input="قال\n", text=True).strip() == gold
            assert subprocess.run(cmd, input="bad", text=True, capture_output=True).returncode
        for lang, forms in (("la", ["Dixit", "mihi"]), ("grc", ["Σοφία", "ἐστίν"]),
                            ("ar", ["قال", "زيد"]), ("fa", ["می‌روم", "يك"]),
                            ("he", ["הוּא", "אמר"])):
            classes = [["NOUN", "VERB"], ["0:", "1:a"], ["_", "Case=Nom"], ["root", "obj"],
                       ["True", "False"], ["S-PER", "O"]]
            assert len(classes) == len(TASKS)
            vocab = [{label: i for i, label in enumerate(options)} for options in classes]
            model = Words([len(v) for v in vocab], 32, 3, 2)
            torch.save(dict(state=model.state_dict(), vocab=vocab, lang=lang, width=32, layers=3,
                            attention=2), root / "words.pt")
            dev = root / "sample"
            dev.write_text(f"1\t{forms[0]}\t{forms[0]}\tVERB\t_\t_\t0\troot\t_\t_\n"
                           f"2\t{forms[1]}\t{forms[1]}\tNOUN\t_\t_\t1\tobj\t_\t_\n")
            subprocess.run([sys.executable, Path(__file__).with_name("export_words.py"), root,
                            dev, args.build / "crispnlp-sentence"], check=True)
            result = json.loads((root / "native.json").read_text())
            assert not any(result["disagreements"].values())
    print("Both native architectures passed.")


if __name__ == "__main__":
    main()
