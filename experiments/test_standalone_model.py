"""Small CPU train -> Q8 GGUF -> native decoder check with synthetic labels only."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile


def main():
    runtime, binary = sys.argv[1:]
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        text = "قال:101 محمد:2141"
        (root / "fit.txt").write_text(("related\t" + text + "\nhadith\t" + text + "\n") * 16)
        (root / "dev.txt").write_text("dev\t" + text + "\n")
        subprocess.run([sys.executable, Path(__file__).with_name("train_standalone.py"), runtime, root,
                        "--epochs", "1", "--adapt", "1", "--width", "32"],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), check=True)
        for action in ("train", "patterns", "network"):
            with (root / action).open("wb") as stream:
                subprocess.run([binary, action, root / "fit.txt"], stdout=stream, check=True)
        for dim in [21, 24, 27]:
            params = root / "weights.txt"
            params.write_text(("1 " + "0 "*(dim-1) + "\n")*2)
            cmd = [binary, root / "standalone-q8_0.gguf", root / "train", params]
            if dim >= 24:
                cmd.append(root / "patterns")
            if dim == 27:
                cmd.append(root / "network")
            for n in (1, 21, 53):
                prompt = " ".join(["قال محمد"]*n)
                output = subprocess.check_output(cmd, input=prompt+"\n", text=True)
                a, b = output.rstrip("\n").split("\t")
                assert a == b and len(a.split()) == 2*n
            assert subprocess.run(cmd, input="bad", text=True, capture_output=True).returncode
            params.write_text("0")
            assert subprocess.run(cmd, capture_output=True).returncode
    print("Both training stages, Q8 export and the native windows passed.")


if __name__ == "__main__":
    main()
