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
        subprocess.run([sys.executable, Path(__file__).with_name("train_word_context.py"), root,
                        "--epochs", "1", "--adapt", "1"], check=True)
        data = (root / "words.bin").read_bytes()
        malformed = root / "bad.bin"
        for invalid in (data[:-1], data+b"x", b"v0\n", data[:21]+b"\0\0\xc0\x7f"+data[25:]):
            malformed.write_bytes(invalid)
            assert subprocess.run([binary, "probe-words", malformed], input=b"", capture_output=True).returncode
        probe = [binary, "probe-words", root / "words.bin"]
        prompt = "قال محمد " * 24
        assert subprocess.check_output(probe, input=(prompt+"قال").encode()) == (
            subprocess.check_output(probe, input=prompt.encode()) +
            subprocess.check_output(probe, input="قال".encode()))
        for dim in [21, 24, 27, 30]:
            params = root / "weights.txt"
            params.write_text(("1 " + "0 "*(dim-1) + "\n")*2)
            cmd = [binary, root / "standalone-q8_0.gguf", root / "train", params]
            if dim >= 24:
                cmd.append(root / "patterns")
            if dim >= 27:
                cmd.append(root / "network")
            if dim == 30:
                cmd.append(root / "words.bin")
            for n in (1, 21, 53):
                prompt = " ".join(["قال محمد"]*n)
                output = subprocess.check_output(cmd, input=prompt+"\n", text=True)
                a, b = output.rstrip("\n").split("\t")
                assert a == b and len(a.split()) == 2*n
                if dim == 21:
                    raw = subprocess.check_output([binary, "--base", cmd[1]], input="\n"+prompt+"\n", text=True)
                    assert raw == "\n"+a+"\n"
                    revise = [binary, "--revise", cmd[1]]
                    assert subprocess.check_output(revise, input=prompt, text=True) == prompt+"\n"
                    assert subprocess.check_output(revise, input=a, text=True) == a+"\n"
                    assert subprocess.run(revise, input="َق", text=True, capture_output=True).returncode
            assert subprocess.run(cmd, input="bad", text=True, capture_output=True).returncode
            params.write_text(("0 0 1 " + "0 "*(dim-3) + "\n")*2)
            line = subprocess.check_output([binary, "--explicit-la"] + cmd[1:], input="لا فلا لام لآ", text=True)
            assert line.split("\t")[1] == "لَا فلَا لَام لآ\n"
            rank = root / "rank.txt"
            rank.write_text("crisp-readings-1 2 0 0 0 0\nقال/A 101 1 201 0\nقال/1:محمد 201 2\n")
            ranked = [binary, "--rank", rank] + cmd[1:]
            line = subprocess.check_output(ranked, input="قال محمد قال", text=True)
            assert line.split("\t")[1] == "قُالَ محمد قَالَ\n"
            rank.write_text("crisp-readings-1 1 0 0 0 0\nقال/A 10f 1\n")
            assert subprocess.run(ranked, input="", text=True, capture_output=True).returncode
            params.write_text("0")
            assert subprocess.run(cmd, capture_output=True).returncode
    print("Both training stages, Q8 export and the native windows passed.")


if __name__ == "__main__":
    main()
