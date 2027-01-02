"""Offline primary-pack priority, missing-entry and malformed-pack checks."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from candidates import write


def main():
    with tempfile.TemporaryDirectory() as work:
        primary = Path(work) / "primary.folio"
        extra = Path(work) / "extra.folio"
        write(primary, "la", {"a": [("amo", "amat")], "b": [("rosa", "rosae"), ("roseus", "rosae")]})
        write(extra, "la", {"a": [("wrong", "amat"), ("wrong", "rosae")], "c": [("video", "videt")]})
        cmd = [sys.argv[1], "analyze", "la"]
        def analyze(*args):
            result = subprocess.check_output(cmd + list(args) + ["amat rosae videt"], text=True)
            return [r["candidates"] for r in json.loads(result)["readings"]]
        base = ["--inflections", str(primary)]
        second = ["--fallback-inflections", str(extra)]
        assert analyze(*base) == [["amo"], ["rosa", "roseus"], []]
        assert analyze(*base, *second) == [["amo"], ["rosa", "roseus"], ["video"]]
        assert subprocess.run(cmd + second + ["amat"], capture_output=True).returncode
        extra.write_bytes(b"FOLIO1\n\n")
        assert subprocess.run(cmd + base + second + ["amat"], capture_output=True).returncode
    print("fallback pack checks passed")


if __name__ == "__main__":
    main()
