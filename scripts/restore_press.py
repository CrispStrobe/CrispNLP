"""Restore the frozen Arabic news packet and blank CrispFolio packs without training inputs."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import arabic_press_conllu as folio
import arabic_press_review as press


INVENTORY = Path(press.__file__).resolve().parents[2] / "docs/validation/nlp/arabic-joint-review/press-inventory.json"
INVENTORY_SHA = "674a17b4316401199508b7291efe741ed41492ecb11bcf00f7847268cafdc9c5"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def restore(archive):
    require(press.digest(INVENTORY) == INVENTORY_SHA, "use the pinned review inventory")
    metadata = press.read(INVENTORY)
    require(press.digest(archive) == metadata["archive_sha256"] == press.ARCHIVE_SHA, "wrong Global Voices archive")
    expected = metadata.pop("packet_sha256")
    selected = metadata.pop("splits")
    pool = press.budget(press.paragraphs(archive))
    candidates = {row["id"]: row for row in pool}
    require(len(candidates) == len(pool) == metadata["pool"], "candidate pool changed")
    splits = {}
    for split, limit in press.LIMITS.items():
        rows = []
        for record in selected[split]:
            row = candidates.pop(record["id"])
            require(press.partition(row["author_key"]) == split, "byline partition changed")
            require(row["credit"] == record["credit"] and row["source"] == record["source"], "credit changed")
            for key in ("author_key", "text"):
                require(sha256(row[key].encode()).hexdigest() == record[key+"_sha256"], f"changed {key}")
            rows.append(row)
        counts = dict(passages=len(rows), authors=len({r["author_key"] for r in rows}),
                      tokens=sum(len(r["tokens"]) for r in rows))
        require(len(rows) == limit and counts == metadata["inventory"][split], "partition counts changed")
        splits[split] = rows
    # Keep the original overlap receipt. This restores its exact selection,
    # without claiming to have repeated the original training overlap scan.
    packet = dict(metadata, splits=splits)
    payload = (json.dumps(packet, ensure_ascii=False, indent=2)+"\n").encode()
    require(sha256(payload).hexdigest() == expected, "packet digest mismatch")
    return payload, expected, splits


def verify_pack(folder, split, rows, expected):
    sidecar = press.read(folder/"review.json")
    require(sidecar["packet_sha256"] == expected and sidecar["split"] == split and not sidecar["reviewer"],
            "incorrect review sidecar")
    labels = folio.read_conllu(folder/"review.conllu")
    ids = [row["id"] for row in rows]
    require(list(labels) == ids == list(sidecar["passages"]), "passage order changed")
    with (folder/"tokens.tsv").open(encoding="utf-8", newline="") as stream:
        index = csv.DictReader(stream, delimiter="\t")
        number = 0
        for row in rows:
            uid = row["id"]
            require(sidecar["passages"][uid] == dict(source_reviewed=False, tokens={}), "nonblank review")
            require(labels[uid] == [(word, "_") for word in press.forms(row)], "unexpected label or form")
            text = row["text"].encode()
            for i, token in enumerate(row["tokens"]):
                item = next(index)
                a, b = token["start"], token["end"]
                require(item["sent_id"] == uid and int(item["written_index"]) == i
                        and int(item["folio_token"]) == number, "broken review index")
                require((int(item["start_byte"]), int(item["end_byte"])) == (a, b)
                        and text[a:b].decode() == item["form"] == token["form"], "unaligned spelling")
                require(item["credit"] == row["credit"] and item["source"] == row["source"]
                        and item["publisher_terms"] == row["copyright"] and item["corpus_terms"] == row["corpus_licence"],
                        "missing attribution")
                number += 1
        require(next(index, None) is None, "extra token")
    return dict(passages=len(ids), written=number, files={name: press.digest(folder/name)
                for name in ("review.conllu", "review.json", "tokens.tsv")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, help="new directory, never an existing review")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    payload, expected, splits = restore(args.archive)
    args.output.mkdir(parents=True)
    packet = args.output/"arabic-press-review.json"
    with packet.open("xb") as stream:
        stream.write(payload)
    report = dict(archive_sha256=press.ARCHIVE_SHA, inventory_sha256=INVENTORY_SHA,
                  packet_sha256=expected, restore_sha256=press.digest(Path(__file__)), splits={})
    for split, rows in splits.items():
        folder = args.output/split
        folio.export(packet, split, folder)
        report["splits"][split] = verify_pack(folder, split, rows, expected)
    folio.write_json(args.output/"receipt.json", report)
    print("Verified", expected, sum(r["written"] for r in report["splits"].values()), "blank tokens")


if __name__ == "__main__":
    main()
