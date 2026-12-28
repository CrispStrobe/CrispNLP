#!/usr/bin/env python3
"""Build a CRISP-LEXICON v1 pack from a pinned, independently licensed source."""
import argparse
import csv
import hashlib
import pathlib
import tempfile
from collections import defaultdict

CHAIN_REV = "d41ab8a7bbb7b9573c3000c7aee7ecc177c6a5a5"
CHAIN_SHA = "bcf3a4f15f7ea5edba24ade243196ecd04dd3b80afaadaaf80464571e6e38e7c"
CHAIN_BASE = "https://github.com/CAMeL-Lab/ArabicChainBank"
BW = dict(zip("AbtvjHxd*rzs$SDTZEgfqklmnhwy><&}", "ابتثجحخدذرزسشصضطظعغفقكلمنهويأإؤئ"))
# The source uses conventional Buckwalter root notation, including hamza.
# Do not invent radicals for its NTWS placeholder.
def root_ar(root):
    radicals = root.split(".")
    if len(radicals) not in (3, 4) or any(c not in BW for c in radicals):
        return ""
    return "".join(BW[c] for c in radicals)

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def write_record(out, *fields):
    if any(any(ord(c) < 32 or ord(c) == 127 for c in field) for field in fields):
        raise ValueError(f"control character in {fields[0]}")
    out.write("\t".join(fields) + "\n")

def stable_id(parts):
    # Stable across row reordering; all lexical distinctions used by ChainBank
    # are included. Duplicate rows lose only redundant evidence, not readings.
    return "cb-" + hashlib.sha256("\0".join(parts).encode()).hexdigest()[:32]

def chainbank(src, out):
    if digest(src) != CHAIN_SHA:
        raise ValueError("ChainBank digest mismatch; review new revisions and terms first")
    nodes = {}
    refs = defaultdict(set)
    relations = set()
    required = ("ROOT", "LEMMA", "LEMMA_Ar", "POS", "PATTERN_ABSTRACT", "DER_CLASS", "GLOSS",
                "PAR_LEMMA", "PAR_LEMMA_AR", "PAR_POS", "PAR_PATTERN", "PAR_DER_CLASS", "PAR_GLOSS")
    with src.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError("unknown ChainBank columns")
        for n, row in enumerate(reader, 2):
            ref = f"chainbank_v1.3.csv:{n}"
            root = row["ROOT"]
            def node(keys):
                bw, ar, pos, pattern, cls, gloss = (row[k].strip() for k in keys)
                if not ar or ar == "NULL" or not pos or pos == "root":
                    return None
                parts = (root, bw, ar, pos, pattern, cls, gloss)
                node_id = stable_id(parts)
                if node_id in nodes and nodes[node_id] != parts:
                    raise ValueError("ID collision")
                nodes[node_id] = parts
                refs[node_id].add(ref)
                return node_id
            child = node(("LEMMA", "LEMMA_Ar", "POS", "PATTERN_ABSTRACT", "DER_CLASS", "GLOSS"))
            parent = node(("PAR_LEMMA", "PAR_LEMMA_AR", "PAR_POS", "PAR_PATTERN", "PAR_DER_CLASS", "PAR_GLOSS"))
            if child and parent and child != parent:
                cls = row["DER_CLASS"].strip()
                relations.add((parent, "derives:" + cls, child, ref))
                relations.add((child, "derived-from:" + cls, parent, ref))
    write_record(out, "CRISP-LEXICON", "1")
    write_record(out, "source", "arabic-chainbank-v1.3", "ar", "CC-BY-4.0", CHAIN_BASE,
                 CHAIN_REV, CHAIN_SHA, "Reham Marzouk, Sondos Krouna and Nizar Habash; derived from Camel Morph MSA v1.0, NYU Abu Dhabi. Converted to CrispNLP lexical format. Glosses unreviewed.",
                 f"{CHAIN_BASE}/blob/{CHAIN_REV}/README.md#license")
    for node_id, (root, bw, ar, pos, pattern, cls, gloss) in sorted(nodes.items()):
        ref = sorted(refs[node_id])[0]
        write_record(out, "entry", node_id, ar, root_ar(root), pos, pattern + "|" + cls, ref)
        if gloss and not gloss.startswith("#") and gloss != "NULL":
            write_record(out, "definition", node_id, "en", gloss.replace("_", " "), "unreviewed", ref)
    for start, kind, target, ref in sorted(relations):
        write_record(out, "relation", start, kind, target, ref)
    return len(nodes), len(relations)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=["chainbank"])
    parser.add_argument("input", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Atomic replacement: failure never leaves a half-written pack.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                      dir=args.output.parent, delete=False) as out:
        path = pathlib.Path(out.name)
        try:
            stats = chainbank(args.input, out)
            out.close()
            path.replace(args.output)
        finally:
            path.unlink(missing_ok=True)
    print(f"{stats[0]} lexical records, {stats[1]} directed relations; SHA-256 {digest(args.output)}")

if __name__ == "__main__":
    main()
