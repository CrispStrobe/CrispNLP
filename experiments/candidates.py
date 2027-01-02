"""Write an experimental inflection index for CrispNLP's native FOLIO1 reader."""
from collections import defaultdict
import json
from pathlib import Path
import struct
import sys


def write(pack, lang, pairs):
    sections = {}
    data = bytearray()

    def section(name, raw):
        data.extend(bytes(-len(data) % 4))
        sections[name] = [len(data), len(raw)]
        data.extend(raw)

    def table(name, values):
        raw, offsets = bytearray(), [0]
        for value in values:
            raw.extend(value.encode())
            offsets.append(len(raw))
        section(name + ".o", struct.pack(f"<{len(offsets)}I", *offsets))
        section(name + ".s", raw)

    heads = defaultdict(set)
    for readings in pairs.values():
        for lemma, form in readings:
            if lemma and form:
                heads[lemma].add(form)
    starts, ids, vocabulary = [0], [], {}
    for lemma in sorted(heads):
        for form in sorted(heads[lemma]):
            ids.append(vocabulary.setdefault(form, len(vocabulary)))
        starts.append(len(ids))
    table("refs", sorted(heads))
    table("text", vocabulary)
    section("starts", struct.pack(f"<{len(starts)}I", *starts))
    kind = "H" if len(vocabulary) <= 65536 else "I"
    section("text.c", struct.pack(f"<{len(ids)}{kind}", *ids))
    header = json.dumps(dict(info=dict(id="inflection-" + lang, language=lang),
                             sections=sections, tokens=len(ids)), sort_keys=True).encode()
    pack.write_bytes(b"FOLIO1\n\n" + struct.pack("<I", len(header)) + header + bytes(-len(header) % 4) + data)


if __name__ == "__main__":
    from folio import lexicon
    for language in ("ar", "grc"):
        write(Path(sys.argv[1]) / (language + ".extra.folio"), language, lexicon(language))
