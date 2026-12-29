"""Export a local checkpoint to F32 GGUF and audit the C++ word reference."""
from collections import Counter
import argparse
import json
from pathlib import Path
import subprocess
import torch
import gguf

from train_words import Words, batch, sentences


def export(root):
    checkpoint = torch.load(root / "words.pt", weights_only=True, map_location="cpu")
    vocab = checkpoint["vocab"]
    model = Words([max(1, len(v)) for v in vocab], checkpoint["width"], checkpoint["layers"], checkpoint["attention"])
    model.load_state_dict(checkpoint["state"])
    model.eval()
    if not 1 <= checkpoint["layers"] <= 8 or not 0 <= checkpoint["attention"] <= 2:
        raise ValueError("unsupported encoder")
    writer = gguf.GGUFWriter(str(root / "words.gguf"), "crispnlp-words")
    writer.add_uint32("words.layers", checkpoint["layers"])
    writer.add_string("words.language", checkpoint["lang"])
    for i, labels in enumerate(vocab):
        if labels:
            writer.add_array(f"words.labels.{i}", sorted(labels, key=labels.get))
    for name, value in model.state_dict().items():
        writer.add_tensor(name, value.numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return model, vocab, checkpoint["lang"]


def run(cmd, rows, output=None):
    lines = []
    for row in rows:
        words = [entry[0] for entry in row]
        if len(words) == 1 and len(words[0].split()) > 1:
            words.append("")
        lines.append("\t".join(words))
    data = "\n".join(lines) + "\n"
    result = subprocess.check_output(cmd, input=data, text=True)
    if output is not None:
        output.write_text(result)
    for expected, block in zip(rows, result.rstrip("\n").split("\n\n"), strict=True):
        fields = [line.split("\t") for line in block.splitlines()]
        if [item[0] for item in expected] != [item[1] for item in fields]:
            raise ValueError("alignment changed")
        yield fields


def validate_tree(fields):
    heads = [int(x[6]) for x in fields]
    if heads.count(0) != 1 or any((h == 0) != (f[7] == "root") for h, f in zip(heads, fields)):
        raise ValueError("invalid root")
    for start in range(1, len(heads)+1):
        visited = set()
        while start:
            if start < 1 or start > len(heads) or start in visited:
                raise ValueError("invalid tree")
            visited.add(start)
            start = heads[start-1]


def spans(tags):
    # Score complete BIOSE spans on supplied word positions, including nested types.
    result, active = set(), {}
    for i, labels in enumerate(tags):
        continuing = {}
        for tag in labels.split("|"):
            flag, _, kind = tag.partition("-")
            if kind not in {"PER", "LOC", "GPE", "ORG"}:
                continue
            if flag == "S":
                result.add((i, i+1, kind))
            elif flag == "B":
                continuing.setdefault(kind, []).append(i)
            elif flag in {"I", "E"} and active.get(kind):
                start = active[kind].pop()
                if flag == "I":
                    continuing.setdefault(kind, []).append(start)
                else:
                    result.add((start, i+1, kind))
        active = continuing
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("dev")
    parser.add_argument("binary")
    parser.add_argument("--biose")
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = args.directory
    model, vocab, lang = export(root)
    rows = list(sentences(args.dev, args.biose))
    cmd = [args.binary, str(root / "words.gguf")]
    changes = Counter()
    probe = rows[:10]
    for row, fields in zip(probe, run(cmd + ["--probe"], probe), strict=True):
        x, _ = batch([row], vocab, lang, "cpu")
        pred = [head[0].argmax(-1).tolist() for head in model(x)]
        for t, f in enumerate(fields):
            for i, k in enumerate((3, 2, 5, 7)):
                if vocab[i]:
                    changes[str(i)] += vocab[i].get(f[k]) != pred[i][t]
            for i, value in enumerate(f[9].split("|"), 4):
                if vocab[i]:
                    changes[str(i)] += vocab[i].get(value.split("=", 1)[1].replace(",", "|")) != pred[i][t]
            if vocab[3]:
                changes["arc"] += int(f[6]) != pred[-1][t]
    totals = Counter()
    for row, fields in zip(rows, run(cmd, rows, root / "decoded.conllu"), strict=True):
        if args.biose:
            gold = spans([tags[-1] for _, tags, _ in row])
            predicted = spans([f[9].partition("Entity=")[2].replace(",", "|") for f in fields])
            totals["gold_spans"] += len(gold)
            totals["predicted_spans"] += len(predicted)
            totals["correct_spans"] += len(gold & predicted)
        if vocab[3]:
            validate_tree(fields)
            totals["trees"] += 1
        for (form, tags, head), f in zip(row, fields):
            pos, script, feats, relation = tags[:4]
            if pos and script and pos not in ("PUNCT", "SYM"):
                remove, suffix = script.split(":", 1)
                lemma = form[:len(form)-int(remove)] + suffix
                totals["words"] += 1
                totals["upos"] += pos == f[3]
                totals["lemma"] += lemma == f[2]
                totals["features"] += feats == f[5]
                totals["joint"] += (lemma, pos, feats) == (f[2], f[3], f[5])
            if head >= 0 and relation:
                totals["arcs"] += 1
                totals["uas"] += str(head) == f[6]
                totals["las"] += (str(head), relation) == (f[6], f[7])
    result = dict(lang=lang, probe_words=sum(map(len, probe)), disagreements=changes, scores=totals)
    print(result, flush=True)
    (root / "native.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
