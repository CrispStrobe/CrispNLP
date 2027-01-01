"""Score the two C++ component views against unchanged full WikiNews and NoorGhateh references."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace


def traces(binary, model, texts, split):
    command = [binary, "analyze", "ar", "--model", model, "--format", "components", "--lines"]
    if split:
        command.append("--split-articles")
    raw = subprocess.check_output(command, input=("\n".join(texts)+"\n").encode())
    result = []
    for line, text in zip(raw.splitlines(), texts, strict=True):
        tokens = defaultdict(list)
        previous = 0
        source = text.encode()
        for part in json.loads(line):
            start, end = part["start_byte"], part["end_byte"]
            if not (previous <= start < end <= len(source) and source[start:end].decode() == part["text"]):
                raise ValueError("component detached from source")
            pieces = tokens[part["token"]]
            if pieces and previous != start:
                raise ValueError("gap in written token")
            pieces.append(part)
            previous = end
        trace = {}
        for index, parts in enumerate(tokens.values()):
            if parts[0]["token"] != index:
                raise ValueError("changed parent order")
            span = (parts[0]["start_byte"], parts[-1]["end_byte"])
            trace[span] = SimpleNamespace(components=[(p["text"], p["upos"]) for p in parts],
                                          literal=len(parts) > 1, tag=parts[0]["upos"])
        result.append(trace)
    return result


def audit(windows, texts, native, articles, panel, scores):
    """Count paired word outcomes and the first remaining tag error on correctly segmented words."""
    import arabic_wikinews_eval as wiki
    import arabic_noorghateh_eval as noor
    news = panel == "wikinews"
    outcomes = {"boundaries": Counter(), "tagged": Counter()}
    errors = Counter()
    for window, text, before, after in zip(windows, texts, native, articles, strict=True):
        spans = wiki.align(text, [form for form, _ in window])
        predictions = []
        for trace in (before, after):
            pieces = {}
            for (start, _), token in trace.items():
                pieces.update(wiki.component_offsets(start, token.components))
            predictions.append(pieces)
        for span, (_, gold) in zip(spans, window, strict=True):
            if not gold:
                continue
            reference = wiki.component_offsets(span[0], gold)
            correct = []
            for trace, pieces in zip((before, after), predictions, strict=True):
                if news:
                    found = {s: pieces[s] for s in wiki.offsets_between(pieces, *span)}
                elif span in trace:
                    found = wiki.component_offsets(span[0], trace[span].components)
                else:
                    found = {}
                boundaries = found.keys() == reference.keys()
                first = None
                if boundaries:
                    for part, label in reference.items():
                        tag = found[part]
                        if not (tag in wiki.TAGS[label] if news else noor.COARSE.get(tag) == label):
                            first = (label, tag)
                            break
                correct.append((boundaries, boundaries and first is None))
            if first is not None:
                errors[first] += 1
            for key, old, new in zip(outcomes, *correct, strict=True):
                outcomes[key][("both_wrong", "fixed", "lost", "both_correct")[2*old + new]] += 1
    fields = (("words_with_correct_boundaries", "words_with_correct_tags") if news
              else ("whole_boundary_correct", "whole_coarse_correct"))
    for field, counts in zip(fields, outcomes.values(), strict=True):
        if (counts["both_correct"] + counts["lost"] != scores["native"][field]
                or counts["both_correct"] + counts["fixed"] != scores["articles"][field]
                or sum(counts.values()) != scores["native"]["words" if news else "scored_words"]):
            raise ValueError("paired counts differ from the reference scorer")
    if sum(errors.values()) != scores["articles"][fields[0]] - scores["articles"][fields[1]]:
        raise ValueError("incomplete error counts")
    return dict(**outcomes, first_tag_errors=[dict(reference=label, upos=tag, words=count)
                                              for (label, tag), count in errors.most_common()])


def compare(binary, model, windows, scorer, panel, archived):
    texts = [" ".join(form for form, _ in window) for window in windows]
    native = traces(binary, model, texts, False)
    articles = traces(binary, model, texts, True)
    changed = 0
    for before, after in zip(native, articles, strict=True):
        if before.keys() != after.keys():
            raise ValueError("changed written token spans")
        for span in before:
            orig, new = before[span].components, after[span].components
            i = 0
            for form, tag in orig:
                if new[i] != (form, tag):
                    if (new[i][1] != "DET" or new[i][0]+new[i+1][0] != form or new[i+1][1] != tag):
                        raise ValueError("changed stem or tag")
                    i += 1
                    changed += 1
                i += 1
            if i != len(new):
                raise ValueError("unexpected components")
    scores = {name: scorer(windows, texts, values) for name, values in (("native", native), ("articles", articles))}
    if scores["native"] != archived:
        raise ValueError((panel, "native baseline differs", scores["native"], archived))
    print(panel, changed, scores, flush=True)
    paired = audit(windows, texts, native, articles, panel, scores)
    return dict(added_articles=changed, windows=len(windows), **scores, paired=paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "model", "reference", "panel", "source", "out"):
        parser.add_argument(name, type=Path if name != "panel" else str)
    args = parser.parse_args()
    import arabic_wikinews_eval as wiki
    import arabic_noorghateh_eval as noor
    receipt = args.reference/("arabic-"+args.panel)/"scores.json"
    baseline = json.loads(receipt.read_text())
    general = baseline["models"]["general"]
    if sha256(args.model.read_bytes()).hexdigest() != general["sha256"]:
        raise ValueError("use the released general Q8")
    if args.panel == "wikinews":
        groups, _ = wiki.load(args.source)
        scorer = lambda groups, texts, traces: wiki.evaluate(groups, texts, traces, set())
    elif args.panel == "noorghateh":
        words, _ = noor.load(args.source)
        groups = [words[i:i+noor.CHUNK] for i in range(0, len(words), noor.CHUNK)]
        scorer = lambda groups, texts, traces: noor.score(groups, traces)
    else:
        parser.error("unknown reference")
    result = compare(args.binary.resolve(), args.model, groups, scorer, args.panel, general["all"])
    result.update(source=baseline["source"], reference=baseline["source_sha256"], model=general["sha256"],
                  scorer=sha256(Path(__file__).read_bytes()).hexdigest(), panel=args.panel)
    args.out.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
