"""Private Tashkeela transfer study. Reserve whole works before screening fit text."""
from collections import Counter
import json
from pathlib import Path
import random
import sys

from paired_arabic import fetch
from standalone_data import INDEX, DIGEST, additional, decode, encode, novel_spans

TEST = ("al-maghazi", "al-sahifa-al-sajjadiyya")
TRAIN = ("al-muhalla", "al-rawd-al-unuf", "al-sira-al-nabawiyya", "al-umm")
SEED = 301230


def eligible(row):
    return sum(min(tags) >= 0 and max(tags) > 0 for _, tags in row)


def sample(rows, protected, limit, evaluation, counts):
    from arabic import keys
    rng = random.Random(SEED)
    pool = []
    for row in rows:
        counts.update(passages=1, raw_words=len(row))
        chunks = []
        for span in novel_spans(row, protected):
            for i in range(0, len(span), 60):
                part = span[i:i+60]
                if len(part) >= 8 and eligible(part) >= .9*len(part):
                    chunks.append(part)
        if chunks:
            pool.extend([rng.choice(chunks)] if evaluation else chunks)
    rng.shuffle(pool)
    for chunk in pool:
        if keys(chunk) & protected:
            continue
        protected.update(keys(chunk))
        counts.update(rows=1, words=len(chunk), scored=eligible(chunk))
        yield chunk
        if counts["scored"] >= limit:
            break


def build(runtime, data, out):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    from arabic import prepare, keys
    cache = Path("arabic-cache")
    out.mkdir(exist_ok=True)
    index = json.loads(fetch(INDEX, DIGEST))
    sources = {e["id"].split("/")[1]: e for e in index
               if e["source"] == "tashkeela" and e["licence"] == "GPL-2.0-only"}
    control, = [e for e in index if e["id"].split("/")[1] == "tahdhib-al-ahkam-vol-5"]
    groups, _ = prepare(cache)
    protected = {k for _, rows in groups.values() for row in rows for k in keys(row)}
    for row in additional(cache, control):
        protected.update(keys(row))
    for split in ("fit", "dev", "initial", "reserve", "fresh"):
        with (data/(split+".txt")).open() as stream:
            for line in stream:
                protected.update(keys(decode(line.split("\t")[1])))
    stats = dict(registry=DIGEST, seed=SEED, works={})
    # Screen both evaluation works against previous training. Protect even
    # their unsampled passages before considering any additional training.
    for role, works, limit in (("transfer", TEST, 4000), ("extra", TRAIN, 100000)):
        with (out/(role+".txt")).open("w") as stream:
            for work in works:
                e = sources[work]
                rows = list(additional(cache, e))
                counts = Counter()
                for row in sample(rows, protected, limit, role == "transfer", counts):
                    print(work, encode(row), sep="\t", file=stream)
                if role == "transfer":
                    for row in rows:
                        protected.update(keys(row))
                stats["works"][work] = dict(counts, role=role, revision=e["revision"], sha256=e["sha256"])
                print(work, counts, flush=True)
                del rows
    (out/"transfer-data.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
