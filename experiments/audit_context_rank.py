"""Audit where the placement correction changes the bare decision before spelling."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from context_folds import split_data
from evaluate_recurrent import PANELS
from standalone import records
from train_context_rank import CLASSES, LETTERS, HIDDEN, RADIUS, contextual, decisions, observations


@torch.no_grad()
def main():
    runtime, data, folds, rank, cache = map(Path, sys.argv[1:])
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    net = nn.Sequential(nn.Linear((2*RADIUS+1)*(LETTERS+CLASSES), HIDDEN), nn.ReLU(),
                        nn.Linear(HIDDEN, CLASSES))
    net.load_state_dict(torch.load(rank/"context.pt", map_location="cpu", weights_only=True))
    net.eval().to(device)
    stats = {}

    def audit(name, rows, scores):
        data = observations(rows, scores, device)
        delta = torch.cat([contextual(net, data, idx)
                           for idx in torch.arange(len(scores), device=device).split(16384)]).cpu().numpy()
        a = scores.argmax(1)
        b, _ = decisions(scores, delta, 0., .5)
        gold = data[3].cpu().numpy()
        marked = (gold > 0) & (gold != 8)
        valid = gold >= 0
        changes = valid & ((a > 0) != (b > 0))
        margin = scores[:, 0]-scores[:, 1:].max(1)
        counts = dict(letters=int(valid.sum()), bare=int((gold == 0).sum()),
                      predicted_bare=int((valid & (a == 0)).sum()),
                      marked_without_shadda_only=int(marked.sum()),
                      median_bare_margin=float(np.median(margin[valid & (a == 0)])),
                      median_mark_margin=float(np.median(-margin[valid & (a > 0)])),
                      changed=int(changes.sum()), added=int((changes & (b > 0)).sum()),
                      corrected=int((changes & (gold == b)).sum()), lost=int((changes & (a == gold)).sum()))
        chars = "".join(w for row in rows for w, _ in row)
        counts["by_letter"] = dict(Counter(chars[i] for i in np.flatnonzero(changes)))
        counts["by_label"] = dict(Counter(f"{a[i]}-{b[i]}" for i in np.flatnonzero(changes)))
        stats[name] = counts
        print(name, counts["changed"], counts["added"], counts["corrected"], counts["lost"],
              Counter(counts["by_letter"]).most_common(5), Counter(counts["by_label"]).most_common(4), flush=True)

    groups, _ = split_data(data)
    for name, rows in groups.items():
        audit(name, rows, np.load(folds/(name+".npy")))
    for name in ("dev", *PANELS):
        rows = [r for _, r in records(data/(name+".txt"))]
        audit(name, rows, np.fromfile(cache/(name+".bin"), dtype=np.float32).reshape(-1, CLASSES))
    (rank/"audit.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    main()
