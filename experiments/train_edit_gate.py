"""Select a confidence check for Arabic mark edits using development reports only."""
import math

import numpy as np

from train_word_beam import DIM, fit
from tune_word_beam import penalize

FEATURES = 12
MARGINS = (.125, .25, .5, 1., 2.)
PROBABILITIES = (.4, .5, .6)
POLICIES = ("accept", *(f"margin-{t}" for t in MARGINS), *(f"logistic-{p}" for p in PROBABILITIES))


def decisions(x, valid, readings, prior, strengths, supported):
    """Match the C++ top two scores and directed differences between the two winners."""
    parent = np.where(valid, x[:, :, :-2] @ prior, -np.inf)
    trial = parent+x[:, :, -2:] @ strengths
    a, b = parent.argmax(1), trial.argmax(1)
    z = np.zeros((len(a), FEATURES))
    ix = np.where(a != b)[0]
    old, new = a[ix], b[ix]
    change = x[ix, new]-x[ix, old]
    z[ix, 0] = 1.
    z[ix, 1] = np.log1p(trial[ix, new]-np.partition(trial[ix], -2, axis=1)[:, -2])
    z[ix, 2] = np.log1p(trial[ix, new]-trial[ix, old])
    z[ix, 3] = np.log1p(parent[ix, old]-parent[ix, new])
    z[ix, 4:6] = np.tanh(change[:, :2])
    z[ix, 6] = [readings[i][b[i]][-1] != readings[i][a[i]][-1] for i in ix]
    z[ix, 7] = (new == 0).astype(float)-(old == 0)
    z[ix, 8:10] = np.tanh(change[:, [5, 21]]/4)
    z[ix, 10] = supported[ix]
    z[ix, 11] = x[ix, new, 2] > 1
    return a, b, z


def examples(decision, y):
    a, b, z = decision
    keep = (a != b) & ((a == y) | (b == y))
    return z[keep], (b[keep] == y[keep]).astype(float)


def logistic(parts):
    # Fit only disagreements where one reading is exact. The resulting score
    # concerns the choice between them, not absolute word accuracy.
    z, target = (np.concatenate(items) for items in zip(*parts))
    w = np.zeros(FEATURES)
    penalty = np.diag([1.]+[8.]*(FEATURES-1))
    for _ in range(25):
        p = 1/(1+np.exp(-np.clip(z @ w, -40, 40)))
        hessian = (z.T*(p*(1-p))) @ z+penalty
        step = np.linalg.solve(hessian, z.T @ (p-target)+penalty @ w)
        w -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    if not np.isfinite(w).all():
        raise ValueError("invalid edit calibration")
    return w


def policies(w):
    yield np.zeros(FEATURES)
    for margin in MARGINS:
        yield np.array([-math.log1p(margin), 1.]+[0.]*(FEATURES-2))
    for p in PROBABILITIES:
        row = w.copy()
        row[0] -= math.log(p/(1-p))
        yield row


def apply(decision, w):
    a, b, z = decision
    return np.where(z @ w >= 0, b, a)


def select(data, prior, strengths, supported, costs):
    """Refit the lexical coefficients inside both levels of the report split."""
    x, valid, y, folds, readings = data[:5]
    held = [np.where(folds == k)[0] for k in range(5)]
    predictions = {}

    def predict(k, other=None):
        def score(weights):
            idx = held[k]
            return decisions(x[idx], valid[idx], [readings[i] for i in idx], weights, strengths, supported[idx])
        # Each pair of excluded folds shares a lexical fit.
        key = (k,) if other is None or costs is None else tuple(sorted((k, other)))
        if key not in predictions:
            weights = prior
            if costs is not None:
                w = fit(x[:, :, :DIM], valid, y, ~np.isin(folds, key))
                weights = np.append(penalize(w, costs["internal"], costs["ending"]), prior[DIM:])
            predictions[key] = weights
        return score(predictions[key])

    final_parts, votes, decisions_per_fold = [], [], []
    for k in range(5):
        val = predict(k)
        gold = y[held[k]]
        training = [examples(predict(j, k), y[held[j]]) for j in range(5) if j != k]
        w = logistic(training)
        votes.append([int((apply(val, weights) == gold).sum()) for weights in policies(w)])
        decisions_per_fold.append(sum(len(labels) for _, labels in training))
        final_parts.append(examples(val, gold))
    fitted = logistic(final_parts)
    chosen = int(np.sum(votes, axis=0).argmax())
    # If no gate wins, measure the neutral learned cutoff as a diagnostic only.
    test = chosen or POLICIES.index("logistic-0.5")
    weights = list(policies(fitted))[test]
    return dict(policies=POLICIES, folds=votes, training=decisions_per_fold,
                refit=sum(len(labels) for _, labels in final_parts),
                selected=POLICIES[chosen], tested=POLICIES[test], weights=weights.tolist())
