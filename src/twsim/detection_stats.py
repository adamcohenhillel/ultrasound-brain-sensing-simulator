"""Exact five-versus-five assignment ranks and finite-pool summaries."""

from itertools import combinations

import numpy as np

TRIALS = 4096
ASSIGNMENTS = np.zeros((252, 10))
for _i, _indices in enumerate(combinations(range(10), 5)):
    ASSIGNMENTS[_i, list(_indices)] = 1.0
# The observed group is the last five columns. Count tied assignments against it.
assert np.array_equal(ASSIGNMENTS[-1], [0] * 5 + [1] * 5)


def detect(off, on):
    """One-sided permutation test for the mean power increase.

    Every balanced allocation has the same pooled total, so ranking ON sums
    ranks ON minus OFF means. Include ties and a small roundoff tolerance.
    """
    x = np.concatenate((off, on), axis=1)
    if x.shape[1] != 10 or off.shape != on.shape or not np.isfinite(x).all():
        raise ValueError("need finite paired matrices with five columns each")
    sums = np.dot(x, ASSIGNMENTS.T)
    tol = 32 * np.finfo(float).eps * np.sum(np.abs(x), axis=1)
    rank = np.count_nonzero(sums >= (sums[:, -1] - tol)[:, None], axis=1)
    return rank <= 5


def samples(n, head, split=0):
    """Ten unique seed IDs per trial. Pair IDs across doses, speeds and filters."""
    rng = np.random.default_rng(189500 + 100 * head + split)
    return rng.random((TRIALS, n)).argsort(axis=1)[:, :10]


def crossing(curves, doses):
    """Index len(doses) is an unresolved crossing, never a new dose."""
    passed = np.asarray(curves) >= 0.80
    return np.where(passed.any(axis=-1), passed.argmax(axis=-1), len(doses))


def curves(values, ids, reference=None):
    """Input is clip x method x dose. Optional separate baseline for motion drift."""
    ref = values if reference is None else reference
    n, arms, doses = values.shape
    if n != len(ref) or ids.shape[1] != 10:
        raise ValueError("pool shape mismatch")
    result = np.empty((arms, doses), float)
    for k in range(arms):
        off = ref[ids[:, :5], k, 0]
        for j in range(doses):
            on = values[ids[:, 5:], k, j]
            result[k, j] = np.mean(detect(off, on))
    return result


def interval(draws):
    return np.percentile(draws, [2.5, 97.5], axis=0).T.tolist()


def summarize(rates, halves, counts, doses, methods, disjoint_n):
    """Resample entire head records jointly. No binomial inference from reused trials."""
    n = len(rates)
    idx = np.random.default_rng(10503).integers(0, n, size=(4000, n))
    out = {}
    sampled = rates[idx].mean(axis=1)
    for j, key in enumerate(methods):
        means = rates[:, j].mean(axis=0)
        by_head = crossing(rates[:, j], doses)
        first = int(crossing(means, doses))
        shifts = sampled[:, j] - sampled[:, 0]
        out[key] = dict(
            mean=means.tolist(),
            interval=interval(sampled[:, j]),
            first_tested_pct=doses[first] if first < len(doses) else None,
            later_below_pct=[doses[i] for i in range(first + 1, len(doses)) if means[i] < 0.80],
            heads_passing=(rates[:, j] >= 0.8).sum(axis=0).tolist(),
            heads_first=np.bincount(by_head, minlength=len(doses) + 1).tolist(),
            bootstrap_first=np.bincount(
                crossing(sampled[:, j], doses), minlength=len(doses) + 1
            ).tolist(),
            mean_by_half=halves[:, :, j].mean(axis=0).tolist(),
            delta_vs_taper=(means - rates[:, 0].mean(axis=0)).tolist(),
            delta_interval=interval(shifts),
            nonoverlap_positive=counts[:, j].sum(axis=0).tolist(),
            nonoverlap_trials=n * disjoint_n,
        )
    return out


SIX = np.zeros((924, 12))
for j, index in enumerate(combinations(range(12), 6)):
    SIX[j, list(index)] = 1.0


def ordered_ids(i):
    # Same first ten as the S2 assignment procedure, plus two for the time control.
    rng = np.random.default_rng(189500 + 100 * i)
    ids = rng.random((TRIALS, 30)).argsort(axis=1)[:, :12]
    assert np.array_equal(ids[:, :10], samples(30, i))
    return ids


def detect_six(off, on):
    if off.shape != on.shape or off.shape[1] != 6:
        raise ValueError("expected six clips in each interval")
    x = np.concatenate((off, on), axis=1)
    if not np.isfinite(x).all():
        raise ValueError("invalid input")
    sums = np.dot(x, SIX.T)
    tol = 32 * np.finfo(float).eps * np.sum(abs(x), axis=1)
    return np.sum(sums >= (sums[:, -1] - tol)[:, None], axis=1) <= 21
