"""Paired and joint DocWSA metrics. Columns are registered (method, key) pairs."""
import csv

import numpy as np

METHODS = ("waterfall", "kgw")


def calibrate(scores, lengths, null, null_lengths):
    """Map larger scores to smaller empirical tails; never fit bins on queries."""
    valid = null_lengths > 0
    if not valid.any() or not np.isfinite(null[valid]).all():
        raise ValueError("Invalid calibration scores")
    # Equal lengths stay together. Coalesce empty bins if quartiles coincide.
    cuts = np.unique(np.quantile(null_lengths[valid], [.25, .50, .75], method="higher"))
    cuts = cuts[cuts > null_lengths[valid].min()]
    ref_bin = np.searchsorted(cuts, null_lengths, side="right")
    query_bin = np.searchsorted(cuts, lengths, side="right")
    p = np.full(scores.shape, np.inf)
    floor = np.zeros(scores.shape, dtype=bool)
    pools = []
    for i in range(len(cuts) + 1):
        pool = np.sort(null[valid & (ref_bin == i)].ravel())
        pools.append(len(pool))
        use = (query_bin == i) & (lengths > 0)
        # "left" includes null scores equal to the observed value.
        exceed = len(pool) - np.searchsorted(pool, scores[use], side="left")
        p[use] = (1 + exceed) / (1 + len(pool))
        floor[use] = exceed == 0
    return p, floor, dict(lower_cuts=cuts.tolist(), pool_sizes=pools,
                          n_excluded=int((~valid).sum()))


def rank_metrics(scores, truth, families=None):
    """Higher is better. -inf masks unscorable candidates, which earn no credit."""
    rows = np.arange(len(truth))
    correct = scores[rows, truth]
    valid = np.isfinite(correct)
    above = (scores > correct[:, None]).sum(axis=1)
    tied = (scores == correct[:, None]).sum(axis=1)
    top = (scores == scores.max(axis=1, keepdims=True)) & np.isfinite(scores)
    ntop = top.sum(axis=1)
    metrics = {f"acc_at_{k}": valid * np.clip(k - above, 0, tied) / np.maximum(tied, 1)
               for k in (1, 5)}
    metrics.update(top_tie=ntop > 1, unscorable=~valid)
    if families is not None:
        matched = families[None, :] == families[truth, None]
        metrics["method_acc"] = (matched & top).sum(axis=1) / np.maximum(ntop, 1)
        metrics["cross_method_top_tie"] = (matched & top).any(axis=1) & (~matched & top).any(axis=1)
    return metrics


def paired_delta(mixed, homogeneous, seed=42):
    """Paired document bootstrap; uncertainty conditional on this split and model."""
    delta = mixed - homogeneous
    rng = np.random.default_rng(seed)
    means = np.concatenate([delta[rng.integers(len(delta), size=(500, len(delta)))].mean(axis=1)
                            for _ in range(20)])
    lo, hi = np.quantile(means, [.025, .975])
    return delta.mean(), lo, hi


def write_table(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def evaluate(root, families, fields):
    """Matrices use canonical row order, then within-method canonical column order."""
    groups = {m: np.flatnonzero(families == m) for m in METHODS}
    n = len(families)
    if any(len(g) != n // 2 for g in groups.values()) or n % 2:
        raise ValueError("Expected balanced Waterfall and KGW groups")
    specific, joint, calibration, details = [], [], {}, {}
    labels = ("oracle", *fields)
    combined = {label: np.empty((n, n)) for label in labels}
    floor = {label: np.zeros(n, dtype=bool) for label in labels}
    for method, group in groups.items():
        with np.load(root / f"{method}.npz", allow_pickle=False) as data:
            scores, lengths = data["scores"], data["lengths"]
            if not np.array_equal(data["columns"], group):
                raise ValueError("Misaligned registered candidates")
        stop = (1 + len(labels)) * n
        if (scores.shape != (stop + len(fields) * len(group), len(group))
                or lengths.shape != (len(scores),) or not np.isfinite(scores).all()):
            raise ValueError(f"Invalid {method} score matrix")
        p, minimum, calibration[method] = calibrate(
            scores[n:stop], lengths[n:stop], scores[:n], lengths[:n])
        scores[lengths == 0] = -np.inf
        truth = np.arange(len(group))
        for i, label in enumerate(labels):
            part = slice(i*n, (i+1)*n)
            combined[label][:, group] = -p[part]
            floor[label][group] = minimum[part][group, truth]
            mixed = rank_metrics(scores[(i+1)*n + group], truth)
            row = dict(method=method, prompt=label, n=len(group), candidates=len(group))
            row.update({f"mixed_{k}": v.mean() for k, v in mixed.items()})
            for key, values in mixed.items():
                details[f"{method}_{label}_mixed_{key}"] = values
            # The direct marked text is identical in mixed and homogeneous corpora.
            if i:
                baseline = rank_metrics(scores[stop + (i-1)*len(group) + truth], truth)
                for key, values in baseline.items():
                    details[f"{method}_{label}_homogeneous_{key}"] = values
                    row[f"homogeneous_{key}"] = values.mean()
                    if key.startswith("acc_at_"):
                        delta, lo, hi = paired_delta(mixed[key], values)
                        row.update({f"{key}_delta": delta, f"{key}_ci_low": lo, f"{key}_ci_high": hi})
            specific.append(row)
    for label, scores in combined.items():
        metrics = rank_metrics(scores, np.arange(n), families)
        metrics["correct_at_floor"] = floor[label]
        for key, values in metrics.items():
            details[f"joint_{label}_{key}"] = values
        for method, group in {**groups, "overall": np.arange(n)}.items():
            joint.append(dict(prompt=label, method=method, n=len(group), candidates=n,
                              **{k: v[group].mean() for k, v in metrics.items()}))
    np.savez_compressed(root / "credits.npz", **details)
    write_table(root / "interference.csv", sorted(specific, key=lambda r: r["prompt"] == "oracle"))
    write_table(root / "joint.csv", joint)
    return calibration
