"""Empirical raw and standardized MaxQ detection and attribution metrics.

Thresholds use negatives only. Accept iff score > threshold; ties at the
threshold are rejected. These are in-sample ROC operating points, not estimates
of performance at a threshold calibrated on an independent negative set.
"""
import math

import numpy as np
from sklearn.metrics import roc_auc_score


def evaluate_open_set(closed, opened, fpr_targets=(0.01, 0.05), score_type='raw_maxq'):
    """OpenAcc divides jointly detected/correctly attributed positives by ALL positives."""
    if closed['n_candidates'] != opened['n_candidates']:
        raise ValueError('Positive and negative candidate counts differ')
    pos = np.asarray(closed['top_scores'], dtype=np.float64)[:, 0]
    neg = np.asarray(opened['top_scores'], dtype=np.float64)[:, 0]
    ranks = np.asarray(closed['correct_ranks'])
    if not pos.size or not neg.size or ranks.shape != pos.shape:
        raise ValueError('Empty scores or misaligned positive ranks')
    if not np.isfinite(pos).all() or not np.isfinite(neg).all():
        raise ValueError('Nonfinite detector scores')
    if score_type == 'standardized_maxq':
        transformed = []
        for scores, verification in ((pos, closed), (neg, opened)):
            mean = np.asarray(verification['score_mean'], dtype=np.float64)
            std = np.asarray(verification['score_std'], dtype=np.float64)
            if (mean.shape != scores.shape or std.shape != scores.shape
                    or not np.isfinite(mean).all() or not np.isfinite(std).all()
                    or (std < 0).any()):
                raise ValueError('Invalid score moments')
            # Flat candidate vectors (e.g. empty generations) have no evidence.
            transformed.append(np.divide(scores - mean, std, out=np.zeros_like(scores), where=std > 0))
        pos, neg = transformed
    elif score_type != 'raw_maxq':
        raise ValueError(f'Unknown score type: {score_type}')
    # Check the actual returned top-1 key as well: rank=1 alone can include ties.
    correct = (ranks == 1) & (np.asarray(closed['score_std']) > 0) & (
        np.asarray(closed['top_k_p'])[:, 0] == np.asarray(closed['correct_k_ps'])
    )
    result = {
        'score_type': score_type,
        'n_pos': int(pos.size), 'n_neg': int(neg.size),
        'auroc': float(roc_auc_score(
            np.r_[np.ones(pos.size), np.zeros(neg.size)], np.r_[pos, neg])),
        'closed_top1_accuracy': float(correct.mean()),
    }
    descending = np.sort(neg)[::-1]
    for target in fpr_targets:
        if not 0 <= target < 1:
            raise ValueError('FPR targets must be in [0, 1)')
        budget = math.floor(target * neg.size)
        threshold = float(descending[budget])
        detected = pos > threshold
        suffix = f'{target:g}'
        result.update({
            f'threshold@{suffix}': threshold,
            f'fpr@{suffix}': float((neg > threshold).mean()),
            f'tpr@{suffix}': float(detected.mean()),
            f'openacc@{suffix}': float((detected & correct).mean()),
            f'n_detected@{suffix}': int(detected.sum()),
            f'n_correct_attributed@{suffix}': int((detected & correct).sum()),
        })
    return result
