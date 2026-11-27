"""Persistent, combined tables for the two controlled scalability experiments."""
import csv
import json
from pathlib import Path

from src.util.filereader import REPO_ROOT

SIZES = (1000, 5000, 10000, 50000)
DEFAULT_ROOT = REPO_ROOT / 'results/scalability_controls'


def write_tables(root=DEFAULT_ROOT):
    root = Path(root)
    rows = []
    for experiment in (1, 2):
        path = root / f'experiment{experiment}' / 'summary.json'
        summary = json.loads(path.read_text()) if path.exists() else {'results': []}
        records = {r['n_candidates' if experiment == 1 else 'n_training']: r for r in summary['results']}
        for size in SIZES:
            r = records.get(size)
            rows.append(dict(experiment=experiment, n_training=1000 if experiment == 1 else size,
                             n_candidates=size if experiment == 1 else 1000,
                             n_evaluation=r['n_evaluation'] if r else '', status='complete' if r else 'pending',
                             acc_at_1=r['acc_at_1'] if r else '', acc_at_5=r['acc_at_5'] if r else '',
                             mean_correct_q=r['mean_correct_q'] if r else '',
                             mean_margin=r['mean_margin'] if r else ''))
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'comparison.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    lines = ['| Experiment | Training abstracts | Candidate keys | Outputs | Acc@1 | Acc@5 | CorrectQ | Status |',
             '|---|---:|---:|---:|---:|---:|---:|---|']
    for r in rows:
        metrics = ([f"{100*r['acc_at_1']:.1f}%", f"{100*r['acc_at_5']:.1f}%", f"{r['mean_correct_q']:.5f}"]
                   if r['status'] == 'complete' else ['—'] * 3)
        lines.append('| ' + ' | '.join(map(str, [r['experiment'], r['n_training'], r['n_candidates'],
                                                r['n_evaluation'] or '—', *metrics, r['status']])) + ' |')
    lines.extend(['', 'Experiment 1 holds saved epoch-100 Llama 1k outputs fixed.',
                  'Experiment 2 regenerates continuations on the same 1k documents for each training size.',
                  'CorrectQ is the mean raw correct-key Fourier score. Acc@k uses strict-greater ranks;',
                  'texts with no counted tokens are incorrect and remain in the denominator.',
                  'The experiments use different output-generation runs; compare within each experiment.'])
    (root / 'comparison.md').write_text('\n'.join(lines) + '\n')
    return rows


def summarize(result, n_candidates, **extra):
    total = len(result['correct_ranks'])
    if not total:
        raise ValueError('No outputs to summarize')
    return dict(n_candidates=n_candidates, n_evaluation=total,
                acc_at_1=sum(v and r == 1 for v, r in zip(result['valid'], result['correct_ranks'])) / total,
                acc_at_5=sum(v and r <= 5 for v, r in zip(result['valid'], result['correct_ranks'])) / total,
                mean_correct_q=sum(result['correct_scores']) / total,
                mean_margin=sum(result['margins']) / total,
                n_invalid=result['valid'].count(False), **extra)
