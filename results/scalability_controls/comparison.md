| Experiment | Training abstracts | Candidate keys | Outputs | Acc@1 | Acc@5 | CorrectQ | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| 1 | 1000 | 1000 | 1000 | 83.9% | 89.6% | 0.35271 | complete |
| 1 | 1000 | 5000 | 1000 | 79.3% | 85.6% | 0.35271 | complete |
| 1 | 1000 | 10000 | 1000 | 77.7% | 83.5% | 0.35271 | complete |
| 1 | 1000 | 50000 | 1000 | 73.2% | 79.0% | 0.35271 | complete |
| 2 | 1000 | 1000 | — | — | — | — | pending |
| 2 | 5000 | 1000 | — | — | — | — | pending |
| 2 | 10000 | 1000 | — | — | — | — | pending |
| 2 | 50000 | 1000 | — | — | — | — | pending |

Experiment 1 holds saved epoch-100 Llama 1k outputs fixed.
Experiment 2 regenerates continuations on the same 1k documents for each training size.
CorrectQ is the mean raw correct-key Fourier score. Acc@k uses strict-greater ranks;
texts with no counted tokens are incorrect and remain in the denominator.
The experiments use different output-generation runs; compare within each experiment.
