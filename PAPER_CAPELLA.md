# SourceTag paper revision on Capella

From the existing `capella-kgw-oracle` checkout, with the working `.venv-kgw`:

```bash
cd /data/cat/ws/jumo744h-cllm-kgw/watermark-attr-git
git pull --ff-only &&
bash scripts/submit/submit_paper.sh 5000
```

The argument is the largest KGW corpus to queue. `1000` submits only the required grid;
`5000` (default), `10000`, and `50000` include all smaller sizes. The additions
are real GPU jobs, eligible after 12, 24 and 48 hours respectively. Slurm controls
actual starts, billing and fair share. No downstream job needs an active login.
Wait for the submission ledger message before disconnecting. Do not run the
older KGW pipeline submitter concurrently or change code under queued jobs.

## Inputs and scheduling

- The helper expands the existing non-cone sparse checkout, checks the KGW
  environment, probes HF access (including gated Llama), stages adapters, and
  finds or creates a 60-day Horse workspace. It prints the destination.
  Set `PAPER_DEST=/data/horse/ws/<workspace>/sourcetag` for a dedicated existing
  destination. Set `WATERFALL_ROOT` to the previous checkout if necessary.
  `KGW_VENV_DIR` and `EXPERIMENT_VENV_DIR` can point to compatible environments.
  Missing default `.venv-experiment` installation is a separate Slurm dependency.
- Waterfall: four independent model/task jobs, epoch 100, N=1,000, batch 32.
  The helper searches the current repo and `/data/cat/ws/$USER-cllm` for the
  canonical `llama-on-llama` and `qwen-on-qwen` adapters and copies the needed
  weights to the new checkout. Missing adapters cause that task to retrain
  from the exact Waterfall corpus (old workspace or Git LFS). Both positives
  and negatives are generated from the same adapter. `archive_matches` counts
  exact positive responses matching the archived epoch-100 answers.
  Negatives use rows 64000–64999, matching title perturbations or question
  columns. The legacy Fourier convention is used only for Llama. Table 3
  uses separate raw and standardized MaxQ thresholds per condition; ties at
  the threshold are rejected. No new recitation open run is needed.
- KGW: independent seed-48 draw ranges, not slices of the source-sorted corpus.
  Each job can reuse already-written records from the original 1,000-document
  generation checkpoint, after validation. No previous Slurm IDs are required.
  The new shards never write to the old job's files. Each model uses its own
  200 validation rows (63800–63999). A training depends only on successful
  generation of its required shards and validation data, never on another
  training or a larger corpus. Size N uses all N keys and min(N,1000) queries
  (evaluation seed 1234). Verification runs in `.venv-kgw`.
- One GPU allocation per KGW model/task/size runs training and epoch-100
  generation, then verification and backup. At 100/500/1000 the same job
  continues with epochs 5–95 every five epochs. Each stage has its own
  completion and sync markers, so retries skip completed stages. The required
  grid uses 30 jobs plus one setup job if needed. Larger runs evaluate only epoch 100. Training loss
  and held-out loss are saved in the training metadata. Watermark checkpoints
  are saved every ten documents; scoring checkpoints every 50 keys.
- Workers retry a failed command once and request Slurm requeue near timeout
  (up to five restarts, subject to cluster policy). Failed prerequisites cancel
  dependent jobs. Rerun the same command to resume after an interruption; it
  reuses active Slurm IDs, skips finished transfers and retries unfinished work.
  Check remaining lifetime with `ws_list`; the source workspace must outlive the jobs.

## Results while login nodes are unavailable

Each completed stage runs `dtrsync --blocking` from Cat to Horse. If the transfer
service fails, workers retry and then use `rsync` directly on the mounted Horse
filesystem. An unsuccessful backup is logged as `UNSYNCED` and does not block
computation. A subsequent submission retries that copy. The destination contains
responses, detector outputs, diagnostics, loss histories, KGW shards, final
adapters, logs and completion records. Intermediate adapters, optimizer states
and scratch counts stay on Cat. The CSVs refresh as results arrive:

| File | Contents for mandatory grid |
|---|---|
| `kgw_epoch100.csv` | 42 rows, including all four title conditions. For Figure 3 use `prefix_10`, `titles`, `titles_3`, `train_questions`, `held_out_questions`. |
| `kgw_oracle.csv` | 6 rows scoring the watermarked documents directly. |
| `kgw_history.csv` | 798 earlier-checkpoint rows. |
| `waterfall_open.csv` | 24 new rows: 12 conditions × two score statistics. |

KGW `acc_at_1` and `acc_at_5` give fractional credit under uniform tie-breaking.
`strict_greater_acc_at_*` also reports the optimistic rank convention. Empty
or single-token continuations receive no credit. `mean_correct_z` is CorrectQ
in KGW z-score units; the three margins use those same units, weighting tied
predictions by top-1 credit. Compare score trends within methods. Generation
diagnostics use unique token bigram recall, watermark-only bigram recall
(empty denominators excluded), normalized token length and MPNet cosine
similarity to the watermarked target.

```bash
# Capella: jobs, dependencies and transfer queue
squeue --me -o '%.18i %.48j %.10T %R'
dtqueue

# Local machine: substitute the exact printed path. Omit the include/exclude
# filters to retrieve the full backup, including final adapters.
rsync -av --include='/*.csv' --exclude='*' \
  jumo744h@dataport1.hpc.tu-dresden.de:/data/horse/ws/jumo744h-sourcetag-paper/REVISION/ ./paper-results/
```

ZIH references: [Datamover](https://compendium.hpc.tu-dresden.de/data_transfer/datamover/),
[Dataport](https://compendium.hpc.tu-dresden.de/data_transfer/dataport_nodes/),
[working filesystems](https://compendium.hpc.tu-dresden.de/data_lifecycle/working/),
[workspaces](https://compendium.hpc.tu-dresden.de/data_lifecycle/workspaces/),
[Slurm limits](https://compendium.hpc.tu-dresden.de/jobs_and_resources/slurm_limits/).
