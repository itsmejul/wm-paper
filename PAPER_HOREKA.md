# SourceTag on KIT HoreKa 2 (x86)

Use the [KIT login username](https://docs.nhr.kit.edu/usage/login/) shown in
FeLS. From your laptop:

```bash
ssh YOUR_KIT_USERNAME@hk2-x86.scc.kit.edu
```

On the login node, create a private workspace once. `ws_find` is also how
to locate it on future logins.

```bash
umask 077
ws_allocate sourcetag 60
cd "$(ws_find sourcetag)"
python3.12 --version
git lfs version
sacctmgr show associations user="$USER" -n -P format=Account
```

If Git LFS is unavailable, install it before checkout (x86 only):

```bash
mkdir -p "$HOME/.local/bin"
curl -fL https://github.com/git-lfs/git-lfs/releases/download/v3.6.1/git-lfs-linux-amd64-v3.6.1.tar.gz -o git-lfs.tar.gz
tar -xzf git-lfs.tar.gz git-lfs-3.6.1/git-lfs
install -m 755 git-lfs-3.6.1/git-lfs "$HOME/.local/bin/git-lfs"
export PATH="$HOME/.local/bin:$PATH"
git lfs version
```

For private repository access, use an authorized GitHub SSH key. If needed,
create a dedicated one and add **only the public key** at
<https://github.com/settings/keys>:

```bash
mkdir -p ~/.ssh
ssh-keygen -t ed25519 -f ~/.ssh/sourcetag_github -C "HoreKa SourceTag"
cat ~/.ssh/sourcetag_github.pub
```

After adding the key:

```bash
eval "$(ssh-agent -s)"
ssh-add ~/.ssh/sourcetag_github
git clone --filter=blob:none --single-branch --no-checkout -b capella-kgw-oracle \
  git@github.com:itsmejul/wm-paper.git wm-paper
cd wm-paper
git lfs install --local
git sparse-checkout set --no-cone '/*' '!/*/' '/scripts/' '/src/'
git checkout capella-kgw-oracle
python3.12 -m src.experiments.main.paper_prepare
```

Preparation fetches the exact LFS dataset, watermark configurations, keys,
prompt files, archived positives and, when needed, both Waterfall corpora.
It is safe to repeat. If you have original epoch-100 adapters available,
set `WATERFALL_ROOT` to a directory containing `lora_adapters/{llama-on-llama,qwen-on-qwen}`
before preparation and submission. Otherwise the four Waterfall adapters
are retrained in their respective jobs.

Authenticate once with a Hugging Face read token approved for
`meta-llama/Llama-3.1-8B-Instruct`. Decline adding it as a Git credential.

```bash
export HF_HOME="$PWD/.cache/huggingface"
python3.12 -m venv .venv-kgw
.venv-kgw/bin/python -m pip install -U pip huggingface_hub
.venv-kgw/bin/hf auth login
.venv-kgw/bin/hf auth whoami
```

Choose a Slurm account if necessary (`export SBATCH_ACCOUNT=your_project`).
Default GPU partition is `gpu-h100`; `export HOREKA_PARTITION=gpu-h200`
selects the other x86 4-GPU partition. Use a single partition throughout.

```bash
cd "$(ws_find sourcetag)/wm-paper"
bash scripts/submit/submit_paper_horeka.sh 1000
```

Wait for `Submitted. Ledger:` before disconnecting. A CPU job installs
the two environments and caches model snapshots. A GPU job checks both
environments before releasing any paper jobs. Compute nodes must reach
PyPI and Hugging Face for the initial installation. If that is unavailable,
use `bash scripts/submit/horeka_setup.sh` from an authorized network-enabled
environment on the same x86 filesystem, then rerun the submitter. Successful
downloads are cached. The helper uses the shared graph documented in
`PAPER_CAPELLA.md`, with the KIT 48-hour GPU limit and direct rsync to
`$HOME/sourcetag-results/<git-revision>` instead of Dresden transfers.

The required grid needs 32 slots on first submission: two setup/check jobs,
eight watermarking jobs, four Waterfall jobs and 18 KGW jobs. Each KGW job
trains, generates, verifies and syncs epoch 100 before processing earlier
checkpoints in the same GPU allocation. KIT limits each association to 100
pending/running jobs. Initial submissions through `5000` or `10000` need
46 or 62 slots respectively. For `50000`, finish the `10000` wave first,
then rerun with `50000` for 86 additional tasks.
These sizes retain 12/24/48-hour start delays from their submission times.
Keep the same checkout and revision during the run. Rerunning the same
command resumes incomplete stages.

```bash
cd "$(ws_find sourcetag)/wm-paper"
squeue --me -o '%.18i %.48j %.10T %R'
sacct -X -S today -o JobID,JobName%50,State,Elapsed,ExitCode
ls -lt job_outputs/ | head
ls -lh "$HOME/sourcetag-results/$(git rev-parse --short=10 HEAD)/"
ws_list
```

From your laptop, download just the consolidated CSVs:

```bash
rsync -av --partial --include='*/' --include='*.csv' --exclude='*' \
  YOUR_KIT_USERNAME@hk2-x86.scc.kit.edu:sourcetag-results/ ./horeka-results/
```

For the full synced results including final adapters, remove all three
include/exclude options. The workspace holds intermediate adapters and
optimizer states; it expires. Near expiry use `ws_extend sourcetag 60`.

KIT references: [workspaces](https://docs.nhr.kit.edu/usage/storage/workspaces/),
[Slurm](https://docs.nhr.kit.edu/usage/slurm/), [data transfer](https://docs.nhr.kit.edu/usage/datatransfer/),
[Python](https://docs.nhr.kit.edu/software/python/).
