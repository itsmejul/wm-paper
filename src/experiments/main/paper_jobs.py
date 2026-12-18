"""Independent Slurm graph and restartable workers for the SourceTag paper revision."""
import argparse
import csv
from dataclasses import dataclass, replace
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from src.data_creation.create_kgw_corpus import REFIT, shards
from src.util.experiment_profile import PROMPT_TYPES, QWEN_SIZES, SAMPLE_TYPES
from src.util.filereader import REPO_ROOT, write_path_file_atomic
from src.util.scalability_inputs import read


MODELS = ("llama",) if REFIT else ("llama", "qwen")
MODULE = "src.experiments.main.paper_jobs"


@dataclass(frozen=True)
class Job:
    name: str
    module: str
    args: tuple
    outputs: tuple
    needs: tuple = ()
    experiment: bool = False
    size: int = 0
    array: tuple = ()
    followups: tuple = ()

    def stages(self):
        return (self, *self.followups)

    def instance(self, index):
        if not self.array:
            return self
        start, end = self.array[index]
        return Job(f"{self.name}-{index}", self.module, self.args + ("--shard", str(start), str(end)),
                   (self.outputs[0] + f"/shards/{start}-{end}",))


def graph(max_size):
    dependencies = {}
    corpus = "src.data_creation.create_kgw_corpus"
    for model in MODELS:
        for task in (() if REFIT else SAMPLE_TYPES[1:]):
            yield Job(f"open-{model}-{task}", "src.experiments.main.paper_open", (model, task),
                      (f"results/paper_open/{model}/{task}",
                       f"lora_adapters/paper_open/{model}/{task}/1000/32/100/lora_adapter"),
                      experiment=True)
        name = f"{model}-validation"
        yield Job(name, corpus, ("--profile", model, "--held-out"), (f"data/t_ws/kgw/{model}/heldout",))
        dependencies[model] = [name]

    previous = 0
    for n in QWEN_SIZES:
        if n > max_size:
            break
        layer = tuple((a, b) for a, b in shards(n) if a >= previous)
        previous = n
        for model in MODELS:
            name = f"{model}-{n}-wm"
            yield Job(name, corpus, ("--profile", model), (f"data/t_ws/kgw/{model}",),
                      size=n, array=layer)
            dependencies[model].append(name)
        for model in MODELS:
            for number, task in enumerate(SAMPLE_TYPES, 1):
                prefix = f"{model}-{n}-t{number}"
                module = "src.experiments.main.kgw_pipeline"
                args = ("--profile", model, "--size", str(n), "--task", task)
                result = f"results/kgw/{model}/experiment{number}"
                run = f"kgw/{model}/{task}/{n}/32"
                stages = []
                for phase in (("final", "history") if n <= 1000 else ("final",)):
                    history = phase == "history"
                    train = f"{prefix}-{phase}"
                    epochs = range(5, 100, 5) if history else [100]
                    paths = tuple(f"{result}/{p}/{n}/32/{e}" for p in PROMPT_TYPES[task] for e in epochs)
                    extra = () if history else (f"training_metadata/{run}", f"lora_adapters/{run}/100/lora_adapter")
                    stages.append(Job(train, module, ("train-generate", *args, "--phase", phase),
                                      paths + extra, experiment=True, size=n))
                    summary = "history.csv" if history else "summary.csv"
                    if number == 1 and not history:
                        paths += (f"{result}/kgw_oracle/{n}/32/0",)
                    stages.append(Job(f"{train}-score", module, ("verify", *args, "--phase", phase),
                                      paths + (f"{result}/{n}/32/{summary}",), size=n))
                yield replace(stages[0], needs=tuple(dependencies[model]), followups=tuple(stages[1:]))


def sync(paths, destination):
    """Datamover runs on another host: both paths must be absolute shared paths."""
    existing = [p for p in paths if (REPO_ROOT / p).exists()]
    sources = [f"{REPO_ROOT}/./{p}" for p in existing]
    if not sources:
        return False
    commands = (["rsync"], ["rsync"]) if os.environ.get("HOREKA_PARTITION") else (
        ["dtrsync", "--blocking"], ["dtrsync", "--blocking"], ["rsync"])
    for command in commands:
        try:
            subprocess.run([*command, "-aR", "--exclude=.*", *sources, f"{destination}/"],
                           check=True, timeout=900)
            if all((destination / p).exists() for p in existing):
                return True
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"Transfer failed ({command[0]}): {exc}", file=sys.stderr, flush=True)
    return False


def collect(destination):
    """Refresh tables after each transfer, without waiting on any other result."""
    tables = (("kgw_epoch100", "kgw/*/experiment*/*/32/summary.csv"),
              ("kgw_oracle", "kgw/*/experiment1/*/32/summary.csv"),
              ("kgw_history", "kgw/*/experiment*/*/32/history.csv"),
              ("waterfall_open", "paper_open/*/*/summary.csv"))
    with (destination / ".tables.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name, pattern in tables:
            rows = []
            for path in sorted((destination / "results").glob(pattern)):
                with path.open(newline="") as stream:
                    rows.extend(row for row in csv.DictReader(stream)
                                if (name == "kgw_oracle") == (row["prompt_type"] == "kgw_oracle"))
            if rows:
                tmp = destination / f".{name}.tmp"
                with tmp.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                tmp.replace(destination / f"{name}.csv")


def finished(stage, state, destination):
    marker = state / f"{stage.name}.json"
    if not marker.is_file():
        return False
    if not all((REPO_ROOT / p).exists() for p in read(marker)["outputs"]):
        raise RuntimeError(f"Missing outputs recorded by {marker}")
    synced = marker.with_suffix(".synced")
    return (synced.is_file() and synced.read_text() == str(destination)
            and (destination / marker.relative_to(REPO_ROOT)).is_file())


def worker(job, state, destination):
    # Older Slurm releases may omit SLURM_JOB_END_TIME from the batch environment.
    hours = 48 if os.environ.get("HOREKA_PARTITION") else (144 if job.size > 1000 else 40)
    end = int(os.environ.get("SLURM_JOB_END_TIME", 0)) or time.time() + 3600 * hours
    if job.array:
        job = job.instance(int(os.environ["SLURM_ARRAY_TASK_ID"]))
    # All stages share one allocation deadline. Separate processes release GPU
    # memory and isolate Unsloth from the watermarking Torch/CUDA version.
    for stage in job.stages():
        if not finished(stage, state, destination):
            run_stage(stage, state, destination, end)


def run_stage(job, state, destination, end):
    marker = state / f"{job.name}.json"
    log = f"job_outputs/slurm-{os.environ['SLURM_JOB_NAME']}-{os.environ['SLURM_JOB_ID']}"
    paths = (*job.outputs, f"{log}.out", f"{log}.err")
    if not marker.is_file():
        env = os.environ.copy()
        venv = env["EXPERIMENT_VENV_DIR" if job.experiment else "KGW_VENV_DIR"]
        env.update(VIRTUAL_ENV=venv, RUN_VENV_DIR=venv, PATH=f"{venv}/bin:{env['PATH']}")
        command = [f"{venv}/bin/python", "-m", job.module, *job.args]
        print(f"Starting {job.name} with {venv}", flush=True)
        for attempt in range(2):
            # Preserve the same Slurm ID and dependency edges across time limits.
            timeout = max(1, end - time.time() - 600)
            process = subprocess.Popen(command, start_new_session=True, env=env)
            try:
                status = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                if int(os.environ.get("SLURM_RESTART_COUNT", 0)) < 5:
                    task_id = (f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ['SLURM_ARRAY_TASK_ID']}"
                               if "SLURM_ARRAY_JOB_ID" in os.environ else os.environ["SLURM_JOB_ID"])
                    subprocess.run(["scontrol", "requeue", task_id], check=True)
                raise SystemExit(124)
            if status == 0:
                break
            print(f"Attempt {attempt + 1} failed: {status}", flush=True)
        if status:
            sync(paths, destination)
            raise SystemExit(status)
        for p in job.outputs:
            if not (REPO_ROOT / p).exists():
                raise FileNotFoundError(p)
        write_path_file_atomic([str(state)], marker.name,
                               dict(job=job.name, job_id=os.environ["SLURM_JOB_ID"],
                                    outputs=job.outputs, command=command))
    # A transfer outage should never invalidate a trained model or block scoring.
    if sync(paths, destination) and sync([str(marker.relative_to(REPO_ROOT))], destination):
        if job.name.endswith("-score") or job.name.startswith("open-"):
            collect(destination)
        marker.with_suffix(".synced").write_text(str(destination))
    else:
        print(f"UNSYNCED {job.name}: rerun the submitter to retry the transfer", file=sys.stderr)


def submit(max_size, state, destination, dry_run):
    partition = os.environ.get("HOREKA_PARTITION")
    launcher = "scripts/launch_horeka.sh" if partition else "scripts/launch_capella.sh"
    active = {}
    remaining = 100
    if not dry_run:
        query = ["squeue", "--me", "-h", "-o", "%F|%j"]
        if partition:
            query.append("--array")  # Each element counts towards KIT's MaxSubmitJobs.
        for row in subprocess.check_output(query, text=True).splitlines():
            job_id, name = row.strip().split("|", 1)
            active[name] = job_id
            remaining -= 1
    ids = {}
    setup = os.environ.get("PAPER_SETUP_JOB")
    # Submit smaller configurations before optional larger sizes.
    for job in graph(max_size):
        name = f"st-{state.name}-{job.name}"
        if name in active:
            ids[job.name] = active[name]
            print("Already queued:", name, active[name])
            continue
        missing = []
        for i in range(len(job.array) or 1):
            if not dry_run and all(finished(s, state, destination) for s in job.instance(i).stages()):
                continue
            missing.append(i)
        if not missing:
            continue
        if partition and not dry_run:
            remaining -= len(missing)
            if remaining < 0:
                raise SystemExit("HoreKa submission limit reached. Earlier jobs remain queued; "
                                 "rerun the same command after jobs finish to submit remaining work.")
        deps = [ids[parent] for parent in job.needs if parent in ids]
        if (job.experiment or partition) and setup:
            deps.append(setup)
        priority = QWEN_SIZES.index(job.size) + 1 if job.size else 0
        options = ["sbatch", "--parsable", "--requeue", "--kill-on-invalid-dep=yes",
                   f"--partition={partition}" if partition else "--licenses=cat,horse", f"--job-name={name}",
                   f"--nice={priority * 100}"]
        if job.size > 1000:
            # Submit now, but leave the first allocation window for the paper grid.
            delay = {5000: 12, 10000: 24, 50000: 48}[job.size]
            options.append(f"--begin=now+{delay}hours")
            if not partition:
                options.append("--time=6-00:00:00")
        if job.array:
            options.append("--array=" + ",".join(map(str, missing)) + "%2")
        if deps:
            options.append("--dependency=afterok:" + ":".join(deps))
        command = [*options, launcher, MODULE, "--worker", job.name,
                   "--state", str(state), "--destination", str(destination)]
        if dry_run:
            ids[job.name] = str(len(ids) + 1)
            print(ids[job.name], *command)
        else:
            env = os.environ.copy()
            env["RUN_VENV_DIR"] = env["EXPERIMENT_VENV_DIR" if job.experiment else "KGW_VENV_DIR"]
            value = subprocess.check_output(command, text=True, env=env).strip().split(";")[0]
            if not value.isdecimal():
                raise RuntimeError(f"Unexpected sbatch response: {value!r}")
            ids[job.name] = value
            with (state / "jobs.tsv").open("a") as stream:
                print(value, name, ",".join(deps), sep="\t", file=stream)
            print(value, name, "after", deps, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker")
    parser.add_argument("--max-size", type=int, choices=QWEN_SIZES[2:], default=5000)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker(next(j for j in graph(50000) if j.name == args.worker), args.state, args.destination)
    else:
        submit(args.max_size, args.state, args.destination, args.dry_run)
