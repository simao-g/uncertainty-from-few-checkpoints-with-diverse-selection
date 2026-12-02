# Cluster runs

These scripts run the 9 training runs of Phase 3 in [`docs/next_steps.md`](../../docs/next_steps.md): CIFAR-10, CIFAR-100 and SVHN, with seeds 42, 43 and 44 each. All runs use the settings of the seed-42 run:
- 100 epochs of SGD: learning rate 0.01, halved every 25 epochs; momentum 0.9; weight decay 1e-4; batch size 128;
- the code's entropy term (0.01);
- a 10% validation split;
- test and validation predictions recorded every 50 mini-batches.

**Cluster limits** (checked with `sacctmgr`, November 2026):
- Jobs run in partition `normal` with QoS `gpu_batch`, for at most **12 hours** each.
- Each user can have **2 GPUs** in use and **10 jobs** submitted at once.
- There's no GPU-hour quota.
- The GPUs are L40S and H100.
- Home is limited to 10 GB, so everything goes in one folder in the group space, `SPTD_ROOT`.

## 1. One-time setup (login node, about 15 minutes)

1. Get the repository on the cluster, at the version you want to run (`git clone` or `git pull`). Each job records the commit it ran in its log.
2. In `experiments/slurm/config.sh`, set `SPTD_ROOT` to a folder in the group space, for example `/data/01/<group>/sptd`. `ls /data/01` shows the group folders.
3. Run `experiments/slurm/setup.sh`. It creates the Python environment in `$SPTD_ROOT/sptd_env` (about 5 GB) and downloads the three datasets to `$SPTD_ROOT/datasets` (about 0.6 GB).

PyTorch 2.0.0 needs **Python 3.8–3.11**, and `setup.sh` stops if `python3` is another version. In that case, look for a module (`module avail python`) and pass it with `SPTD_PYTHON=/path/to/python3.10 experiments/slurm/setup.sh`. Or install Miniconda in the group space:

```bash
ROOT=/data/01/<group>/sptd   # the same folder as SPTD_ROOT
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p "$ROOT/miniconda3"
"$ROOT/miniconda3/bin/conda" create -y -p "$ROOT/py310" python=3.10
SPTD_PYTHON="$ROOT/py310/bin/python" experiments/slurm/setup.sh
```

## 2. Timing check (about 1 hour)

```bash
experiments/slurm/submit.sh timing
```

This submits two short jobs, one on an L40S and one on an H100. Each job:
1. checks that PyTorch runs on that GPU;
2. times 1-epoch and 3-epoch runs of SVHN and CIFAR-10;
3. prints the estimated time of a 100-epoch run.

When both have finished (`squeue -u $USER` no longer lists them), read the end of their logs:

```bash
tail -n 8 "$SPTD_ROOT"/logs/sptd-timing-*.out
```

- **"fits" everywhere:** go to step 3.
- **"TIGHT" or "TOO LONG" for SVHN:** those runs will need a second job each. Submit as usual, and when an SVHN run stops at the time limit, submit it again; it continues where it stopped (section 4).
- **A job fails its GPU check** ("GPU check" in the log): set `SPTD_GPU_TYPE` in `config.sh` to the GPU type that worked, so all runs use that type.

## 3. Submit the runs

```bash
experiments/slurm/submit.sh all
```

This submits the 9 runs, seed 42 of every dataset first. They run 2 at a time; the timing jobs print the total time. To follow them:

```bash
squeue -u $USER                       # PD = waiting, R = running
tail -c 300 "$SPTD_ROOT"/logs/sptd-svhn-s42-*.out | tr '\r' '\n' | tail -n 2   # progress of one run
```

Each run writes its results to its own folder in `$SPTD_ROOT/results/`, for example:

```
cifar10_nntd_seed42_epsiloninf_ep100_lr0.01_wd0.0001_mom0.9_bs128_sched25x0.5_ent0.01_val0.1_ckpt50_v3/
```

A run has finished when its folder contains `config.json`. W&B runs offline; its logs are in `$SPTD_ROOT/results/wandb/`. To upload them later, run `wandb sync` on those folders (this needs a W&B login).

## 4. If a job stops

A job can stop because it hit the time limit, a node failed, or you cancelled it. Submit that run again:

```bash
experiments/slurm/submit.sh svhn:43
```

The run continues from its last finished epoch; the log says "Job was preempted, loading checkpoint". If the job was killed while it was saving that checkpoint, loading it fails. In that case, delete the run's folder and submit it again; it starts over. Submitting a run that has already finished doesn't retrain it: it only evaluates the saved model again.

## 5. Copy the results back

The analysis only needs each run's predictions, labels, softmax outputs and `config.json`, about 1.5 GB for the 9 runs. From the repository root on your computer:

```bash
rsync -av --prune-empty-dirs --include='*/' --include='preds_*_run0.pt' --include='true_*.pt' \
  --include='softmax_*.pt' --include='config.json' --exclude='*' \
  <user>@<cluster>:<SPTD_ROOT>/results/ sptd_code/results/
```

## Files

| File | What it does |
|---|---|
| `config.sh` | The only file to edit: `SPTD_ROOT`, and optionally `SPTD_GPU_TYPE` |
| `setup.sh` | One-time setup: Python environment and datasets |
| `submit.sh` | Submits the timing jobs, all 9 runs, or chosen runs (`dataset:seed`) |
| `train.sh` | The job for one 100-epoch run |
| `timing.sh` | The timing job |
| `common.sh` | Paths, the GPU check, and the exact `main.py` command shared by the jobs |
| `requirements_cluster.txt` | The environment: `sptd_code/requirements.txt` with the CUDA 11.8 build of the same PyTorch |
| `treino2.sh` | The job of the original seed-42 run; not used for the new runs |

**Disk use in `SPTD_ROOT`:**
- the environment, about 5 GB;
- the datasets, about 0.6 GB;
- the results, about 2.3 GB in total: about 0.2 GB per CIFAR run and 0.4 GB per SVHN run, and up to twice that while a run is training.
