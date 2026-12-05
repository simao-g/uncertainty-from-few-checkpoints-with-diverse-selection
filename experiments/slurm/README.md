# Cluster runs

These scripts run the training runs of [`docs/next_steps.md`](../../docs/next_steps.md): the 9 of Phase 3 (CIFAR-10, CIFAR-100 and SVHN), the 6 of Phase 5 (FashionMNIST and GTSRB) and the 6 of task 5.3 (Food-101 and Stanford Cars), with seeds 42, 43 and 44 each. All runs use the settings of the seed-42 run:
- 100 epochs of SGD: learning rate 0.01, halved every 25 epochs; momentum 0.9; weight decay 1e-4; batch size 128;
- the code's entropy term (0.01);
- a 10% validation split;
- test and validation predictions recorded every 50 mini-batches.

**The cluster:**
- **Login:** `ssh <username>@10.227.246.75`. The address is on the university network, so from outside you need the VPN.
- **Jobs:** partition `normal` with QoS `gpu_batch`, at most **12 hours** each (checked with `sacctmgr` in November 2026; the cluster's README says 16).
- **Per user:** **2 GPUs** in use and **10 jobs** submitted at once; no GPU-hour quota.
- **GPUs:** L40S and H100.
- **Resources:** a job gets 1 CPU and 1 GB of memory unless it asks for more; ours ask for 8 CPUs and 32 GB.
- **Disk:** home is limited to 10 GB, and all students share `/data/01`. So by default everything goes in your own folder there, `/data/01/<username>/sptd` (`SPTD_ROOT` in `config.sh`).

## 1. One-time setup (about 15 minutes)

1. **Copy the code to the cluster, from your computer.** The GitHub repository is private, so copying is simpler than cloning. The cluster has no `rsync`, so the code goes as a `tar` archive through `ssh`. From the repository root on your computer:

   ```bash
   tar --exclude=./sptd_code/datasets --exclude=./sptd_code/results --exclude=./sptd_code/wandb \
     --exclude=__pycache__ -czf - . | ssh <username>@10.227.246.75 'mkdir -p ~/SPTD_v2 && tar -xzf - -C ~/SPTD_v2'
   ```

   This sends about 1.5 MB, including the git history, so each job's log records the commit it ran. Run it again whenever the code changes; it overwrites the copied files.
2. **On the cluster** (the login node), from `~/SPTD_v2`, run `experiments/slurm/setup.sh`. It creates the Python environment in `$SPTD_ROOT/sptd_env` (about 5 GB) and downloads the seven datasets to `$SPTD_ROOT/datasets` (about 8 GB). Running it again only downloads what is missing, which is how the Phase 5 datasets and those of task 5.3 were added. To keep it running if the connection drops: `nohup experiments/slurm/setup.sh > ~/sptd_setup.log 2>&1 &`, then `tail -f ~/sptd_setup.log`.

PyTorch 2.0.0 needs **Python 3.8–3.11**, and `setup.sh` stops if `python3` is another version. In that case, look for a module (`module avail python`) and pass it with `SPTD_PYTHON=/path/to/python3.10 experiments/slurm/setup.sh`. Or install Miniconda next to the rest:

```bash
ROOT=/data/01/$USER/sptd   # the same folder as SPTD_ROOT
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

- **"fits in one job" everywhere:** go to step 3.
- **"TIGHT for one job" or "needs 2 jobs per run" for SVHN:** those runs will need a second job each. Submit as usual, and when an SVHN run stops at the time limit, submit it again; it continues where it stopped (section 4).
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

### Extra datasets (Phase 5)

FashionMNIST and GTSRB, 3 seeds each, with the same settings:

```bash
experiments/slurm/setup.sh          # once: downloads the two new datasets (the environment is already there)
experiments/slurm/submit.sh extra   # 6 runs
```

`submit.sh` checks that each dataset it submits is on disk, so run `setup.sh` again first if you set up before Phase 5.

torchvision downloads GTSRB only from `sid.erda.dk`, which refused connections in December 2026. If it fails, `setup.sh` falls back to `gtsrb_from_zenodo.py`. That script downloads the Zenodo copy (record 13741936, 320 MB, MD5 checked) and converts it to the layout torchvision reads. The Zenodo copy is the same images repackaged as PNGs. The conversion to PPM is lossless, and the result has the original counts: 39,209 training and 12,630 test images in 43 classes. To run only this step on a cluster where setup is already done:

```bash
/data/01/$USER/sptd/sptd_env/bin/python experiments/slurm/gtsrb_from_zenodo.py /data/01/$USER/sptd/datasets
```

If both sources fail, `setup.sh` says "GTSRB download FAILED from both sources" and still finishes the rest, and `submit.sh extra` refuses to start. Then either submit FashionMNIST alone (`submit.sh fashionmnist:42 fashionmnist:43 fashionmnist:44`), or convert GTSRB on a laptop with the command above (pointing at `sptd_code/datasets`) and copy `sptd_code/datasets/gtsrb` (560 MB) to the cluster with `tar | ssh`.

### Stanford Cars and Food-101 (task 5.3)

Food-101 and Stanford Cars, 3 seeds each, with the same settings. Their images are larger (224×224 crops of JPEGs), so the runs are slower, Food-101's by far: each of its 1,100 checkpoints is a forward pass over 32,825 test and validation images.

```bash
experiments/slurm/setup.sh               # once: downloads the two datasets (about 7 GB)
experiments/slurm/submit.sh timing-large # 2 timing jobs, about 1-3 hours (Food-101: 1 and 3 epochs)
```

**Read the timing first** (`tail -n 8 "$SPTD_ROOT"/logs/sptd-timing-large-*.out`). It gives the hours of a 100-epoch run and how many 12-hour jobs one needs. Set `SPTD_FOOD_JOBS` in `config.sh` to that number for Food-101 (2 by default), then submit the 6 runs:

```bash
experiments/slurm/submit.sh large        # 3 Food-101 runs x SPTD_FOOD_JOBS jobs, plus 3 Stanford Cars runs
```

With 2 jobs per Food-101 run, that is 9 jobs, so the queue must hold at most 1 other job (the limit is 10). **Each Food-101 run is a chain of jobs:** each job waits for the one before to end, then continues from its last finished epoch, and a job whose run has already finished exits at once. Nothing has to be resubmitted by hand unless a job fails for another reason (section 4). The order puts Food-101 seed 42 on one GPU while the other does the three Stanford Cars runs.

**Where the data comes from:**
- **Food-101:** its official server (ETH Zürich), through torchvision, which checks the archive's MD5. `setup.sh` extracts it in a temporary folder and moves it into place only once all 101,000 images are there, then deletes the archive.
- **Stanford Cars:** Stanford's server no longer has the files (404 when checked on 2026-12-04), and newer torchvision versions don't download it at all. `cars_from_wayback.py` takes the four original files from the Internet Archive's copy of that server (captured on 2022-12-12) and checks each against the MD5 torchvision 0.15 uses for the original. They match, so these are the original files, byte for byte. It also checks that every annotated image is there (8,144 training and 8,041 test images, 196 classes). To run only this step: `/data/01/$USER/sptd/sptd_env/bin/python experiments/slurm/cars_from_wayback.py /data/01/$USER/sptd/datasets`. If the cluster can't reach the Internet Archive, run it on a laptop (pointing at `sptd_code/datasets`) and copy `sptd_code/datasets/stanford_cars` (1.9 GB) with `tar | ssh`.

**Three things that differ from the other runs:**
- **The released code's split didn't work for Stanford Cars:** its training set kept all 8,144 images, and the validation set was those same images. This is fixed in `sptd_code/utils/datasets_utils.py` (Problem 7 in `docs/reproducibility_notes.md`), so the runs train on 7,329 images and validate on the other 815.
- **Model and augmentation:** for these two datasets the code uses torchvision's ResNet-18 (the ImageNet version, with a 7×7 first layer and max pooling, still trained from scratch) and much stronger augmentation (random crops, rotations, perspective, greyscale and posterize).
- **8 data-loading workers instead of 4** (`sptd_run` in `common.sh`), one per CPU the jobs ask for. This makes loading faster, and changes which random augmentation each image gets (each worker draws its own), as a different seed would; the setup is the same.

## 4. If a job stops

A job can stop because it hit the time limit, a node failed, or you cancelled it. Submit that run again:

```bash
experiments/slurm/submit.sh svhn:43
```

The run continues from its last finished epoch; the log says "Job was preempted, loading checkpoint". Since task 5.3, `main.py` writes that checkpoint to a temporary file and then renames it, so a job killed while saving leaves the previous one intact. (Runs from before that could fail to load it; then delete the run's folder and submit it again, and it starts over.) Submitting a run that has already finished does nothing: the job says so and exits.

## 5. Copy the results back

The analysis only needs each run's predictions, labels, softmax outputs and `config.json`, about 1.5 GB for the 9 runs before compression. From the repository root on your computer:

```bash
mkdir -p sptd_code/results
ssh <username>@10.227.246.75 'cd /data/01/<username>/sptd/results &&
  tar -czf - */preds_*_run0.pt */true_*.pt */softmax_*.pt */config.json' | tar -xzf - -C sptd_code/results/
```

Each run gets its own folder in `sptd_code/results/`, next to the old seed-42 run. To copy only the Phase 5 runs, replace each `*/` in the command with `{fashionmnist,gtsrb}_*/`; for the runs of task 5.3, with `{food,cars}_*/` (about 0.3 GB per Food-101 run and 20 MB per Stanford Cars run). **For task 5.3, copy them back only after the expectations for those runs are committed** (`docs/next_steps.md`, task 5.3).

## Files

| File | What it does |
|---|---|
| `config.sh` | Settings: `SPTD_ROOT` (default `/data/01/<username>/sptd`) and, optionally, `SPTD_GPU_TYPE` |
| `setup.sh` | One-time setup: Python environment and datasets |
| `submit.sh` | Submits the timing jobs (`timing`, `timing-large`), the 9 main runs (`all`), the 6 Phase 5 runs (`extra`), the 6 runs of task 5.3 (`large`), or chosen runs (`dataset:seed`) |
| `train.sh` | The job for one 100-epoch run, or for part of one (Food-101) |
| `timing.sh` | The timing job, for the datasets it is given |
| `cars_from_wayback.py` | Stanford Cars from the Internet Archive's copy of the original files, MD5 checked (task 5.3) |
| `gtsrb_from_zenodo.py` | GTSRB from a Zenodo copy, when torchvision's source is down (Phase 5) |
| `common.sh` | Paths, the GPU check, and the exact `main.py` command shared by the jobs |
| `requirements_cluster.txt` | The environment: `sptd_code/requirements.txt` with the CUDA 11.8 build of the same PyTorch |
| `treino2.sh` | The job of the original seed-42 run; not used for the new runs |

**Disk use in `SPTD_ROOT`:**
- the environment, about 5 GB;
- the datasets, about 8 GB: 5 GB for Food-101, 2 GB for Stanford Cars and 1 GB for the rest. Setting up the first two needs about twice that while their archives are extracted;
- the results, about 2.3 GB for the first 9 runs (about 0.2 GB per CIFAR run and 0.4 GB per SVHN run), and about 0.4 GB per Food-101 run; up to twice that while a run is training.
