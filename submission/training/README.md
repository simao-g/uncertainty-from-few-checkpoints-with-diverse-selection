# The code that produced `data/`

The notebook doesn't run this code: training the 18 runs took dozens of GPU-hours. The folders keep the layout the
scripts ran in, so their relative paths work as they did.

- `sptd_code/`: the authors' released SPTD code with our changes, which `technical_notes.md` (section 1) lists; the
  comments cite its Problems 1-6. `main.py` trains one run, and `requirements.txt` is its environment.
- `experiments/slurm/`: the scripts that set up the environment on the university's SLURM cluster, download the
  datasets and submit the runs. Its `README.md` explains each step. The cluster's address and shared disk are
  replaced by placeholders (`<cluster address>`, `/path/to/shared/disk`).
- `experiments/analysis/export_data.py`: converts each finished run's folder into its file in `data/`. From this
  folder: `PYTHONPATH=../src python experiments/analysis/export_data.py --results sptd_code/results --out ../data`.

The scripts also cover a second dataset of task 5.3, which the report leaves out because its runs didn't train
(`technical_notes.md`, section 6).
