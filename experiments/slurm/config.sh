# Cluster settings for the SPTD runs (task 2.3 in docs/next_steps.md). Every script in this
# folder reads this file. See README.md in this folder.

# Folder for everything the runs need or produce: the Python environment, the datasets, the
# results and the logs (about 8 GB in total). It must be outside home, which is limited to
# 10 GB. All students share /data/01, so by default each user gets their own folder there.
# An SPTD_ROOT environment variable, if set, takes precedence.
SPTD_ROOT="${SPTD_ROOT:-/data/01/${USER:-$(id -un)}/sptd}"

# GPU type for the training runs: empty for any GPU, or "L40S" or "H100" to use only one type.
# The timing jobs (submit.sh timing) test both types.
SPTD_GPU_TYPE="${SPTD_GPU_TYPE:-}"
