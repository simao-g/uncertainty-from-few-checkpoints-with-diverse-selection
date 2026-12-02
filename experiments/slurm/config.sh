# Cluster settings for the SPTD runs (task 2.3 in docs/next_steps.md). This is the only file
# to edit; every script in this folder reads it. See README.md in this folder.

# Folder for everything the runs need or produce: the Python environment, the datasets, the
# results and the logs (about 8 GB in total). Use the group space, not home: home is limited
# to 10 GB. An SPTD_ROOT environment variable, if set, takes precedence.
SPTD_ROOT="${SPTD_ROOT:-/data/01/CHANGE_ME/sptd}"

# GPU type for the training runs: empty for any GPU, or "L40S" or "H100" to use only one type.
# The timing jobs (submit.sh timing) test both types.
SPTD_GPU_TYPE="${SPTD_GPU_TYPE:-}"
