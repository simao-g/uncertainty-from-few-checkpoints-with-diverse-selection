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

# Jobs per Food-101 run (task 5.3). A Food-101 run may take longer than the 12-hour job limit, so
# submit.sh chains this many jobs for each one: each starts when the one before ends and continues
# from its last finished epoch, and a job that finds its run finished exits at once. Set it from
# the estimate of the timing jobs (submit.sh timing-large).
SPTD_FOOD_JOBS="${SPTD_FOOD_JOBS:-2}"
