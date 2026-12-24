#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Stefano Campanella
# SPDX-License-Identifier: Apache-2.0

#SBATCH --job-name=train
#SBATCH --account=IscrC_GNNOCEAN
#SBATCH --partition=boost_usr_prod
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
# No --gpu-bind: JAX takes the GPU of the process's local number, so every process must see the node's four.
#SBATCH --gres=gpu:4
#SBATCH --mem=490000M
# SIGTERM to the training processes 2 minutes before the time limit: they save a checkpoint at the next step all agree on
# and exit with status 75; resume with --continue.
#SBATCH --signal=TERM@120
# After a node failure Slurm would run the same command again, which without --continue deletes the checkpoints.
#SBATCH --no-requeue

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: sbatch clusters/leonardo/slurm/train.slurm [--env-file FILE] [options] CONFIG_NAME OUTPUT_NAME TRAIN_CKPT_NAME

Train on whole nodes, one process per GPU, or evaluate a model with --evaluate (one process, one node). Submit from the project directory; sbatch options before the
script path override the resources: --nodes=N, --time=..., and for tests --qos=boost_qos_dbg (at most 30 minutes, 8
nodes and 2 jobs, with priority).
  --env-file FILE   Bash environment (default: PROJECT_DIR/clusters/leonardo/.env)
Other arguments are forwarded to scripts/train.sh; see its --help. Give each run its own --tb-dir: without it all runs
log to DATA_ROOT/tensorboard.
The output of all processes, each line with its process number, goes to PROJECT_DIR/logs/training/JOB_ID.log.
Two minutes before the time limit the run saves a checkpoint and exits with status 75 (resume with --continue).
EOF
}

fail() {
    printf 'Leonardo train.slurm: %s\n' "$*" >&2
    exit 1
}

# sbatch runs a copy of this script: find the project from the submit directory.
PROJECT_DIR=${SLURM_SUBMIT_DIR:-$PWD}
ENV_FILE=$PROJECT_DIR/clusters/leonardo/.env
case "${1:-}" in
    --help)
        usage
        exit 0
        ;;
    --env-file)
        [[ -n ${2:-} ]] || fail 'missing value for --env-file'
        ENV_FILE=$2
        shift 2
        ;;
esac
[[ -x $PROJECT_DIR/scripts/train.sh ]] \
    || fail "$PROJECT_DIR/scripts/train.sh not found; submit from the project directory"
[[ -f $ENV_FILE && -r $ENV_FILE ]] || fail "environment file is not readable: $ENV_FILE"
set -a
# shellcheck source=/dev/null
source "$ENV_FILE"
set +a

mkdir -p "$PROJECT_DIR/logs/training"
# srun does not inherit --cpus-per-task from sbatch (Slurm >= 22.05): without it each task gets one core.
export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-8}
# moby-dick evaluate is not parallel: several processes would share a GPU and write the same store.
STEP_SIZE=()
for ARGUMENT in "$@"; do
    [[ $ARGUMENT != --evaluate ]] || STEP_SIZE=(--nodes=1 --ntasks=1)
done
exec srun ${STEP_SIZE[@]+"${STEP_SIZE[@]}"} --kill-on-bad-exit=1 --label --output="$PROJECT_DIR/logs/training/%j.log" \
    "$PROJECT_DIR/scripts/train.sh" --project-dir "$PROJECT_DIR" "$@"
