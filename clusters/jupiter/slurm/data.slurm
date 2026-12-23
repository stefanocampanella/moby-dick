#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Stefano Campanella
# SPDX-License-Identifier: Apache-2.0

#SBATCH --job-name=data
#SBATCH --account=e-dev-2026d09-119
#SBATCH --partition=booster
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=288

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: sbatch clusters/jupiter/slurm/data.slurm [--env-file FILE] COMMAND [ARGUMENTS...]
       bash clusters/jupiter/slurm/data.slurm [--env-file FILE] COMMAND [ARGUMENTS...]

Run a moby-dick command that prepares the data (download, compute-mask, ...) on a compute node, using all of its CPUs
(no GPUs). Compute nodes have no internet access: run `download` from S3 on a login node, with bash instead of sbatch
(and fewer threads, e.g. --set num_workers=8 --set io_threads=16); so too the small compute-mask.
  --env-file FILE   Bash environment (default: PROJECT_DIR/clusters/jupiter/.env), providing APPTAINER_IMAGE and
                    APPTAINERENV_PYTHONPATH
Other arguments are forwarded to scripts/data.sh (submit from the project directory); see its --help.
For short tests, add --reservation=develbooster before the script path.
EOF
}

fail() {
    printf 'Jupiter data.slurm: %s\n' "$*" >&2
    exit 1
}

# sbatch runs a copy of this script: find the project from the submit directory.
PROJECT_DIR=${SLURM_SUBMIT_DIR:-$PWD}
ENV_FILE=$PROJECT_DIR/clusters/jupiter/.env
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
[[ -x $PROJECT_DIR/scripts/data.sh ]] || fail "$PROJECT_DIR/scripts/data.sh not found; submit from the project directory"
[[ -f $ENV_FILE && -r $ENV_FILE ]] || fail "environment file is not readable: $ENV_FILE"
set -a
# shellcheck source=/dev/null
source "$ENV_FILE"
set +a

printf 'Job %s on %s: %s CPUs\n' "${SLURM_JOB_ID:-}" "$(hostname)" "${SLURM_CPUS_PER_TASK:-?}"
exec "$PROJECT_DIR/scripts/data.sh" "$@"
