#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Stefano Campanella
# SPDX-License-Identifier: Apache-2.0

#SBATCH --job-name=data
#SBATCH --account=IscrC_GNNOCEAN
#SBATCH --partition=lrd_all_serial
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30800M

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: sbatch clusters/leonardo/slurm/data.slurm [--env-file FILE] COMMAND [ARGUMENTS...]

Run a moby-dick command that prepares the data (download, compute-mask, ...). The default resources are the serial
partition's largest (4 cores, 30800 MB, 4 hours, free of charge), the only nodes with both internet access and more than
10 minutes of CPU time: run `download` there, with settings that fit, e.g. --set num_workers=4 --set io_threads=32.
The other commands read local files and are faster on a whole node of the CPU partition, with an account that has hours
there (and num_workers up to the number of cores):
  sbatch --partition=dcgp_usr_prod --account=ACCOUNT --cpus-per-task=112 --mem=490000M \
    clusters/leonardo/slurm/data.slurm ...
make-ocean-mesh runs there too, in the mesh image, with a data directory holding mask and geometry/ne_10m_coastline:
  APPTAINER_IMAGE=$PWD/moby-dick-mesh.sif sbatch ... clusters/leonardo/slurm/data.slurm --data-dir DIR \
    make-ocean-mesh configs/mesh/uniform_120km.toml DIR/geometry/uniform_120km.zarr
  --env-file FILE   Bash environment (default: PROJECT_DIR/clusters/leonardo/.env), providing APPTAINER_IMAGE and
                    APPTAINERENV_PYTHONPATH
Other arguments are forwarded to scripts/data.sh (submit from the project directory); see its --help.
EOF
}

fail() {
    printf 'Leonardo data.slurm: %s\n' "$*" >&2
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
[[ -x $PROJECT_DIR/scripts/data.sh ]] || fail "$PROJECT_DIR/scripts/data.sh not found; submit from the project directory"
[[ -f $ENV_FILE && -r $ENV_FILE ]] || fail "environment file is not readable: $ENV_FILE"
set -a
# shellcheck source=/dev/null
source "$ENV_FILE"
set +a

printf 'Job %s on %s: %s CPUs\n' "${SLURM_JOB_ID:-}" "$(hostname)" "${SLURM_CPUS_PER_TASK:-?}"
exec "$PROJECT_DIR/scripts/data.sh" "$@"
