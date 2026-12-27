#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Stefano Campanella
# SPDX-License-Identifier: Apache-2.0

#SBATCH --job-name=build
#SBATCH --account=IscrC_GNNOCEAN
#SBATCH --partition=lrd_all_serial
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30800M
#SBATCH --gres=tmpfs:200G

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: sbatch clusters/leonardo/slurm/build.slurm IMAGE RECIPE

Build the Apptainer image IMAGE from RECIPE (submit from the project directory: recipes copy its files), e.g.
  spack env create --dir spack-env spack.yaml
  spack -e spack-env containerize > moby-dick.def
  sbatch clusters/leonardo/slurm/build.slurm moby-dick.sif moby-dick.def
  sbatch clusters/leonardo/slurm/build.slurm moby-dick-mesh.sif containers/mesh.def

Images are built on the serial partition only: login nodes allow no user namespaces, which Apptainer without root needs,
and 10 minutes of CPU time; compute nodes have no internet access. Apptainer must be on PATH: install it with its
install-unprivileged.sh (https://apptainer.org/docs/admin/main/installation.html). The layers downloaded are kept in
APPTAINER_CACHEDIR (default: $SCRATCH/.apptainer). An existing IMAGE is not replaced.
EOF
}

fail() {
    printf 'Leonardo build.slurm: %s\n' "$*" >&2
    exit 1
}

if [[ ${1:-} == --help ]]; then
    usage
    exit 0
fi
[[ $# == 2 ]] || { usage >&2; exit 1; }
[[ ! -e $1 ]] || fail "$1 exists: move it away first (running jobs may use it)"
[[ -f $2 ]] || fail "no recipe $2; submit from the project directory"

export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$SCRATCH/.apptainer}
# The local disk of the job (gres/tmpfs): images unpack to tens of GB, in many small files.
export APPTAINER_TMPDIR=${TMPDIR:-/tmp}
exec apptainer build "$1" "$2"
