#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Stefano Campanella
# SPDX-License-Identifier: Apache-2.0

# Train configs/training/demo_5000.toml on anomalies and on raw fields, once per precision and seed, then write the
# errors of each model over the validation days (moby-dick evaluate, a job of one task that waits for the training).
# Only the training store and the scales of its inputs change: the residuals of both are normalized by the daily changes
# of the anomalies, so that the two losses measure the same errors. bfloat16 may not resolve the daily changes of raw
# fields, which float32 does: comparing the two precisions tells rounding from the representation.
# Usage: clusters/jupiter/slurm/representation_study.sh [--account A] [--env-file F] [--nodes N] [--time HH:MM:SS]
#          STUDY_NAME SEEDS PRECISIONS [train options]
#   e.g. clusters/jupiter/slurm/representation_study.sh anomalies_vs_raw 42,43 bfloat16 \
#          --set graph.path=geometry/uniform_50km.zarr --set model.gnn_msg_steps=16
# The environment file (default clusters/jupiter/.env) names the two stores: DATASET and SCALES (anomalies), RAW_DATASET
# and RAW_SCALES (make-training-store with --set 'anomalies=[]').
# Models and errors: OUTPUT_DIR/STUDY_NAME_CASE and OUTPUT_DIR/STUDY_NAME_CASE.errors.zarr.
set -euo pipefail
PROJECT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
ACCOUNT=training2647
SITE_ENV="$PROJECT_DIR/clusters/jupiter/.env"
NODES=8
TIME=03:00:00
while [[ ${1:-} == --* ]]; do
    case "$1" in
        --account) ACCOUNT=$2 ;;
        --env-file) SITE_ENV=$2 ;;
        --nodes) NODES=$2 ;;
        --time) TIME=$2 ;;
        *) echo "unknown option $1" >&2; exit 1 ;;
    esac
    shift 2
done
STUDY=${1:?study name}
SEEDS=${2:?comma-separated seeds}
PRECISIONS=${3:?comma-separated precisions (bfloat16, float32)}
shift 3
# shellcheck source=/dev/null
source "$SITE_ENV"
for NAME in DATASET SCALES RAW_DATASET RAW_SCALES; do
    [[ -e ${!NAME:-} ]] || { echo "$NAME is not in $SITE_ENV, or does not exist: ${!NAME:-}" >&2; exit 1; }
done
# Bound a second time under another name, without the options of a SquashFS image; the scales are under 1 MB.
[[ -d $SCALES ]] || { echo "SCALES must be a directory: $SCALES" >&2; exit 1; }
IFS=, read -r -a SEED_LIST <<< "$SEEDS"
IFS=, read -r -a PRECISION_LIST <<< "$PRECISIONS"
for PRECISION in "${PRECISION_LIST[@]}"; do
    [[ $PRECISION == bfloat16 || $PRECISION == float32 ]] || { echo "unknown precision $PRECISION" >&2; exit 1; }
done
STUDY_DIR="$PROJECT_DIR/runs/$STUDY"
mkdir -p "$STUDY_DIR"
for REPRESENTATION in anomalies raw; do
    # The site settings, with the code of this checkout and the store of the representation (the last assignment wins).
    ENV_FILE="$STUDY_DIR/$REPRESENTATION.env"
    cp "$SITE_ENV" "$ENV_FILE"
    printf '\nAPPTAINERENV_PYTHONPATH=%q\n' "$PROJECT_DIR/src" >> "$ENV_FILE"
    OPTIONS=("$@")
    if [[ $REPRESENTATION == raw ]]; then
        printf 'DATASET=%q\nSCALES=%q\n' "$RAW_DATASET" "$RAW_SCALES" >> "$ENV_FILE"
        OPTIONS+=(--bind "$SCALES:/data/anomaly_scales:ro" --set normalization.residual_scales=anomaly_scales)
    fi
    for PRECISION in "${PRECISION_LIST[@]}"; do
        BFLOAT16=false
        [[ $PRECISION == bfloat16 ]] && BFLOAT16=true
        for SEED in "${SEED_LIST[@]}"; do
            CASE="${REPRESENTATION}_${PRECISION}_seed$SEED"
            ARGUMENTS=(--project-dir "$PROJECT_DIR" --env-file "$ENV_FILE" ${OPTIONS[@]+"${OPTIONS[@]}"} --set "seed=$SEED"
                --set "policy.bfloat16=$BFLOAT16")
            NAMES=(demo_5000 "${STUDY}_$CASE" "${STUDY}_$CASE")
            JOB=$(sbatch --parsable --account="$ACCOUNT" --nodes="$NODES" --time="$TIME" --job-name="$STUDY-$CASE" \
                "$PROJECT_DIR/clusters/jupiter/slurm/train.slurm" "${ARGUMENTS[@]}" \
                --tb-dir "$DATA_ROOT/tensorboard/$STUDY/$CASE" "${NAMES[@]}")
            sbatch --account="$ACCOUNT" --nodes=1 --ntasks-per-node=1 --time=01:00:00 \
                --dependency="afterok:${JOB%%;*}" --job-name="$STUDY-$CASE-errors" \
                "$PROJECT_DIR/clusters/jupiter/slurm/train.slurm" "${ARGUMENTS[@]}" --evaluate "${NAMES[@]}"
        done
    done
done
