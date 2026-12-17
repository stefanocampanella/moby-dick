#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Stefano Campanella
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/download.sh DATASET STATISTICS OUTPUT [--config FILE] [--dataset-ref REF] [--statistics-ref REF]
                           [--overwrite] [--log-level LEVEL]
       scripts/download.sh --mask DATASET OUTPUT [--config FILE] [--dataset-ref REF] [--overwrite] [--log-level LEVEL]
       scripts/download.sh --tendency-std STANDARDIZED OUTPUT [--config FILE] [--overwrite] [--log-level LEVEL]

Write the standardized anomalies of DATASET to the local Zarr store OUTPUT with `moby-dick download` in Apptainer,
or, with --mask, its mask at one depth level with `moby-dick download-mask`, or, with --tendency-std, the
standard deviation of the one-step differences of a standardized store (STANDARDIZED, written by `moby-dick
download`) with `moby-dick compute-tendency-std`, using the inherited environment (APPTAINER_IMAGE, default
PROJECT_DIR/moby-dick.sif; APPTAINERENV_*).
DATASET and STATISTICS are Icechunk repositories, local paths or s3://bucket/prefix (read anonymously), at the
branch, tag or snapshot of --dataset-ref and --statistics-ref (default main); STANDARDIZED is a local path or a URL.
Settings are read from --config, see configs/download: Zarr format, shards, compression and threads of the
anomalies (zarr_*.toml); mask variable and level (mask.toml); variables, chunks and attributes of the tendency
statistics (tendency_std.toml).
Local paths must be visible in the container.
EOF
}

fail() {
    printf 'download.sh: %s\n' "$*" >&2
    exit 1
}

if [[ ${1:-} == --help ]]; then
    usage
    exit 0
fi
COMMAND=download
MIN_ARGS=3
case "${1:-}" in
    --mask)
        COMMAND=download-mask
        MIN_ARGS=2
        shift
        ;;
    --tendency-std)
        COMMAND=compute-tendency-std
        MIN_ARGS=2
        shift
        ;;
esac
[[ $# -ge $MIN_ARGS ]] || { usage >&2; exit 1; }

PROJECT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
APPTAINER_IMAGE=${APPTAINER_IMAGE:-$PROJECT_DIR/moby-dick.sif}
[[ -f $APPTAINER_IMAGE && -r $APPTAINER_IMAGE ]] || fail "image is not readable: $APPTAINER_IMAGE"
# python -m runs the package found first on the path (the sources of PYTHONPATH, if set), not the moby-dick command
# installed in the image, which an image built from older sources would break.
exec apptainer exec "$APPTAINER_IMAGE" python -m mobydick "$COMMAND" "$@"
