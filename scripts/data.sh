#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Stefano Campanella
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/data.sh COMMAND [ARGUMENTS...]

Run a moby-dick command that prepares the data (download, compute-mask, ...) in Apptainer, using the inherited
environment (APPTAINER_IMAGE, default PROJECT_DIR/moby-dick.sif; APPTAINERENV_*). The arguments are the command's:
scripts/data.sh COMMAND --help lists them. The settings are in configs/data.
Local paths must be visible in the container.
EOF
}

fail() {
    printf 'data.sh: %s\n' "$*" >&2
    exit 1
}

if [[ ${1:-} == --help ]]; then
    usage
    exit 0
fi
[[ $# -ge 1 ]] || { usage >&2; exit 1; }

PROJECT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
APPTAINER_IMAGE=${APPTAINER_IMAGE:-$PROJECT_DIR/moby-dick.sif}
[[ -f $APPTAINER_IMAGE && -r $APPTAINER_IMAGE ]] || fail "image is not readable: $APPTAINER_IMAGE"
# python -m runs the package found first on the path (the sources of PYTHONPATH, if set), not the moby-dick command
# installed in the image, which an image built from older sources would break.
exec apptainer exec "$APPTAINER_IMAGE" python -m mobydick "$@"
