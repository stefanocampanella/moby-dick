#!/usr/bin/env bats
# SPDX-FileCopyrightText: 2026 Stefano Campanella
# SPDX-License-Identifier: Apache-2.0
#
# scripts/data.sh: the command and arguments it forwards to Apptainer unchanged, and its
# checks before starting the container.

setup() {
    load common
    common_setup
    IMAGE="${BATS_TEST_TMPDIR}/moby-dick.sif"
    touch "${IMAGE}"
    export APPTAINER_IMAGE="${IMAGE}"
    stub apptainer
}

@test "--help prints the usage and succeeds without an image" {
    unset APPTAINER_IMAGE
    run "${REPO}/scripts/data.sh" --help
    assert_success
    assert_output --partial 'Usage: scripts/data.sh COMMAND'
    assert_equal "$(calls)" ''
}

@test "no command prints the usage and fails" {
    run "${REPO}/scripts/data.sh"
    assert_failure 1
    assert_output --partial 'Usage:'
    assert_equal "$(calls)" ''
}

@test "the command runs in the image with every argument forwarded" {
    run "${REPO}/scripts/data.sh" download s3://bucket/dataset out --config configs/data/dataset.toml \
        --dataset-ref v2.0 --set 'variables=["zos", "tp"]' --overwrite
    assert_success
    assert_equal "$(calls)" "apptainer exec ${IMAGE} python -m mobydick download s3://bucket/dataset out --config \
configs/data/dataset.toml --dataset-ref v2.0 --set 'variables=[\"zos\", \"tp\"]' --overwrite"
}

@test "an unreadable image fails before Apptainer starts" {
    export APPTAINER_IMAGE="${BATS_TEST_TMPDIR}/missing.sif"
    run "${REPO}/scripts/data.sh" download dataset out
    assert_failure 1
    assert_output --partial "image is not readable: ${BATS_TEST_TMPDIR}/missing.sif"
    assert_equal "$(calls)" ''
}

@test "the image defaults to moby-dick.sif in the project" {
    unset APPTAINER_IMAGE
    copy_into_project scripts/data.sh
    touch "${PROJECT}/moby-dick.sif"
    run "${PROJECT}/scripts/data.sh" download dataset out
    assert_success
    assert_equal "$(calls)" "apptainer exec ${PROJECT}/moby-dick.sif python -m mobydick download dataset out"
}

@test "the exit status of the container reaches the caller" {
    stub apptainer 'exit 3'
    run "${REPO}/scripts/data.sh" download dataset out
    assert_failure 3
}
