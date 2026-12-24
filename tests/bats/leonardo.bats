#!/usr/bin/env bats
# SPDX-FileCopyrightText: 2026 Stefano Campanella
# SPDX-License-Identifier: Apache-2.0
#
# The launchers in clusters/leonardo/slurm: how train.slurm and data.slurm source the site environment and hand their
# arguments to the portable scripts, and how build.slurm calls Apptainer. Slurm, Apptainer and the scripts they start
# are stand-ins. The launchers run with bash, as sbatch runs them (they are not executable).

setup() {
    load common
    common_setup
    SLURM="${PROJECT}/clusters/leonardo/slurm"
    copy_into_project clusters/leonardo/slurm/build.slurm clusters/leonardo/slurm/data.slurm \
        clusters/leonardo/slurm/train.slurm
    # A site environment like clusters/leonardo/.env, with this test's paths.
    ENV_FILE="${PROJECT}/clusters/leonardo/.env"
    printf '%s\n' APPTAINERENV_PYTHONPATH=/site/src DATASET=/site/dataset > "${ENV_FILE}"
    export SLURM_SUBMIT_DIR="${PROJECT}"
    unset APPTAINER_CACHEDIR APPTAINER_TMPDIR TMPDIR
    export SCRATCH="${BATS_TEST_TMPDIR}/scratch"
    stub srun 'echo "DATASET=${DATASET} SRUN_CPUS_PER_TASK=${SRUN_CPUS_PER_TASK}" >> "${CALLS}"'
    stub apptainer 'echo "CACHEDIR=${APPTAINER_CACHEDIR} TMPDIR=${APPTAINER_TMPDIR}" >> "${CALLS}"'
    stub_at "${PROJECT}/scripts/train.sh"
    stub_at "${PROJECT}/scripts/data.sh" 'echo "PYTHONPATH=${APPTAINERENV_PYTHONPATH}" >> "${CALLS}"'
}

@test "every launcher prints its usage with --help, without a site environment" {
    rm "${ENV_FILE}"
    local name
    for name in build data train; do
        run bash "${SLURM}/${name}.slurm" --help
        assert_success
        assert_output --partial "Usage: sbatch clusters/leonardo/slurm/${name}.slurm"
    done
    assert_equal "$(calls)" ''
}

# --- train.slurm --------------------------------------------------------------------------------------------------

@test "train.slurm starts one step of train.sh with its arguments unchanged and exports the site settings" {
    export SLURM_CPUS_PER_TASK=8
    run bash "${SLURM}/train.slurm" --continue --bind 'a b:/data/x' --set seed=1 demo model ckpt
    assert_success
    assert_dir_exists "${PROJECT}/logs/training"
    run calls
    assert_line --index 0 "srun --kill-on-bad-exit=1 --label --output=${PROJECT}/logs/training/%j.log \
${PROJECT}/scripts/train.sh --project-dir ${PROJECT} --continue --bind 'a b:/data/x' --set seed=1 demo model ckpt"
    assert_line --index 1 'DATASET=/site/dataset SRUN_CPUS_PER_TASK=8'
}

@test "train.slurm evaluates with one process, whatever the job's size" {
    run bash "${SLURM}/train.slurm" --evaluate demo model ckpt
    assert_success
    run calls
    assert_line --index 0 --partial 'srun --nodes=1 --ntasks=1 --kill-on-bad-exit=1 '
    assert_line --index 0 --partial ' --evaluate demo model ckpt'
}

@test "train.slurm exits with the status of the step (75: preempted)" {
    stub srun 'exit 75'
    run bash "${SLURM}/train.slurm" demo model ckpt
    assert_failure 75
}

# --- data.slurm ---------------------------------------------------------------------------------------------------

@test "data.slurm sources the site environment and runs data.sh with its arguments" {
    run bash "${SLURM}/data.slurm" compute-mask dataset mask --set 'variables=["zos", "tp"]'
    assert_success
    run calls
    assert_line --index 0 "data.sh compute-mask dataset mask --set 'variables=[\"zos\", \"tp\"]'"
    assert_line --index 1 'PYTHONPATH=/site/src'
}

# --- both ---------------------------------------------------------------------------------------------------------

@test "train.slurm and data.slurm take another environment file with --env-file" {
    local other="${BATS_TEST_TMPDIR}/other.env"
    printf '%s\n' APPTAINERENV_PYTHONPATH=/worktree/src DATASET=/other/dataset > "${other}"
    run bash "${SLURM}/data.slurm" --env-file "${other}" download a b
    assert_success
    run bash "${SLURM}/train.slurm" --env-file "${other}" demo model ckpt
    assert_success
    run calls
    assert_line --index 0 'data.sh download a b'
    assert_line --index 1 'PYTHONPATH=/worktree/src'
    assert_line --index 2 --partial "train.sh --project-dir ${PROJECT} demo model ckpt"
    assert_line --index 3 --partial 'DATASET=/other/dataset'
}

@test "train.slurm and data.slurm fail before starting anything without the project or the site environment" {
    local name
    for name in data train; do
        SLURM_SUBMIT_DIR="${BATS_TEST_TMPDIR}" run bash "${SLURM}/${name}.slurm" a b c
        assert_failure 1
        assert_output --partial 'submit from the project directory'
        run bash "${SLURM}/${name}.slurm" --env-file "${BATS_TEST_TMPDIR}/missing.env" a b c
        assert_failure 1
        assert_output --partial "environment file is not readable: ${BATS_TEST_TMPDIR}/missing.env"
        run bash "${SLURM}/${name}.slurm" --env-file
        assert_failure 1
        assert_output --partial 'missing value for --env-file'
    done
    assert_equal "$(calls)" ''
}

# --- build.slurm --------------------------------------------------------------------------------------------------

@test "build.slurm builds the image with the cache in the scratch area and the job's local disk" {
    touch "${PROJECT}/recipe.def"
    cd "${PROJECT}"
    TMPDIR=/local run bash "${SLURM}/build.slurm" image.sif recipe.def
    assert_success
    run calls
    assert_line --index 0 'apptainer build image.sif recipe.def'
    assert_line --index 1 "CACHEDIR=${SCRATCH}/.apptainer TMPDIR=/local"
}

@test "build.slurm replaces no image, and fails without a recipe" {
    cd "${PROJECT}"
    run bash "${SLURM}/build.slurm" image.sif recipe.def
    assert_failure 1
    assert_output --partial 'no recipe recipe.def'
    touch image.sif recipe.def
    run bash "${SLURM}/build.slurm" image.sif recipe.def
    assert_failure 1
    assert_output --partial 'image.sif exists'
    run bash "${SLURM}/build.slurm" image.sif
    assert_failure 1
    assert_output --partial 'Usage:'
    assert_equal "$(calls)" ''
}
