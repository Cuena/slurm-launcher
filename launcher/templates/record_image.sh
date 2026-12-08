# Source this file in a Bash batch job after loading Singularity.
record_image() (
    if (( $# < 1 || $# > 2 )); then
        printf '[slurm-launcher image] ERROR: usage: record_image IMAGE [EXPECTED_SHA256]\n' >&2
        return 1
    fi
    image=$1
    expected=${2-}
    if (( $# == 2 )) && [[ ! $expected =~ ^[0-9a-fA-F]{64}$ ]]; then
        printf '[slurm-launcher image] ERROR: expected SHA-256 must contain 64 hexadecimal characters\n' >&2
        return 1
    fi
    if [[ ! -f $image || ! -r $image ]]; then
        printf '[slurm-launcher image] ERROR: image is not a readable regular file: %s\n' "$image" >&2
        return 1
    fi
    if checksum=$(sha256sum < "$image"); then
        actual=${checksum%% *}
    else
        status=$?
        printf '[slurm-launcher image] ERROR: SHA-256 failed (exit %s): %s\n' "$status" "$image" >&2
        return "$status"
    fi
    if [[ ! $actual =~ ^[0-9a-fA-F]{64}$ ]]; then
        printf '[slurm-launcher image] ERROR: invalid sha256sum output: %s\n' "$image" >&2
        return 1
    fi
    printf '[slurm-launcher image] SHA-256 %s  %s\n' "$actual" "$image"
    if (( $# == 2 )) && [[ ${actual,,} != ${expected,,} ]]; then
        printf '[slurm-launcher image] ERROR: SHA-256 mismatch (expected %s): %s\n' "$expected" "$image" >&2
        return 1
    fi
    printf '[slurm-launcher image] Singularity version\n'
    if singularity --version; then
        :
    else
        status=$?
        printf '[slurm-launcher image] WARNING: singularity --version failed (exit %s)\n' "$status" >&2
    fi
    printf '[slurm-launcher image] Definition: %s\n' "$image"
    if singularity inspect -d -- "$image"; then
        :
    else
        status=$?
        printf '[slurm-launcher image] WARNING: singularity inspect -d failed (exit %s): %s\n' "$status" "$image" >&2
    fi
)
