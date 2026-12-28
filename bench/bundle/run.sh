#!/usr/bin/env bash
# Group directories should have inputs/<sequence> and separate reference files.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ $# -lt 3 ]]; then
    echo "Usage: bash bench/bundle/run.sh DATA OUTPUT GROUP [GROUP ...]" >&2
    exit 1
fi
sha256sum --check bench/bundle/release.sha256
data=$1
out=$2
shift 2
for group in "$@"; do
    methods=(bundle)
    case "$group" in
        extra) methods+=(scene plane video gray7) ;;
        tumnew|euroc) methods+=(scene plane) ;;
        droid|repeat|tum) ;;
        *) echo "Unknown group $group" >&2; exit 1 ;;
    esac
    for method in "${methods[@]}"; do
        printf '%s\0' "$data/$group/inputs/"* |
            xargs -0 -P "${JOBS:-1}" -n1 python bench/bundle/predict.py "$out/$group" "$method"
    done
done
