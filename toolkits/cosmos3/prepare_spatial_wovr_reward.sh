#!/usr/bin/env bash
# Usage: bash toolkits/cosmos3/prepare_spatial_wovr_reward.sh [project-directory]
set -euo pipefail

if (( $# > 1 )); then
    echo "Usage: bash $0 [project-directory]" >&2
    exit 2
fi
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
project=${1:-${COSMOS3_PROJECT_DIR:-$(dirname -- "$repo")}}
state="$project/.baidu-h800-wovr"
vendor="$state/vendor/diffsynth"
mkdir -p -- "$state/assets" "$vendor/models"
stage=$(mktemp -- "$state/.reward-download.XXXXXXXX")
trap 'rm -f -- "$stage"' EXIT

fetch_verified() {
    local output=$1 expected=$2 url
    shift 2
    if [[ -f "$output" ]] && echo "$expected  $output" | sha256sum --check --status; then
        return
    fi
    for url in "$@"; do
        if curl -fsSL --retry 2 --connect-timeout 15 --max-time 180 "$url" -o "$stage" &&
                echo "$expected  $stage" | sha256sum --check --status; then
            chmod 644 "$stage"
            mv -f -- "$stage" "$output"
            return
        fi
    done
    echo "Could not download and verify $output" >&2
    return 1
}

source_url=https://raw.githubusercontent.com/RLinf/diffsynth-studio/2a2e05fa1f724828b243f272540989b19a6e54f8
fetch_verified "$vendor/models/reward_model.py" \
    39838f06553d0c62ef42f3cf45d7b3cb34e1bc0b3543cbd12dac72b5d1141a65 \
    "$source_url/diffsynth/models/reward_model.py"
fetch_verified "$vendor/LICENSE" \
    d43b96112d60d83595395649e61c6bc215f568052a979320489556c6c1262eb1 \
    "$source_url/LICENSE"
weights=RLinf/RLinf-Wan-LIBERO-Spatial/resolve/cfffe6b86babb4a9464d4ba53339e6fa31c3e0fb/resnet_rm.pth
fetch_verified "$state/assets/resnet_rm.pth" \
    053d4ae45b70b479a0cd8c943f73e7d84eebdfaefdd0212632d8c9e200093d97 \
    "https://huggingface.co/$weights" "https://hf-mirror.com/$weights"
printf 'Verified Spatial reward checkpoint: %s\n' "$state/assets/resnet_rm.pth"
