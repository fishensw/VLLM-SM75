#!/usr/bin/env bash
# Build exactly one local Ultra image. Publish by ID only after acceptance.
# Usage: bash build.sh [new-iid-file]      stdout contains the full image ID.
set -euo pipefail
umask 077
[[ $# -le 1 ]] || { echo 'Usage: bash build.sh [new-iid-file]' >&2; exit 2; }
context=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
from_prefill=${FROM_PREFILL:-0}
dockerfile="$context/Dockerfile"
if [[ ${FROM_FOURWAY:-0} == 1 ]]; then
  [[ "$from_prefill" == 0 ]]
  base=${BASE_IMAGE:-vllm-sm75:v0.1.7-ultra-beta7}
  expected=sha256:0315ea08426f8e813ed1171161fcfc48cf382e04030cfb2d10d43cdfabaff421
  dockerfile="$context/cards/Dockerfile"
elif [[ "$from_prefill" == 1 ]]; then
  base=${BASE_IMAGE:-vllm-sm75:v0.1.7-ultra-beta7}
  expected=sha256:573dff722f42606b5722cdedfffb8b1254c5dcf27e4fc9024071caa8eabeb425
else
  [[ "$from_prefill" == 0 ]]
  base=${BASE_IMAGE:-vllm-sm75:v0.1.7-ultra-beta6-stable-20261212}
  expected=${BASE_IID:-sha256:475184fe483ac2e3848deeebf524a21780a7a2ca066ba89cd17a975c0b898eff}
fi
[[ "$(docker image inspect -f '{{.Id}}' "$base")" == "$expected" ]] || {
  echo 'Unexpected Ultra parent. Check the archived image ID and FROM_PREFILL.' >&2
  exit 1
}
if (( $# )); then
  iid=$1
  [[ -n "$iid" && ! -e "$iid" && ! -L "$iid" ]] || { echo 'Provide a fresh IID path' >&2; exit 2; }
else
  tmp=$(mktemp -d)
  iid=$tmp/image.id
  trap 'rm -f -- "$iid"; rmdir -- "$tmp"' EXIT
fi
export DOCKER_BUILDKIT=1
docker build --file "$dockerfile" --iidfile "$iid" --build-arg "BASE_IMAGE=$base" --build-arg "FROM_PREFILL=$from_prefill" "$context" >&2
id=$(cat "$iid")
[[ $id =~ ^sha256:[0-9a-f]{64}$ && "$(docker image inspect -f '{{.Id}}' "$id")" == "$id" ]]
printf '%s\n' "$id"
