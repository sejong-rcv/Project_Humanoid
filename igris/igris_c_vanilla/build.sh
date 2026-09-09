#!/usr/bin/env bash
# Stage the vendor drops into vendor/ (gitignored) and build the image.
#   ./build.sh [path/to/ws.zip]        default: ~/Downloads/ws.zip (onboard tree 2.1.0post1)
#   SDK_REF=v2.1.0post2 TAG=igris-c-vanilla:2.1.0post1 ./build.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IG="$HERE/.."
WS_ZIP="${1:-$HOME/Downloads/ws.zip}"
SDK_REF="${SDK_REF:-v2.1.0post2}"
TAG="${TAG:-igris-c-vanilla:2.1.0post1}"

mkdir -p "$HERE/vendor"
cp "$WS_ZIP" "$HERE/vendor/ws.zip"
# NUC /robros/configs copy; cyclonedds_local.xml is ours (sim_local), not the vendor's.
rsync -a --delete --exclude cyclonedds_local.xml "$IG/configs/" "$HERE/vendor/configs/"
git -C "$IG/igris_c_sdk_public" archive --format=tar --prefix=igris_c_sdk_public/ \
    -o "$HERE/vendor/igris_c_sdk_public.tar" "$SDK_REF"
sha256sum "$HERE/vendor/ws.zip" "$HERE/vendor/igris_c_sdk_public.tar" | tee "$HERE/vendor/SHA256SUMS"
echo "sdk ref: $SDK_REF ($(git -C "$IG/igris_c_sdk_public" rev-parse --short "$SDK_REF"))"

docker build -t "$TAG" "$HERE"
