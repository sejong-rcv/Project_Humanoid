#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
UNITY_ROOT="/Applications/Unity/Hub/Editor/6000.0.61f1"
ANDROID_PLAYER="${UNITY_ROOT}/PlaybackEngines/AndroidPlayer"
CMAKE_BIN="${ANDROID_PLAYER}/SDK/cmake/3.22.1/bin/cmake"
NDK_ROOT="${ANDROID_PLAYER}/NDK"
STRIP_BIN="${NDK_ROOT}/toolchains/llvm/prebuilt/darwin-x86_64/bin/llvm-strip"
OPENCV_ANDROID_SDK="${1:-${OPENCV_ANDROID_SDK:-}}"

if [[ -z "${OPENCV_ANDROID_SDK}" ]]; then
    echo "Usage: OPENCV_ANDROID_SDK=/path/to/OpenCV-android-sdk ${0}"
    echo "   or: ${0} /path/to/OpenCV-android-sdk"
    exit 2
fi

OPENCV_ANDROID_SDK="$(cd "${OPENCV_ANDROID_SDK}" && pwd)"

OPENCV_CMAKE_DIR="${OPENCV_ANDROID_SDK}/sdk/native/jni"
if [[ ! -f "${OPENCV_CMAKE_DIR}/OpenCVConfig.cmake" ]]; then
    echo "OpenCVConfig.cmake was not found at: ${OPENCV_CMAKE_DIR}"
    exit 2
fi

BUILD_DIR="${SCRIPT_DIR}/Build/android-arm64"
PLUGIN_DIR="${PROJECT_DIR}/Assets/Plugins/Android/arm64-v8a"

"${CMAKE_BIN}" \
    -S "${SCRIPT_DIR}/Native" \
    -B "${BUILD_DIR}" \
    -DOpenCV_DIR="${OPENCV_CMAKE_DIR}" \
    -DCMAKE_TOOLCHAIN_FILE="${NDK_ROOT}/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM=android-29 \
    -DCMAKE_BUILD_TYPE=Release

"${CMAKE_BIN}" --build "${BUILD_DIR}" --config Release

mkdir -p "${PLUGIN_DIR}"
cp "${BUILD_DIR}/out/libUnityOpenCV.so" "${PLUGIN_DIR}/libUnityOpenCV.so"
"${STRIP_BIN}" --strip-unneeded "${PLUGIN_DIR}/libUnityOpenCV.so"

echo "Wrote Unity Android plugins to: ${PLUGIN_DIR}"
