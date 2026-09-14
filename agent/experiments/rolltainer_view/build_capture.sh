#!/usr/bin/env bash
set -euo pipefail
sdk=/home/tjkim/workspaces/Project2026.Humanoid/igris/igris_c_sdk_public/cyclonedds
dir="$(cd -- "$(dirname -- "$0")" && pwd)"
gcc -c "$sdk/compat/glibc_compat_scanf.c" -o "$dir/glibc_compat.o"
g++ -std=c++17 -O1 "$dir/$1.cpp" "$dir/glibc_compat.o" \
  -I "$sdk/include" -I "$sdk/thirdparty/include/ddscxx" -I "$sdk/thirdparty/include" \
  "$sdk/lib/libigris_c_sdk_lib.a" "$sdk/thirdparty/lib/libddscxx.a" "$sdk/thirdparty/lib/libddsc.a" \
  -lssl -lcrypto -ldl -lpthread -o "$dir/$1"
