#!/usr/bin/env bash
set -eu
sdk=${1:?SDK2 source root}
out=${2:?new executable path}
test ! -e "$out"
c++ -std=c++17 -O3 -I"$sdk/include" -I"$sdk/thirdparty/include" -I"$sdk/thirdparty/include/ddscxx" \
    "$(dirname "$0")/../sdk2/trace_offline.cpp" -o "$out"
