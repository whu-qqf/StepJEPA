#!/usr/bin/env bash
# Run in an empty temporary build dir containing only these adapter sources.
set -eu
test "$#" = 2
python3 -B extract.py "$1" "$2"
compiler=${CXX:-g++}
flags=(-O1 -std=c++17 -pthread -fopenmp)
read -ra inc <<<"${INC:--I/usr/include/pcl-1.12 -I/usr/include/eigen3}"
read -ra libs <<<"${LIB:--lpcl_filters -lpcl_common -lpcl_kdtree -llz4}"
compile() { "$compiler" "${flags[@]}" "${inc[@]}" "$@"; }
for base in lsq_registration nano_gicp nanoflann; do
    compile -Id/include -c "d/src/nano_gicp/$base.cc" -o "$base.o"
done
compile -Id/include direct.cpp nano_gicp.o lsq_registration.o nanoflann.o "${libs[@]}" -o direct_run
compile -Ip/include -c p/include/ikd-Tree/ikd_Tree.cpp -o tree.o
compile -Ip/src -Ip/include -include stream.hpp -c p/src/Estimator.cpp -o est.o
compile -Ip/src -Ip/include point.cpp est.o tree.o "${libs[@]}" -o point_run
