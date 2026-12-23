#!/usr/bin/env bash
set -eu
test "$#" = 1
python3 -B - "$1" <<'PY'
import sys
from pathlib import Path
import extract
dest = Path("d")
dest.mkdir()
extract.export(sys.argv[1], extract.DLIO, dest)
extract.dlio(dest)
src=Path("direct.cpp.txt").read_text()
assert src.count("int main(){")==1
Path("init.inc").write_text(src.split("int main(){")[0])
PY
flags=(-O1 -std=c++17 -pthread -fopenmp -Id/include)
read -ra inc <<<"${INC:--I/usr/include/pcl-1.12 -I/usr/include/eigen3}"
read -ra libs <<<"${LIB:--lpcl_filters -lpcl_common -lpcl_kdtree -llz4}"
for f in lsq_registration nano_gicp nanoflann; do
    g++ "${flags[@]}" "${inc[@]}" -c "d/src/nano_gicp/$f.cc" -o "$f.o"
done
g++ "${flags[@]}" "${inc[@]}" live.cpp nano_gicp.o lsq_registration.o nanoflann.o "${libs[@]}" -o dstream
