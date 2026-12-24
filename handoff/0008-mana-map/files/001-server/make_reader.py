"""Add an offline, post-update point dump to the pinned 009 reader."""
import hashlib
from pathlib import Path
import sys

src = Path(sys.argv[1]).read_bytes()
if hashlib.sha256(src).hexdigest() != "f0f73540eb28d862c96ebb5f9244f1da465d06f6e8d78dfd3da3c8db2c41242a":
    raise ValueError("Expected the 009 offline reader")
code = src.decode()
snippet = """
        // Full filtered scan, deskewed in end-of-scan lidar frame.
        // Use the posterior pose and the per-update L-to-I estimate.
        const std::uint32_t count = feats_undistort->size();
        check_input(count > 0 && count < 100000);
        const std::uint32_t header[] = {k, count};
        check_input(std::fwrite(header, sizeof header, 1, dump) == 1);
        std::vector<float> xyz;
        xyz.reserve(count * 3);
        for (const auto &point : feats_undistort->points) {
            PointType transformed;
            pointBodyToWorld(&point, &transformed);
            xyz.insert(xyz.end(), {transformed.x, transformed.y, transformed.z});
        }
        check_input(std::fwrite(xyz.data(), sizeof(float), xyz.size(), dump) == xyz.size());
"""
for marker, new in [
    ("int main() try {", """int main(int argc, char **argv) try {
    check_input(argc == 2);
    auto *dump = std::fopen(argv[1], "wbx");
    check_input(dump != nullptr);"""),
    ("        const double elapsed=1000*(omp_get_wtime()-begin);",
     "        const double elapsed=1000*(omp_get_wtime()-begin);" + snippet),
    ("    check_input(std::cin.peek()==EOF);",
     "    check_input(std::cin.peek()==EOF);\n    check_input(std::fclose(dump) == 0);"),
]:
    if code.count(marker) != 1:
        raise ValueError("Reader layout changed")
    code = code.replace(marker, new)
with Path(sys.argv[2]).open("x") as out:
    out.write("#include <cstdio>\n" + code)
