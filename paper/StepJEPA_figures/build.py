"""Rebuild the seven StepJEPA figures in a clean scratch directory."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FIGURES = {
    1: "profiles/elevation_clamp_schematic",
    2: "architecture/stepjepa_reconstructor",
    3: "stepjepa_traversal",
    4: "occlusion/occlusion_completion_qualitative",
    5: "control/stepjepa_three_stage_control",
    6: "profiles/foot_slice_2x2",
    7: "results/closed_loop_comparison",
}


def build(work, requested, output):
    env = dict(os.environ, STEPJEPA_ROOT=str(REPO), PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    env.pop("PYTHONOPTIMIZE", None)  # Keep numerical assertions enabled.

    def run(directory, *command, blender=False):
        config = env.copy()
        if blender and env.get("BPY_PATH"):
            config["PYTHONPATH"] = os.pathsep.join(
                filter(None, (env["BPY_PATH"], env.get("PYTHONPATH")))
            )
        print(f"[{directory}] {' '.join(command)}", flush=True)
        subprocess.run(command, cwd=work / directory, env=config, check=True)

    def script(name, *args, blender=False):
        path = Path(name)
        run(path.parent, sys.executable, path.name, *args, blender=blender)

    audits = []
    if 3 in requested:
        script("render.py", "stair_ascent", "2650", "42", blender=True)
        script("render.py", "narrow_stones", "3200", "42", blender=True)
        script("verify.py")
        audits.append("tread_heights.csv")
        run(".", "pdftex", "-interaction=nonstopmode", "-halt-on-error", "stepjepa_traversal.tex")
        run(
            ".",
            "pdftoppm",
            "-png",
            "-scale-to",
            "1640",
            "-singlefile",
            "stepjepa_traversal.pdf",
            "stepjepa_traversal",
        )

    if requested & {2, 4, 5}:
        script("occlusion/verify.py")
        audits.append("occlusion/validation.json")
    if requested & {2, 5}:
        script("architecture/extract.py")
        audits.append("architecture/provenance.json")
    if 2 in requested:
        script("architecture/draw.py")
    if 4 in requested:
        script("occlusion/render.py", "36", "0", "1", "2", blender=True)
        script("occlusion/plate.py")
    if 5 in requested:
        script("control/check.py")
        script("control/render.py", "48", "0", blender=True)
        script("control/draw.py")
        audits.append("control/provenance.json")
    if requested & {1, 6}:
        script("profiles/geometry.py")
        if 1 in requested:
            script("profiles/render_side.py", "28", "clamp", blender=True)
        if 6 in requested:
            script("profiles/render_side.py", "40", "0", "1", "2", "3", blender=True)
            audits.append("profiles/profiles.csv")
        script("profiles/plates.py", *map(str, sorted(requested & {1, 6})))
    if 7 in requested:
        script("results/draw.py")

    output.mkdir(exist_ok=True, parents=True)
    for number in sorted(requested):
        stem = work / FIGURES[number]
        extensions = [".pdf", ".png"]
        if number in {2, 5, 7}:
            extensions.append(".svg")
        for ext in extensions:
            src = stem.with_suffix(ext)
            if not src.stat().st_size:
                raise RuntimeError(f"Empty output {src}")
            shutil.copyfile(src, output / src.name)
        print(f"Fig. {number}  {output / stem.with_suffix('.pdf').name}")
    for name in audits:
        dest = output / "checks" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / name, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", type=int, choices=FIGURES, nargs="+", default=list(FIGURES))
    parser.add_argument("--output", type=Path, default=HERE / "build")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(REPO / "paper/figures") or output.is_relative_to(HERE / "src"):
        parser.error("Choose an output directory outside the published figures and source inputs.")
    with tempfile.TemporaryDirectory(prefix="stepjepa-") as tmp:
        work = Path(tmp) / "src"
        shutil.copytree(HERE / "src", work)
        build(work, set(args.figures), output)


if __name__ == "__main__":
    main()
