"""Run the probe and both smoke checks before launching a pair on idle devices."""

from pathlib import Path
import csv, datetime, fcntl, os, statistics, subprocess, sys, time

J = Path(__file__).resolve().parent
S = J.parents[1]
D = S.parent
L = D / "logs"
BAN = "GPU-9601a4b8-9c13-cea8-f208-f5898c43c76b"
ARMS = ("BF-R2-BC2", "BF-R2-BC0-Stair")


def log(*args):
    print(datetime.datetime.now().isoformat(timespec="seconds"), *args, flush=True)


def save(name, value):
    (L / name).write_text(str(value) + "\n")


def eligible(rows, shared=False):
    cards = []
    for row in csv.reader(rows):
        index, uuid, used, free, load = map(str.strip, row)
        if uuid == BAN or int(index) not in range(5):
            continue
        if (shared and int(free) >= 13000) or (
            int(used) < 1024 and int(free) >= 20000 and int(load) <= 5
        ):
            cards.append((int(free), uuid))
    return [u for _, u in sorted(cards, reverse=True)]


def idle(excluded):
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).splitlines()
    save("gpu_sample.txt", "\n".join(rows))
    cards = [
        u for u in eligible(rows, shared="--shared" in sys.argv) if u not in excluded
    ]
    if cards:
        time.sleep(4)
        fresh = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).splitlines()
        cards = [
            u for u in cards if u in eligible(fresh, shared="--shared" in sys.argv)
        ]
    return cards


def revision():
    assert (
        subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=S, text=True
        ).strip()
        == "experiment-bev-full-r2-stair"
    )
    assert not subprocess.check_output(["git", "status", "--porcelain"], cwd=S)
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=S, text=True
    ).strip()


def begin(job, gpu):
    log("Launch", job, gpu)
    with (L / (job + ".log")).open("a") as out:
        p = subprocess.Popen(
            ["bash", J / (job + ".sh")],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
            stdout=out,
            stderr=subprocess.STDOUT,
        )
    save(job + ".pid", p.pid)
    save(job + ".gpu", gpu)
    return p


def calibrate():
    # One common adjustment from measured absolute shares. R1 never reads this file.
    if (L / "r2_wall.txt").exists() or not (L / "rewards_5.csv").exists():
        return False
    with (L / "rewards_5.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    wall = [
        float(r["absolute_percent"]) / 100
        for r in rows
        if r["scope"] == "all" and r["term"] == "speed_wall"
    ]
    if len(wall) != 2 or min(wall) <= 0 or all(0.005 <= x <= 0.015 for x in wall):
        return False
    if any(
        float(r["absolute_percent"]) <= 0
        for r in rows
        if r["term"]
        in ("toe_blocked", "riser_impulse", "edge_clearance", "toe_landing")
    ):
        return False
    v = statistics.mean(wall)
    value = round(-0.025 * (1 - v) / (99 * v), 6)
    assert -0.5 <= value < 0
    log("Measured global wall shares", wall, "repeat both smoke tests with", value)
    dest = D / "calibration"
    dest.mkdir()
    for p in (
        D / "smoke0",
        D / "smoke2",
        L / "smoke0.log",
        L / "smoke2.log",
        L / "check5.log",
        L / "rewards_5.csv",
        L / "smoke.status",
    ):
        p.rename(dest / p.name)
    save("r2_wall.txt", value)
    return True


def main():
    lock = (L / "schedule.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    rev = revision()
    save("schedule.pid", os.getpid())
    if not (L / "train_source.txt").exists():
        save("train_source.txt", rev)
    pending = ["probe", "smoke"]
    if (L / "probe.pass").exists():
        pending.remove("probe")
    if (L / "smoke.status").exists() and (
        L / "smoke.status"
    ).read_text().strip() == "0":
        pending.remove("smoke")
    active = {}
    log("Selecting GPU UUIDs", pending, rev)
    while pending or active:
        for job, (proc, gpu) in list(active.items()):
            if proc.poll() is None:
                continue
            del active[job]
            log(job, "exit", proc.returncode)
            if proc.returncode:
                if job == "smoke" and calibrate():
                    pending.append(job)
                    continue
                for running, _ in active.values():
                    running.wait()
                raise RuntimeError(job + " failed, formal launch blocked")
        if pending:
            cards = idle({gpu for _, gpu in active.values()})
            for gpu in cards[: len(pending)]:
                assert revision() == rev
                job = pending.pop(0)
                active[job] = (begin(job, gpu), gpu)
        if pending or active:
            time.sleep(45 if not active else 15)
    assert (L / "probe.pass").exists()
    log("Preflight complete. Selecting two devices")
    while len(cards := idle(set())) < 2:
        time.sleep(60)
    assert revision() == rev
    log("Start formal pair", cards[:2])
    subprocess.run(["bash", J / "launch.sh", *cards[:2]], check=True)
    while not all(
        "[frozen PASS] Teacher BEV 20"
        in (L / (arm + ".log")).read_text(errors="replace")
        for arm in ARMS
    ):
        for arm in ARMS:
            if (L / (arm + ".status")).exists():
                raise RuntimeError(arm + " exited before verification")
        time.sleep(10)
    with (L / "check20.log").open("w") as out:
        subprocess.run(
            [sys.executable, J / "check.py", "20"],
            stdout=out,
            check=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
    log("20 iterations verified, handing off to evaluation queue")
    save("check20.pass", rev)


if __name__ == "__main__":
    main()
