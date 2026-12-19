"""Build a local, portable trace gallery from completed offline sweeps."""

import argparse
import csv
from html import escape
import json
from pathlib import Path

import numpy as np


def measure(folder):
    r = json.loads((folder / "result.json").read_text())
    case = r["config"]["case"]
    with np.load(folder / "trace.npz", allow_pickle=False) as z:
        drive = z["drive"]
        t = drive["sent_ns"] * 1e-9
        active = (z["setpoint"][:, 0] > 0) & (drive["zero_latched"] == 0)
        load = z["load"]
        x = z["qpos"][:, 0]
        vx = z["linear"][:, 0]
        free = [float(np.sum(active & (f < 1)) * 0.002) for f in load.T]
        # Distance signed along the instantaneous pelvis X. Exclude post-latch drift.
        travel = float(np.sum(vx[active]) * 0.002)
        start = next((s["start_s"] for s in r["segments"] if any(s["command"])), None)
        first = next((s for s in r["events"] if "slot=" in s), "")
        before = np.flatnonzero(active)
        x_peak = float(x[before].max() - x[before[0]]) if before.size else None
        return dict(
            group=folder.parent.name,
            case=case["name"],
            device=r["config"]["device"],
            end=r["termination"],
            duration_s=r["duration_s"],
            latch_s=r["zero_latch_s"],
            start_s=start,
            event=first,
            peak_tilt_deg=r["tilt_deg_max"],
            end_x_m=r["final_x"],
            end_speed_mps=r["end_speed"],
            active_forward_s=float(0.002 * len(before)),
            active_forward_m=travel,
            peak_delta_x_m=x_peak,
            left_unloaded_s=free[0],
            right_unloaded_s=free[1],
            stand_peak_speed_rad_s=float(
                abs(drive["velocity"][t < min(2.0, t[-1] + 1e-6)]).max()
            ),
        )


def build(root):
    paths = sorted(p.parent for p in root.glob("*/*/result.json"))
    if not paths:
        raise ValueError("Expected group/case/result.json under root")
    records = [measure(folder) for folder in paths]
    with (root / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    rows = []
    for path, r in zip(paths, records):
        base = escape(path.relative_to(root).as_posix())
        latch = r["latch_s"]
        state = {"duration": "到时", "tilt": "倾角保护", "gyro": "角速度保护"}.get(
            r["end"], r["end"]
        )
        if latch is not None:
            state += f" · {latch:.3f} s 锁零"
        values = [
            base,
            state,
            f"{r['duration_s']:.2f}",
            f"{r['peak_tilt_deg']:.2f}",
            f"{r['end_x_m']:+.3f}",
            escape(r["event"]),
        ]
        cells = "".join(f"<td>{v}</td>" for v in values)
        rows.append(
            f'<tr data-dir="{base}" data-video="{int((path / "replay.mp4").exists())}">{cells}</tr>'
        )
    html = (
        """<!doctype html><html lang="zh"><meta charset="utf-8"><title>StepJEPA · 回放</title>
<style>body{font:15px system-ui;margin:2% 4%;color:#173142}section{display:grid;grid-template-columns:1.35fr 1fr;align-items:center;gap:2%}
video,img{width:100%;max-height:52vh;object-fit:contain}a{color:#116552}td,th{padding:8px;border-bottom:1px solid #dde5e9;text-align:left}
table{font-size:14px;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
tr[data-dir]{cursor:pointer}tr[data-dir]:hover,.active{background:#e2f1ed}input{padding:7px;min-width:250px}</style>
<h2>StepJEPA　/　MuJoCo 离线回放</h2>
<p>选择下方记录对照动作与反馈。图中浅橙色区间表示速度指令被锁为零。到时仅表示仿真走完，不能据此认定行走成功。</p>
<section><div><video controls muted></video><p><b></b>　<a id="raw">原始记录</a>　<a id="result">指标</a>　<a id="events">保护日志</a></p></div>
<a id="figure"><img alt="关节目标与反馈"></a></section>
<input type="search" placeholder="筛选工况、组名或 slot=10">　<a href="summary.csv">全部工况 CSV</a>
<table><thead><tr><th>组别 / 工况</th><th>终止与锁零</th><th>时长 s</th><th>峰值倾角 °</th><th>终点 x 米</th><th>首次关节事件</th></tr></thead>
<tbody>"""
        + "".join(rows)
        + """</tbody></table>
<script>
const all=[...document.querySelectorAll('[data-dir]')],q=s=>document.querySelector(s);
function select(row){
 const dir=row.dataset.dir+'/';
 all.forEach(r=>r.classList.toggle('active',r===row));
 q('b').textContent=row.dataset.dir;
 q('video').pause();q('video').hidden=row.dataset.video==='0';
 if(!q('video').hidden) q('video').src=dir+'replay.mp4';
 q('#figure').href=q('img').src=dir+'trace.png';q('#raw').href=dir+'trace.npz';
 q('#result').href=dir+'result.json';q('#events').href=dir+'native.log';
}
all.forEach(r=>r.onclick=()=>{select(r);window.scrollTo(0,0)});
q('input').oninput=e=>all.forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(e.target.value.toLowerCase()));
select(all.find(r=>r.dataset.dir==='draft/walk30')||all[0]);
</script></html>"""
    )
    (root / "index.html").write_text(html)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
