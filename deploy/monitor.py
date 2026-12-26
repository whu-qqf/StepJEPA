"""Render a StepJEPA rollout or serve read-only diagnostics on localhost."""

import argparse
from contextlib import ExitStack
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import multiprocessing
from pathlib import Path
import queue
import threading
import time

import cv2
import numpy as np

SIZE = (1440, 608)
INK = (54, 43, 28)
MUTED = (115, 94, 71)
WHITE = (255, 255, 255)
ACCENT = (107, 111, 3)


def dashboard(f, label="MUJOCO"):
    canvas = np.full((SIZE[1], SIZE[0], 3), (248, 247, 243), np.uint8)

    def text(x, y, s, size=0.55, color=INK, thickness=1):
        cv2.putText(canvas, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv2.LINE_AA)

    def tiles(x, y, a, lo, hi, palette, cell, valid=None):
        norm = np.clip((a - lo) / (hi - lo), 0, 1)
        colors = cv2.applyColorMap((norm * 255).astype(np.uint8), palette)
        if valid is not None:
            colors[~valid] = (226, 222, 214)
        h, w = np.array(norm.shape) * cell
        canvas[y : y + h, x : x + w] = cv2.resize(colors, (w, h), interpolation=cv2.INTER_NEAREST)

    def bar(x, y, width, palette, left, right):
        gradient = np.tile(np.linspace(0, 255, width, dtype=np.uint8), (9, 1))
        canvas[y : y + 9, x : x + width] = cv2.applyColorMap(gradient, palette)
        text(x, y + 33, left, 0.47, MUTED)
        text(x + width - cv2.getTextSize(right, 0, 0.47, 1)[0][0], y + 33, right, 0.47, MUTED)

    text(30, 45, "StepJEPA", 1, INK, 2)
    text(212, 44, "/   G1    +    Local terrain reconstruction", 0.65, MUTED)
    text(902, 43, label, 0.56, ACCENT, 2)
    text(1188, 43, f"{f['t']:6.2f} s    {f['inference_ms']:5.1f} ms", 0.54)
    cv2.line(canvas, (30, 69), (1410, 69), (211, 208, 203), 1)
    for x, title in zip(
        (30, 390, 750, 1110),
        ("Optical depth", "Projected height", "Reconstructed height", "Support probability"),
    ):
        text(x, 111, title, 0.64, INK, 2)
    d = f["depth"]
    tiles(30, 137, d * 2.5, 0, 2.5, cv2.COLORMAP_INFERNO, 10, d > 0)
    bar(30, 336, 320, cv2.COLORMAP_INFERNO, "0 m", "2.5 m")
    text(30, 411, "Predicted footholds", 0.59, INK, 2)
    text(30, 443, "        Forward        Left", 0.51, MUTED)
    for i, (forward, left) in enumerate(f["feet_map"]):
        text(30, 477 + 31 * i, f"{i + 1}       {forward:+.2f} m        {left:+.2f} m", 0.53)
    for x, key in ((390, "coarse"), (750, "height"), (1110, "support_probability")):
        support = key == "support_probability"
        # Map tensors are [left, forward]. Draw forward up and left toward the left.
        values = f[key] if key != "coarse" else f["coarse"][0] - 0.5
        valid = f["coarse"][1][::-1, ::-1].T > 0 if key == "coarse" else None
        palette = cv2.COLORMAP_VIRIDIS if support else cv2.COLORMAP_TURBO
        tiles(
            x,
            137,
            values[::-1, ::-1].T,
            0 if support else -1.25,
            1 if support else -0.25,
            palette,
            14,
            valid,
        )
        bar(x, 476, 294, palette, "0" if support else "-1.25 m", "1" if support else "-0.25 m")
        center = (x + 147, 137 + 16 * 14 + 7)
        for color, linewidth in ((INK, 5), (WHITE, 2)):
            cv2.arrowedLine(
                canvas,
                center,
                (center[0], center[1] - 21),
                color,
                linewidth,
                cv2.LINE_AA,
                tipLength=0.42,
            )
        if key != "coarse":
            for i, (forward, left) in enumerate(f["feet_map"]):
                if -0.3 <= forward <= 0.8 and abs(left) <= 0.5:
                    cx, cy = round(center[0] - left * 280), round(center[1] - forward * 280)
                    cv2.circle(canvas, (cx, cy), 12, INK, -1, cv2.LINE_AA)
                    cv2.circle(canvas, (cx, cy), 12, WHITE, 2, cv2.LINE_AA)
                    text(cx - 5, cy + 6, str(i + 1), 0.49, WHITE, 1)
    cv2.line(canvas, (30, 543), (1410, 543), (211, 208, 203), 1)
    text(
        30,
        581,
        "Torso-relative height    /    5 cm cells    /    Forward up    /    Grey cells unobserved",
        0.55,
        MUTED,
    )
    text(
        1110,
        581,
        f"Depth age   {f.get('age_ms', 0):.0f} ms" if "age_ms" in f else "Simulated depth",
        0.53,
        ACCENT,
    )
    if "phase" in f:
        canvas = cv2.copyMakeBorder(canvas, 0, 65, 0, 0, cv2.BORDER_CONSTANT, value=WHITE)
        vx, vy, wz = f["command"]
        text(30, 648, f"MOCK   /   {str(f['phase']).upper()}", 0.60, ACCENT)
        text(310, 648, f"Command   {vx:+.2f}, {vy:+.2f} m/s    {wz:+.2f} rad/s", 0.58)
        text(820, 648, f"Sim speed   {np.linalg.norm(f['linear'][:2]):.2f} m/s", 0.58)
        count = np.count_nonzero(f["target_raw_sdk"] != f["target_sdk"])
        text(1150, 648, f"Clamped joints   {count}/29", 0.56, ACCENT)
    elif "sticks" in f:
        canvas = cv2.copyMakeBorder(canvas, 0, 65, 0, 0, cv2.BORDER_CONSTANT, value=WHITE)
        text(30, 648, "SHADOW   /   " + f["sticks"].describe(), 0.58, ACCENT)
        text(1110, 648, f"Peak |action|  {np.abs(f['action']).max():.3f}", 0.53, INK)
    return canvas


class LiveView:
    """Latest JPEG only. A stale image must never look live."""

    def __init__(self, port):
        self.latest = None
        self.pending = None
        self.event = threading.Event()
        self.closed = False
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/":
                    mime = "text/html"
                    payload = b"""<!doctype html><meta name="viewport" content="width=device-width">
                    <title>StepJEPA read only</title><body style="background:#182235;color:white;font:18px sans-serif">
                    <p id="s">Waiting for data</p><img id="v" style="width:100%">
                    <script>let img=document.getElementById("v"),s=document.getElementById("s");
                    img.onload=()=>{s.textContent="G1 / Read only";img.style.opacity=1};
                    img.onerror=()=>{s.textContent="No fresh samples"; img.style.opacity=.15};
                    setInterval(()=>img.src="/frame.jpg?"+Date.now(),125)</script>"""
                elif self.path.split("?")[0] == "/frame.jpg":
                    pair = owner.latest
                    if pair is None or time.monotonic() - pair[0] > 0.6:
                        self.send_error(503)
                        return
                    mime, payload = "image/jpeg", pair[1]
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        threading.Thread(target=self.worker, daemon=True).start()

    def worker(self):
        while True:
            self.event.wait()
            self.event.clear()
            if self.closed:
                return
            stamp, frame, label = self.pending
            ok, jpeg = cv2.imencode(".jpg", dashboard(frame, label))
            if ok:
                self.latest = stamp, jpeg.tobytes()

    def publish(self, frame, label):
        self.pending = time.monotonic(), frame, label
        self.event.set()

    def close(self):
        self.closed = True
        self.event.set()
        self.server.shutdown()
        self.server.server_close()


def _live_view_child(port, frames, status):
    try:
        view = LiveView(port)
    except Exception as exc:
        status.put(("error", str(exc)))
        return
    status.put(("ready", view.server.server_port))
    try:
        while True:
            item = frames.get()
            if item is None:
                break
            frame, label = item
            view.publish(frame, label)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        view.close()


class LiveViewProcess:
    """LiveView in a separate process so JPEG drawing cannot stall inference."""

    def __init__(self, port, timeout=5.0):
        context = multiprocessing.get_context("spawn")
        self.frames = context.Queue(maxsize=8)
        status = context.Queue()
        self.process = context.Process(
            target=_live_view_child,
            args=(port, self.frames, status),
            name="stepjepa-live-view",
            daemon=True,
        )
        self.closed = True
        self.process.start()
        try:
            kind, value = status.get(timeout=timeout)
        except queue.Empty as exc:
            self._stop_process()
            status.close()
            raise RuntimeError("Live view process did not start") from exc
        if kind != "ready":
            self._stop_process()
            status.close()
            raise RuntimeError(value)
        self.port = value
        self.closed = False
        status.close()

    def publish(self, frame, label):
        if self.closed:
            return
        try:
            self.frames.put_nowait((frame, label))
        except queue.Full:
            try:
                self.frames.get_nowait()
            except queue.Empty:
                pass
            try:
                self.frames.put_nowait((frame, label))
            except queue.Full:
                pass

    def _stop_process(self):
        if self.process is not None:
            self.process.join(timeout=2)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=2)
        if self.frames is not None:
            try:
                self.frames.close()
                self.frames.join_thread()
            except Exception:
                pass
            self.frames = None

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.frames.put(None, timeout=2.0)
        except Exception:
            pass
        self._stop_process()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rollout", type=Path)
    p.add_argument("--time", type=float, default=2.0)
    p.add_argument("--video", action="store_true")
    p.add_argument("--scene", action="store_true", help="Render the recorded MuJoCo pose above the maps")
    p.add_argument("--xml", type=Path, help="Use the same XML as sim2sim")
    args = p.parse_args()
    with np.load(args.rollout, allow_pickle=False) as r:
        data = dict(r)
    root = args.rollout.parent
    with ExitStack() as stack:
        if args.scene:
            from .sim2sim import DEFAULT_DIR, mj, scene

            config = json.loads((root / "summary.json").read_text())
            m, d, _, _ = scene(
                args.xml or DEFAULT_DIR / "g1.xml", config["stairs"], config["rise"], config["tread"]
            )
            renderer = stack.enter_context(mj.Renderer(m, 440, SIZE[0]))
            camera = mj.MjvCamera()
            mj.mjv_defaultCamera(camera)
            camera.azimuth = 66
            camera.elevation = -26
            camera.distance = 2.68

        def render(i):
            board = dashboard({k: v[i] for k, v in data.items()})
            if not args.scene:
                return board
            d.qpos[:] = data["qpos"][i]
            mj.mj_forward(m, d)
            camera.lookat[:] = d.qpos[:3] + [0.43, 0, 0.02]
            renderer.update_scene(d, camera)
            return np.vstack([renderer.render()[:, :, ::-1], board])

        preview = render(np.argmin(abs(data["t"] - args.time)))
        if not cv2.imwrite(str(root / "terrain.png"), preview):
            raise IOError("Failed to save terrain.png")
        if args.video:
            video = cv2.VideoWriter(
                str(root / "terrain.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, preview.shape[1::-1]
            )
            if not video.isOpened():
                raise IOError("No mp4v encoder in this OpenCV build")
            stack.callback(video.release)
            for i in range(0, len(data["t"]), 2):
                video.write(render(i))
