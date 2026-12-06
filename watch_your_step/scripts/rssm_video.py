"""Compose synchronized simulator and reconstructed height frames."""
import subprocess

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont


class RSSMVideo:
    def __init__(self, directory, dt):
        self.encoder = subprocess.Popen([
            "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "1280x720", "-r", str(round(1 / dt)), "-i", "-", "-an",
            "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(directory / "stairs_rssm.mp4"),
        ], stdin=subprocess.PIPE)
        self.title = ImageFont.truetype("DejaVuSans-Bold.ttf", 27)
        self.label = ImageFont.truetype("DejaVuSans.ttf", 18)
        self.color = matplotlib.colormaps["viridis"]
        self.first_z = None
        self.frames = 0

    def frame(self, rgb, height, time, z):
        if self.first_z is None:
            self.first_z = z
        panel = Image.new("RGB", (1280, 720), "#111b28")
        scene = Image.fromarray(rgb[..., :3]).convert("RGB")
        scene.thumbnail((832, 620))
        panel.paste(scene, ((832 - scene.width) // 2, 76 + (620 - scene.height) // 2))
        draw = ImageDraw.Draw(panel)
        draw.text((24, 23), "G1 stair ascent  /  WYS closed loop", font=self.title, fill="white")
        draw.text((852, 105), "RSSM local elevation", font=self.title, fill="white")
        draw.text((852, 149), "33 x 21 cells  /  5 cm per cell", font=self.label, fill="#a9bfd5")
        # Forward (+X) points up. Robot left (+Y) appears on the left.
        values = np.clip((height.T[::-1, ::-1] + 1.25) / .75, 0, 1)
        heatmap = Image.fromarray(self.color(values, bytes=True)[..., :3])
        panel.paste(heatmap.resize((252, 396), Image.Resampling.NEAREST), (895, 201))
        center = (1021, 399)
        draw.ellipse((center[0]-4, center[1]-4, center[0]+4, center[1]+4), outline="white", width=2)
        draw.text((895, 175), "Forward", font=self.label, fill="white")
        for y, fraction in enumerate(np.linspace(1, 0, 396)):
            draw.line((1160, 201+y, 1175, 201+y), fill=tuple(self.color(float(fraction), bytes=True)[:3]))
        draw.text((1184, 198), "-0.50", font=self.label, fill="white")
        draw.text((1184, 575), "-1.25", font=self.label, fill="white")
        draw.text((880, 619), "Height relative to torso (m)", font=self.label, fill="white")
        draw.text((26, 679), f"Sim time {time:4.2f} s     Base rise {z-self.first_z:+.2f} m", font=self.label, fill="white")
        self.encoder.stdin.write(panel.tobytes())
        self.frames += 1

    def close(self):
        self.encoder.stdin.close()
        if self.encoder.wait() or not self.frames:
            raise RuntimeError("Could not encode the RSSM stairs video")


class FootElevationVideo(RSSMVideo):
    """Draw the predicted samples in the same 3D scene as the robot."""

    method_label = "Elevation + WYS"

    def __init__(self, directory, dt, direction):
        import omni.usd
        import torch
        from pxr import UsdGeom

        super().__init__(directory, dt)
        self.direction = direction
        y, x = torch.meshgrid(torch.arange(21) * .05 - .5, torch.arange(33) * .05 - .8, indexing="ij")
        self.grid = torch.stack((x, y, torch.zeros_like(x)), dim=-1).reshape(-1, 3)
        stage = omni.usd.get_context().get_stage()
        self.points = UsdGeom.Points.Define(stage, "/World/RSSM_Elevation")
        self.points.CreateWidthsAttr([.034])
        self.points.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        self.colors = self.points.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)

    def update_grid(self, xyz, elevation):
        from pxr import Vt

        xyz[:, 2] += .075  # Lift markers slightly to keep the overlay visible over the stair mesh.
        colors = self.color(np.clip((elevation + 1.35) / .85, 0, 1))[..., :3]
        self.points.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(xyz))
        self.colors.Set(Vt.Vec3fArray.FromNumpy(colors.astype(np.float32)))

    def frame(self, rgb, height, time, z):
        if self.first_z is None:
            self.first_z = z
        panel = Image.new("RGB", (1280, 720), "#111b28")
        scene = Image.fromarray(rgb[..., :3]).convert("RGB")
        scale = min(1280 / scene.width, 720 / scene.height)
        scene = scene.resize((round(scene.width * scale), round(scene.height * scale)), Image.Resampling.BILINEAR)
        panel.paste(scene, ((1280 - scene.width) // 2, (720 - scene.height) // 2))
        draw = ImageDraw.Draw(panel)
        title = "Stair ascent" if self.direction == "up" else "Stair descent"
        if self.direction == "gap":
            title = "GAP traversal"
        draw.rounded_rectangle((18, 18, 475, 103), radius=10, fill="#111b28")
        draw.text((33, 27), f"G1  /  {title}", font=self.title, fill="white")
        draw.text((33, 69), f"{self.method_label}   {time:05.2f} s   Base dz {z-self.first_z:+.2f} m",
                  font=self.label, fill="white")
        draw.rounded_rectangle((18, 627, 392, 702), radius=10, fill="#111b28")
        draw.text((33, 633), "Predicted elevation relative to torso", font=self.label, fill="white")
        for x, fraction in enumerate(np.linspace(0, 1, 194)):
            draw.line((100+x, 664, 100+x, 681), fill=tuple(self.color(float(fraction), bytes=True)[:3]))
        draw.text((33, 664), "-1.35", font=self.label, fill="white")
        draw.text((305, 664), "-0.50 m", font=self.label, fill="white")
        self.encoder.stdin.write(panel.tobytes())
        self.frames += 1
