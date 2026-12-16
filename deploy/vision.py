"""Calibrated optical-depth preprocessing for the G1 deployment."""

import cv2
import numpy as np

from .calibration import K64
from .errors import NotReady


def stamp(msg):
    t = msg.header.stamp
    return t.sec + t.nanosec * 1e-9


def rectify_grid(info):
    """Rectified optical-Z (CameraInfo.P) to 64x36 training rays, pixel centers."""
    p = np.asarray(info.p).reshape(3, 4)
    if not np.isfinite(p).all() or min(p[0, 0], p[1, 1]) <= 0 or abs(p[0, 1]) + abs(p[1, 0]) > 1e-6:
        raise ValueError("Invalid rectified depth CameraInfo.P")
    v, u = np.mgrid[:36, :64]
    x = (u + 0.5 - K64[0, 2]) * p[0, 0] / K64[0, 0] + p[0, 2]
    y = (v + 0.5 - K64[1, 2]) * p[1, 1] / K64[1, 1] + p[1, 2]
    return x.astype(np.float32), y.astype(np.float32)


def read_depth(image, info, maps):
    if (image.width, image.height, image.header.frame_id) != (
        info.width,
        info.height,
        info.header.frame_id,
    ):
        raise NotReady("Depth image and CameraInfo do not match")
    formats = {"16UC1": ("u2", 0.001), "32FC1": ("f4", 1.0)}
    if image.encoding not in formats:
        raise ValueError("Expected rectified 16UC1 (mm) or 32FC1 (m) depth")
    fmt, scale = formats[image.encoding]
    dtype = np.dtype((">" if image.is_bigendian else "<") + fmt)
    if image.step < image.width * dtype.itemsize:
        raise ValueError("Invalid depth row stride")
    raw = np.ndarray(
        (image.height, image.width),
        buffer=memoryview(image.data),
        dtype=dtype,
        strides=(image.step, dtype.itemsize),
    )
    z = cv2.remap(
        raw.astype(dtype.newbyteorder("="), copy=False),
        *maps,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
    )
    z = z.astype(np.float32) * scale
    z[~np.isfinite(z) | (z < 0.10)] = 0
    if not (z[18:, 16:-16] > 0).any():
        raise NotReady("No depth in policy crop")
    return np.minimum(z, 2.5)
