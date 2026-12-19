"""Draw the StockAI icon (three candles on a dark tile) and write assets/stockai.ico.

Pure numpy + zlib: each size is rendered at 4x and box-filtered for anti-aliasing,
then stored as a PNG inside the .ico container (supported since Windows Vista).
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "stockai.ico"
SIZES = (16, 24, 32, 48, 64, 128, 256)

BG = (19, 23, 34)        # #131722
GRID = (42, 46, 57)      # #2a2e39
UP = (235, 98, 99)       # #eb6263  (Korean convention: up = red)
DOWN = (51, 140, 237)    # #338ced  (down = blue)


def rounded_mask(n: int, radius: float) -> np.ndarray:
    y, x = np.mgrid[0:n, 0:n] + 0.5
    cx = np.clip(x, radius, n - radius)
    cy = np.clip(y, radius, n - radius)
    return ((x - cx) ** 2 + (y - cy) ** 2) <= radius**2


def rect(img: np.ndarray, alpha: np.ndarray, x0, y0, x1, y1, color) -> None:
    n = img.shape[0]
    xs = slice(max(0, int(round(x0 * n))), min(n, int(round(x1 * n))))
    ys = slice(max(0, int(round(y0 * n))), min(n, int(round(y1 * n))))
    img[ys, xs] = color
    alpha[ys, xs] = 1.0


def render(size: int) -> np.ndarray:
    ss = 4
    n = size * ss
    img = np.zeros((n, n, 3), dtype=float)
    alpha = np.zeros((n, n), dtype=float)
    tile = rounded_mask(n, n * 0.22)
    img[tile] = BG
    alpha[tile] = 1.0
    if size >= 32:  # faint grid only where it can be seen
        for gy in (0.34, 0.56, 0.78):
            rect(img, alpha, 0.12, gy - 0.006, 0.88, gy + 0.006, GRID)
        img[~tile] = 0
        alpha[~tile] = 0
    # (center x, wick top, wick bottom, body top, body bottom, color)
    candles = [
        (0.27, 0.40, 0.84, 0.48, 0.74, DOWN),
        (0.50, 0.28, 0.76, 0.36, 0.64, UP),
        (0.73, 0.12, 0.62, 0.18, 0.50, UP),
    ]
    body_w = 0.15
    wick_w = 0.035 if size >= 32 else 0.06
    for cx, wt, wb, bt, bb, col in candles:
        rect(img, alpha, cx - wick_w / 2, wt, cx + wick_w / 2, wb, col)
        rect(img, alpha, cx - body_w / 2, bt, cx + body_w / 2, bb, col)
    # box filter down to the target size
    img = img.reshape(size, ss, size, ss, 3)
    alpha = alpha.reshape(size, ss, size, ss)
    a = alpha.mean(axis=(1, 3))
    rgb = (img * alpha[..., None]).sum(axis=(1, 3)) / np.maximum(alpha.sum(axis=(1, 3)), 1e-9)[..., None]
    out = np.zeros((size, size, 4), dtype=np.uint8)
    out[..., :3] = np.clip(rgb, 0, 255).round()
    out[..., 3] = np.clip(a * 255, 0, 255).round()
    return out


def png_bytes(rgba: np.ndarray) -> bytes:
    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def write_ico(path: Path, images: list[np.ndarray]) -> None:
    pngs = [png_bytes(im) for im in images]
    header = struct.pack("<HHH", 0, 1, len(pngs))
    offset = 6 + 16 * len(pngs)
    entries = b""
    for im, data in zip(images, pngs, strict=True):
        s = im.shape[0]
        entries += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + entries + b"".join(pngs))


def main() -> None:
    images = [render(s) for s in SIZES]
    write_ico(OUT, images)
    (OUT.parent / "stockai-256.png").write_bytes(png_bytes(images[-1]))
    print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
