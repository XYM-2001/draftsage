"""Generate original geometric DraftSage app icons (.ico and .png) with pure Python.

Produces:
  - packaging/assets/draftsage.png (512x512 RGBA PNG)
  - packaging/assets/draftsage.ico (multi-resolution 16, 24, 32, 48, 64, 128, 256px Windows ICO)
  - frontend/public/favicon.svg    (crisp vector favicon)

Uses only Python stdlib (`struct`, `zlib`, `math`) so CI never needs extra imaging dependencies.
"""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "packaging" / "assets"
FRONTEND_PUBLIC = ROOT / "frontend" / "public"


def _point_in_polygon(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _dist_point_to_segment(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _hex_vertices(cx: float, cy: float, r: float) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for k in range(6):
        ang = math.radians(60 * k - 90)
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return pts


def _diamond_vertices(cx: float, cy: float, rx: float, ry: float) -> list[tuple[float, float]]:
    return [(cx, cy - ry), (cx + rx, cy), (cx, cy + ry), (cx - rx, cy)]


def _blend(dst: tuple[int, int, int, int], src: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    sa = src[3] / 255.0
    da = dst[3] / 255.0
    out_a = sa + da * (1.0 - sa)
    if out_a <= 0:
        return (0, 0, 0, 0)
    r = int(round((src[0] * sa + dst[0] * da * (1.0 - sa)) / out_a))
    g = int(round((src[1] * sa + dst[1] * da * (1.0 - sa)) / out_a))
    b = int(round((src[2] * sa + dst[2] * da * (1.0 - sa)) / out_a))
    return (max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b)), int(round(out_a * 255)))


def _render_rgba(size: int) -> bytes:
    """Render an original dark-obsidian + hextech-gold + emerald geometric DraftSage emblem."""
    cx = size / 2.0
    cy = size / 2.0
    pad = size * 0.06
    corner_r = size * 0.21
    outer_hex = _hex_vertices(cx, cy, size * 0.36)
    inner_hex = _hex_vertices(cx, cy, size * 0.27)
    gem = _diamond_vertices(cx, cy, size * 0.135, size * 0.19)
    stroke_w = max(1.3, size * 0.036)

    buf = bytearray(size * size * 4)
    for y in range(size):
        py = y + 0.5
        t_y = y / max(1, size - 1)
        for x in range(size):
            px = x + 0.5
            # Rounded square badge SDF
            qx = abs(px - cx) - (size / 2.0 - pad - corner_r)
            qy = abs(py - cy) - (size / 2.0 - pad - corner_r)
            sdf = math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - corner_r
            if sdf > 1.0:
                continue

            alpha = max(0.0, min(1.0, 0.5 - sdf))
            # Obsidian navy vertical gradient background
            bg_r = int(17 + (11 - 17) * t_y)
            bg_g = int(24 + (15 - 24) * t_y)
            bg_b = int(35 + (21 - 35) * t_y)
            col = (bg_r, bg_g, bg_b, int(round(alpha * 255)))

            # Subtle gold outer bezel ring
            if -max(1.5, size * 0.032) <= sdf <= 0.5:
                bezel_a = int(round(alpha * 165))
                col = _blend(col, (201, 162, 75, bezel_a))

            # Subtle inner dark-slate hex fill
            if _point_in_polygon(px, py, outer_hex):
                col = _blend(col, (27, 38, 55, int(round(alpha * 180))))

            # Crisp hextech-gold hexagon outline
            min_d = 9999.0
            for i in range(6):
                ax, ay = outer_hex[i]
                bx, by = outer_hex[(i + 1) % 6]
                min_d = min(min_d, _dist_point_to_segment(px, py, ax, ay, bx, by))
            if min_d <= stroke_w + 0.8:
                cov = max(0.0, min(1.0, (stroke_w + 0.5 - min_d)))
                gold_r = int(232 - 28 * t_y)
                gold_g = int(198 - 34 * t_y)
                gold_b = int(108 - 30 * t_y)
                col = _blend(col, (gold_r, gold_g, gold_b, int(round(cov * 255))))

            # Subtle inner emerald ring accent
            in_d = 9999.0
            for i in range(6):
                ax, ay = inner_hex[i]
                bx, by = inner_hex[(i + 1) % 6]
                in_d = min(in_d, _dist_point_to_segment(px, py, ax, ay, bx, by))
            if in_d <= max(0.9, size * 0.012) + 0.6:
                cov = max(0.0, min(1.0, (max(0.9, size * 0.012) + 0.4 - in_d)))
                col = _blend(col, (52, 211, 153, int(round(cov * 110))))

            # Center luminous gold-to-emerald tactical diamond crystal
            if _point_in_polygon(px, py, gem):
                left_facet = px < cx
                if left_facet:
                    col = _blend(col, (240, 208, 122, 250))
                else:
                    col = _blend(col, (201, 162, 75, 245))
                if py < cy:
                    col = _blend(col, (255, 246, 205, 55))

            idx = (y * size + x) * 4
            buf[idx : idx + 4] = bytes(col)
    return bytes(buf)


def _encode_png(width: int, height: int, rgba: bytes) -> bytes:
    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw_rows = bytearray()
    stride = width * 4
    for y in range(height):
        raw_rows.append(0)  # filter type 0 (None)
        raw_rows.extend(rgba[y * stride : (y + 1) * stride])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=9)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _encode_ico(png_images: list[tuple[int, bytes]]) -> bytes:
    """Pack multiple PNG-compressed sizes into a standard Windows .ico file."""
    count = len(png_images)
    header = struct.pack("<HHH", 0, 1, count)
    offset = 6 + count * 16
    entries = bytearray()
    blobs = bytearray()
    for size, png_data in png_images:
        dim = 0 if size >= 256 else size
        entries.extend(struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png_data), offset))
        blobs.extend(png_data)
        offset += len(png_data)
    return header + bytes(entries) + bytes(blobs)


FAVICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#17202e"/>
      <stop offset="100%" stop-color="#0b0f14"/>
    </linearGradient>
    <linearGradient id="gold" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#f0d07a"/>
      <stop offset="100%" stop-color="#c9a24b"/>
    </linearGradient>
  </defs>
  <rect x="3" y="3" width="58" height="58" rx="14" fill="url(#bg)" stroke="#c9a24b" stroke-opacity="0.55" stroke-width="2"/>
  <polygon points="32,10 51,21 51,43 32,54 13,43 13,21" fill="#1b2637" stroke="url(#gold)" stroke-width="3" stroke-linejoin="round"/>
  <polygon points="32,16 45,24 45,40 32,48 19,40 19,24" fill="none" stroke="#34d399" stroke-opacity="0.4" stroke-width="1.2"/>
  <polygon points="32,20 40,32 32,44 24,32" fill="url(#gold)"/>
</svg>
"""


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    FRONTEND_PUBLIC.mkdir(parents=True, exist_ok=True)

    ico_sizes = [16, 24, 32, 48, 64, 128, 256]
    ico_pngs: list[tuple[int, bytes]] = []
    for s in ico_sizes:
        png = _encode_png(s, s, _render_rgba(s))
        ico_pngs.append((s, png))
        if s == 256:
            (ASSETS_DIR / "draftsage-256.png").write_bytes(png)

    # 512x512 master PNG for macOS iconutil, Linux desktop icon & MSIX store assets
    png_512 = _encode_png(512, 512, _render_rgba(512))
    (ASSETS_DIR / "draftsage.png").write_bytes(png_512)
    (ASSETS_DIR / "draftsage.ico").write_bytes(_encode_ico(ico_pngs))
    (FRONTEND_PUBLIC / "favicon.svg").write_text(FAVICON_SVG, encoding="utf-8")
    print(f"Generated icons in {ASSETS_DIR} and {FRONTEND_PUBLIC / 'favicon.svg'}")


if __name__ == "__main__":
    main()
