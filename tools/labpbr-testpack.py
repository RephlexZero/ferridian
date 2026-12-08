#!/usr/bin/env python3
"""tools/labpbr-testpack.py <out-dir> — write a small labPBR 1.3 test resource pack.

Procedural `_n` (normal, AO, height) and `_s` (smoothness, F0 or metal id,
porosity or subsurface, emission) companions for a handful of vanilla blocks,
chosen to cover what the ferrous terrain shader reads:

  stone, cobblestone, oak_planks, grass_block_top   bumps and dielectric specular
  iron_block, gold_block, copper_block              bevelled panels, metal ids 230/231/234
  polished_diorite                                  a specular map that beats the per-material guess
  dirt                                              `_n` only: specular falls back to the guess
  diamond_ore                                       `_s` emission on the gems' corners only

Everything is 16x16 like the vanilla textures, written with the standard
library only. Point the game at it with `options.txt`'s resourcePacks, or
`tools/capture.sh`'s FERRIDIAN_TEST_RESOURCEPACK.
"""
import math
import random
import struct
import sys
import zlib
from pathlib import Path

SIZE = 16


def write_png(path: Path, pixels):
    """pixels: SIZE*SIZE (r, g, b, a) tuples, row-major, top row first."""
    raw = bytearray()
    for y in range(SIZE):
        raw.append(0)
        for x in range(SIZE):
            raw.extend(bytes(max(0, min(255, int(round(c)))) for c in pixels[y * SIZE + x]))

    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", SIZE, SIZE, 8, 6, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(raw), 9))
    png += chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def normal_map(height, ao_strength=0.6, slope=4.0):
    """height: SIZE*SIZE floats in [0, 1], 1 = top. Wraps at the edges (block
    textures tile). Returns labPBR `_n` texels: DirectX normal (green toward
    +y, down the image), AO from local concavity, height in alpha."""
    def h(x, y):
        return height[(y % SIZE) * SIZE + (x % SIZE)]

    out = []
    for y in range(SIZE):
        for x in range(SIZE):
            dx = (h(x + 1, y) - h(x - 1, y)) * 0.5 * slope
            dy = (h(x, y + 1) - h(x, y - 1)) * 0.5 * slope
            nx, ny, nz = -dx, -dy, 1.0
            length = math.sqrt(nx * nx + ny * ny + nz * nz)
            nx, ny = nx / length, ny / length
            around = sum(h(x + i, y + j) for i in (-1, 0, 1) for j in (-1, 0, 1)) / 9.0
            ao = 1.0 - max(0.0, around - h(x, y)) * ao_strength * 4.0
            out.append((
                (nx * 0.5 + 0.5) * 255,
                (ny * 0.5 + 0.5) * 255,
                max(0.0, ao) * 255,
                max(1.0, h(x, y) * 255),
            ))
    return out


def value_noise(seed, cells):
    rng = random.Random(seed)
    grid = [[rng.random() for _ in range(cells)] for _ in range(cells)]

    def sample(x, y):
        fx, fy = x / SIZE * cells, y / SIZE * cells
        x0, y0 = int(fx), int(fy)
        tx, ty = fx - x0, fy - y0
        tx, ty = tx * tx * (3 - 2 * tx), ty * ty * (3 - 2 * ty)
        g = lambda i, j: grid[j % cells][i % cells]
        top = g(x0, y0) * (1 - tx) + g(x0 + 1, y0) * tx
        bottom = g(x0, y0 + 1) * (1 - tx) + g(x0 + 1, y0 + 1) * tx
        return top * (1 - ty) + bottom * ty

    return [sample(x, y) for y in range(SIZE) for x in range(SIZE)]


def mix(a, b, weights):
    return [x * (1 - weights) + y * weights for x, y in zip(a, b)]


def stone_height():
    return mix(value_noise(1, 4), value_noise(2, 8), 0.45)


def cobble_height():
    rng = random.Random(3)
    seeds = [(rng.uniform(0, SIZE), rng.uniform(0, SIZE)) for _ in range(9)]
    out = []
    for y in range(SIZE):
        for x in range(SIZE):
            d = sorted(
                math.hypot(min(abs(x - sx), SIZE - abs(x - sx)), min(abs(y - sy), SIZE - abs(y - sy)))
                for sx, sy in seeds
            )
            edge = d[1] - d[0]  # distance to the nearest cell border
            out.append(min(1.0, edge / 2.5) * 0.85 + 0.15 * (1 - d[0] / 8))
    return out


def planks_height():
    grain = value_noise(4, 16)
    out = []
    for y in range(SIZE):
        for x in range(SIZE):
            groove = 0.0 if y % 4 == 3 else 1.0
            out.append(groove * (0.8 + 0.2 * grain[(y * SIZE + (x * 3) % SIZE)]))
    return out


def panel_height(inset=2):
    out = []
    for y in range(SIZE):
        for x in range(SIZE):
            edge = min(x, y, SIZE - 1 - x, SIZE - 1 - y)
            out.append(1.0 if edge < 1 else 0.55 if edge < inset else 0.75)
    return out


def grass_height():
    return mix(value_noise(5, 8), value_noise(6, 16), 0.6)


def specular(smoothness, f0, porosity_or_sss=0, emission=255, vary=None, seed=7):
    """Uniform `_s` with optional smoothness variation (0..1 noise weight)."""
    noise = value_noise(seed, 8)
    out = []
    for i in range(SIZE * SIZE):
        s = smoothness
        if vary:
            s = smoothness * (1 - vary) + smoothness * vary * 2 * noise[i]
        out.append((s * 255, f0, porosity_or_sss, emission))
    return out


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = Path(sys.argv[1])
    block = root / "assets/minecraft/textures/block"
    (root / "pack.mcmeta").parent.mkdir(parents=True, exist_ok=True)
    (root / "pack.mcmeta").write_text(
        '{\n  "pack": {\n    "description": "labPBR 1.3 test pack (Ferridian)",\n'
        '    "min_format": 97,\n    "max_format": 97\n  }\n}\n'
    )

    write_png(block / "stone_n.png", normal_map(stone_height(), slope=3.0))
    write_png(block / "stone_s.png", specular(0.30, 10, porosity_or_sss=40, vary=0.6))
    write_png(block / "cobblestone_n.png", normal_map(cobble_height(), slope=5.0))
    write_png(block / "cobblestone_s.png", specular(0.25, 10, porosity_or_sss=45, vary=0.5, seed=8))
    write_png(block / "oak_planks_n.png", normal_map(planks_height(), slope=4.0))
    write_png(block / "oak_planks_s.png", specular(0.45, 10, porosity_or_sss=12, vary=0.3, seed=9))
    write_png(block / "grass_block_top_n.png", normal_map(grass_height(), slope=3.0))
    write_png(block / "grass_block_top_s.png", specular(0.20, 8, porosity_or_sss=140))
    for name, metal, smooth in (("iron_block", 230, 0.82), ("gold_block", 231, 0.88), ("copper_block", 234, 0.70)):
        write_png(block / f"{name}_n.png", normal_map(panel_height(), ao_strength=0.4, slope=3.0))
        write_png(block / f"{name}_s.png", specular(smooth, metal, vary=0.15, seed=metal))
    write_png(block / "polished_diorite_s.png", specular(0.92, 14, porosity_or_sss=2))
    write_png(block / "dirt_n.png", normal_map(mix(value_noise(10, 8), value_noise(11, 16), 0.5), slope=3.0))
    # Diamond ore: stone's bumps, and the 2x2 corners of each 4x4 cell glow.
    write_png(block / "diamond_ore_n.png", normal_map(stone_height(), slope=3.0))
    ore = specular(0.30, 10, porosity_or_sss=40, vary=0.6)
    ore = [
        (r, 200, b, 160) if (i % SIZE) % 8 < 2 and (i // SIZE) % 8 < 2 else (r, g, b, a)
        for i, (r, g, b, a) in enumerate(ore)
    ]
    write_png(block / "diamond_ore_s.png", ore)
    print(f"labPBR test pack written to {root}")


if __name__ == "__main__":
    main()
