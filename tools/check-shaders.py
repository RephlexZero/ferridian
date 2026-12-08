#!/usr/bin/env python3
"""Compile a pack's GLSL core-shader overrides offline, in every variant the
game builds them in, so a typo costs seconds instead of a game launch.

    tools/check-shaders.py [packs/ferrous/resourcepack]

Resolves `#include <ns:path>` the way the game does (the pack first, then
vanilla's shaders, pulled out of the Loom-cached client jar on first use),
injects each variant's defines after `#version`, and hands the result to
glslangValidator. Exit status is non-zero if any variant fails; errors are
reported against the original file and line.
"""

import os
import re
import shutil
import subprocess
import sys
import tomllib
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MC_VERSION = re.search(
    r"^minecraft_version=(.+)$", (ROOT / "shim/gradle.properties").read_text(), re.M
).group(1).strip()
VANILLA_CACHE = ROOT / "target" / "vanilla-shaders" / MC_VERSION


def load_variants() -> dict[str, list[list[str]]]:
    """Define sets per core shader, from tools/shader-variants.toml (the same
    matrix `ferridian check` walks); anything unlisted is checked bare."""
    table = tomllib.loads((ROOT / "tools/shader-variants.toml").read_text())
    sets = table.get("sets", {})

    def expand(variant: list[str]) -> list[str]:
        out: list[str] = []
        for define in variant:
            out += sets[define[1:]] if define.startswith("@") else [define]
        return out

    return {shader: [expand(v) for v in variants] for shader, variants in table.get("variants", {}).items()}


VARIANTS = load_variants()

INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]')


def vanilla_root() -> Path:
    marker = VANILLA_CACHE / "assets/minecraft/shaders"
    if marker.is_dir():
        return VANILLA_CACHE
    jar = Path.home() / f".gradle/caches/fabric-loom/{MC_VERSION}/minecraft-client.jar"
    if not jar.is_file():
        sys.exit(f"no cached client jar at {jar}; run a shim build once (cd shim && gradle :fabric:build)")
    with zipfile.ZipFile(jar) as z:
        for name in z.namelist():
            if name.startswith("assets/minecraft/shaders/") and not name.endswith("/"):
                z.extract(name, VANILLA_CACHE)
    return VANILLA_CACHE


def resolve(ref: str, roots: list[Path]) -> Path:
    ns, _, path = ref.partition(":") if ":" in ref else ("minecraft", "", ref)
    for root in roots:
        candidate = root / "assets" / ns / "shaders" / "include" / path
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(ref)


def expand(path: Path, roots: list[Path], out: list[str], origin: list[tuple[Path, int]], seen: set) -> None:
    for number, line in enumerate(path.read_text().splitlines(), 1):
        m = INCLUDE.match(line)
        if m:
            target = resolve(m.group(1), roots)
            if target not in seen:
                seen.add(target)
                expand(target, roots, out, origin, seen)
            continue
        out.append(line)
        origin.append((path, number))


def compile_variant(source: Path, stage: str, defines: list[str], roots: list[Path], work: Path) -> list[str]:
    lines: list[str] = []
    origin: list[tuple[Path, int]] = []
    expand(source, roots, lines, origin, set())
    # #version (and its #extension lines) stay first; defines go right after,
    # which is where the game puts them.
    head = 0
    while head < len(lines) and (lines[head].startswith("#version") or lines[head].startswith("#extension")):
        head += 1
    injected = [f"#define {d.replace('=', ' ', 1)}" for d in defines]
    text = lines[:head] + injected + lines[head:]
    where = origin[:head] + [(Path("<define>"), 0)] * len(injected) + origin[head:]
    out = work / f"shader.{stage}"
    out.write_text("\n".join(text) + "\n")
    result = subprocess.run(
        ["glslangValidator", "-V", "--auto-map-bindings", "--auto-map-locations", "-o", os.devnull, str(out)],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return []
    errors = []
    for message in (result.stdout + result.stderr).splitlines():
        m = re.match(r"ERROR: (?:[^:]*:)?(\d+): (.*)", message)
        if m:
            line = int(m.group(1))
            path, number = where[line - 1] if 0 < line <= len(where) else (out, line)
            errors.append(f"{path}:{number}: {m.group(2)}")
        elif message.startswith("ERROR") and "compilation errors" not in message:
            errors.append(message)
    return errors or [result.stdout.strip()]


def main() -> int:
    if not shutil.which("glslangValidator"):
        sys.exit("glslangValidator not found (install glslang)")
    pack = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "packs/ferrous/resourcepack").resolve()
    roots = [pack, vanilla_root()]
    # Core-shader overrides, keyed by stem; Sodium's terrain shaders, keyed
    # by their id (sodium:blocks/<name>).
    sources = [(s, s.stem) for s in sorted((pack / "assets/minecraft/shaders/core").glob("*.[vf]sh"))]
    sources += [(s, f"sodium:blocks/{s.stem}") for s in sorted((pack / "assets/sodium/shaders/blocks").glob("*.[vf]sh"))]
    failures = 0
    checked = 0
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for source, key in sources:
            stage = "vert" if source.suffix == ".vsh" else "frag"
            for variant in VARIANTS.get(key, [[]]):
                for ferridian in ([], ["FERRIDIAN"]):
                    # A FERRIDIAN_* define only ever comes from the shim,
                    # alongside FERRIDIAN, so it has no bare variant.
                    if not ferridian and any(d.startswith("FERRIDIAN_") for d in variant):
                        continue
                    defines = ferridian + variant
                    checked += 1
                    errors = compile_variant(source, stage, defines, roots, work)
                    if errors:
                        failures += 1
                        label = " ".join(defines) or "(no defines)"
                        print(f"FAIL {source.relative_to(pack)} [{label}]")
                        for e in errors[:8]:
                            print(f"    {e}")
    print(f"{checked - failures}/{checked} shader variants compile")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
