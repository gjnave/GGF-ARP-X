"""Build the distributable zip.

Ships source only. Everything `installer.bat` provisions on the target machine is
excluded, which is what keeps the download small and, more importantly, keeps
one machine's state out of another machine's install:

* `config/` holds absolute paths discovered on the build machine
* `runtime/`, `comfyui/`, `app/` are installed fresh from pinned sources
* `models/` is tens of GB of separately-licensed weights
* `logs/`, `workspace/` are run artefacts

The result is a few hundred KB that expands into a full install.
"""

from __future__ import annotations

import zipfile
from datetime import datetime
from pathlib import Path

from . import __version__
from .paths import APP_ROOT

# Files and directories that make up the product.
INCLUDE_FILES = (
    "installer.bat",
    "run.bat",
    "doctor.bat",
    "speed.bat",
    "package.bat",
    "README.md",
    "about.nfo",
    "disclaimer.md",
)
INCLUDE_DIRS = ("arpx", "docs")

# Never shipped, whatever else matches.
EXCLUDE_NAMES = {"__pycache__", ".git", ".mypy_cache", ".pytest_cache"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".log", ".corrupt", ".arpx-orig", ".part"}


def _wanted(path: Path) -> bool:
    if any(part in EXCLUDE_NAMES for part in path.parts):
        return False
    return path.suffix.lower() not in EXCLUDE_SUFFIXES


def collect(root: Path = APP_ROOT) -> list[Path]:
    files: list[Path] = []
    for name in INCLUDE_FILES:
        p = root / name
        if p.is_file():
            files.append(p)
    for name in INCLUDE_DIRS:
        d = root / name
        if not d.is_dir():
            continue
        files += [p for p in sorted(d.rglob("*")) if p.is_file() and _wanted(p)]
    return files


def audit(files: list[Path], root: Path = APP_ROOT) -> list[str]:
    """Flag anything that would leak this machine into the package."""
    problems: list[str] = []
    build_root = str(root).lower()
    for p in files:
        if p.suffix.lower() not in {".py", ".bat", ".md", ".nfo", ".txt", ".yaml", ".json"}:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            problems.append(f"{p.name}: unreadable ({exc})")
            continue
        rel = p.relative_to(root)
        lowered = text.lower()
        if build_root in lowered:
            problems.append(f"{rel}: contains this machine's install path")
        # A quoted drive-letter literal in shipped source is almost always a
        # machine-specific path. The patterns are built at runtime so this file
        # does not trip its own check.
        for letter in "cdefgh":
            for quote in ('"', "'"):
                if quote + letter + ":" + chr(92) in lowered:
                    problems.append(f"{rel}: hardcoded drive path {letter}:\\...")
                    break
            else:
                continue
            break
    return problems


def build(dest: Path | None = None, root: Path = APP_ROOT, log=print) -> Path | None:
    files = collect(root)
    stamp = datetime.now().strftime("%Y%m%d")
    dest = dest or (root.parent / f"ARP-X-{__version__}-{stamp}.zip")

    log("Packaging ARP-X " + __version__)
    log("-" * 62)
    log(f"  {len(files)} file(s) from {root}")

    problems = audit(files, root)
    if problems:
        log("\n  Refusing to package - these would leak build-machine state:")
        for p in problems:
            log(f"    {p}")
        return None
    log("  audit: no machine-specific paths in shipped source")

    total = 0
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in files:
            rel = p.relative_to(root)
            zf.write(p, arcname=str(Path("ARP-X") / rel))
            total += p.stat().st_size

    size = dest.stat().st_size
    log(f"\n  wrote {dest}")
    log(f"  {len(files)} files, {total / 1024:.0f} KB raw -> {size / 1024:.0f} KB compressed")
    log("")
    log("  The target machine needs: Windows, an NVIDIA GPU, Python 3.10+, Git.")
    log("  Unzip it, run installer.bat, and it provisions ComfyUI, CUDA PyTorch,")
    log("  the custom nodes, the pipeline and the model weights by itself.")
    return dest


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="arpx package")
    ap.add_argument("--out", help="output zip path")
    args = ap.parse_args(argv)
    dest = build(Path(args.out) if args.out else None)
    return 0 if dest else 1
