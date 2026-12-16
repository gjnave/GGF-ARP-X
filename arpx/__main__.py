"""ARP-X command line.

    python -m arpx setup       provision / re-provision (installer.bat runs this)
    python -m arpx run         launch backend + GUI (run.bat runs this)
    python -m arpx doctor      diagnose without starting anything heavy
    python -m arpx models      show model resolution
    python -m arpx plan        show the GPU speed plan
    python -m arpx revert      undo all FP8 source/workflow patches
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="arpx", description="FP8-first film remaster studio")
    sub = parser.add_subparsers(dest="cmd")

    p_setup = sub.add_parser("setup", help="provision the app (idempotent)")
    p_setup.add_argument("--skip-clone", action="store_true",
                         help="do not clone/update the pipeline source")
    p_setup.add_argument("--skip-deps", action="store_true",
                         help="do not touch Python dependencies")
    p_setup.add_argument("--no-download", action="store_true",
                         help="do not fetch missing weights")
    p_setup.add_argument("--rescan", action="store_true",
                         help="search the drives again for existing model folders")

    sub.add_parser("run", help="start the backend and the GUI")
    p_doc = sub.add_parser("doctor", help="report on the install without rendering")
    p_doc.add_argument("--start-backend", action="store_true",
                       help="also boot the backend and verify node classes")
    sub.add_parser("models", help="show resolved model files")
    sub.add_parser("plan", help="show the GPU speed plan and ComfyUI flags")
    sub.add_parser("revert", help="undo every ARP-X patch from .arpx-orig backups")
    p_pkg = sub.add_parser("package", help="build the distributable zip")
    p_pkg.add_argument("--out", help="output zip path")

    args = parser.parse_args(argv)
    cmd = args.cmd or "run"

    if cmd == "setup":
        from .provision import setup
        report = setup(skip_clone=args.skip_clone, skip_deps=args.skip_deps,
                       download=not args.no_download, rescan=args.rescan)
        if args.no_download and all(step["ok"] for step in report["steps"] if step["name"]!="models") and report["steps"]:
            return 0
        return 0 if report["ok"] else 1

    if cmd == "run":
        from .launcher import run
        return run()

    if cmd == "doctor":
        from .doctor import doctor
        return doctor(start_backend=args.start_backend)

    if cmd == "models":
        from .doctor import show_models
        return show_models()

    if cmd == "plan":
        from .doctor import show_plan
        return show_plan()

    if cmd == "package":
        from .package import main as pkg_main
        return pkg_main(["--out", args.out] if args.out else [])

    if cmd == "revert":
        from . import patcher
        from .paths import APP_DIR
        records = patcher.revert(APP_DIR)
        if not records:
            print("Nothing to revert (no .arpx-orig backups found).")
            return 0
        for r in records:
            print(f"  [{r.status}] {r.target} {r.detail}")
        print(f"Reverted {sum(1 for r in records if r.status == 'applied')} file(s).")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
