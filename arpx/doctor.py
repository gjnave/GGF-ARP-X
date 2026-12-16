"""Diagnostics. Answers "will a render work, and will it be fast?" without rendering."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from . import backend as backendmod
from . import comfyui as comfybundle
from . import gpu as gpumod
from . import models as modelmod
from . import patcher
from .paths import (APP_DIR, APP_ROOT, CONFIG_DIR, EXTRA_MODEL_PATHS,
                    RESOLVED_FILE, load_settings)

# (node class, input name or None for "any enum input", model role)
LOADER_CHECKS: tuple[tuple[str, str | None, str], ...] = (
    ("CheckpointLoaderSimple", "ckpt_name", "ltx_checkpoint"),
    ("LTXVAudioVAELoader", "ckpt_name", "ltx_checkpoint"),
    ("LTXAVTextEncoderLoader", "text_encoder", "ltx_text_encoder"),
    ("LTXAVTextEncoderLoader", "ckpt_name", "ltx_checkpoint"),
    ("LoraLoaderModelOnly", "lora_name", "ltx_distill_lora"),
    ("LoraLoaderModelOnly", "lora_name", "ltx_outpaint_lora"),
    ("LoraLoaderModelOnly", "lora_name", "ltx_dearchive_lora"),
    ("LoraLoaderModelOnly", "lora_name", "qwen_lightning_lora"),
    ("UNETLoader", "unet_name", "qwen_transformer"),
    ("CLIPLoader", "clip_name", "qwen_text_encoder"),
    ("VAELoader", "vae_name", "qwen_vae"),
    ("VAELoader", "vae_name", "ltx_video_vae"),
)


def _hr(title: str) -> None:
    print()
    print(title)
    print("-" * 70)


def check_prompts(backend_python: Path, comfy_url: str) -> list[tuple[str, bool]]:
    """Convert every bundled workflow to an API prompt and validate it.

    Runs under the backend interpreter so it can import the pipeline's own
    converter. Catches the case where a model file exists and is visible but the
    generated job is still invalid - which is how the FP8 checkpoint path failed
    before its widget mapping was fixed.
    """
    import subprocess

    probe = Path(__file__).with_name("_promptprobe.py")
    try:
        proc = subprocess.run(
            [str(backend_python), str(probe), str(APP_DIR), comfy_url],
            capture_output=True, text=True, timeout=420,
        )
        line = next((ln for ln in reversed(proc.stdout.splitlines())
                     if ln.strip().startswith("{")), "")
        data = json.loads(line) if line else {}
    except Exception as exc:
        return [(f"warn could not run the prompt check: {exc}", False)]

    if data.get("error"):
        return [(f"warn {data['error']}", False)]

    out: list[tuple[str, bool]] = []
    for wf in data.get("workflows", []):
        name = Path(wf["file"]).name
        status = wf.get("status", "")
        if status == "ok":
            out.append((f"ok   {name} ({wf.get('node_count', 0)} nodes)", False))
        elif status.startswith("skipped"):
            out.append((f"--   {name}: {status}", False))
        elif status == "PROBLEMS":
            for m in wf.get("missing", []):
                out.append((f"FAIL {name}: required input unset -> {m}", True))
            for b in wf.get("bad_values", []):
                out.append((f"FAIL {name}: {b}", True))
        else:
            out.append((f"warn {name}: {status}", False))
        for u in wf.get("unknown_classes", []):
            out.append((f"warn {name}: backend has no such node class: {u}", False))
    return out or [("warn no workflows checked", False)]


def show_models() -> int:
    data = modelmod.load_resolution()
    if not data:
        print("No config/resolved-models.json yet. Run installer.bat (or "
              "python -m arpx setup) first.")
        return 1
    print("Search roots:")
    for r in data["roots"]:
        print(f"  {r}")
    _hr("Resolved models")
    print(f"{'role':22} {'kind':6} {'size':>8}  file")
    total = 0.0
    for m in data["models"]:
        if m["status"] != "found":
            continue
        total += m["size_gb"]
        star = " " if m["rank"] == 0 else "*"
        print(f"{star}{m['role']:21} {m['kind']:6} {m['size_gb']:7.2f}G  {m['comfy_name']}")
    print(f"\n  total resolved weight bytes: {total:.1f} GB")
    print("  * = a faster candidate was preferred but is not on disk")

    missing = [m for m in data["models"] if m["status"] == "missing"]
    if missing:
        _hr("Missing")
        for m in missing:
            tag = "REQUIRED" if m.get("required") else "optional"
            print(f"  [{tag}] {m['title']}")
            print(f"           source: {m['hf_source'] or 'unknown'}")
            if m.get("note"):
                print(f"           {m['note']}")
    return 0


def show_plan() -> int:
    settings = load_settings()
    target = backendmod.locate(settings)
    if not target:
        print("No ComfyUI backend found; cannot profile the GPU.")
        return 1
    prof = gpumod.detect(target.python)
    ram = gpumod.system_ram_gb()
    plan = gpumod.build_plan(prof, settings, ram)

    _hr("Hardware")
    print(f"  device      : {prof.device}")
    print(f"  arch        : {prof.arch} (sm_{prof.cc[0]}{prof.cc[1]})")
    print(f"  VRAM        : {prof.vram_total_gb:g} GB total, {prof.vram_free_gb:g} GB free")
    print(f"  system RAM  : {ram:g} GB")
    print(f"  torch       : {prof.torch} (CUDA {prof.cuda_build})")
    print(f"  FP8 native  : {prof.fp8_native}   MXFP8 native: {prof.mxfp8_native}")
    print("  kernels     : " + ", ".join(
        f"{k}={v}" for k, v in (prof.libs or {}).items()))

    _hr(f"Speed plan: {plan.profile_name}")
    print(f"  weight format : {plan.weight_format}")
    print(f"  attention     : {plan.attention}")
    print(f"  LTX sampling  : {plan.ltx_steps} steps @ CFG {plan.ltx_cfg:g}")
    print(f"  Qwen sampling : {plan.qwen_steps} steps @ CFG {plan.qwen_cfg:g}")
    print(f"  reserve VRAM  : {plan.reserve_vram_gb:g} GB")
    print("\n  ComfyUI flags:")
    print("    " + " ".join(plan.comfy_args))
    print("\n  Environment:")
    for k, v in plan.env.items():
        print(f"    {k}={v}")
    print("\n  Why:")
    for n in plan.notes:
        print(f"    - {n}")
    return 0


def doctor(start_backend: bool = False) -> int:
    problems: list[str] = []
    warnings: list[str] = []
    settings = load_settings()

    print("=" * 70)
    print("ARP-X doctor")
    print("=" * 70)

    _hr("App layout")
    for label, path, required in (
        ("app root", APP_ROOT, True),
        ("pipeline", APP_DIR / "ai_remaster_gui" / "__main__.py", True),
        ("workflows", APP_DIR / "workflows", True),
        ("settings", CONFIG_DIR / "arpx.json", False),
        ("resolved models", RESOLVED_FILE, True),
        ("extra_model_paths", EXTRA_MODEL_PATHS, True),
    ):
        exists = Path(path).exists()
        print(f"  {'ok  ' if exists else 'MISS'} {label:18} {path}")
        if not exists and required:
            problems.append(f"missing {label}: {path}")

    _hr("External tools")
    for tool in ("git", "ffmpeg", "ffprobe"):
        found = shutil.which(tool)
        print(f"  {'ok  ' if found else 'warn'} {tool:8} {found or 'not on PATH'}")
        if not found and tool == "git":
            problems.append("git is required to install/update the pipeline")
        elif not found:
            warnings.append(f"{tool} not on PATH (the pipeline bundles imageio-ffmpeg, "
                            "but a system ffmpeg is faster and more capable)")

    _hr("Inference backend")
    target = backendmod.locate(settings)
    if not target:
        print("  MISS no ComfyUI backend found")
        print(f"       expected the bundled copy at {comfybundle.COMFY_DIR}")
        problems.append("no ComfyUI backend; run installer.bat")
    else:
        kind = "bundled (self-contained)" if target.bundled else "EXTERNAL (comfy_dir override)"
        print(f"  ok   dir    {target.comfy_dir}")
        print(f"       {kind}")
        if not target.bundled:
            warnings.append(
                "using a ComfyUI outside the app folder; this install is not "
                "portable to another machine until comfy_dir is cleared")
        print(f"  ok   python {target.python}")
        print("       (the GUI and every stage script run on this interpreter)")
        from .provision import ARP_DEPS, check_backend_requirements
        dep_status = check_backend_requirements(target.python, log=lambda m: None)
        for name, present in dep_status.items():
            print(f"  {'ok  ' if present else 'MISS'} dep    {name} ({ARP_DEPS[name]})")
            if not present:
                problems.append(f"pipeline interpreter missing {ARP_DEPS[name]}")
        if not dep_status:
            warnings.append("could not probe the pipeline interpreter for dependencies")
        for name, ok in target.node_status.items():
            required = name in backendmod.REQUIRED_NODES
            tag = "ok  " if ok else ("MISS" if required else "warn")
            extra = "" if required else f"  ({backendmod.OPTIONAL_NODES.get(name, '')})"
            print(f"  {tag} node   {name}{extra}")
            if not ok and required:
                hint = ("re-run installer.bat" if target.bundled
                        else f"install it into {target.comfy_dir / 'custom_nodes'}")
                problems.append(f"required custom node missing: {name} ({hint})")
            elif not ok:
                warnings.append(f"optional node missing: {name}")

    data = modelmod.load_resolution()

    if target:
        _hr("GPU")
        prof = gpumod.detect(target.python)
        if not prof.ok:
            print(f"  MISS {prof.error}")
            problems.append(f"GPU unavailable: {prof.error}")
        else:
            print(f"  ok   {prof.device} | {prof.arch} sm_{prof.cc[0]}{prof.cc[1]} | "
                  f"{prof.vram_total_gb:g} GB")
            print(f"  {'ok  ' if prof.fp8_native else 'warn'} native FP8 matmul: "
                  f"{prof.fp8_native}")
            if not prof.fp8_native:
                warnings.append("no FP8 tensor cores; BF16 weights will be preferred")
            used = prof.vram_total_gb - prof.vram_free_gb
            if used > prof.vram_total_gb * 0.3:
                print(f"  warn {used:.1f} GB VRAM already in use by other processes")
                warnings.append(f"{used:.1f} GB VRAM in use; close GPU apps before "
                                "long outpaint runs")
            for k, v in (prof.libs or {}).items():
                print(f"  {'ok  ' if v else 'warn'} {k}: {v or 'not installed'}")

    _hr("Models")
    if not data:
        print("  MISS no resolved-models.json; run setup")
        problems.append("models not resolved")
    else:
        found = [m for m in data["models"] if m["status"] == "found"]
        print(f"  {len(found)}/{len(data['models'])} roles resolved")
        for m in data["models"]:
            if m["status"] == "found":
                slow = m["kind"] in {"gguf", "fp4"}
                print(f"  {'warn' if slow else 'ok  '} {m['role']:22} [{m['kind']}] "
                      f"{m['comfy_name']}")
                if slow:
                    warnings.append(f"{m['role']} resolved to {m['kind']}")
            elif m.get("required"):
                print(f"  MISS {m['role']:22} {m['hf_source'] or 'no source'}")
                problems.append(f"required model missing: {m['title']}")
            else:
                print(f"  warn {m['role']:22} optional, not present")

    if target:
        _hr("Node-managed weights")
        # Some node packs fetch their own weights outside ARP-X's model plan.
        # A half-finished download here is invisible until a render fails, so
        # it is checked explicitly.
        fvsr = target.comfy_dir / "models" / "FlashVSR-v1.1"
        if not fvsr.is_dir():
            print("  --   FlashVSR weights not downloaded yet "
                  "(~7 GB, fetched on the first Upscale run)")
        else:
            absent = [f for f in patcher.FLASHVSR_REQUIRED if not (fvsr / f).is_file()]
            if absent:
                print(f"  MISS FlashVSR weights incomplete in {fvsr}")
                for f in absent:
                    print(f"       missing {f}")
                print("       An interrupted download leaves the folder present but "
                      "unusable.")
                print(f"       Fix: rename or remove that folder, then re-run the "
                      "Upscale stage to re-download.")
                problems.append("FlashVSR weights are incomplete; the Upscale stage "
                                "will fail until they are re-downloaded")
            else:
                total = sum(f.stat().st_size for f in fvsr.rglob("*") if f.is_file())
                print(f"  ok   FlashVSR weights complete ({total / 1024**3:.1f} GB)")

    _hr("FP8 patches")
    if not APP_DIR.is_dir():
        print("  MISS pipeline not installed")
    else:
        resolutions = []
        if data:
            resolutions = [modelmod.Resolution(**{
                k: v for k, v in m.items() if k in modelmod.Resolution.__annotations__
            }) for m in data["models"]]
        src = patcher.build_source_patches(resolutions)
        for p in src:
            f = APP_DIR / p.rel_path
            if not f.is_file():
                print(f"  warn {p.rel_path}: not present")
                continue
            text = f.read_text(encoding="utf-8", errors="replace")
            # Match apply_source_patches: insertion patches keep `find` inside
            # `replace`, so presence of `replace` is the authoritative signal.
            if p.replace in text:
                print(f"  ok   {p.rel_path}: FP8 default active")
            elif p.find in text:
                print(f"  warn {p.rel_path}: still on the upstream default")
                warnings.append(f"unpatched: {p.rel_path} ({p.why})")
            else:
                print(f"  warn {p.rel_path}: anchor not found (upstream changed?)")

    if start_backend and target:
        _hr("Backend boot test")
        prof = gpumod.detect(target.python)
        plan = gpumod.build_plan(prof, settings, gpumod.system_ram_gb())
        b = backendmod.ComfyBackend(target, settings, plan)
        if b.start(log=lambda m: print("  " + str(m))):
            info = backendmod.object_info(b.url)
            classes = set(info.keys())
            needed = {n for names in backendmod.REQUIRED_NODES.values() for n in names}
            absent = sorted(needed - classes)
            print(f"  backend exposes {len(classes)} node classes")
            if absent:
                print(f"  MISS node classes absent: {', '.join(absent)}")
                problems.append(f"backend missing node classes: {', '.join(absent)}")
            else:
                print(f"  ok   all {len(needed)} required node classes present")

            print()
            print("  Loader targets (can the backend actually see each file?)")
            for node_class, input_name, role in LOADER_CHECKS:
                res = next((m for m in (data or {}).get("models", [])
                            if m["role"] == role and m["status"] == "found"), None)
                if not res:
                    continue
                ok_load, where = backendmod.backend_can_load(
                    info, node_class, res["comfy_name"], input_name)
                print(f"    {'ok  ' if ok_load else 'FAIL'} "
                      f"{node_class}.{where or input_name} <- {res['comfy_name']}")
                if not ok_load:
                    problems.append(
                        f"{node_class} cannot see {res['comfy_name']}; the stage "
                        "will fail at validation")

            print()
            print("  Prompt build (does each workflow convert to a valid job?)")
            for line, is_problem in check_prompts(target.python, b.url):
                print("    " + line)
                if is_problem:
                    problems.append(line)
            b.stop(log=lambda m: print("  " + str(m)))
        else:
            problems.append("backend failed to boot")

    _hr("Summary")
    if problems:
        print(f"  {len(problems)} problem(s):")
        for p in problems:
            print(f"    FAIL {p}")
    if warnings:
        print(f"  {len(warnings)} warning(s):")
        for w in warnings:
            print(f"    warn {w}")
    if not problems and not warnings:
        print("  All checks passed.")
    elif not problems:
        print("\n  No blocking problems. The app should run.")
    print()
    return 1 if problems else 0
