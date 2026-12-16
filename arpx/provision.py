"""One-time (and re-runnable) provisioning: fetch the pipeline, wire it up.

Everything here is idempotent.  Re-running `setup` after an upstream pull
re-resolves models, re-applies the FP8 patches, and rewrites config without
touching generated media.

Nothing here deletes anything. Patched files keep `.arpx-orig` backups and are
only ever overwritten in place.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import models as modelmod
from . import patcher
from .paths import (APP_DIR, CONFIG_DIR, EXTRA_MODEL_PATHS,
                    ensure_tree, load_settings, save_settings)

UPSTREAM_URL = "https://github.com/dtaddis/ai-remaster-pipeline"


def run(cmd: list[str], cwd: Path | None = None, log=print, check: bool = True) -> int:
    log("  $ " + " ".join(str(c) for c in cmd))
    proc = subprocess.run([str(c) for c in cmd], cwd=str(cwd) if cwd else None)
    if check and proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(map(str, cmd))}")
    return proc.returncode


# --------------------------------------------------------------------------
# Pipeline source
# --------------------------------------------------------------------------

def clone_or_update(log=print, ref: str = "") -> bool:
    """Clone the upstream pipeline into app/, or fast-forward an existing clone."""
    git = shutil.which("git")
    if not git:
        log("git not found on PATH. Install Git for Windows and re-run installer.bat.")
        return False

    if (APP_DIR / ".git").is_dir():
        log(f"Updating pipeline in {APP_DIR}")
        # Never clobber local FP8 patches with a merge; a fast-forward is enough
        # and fails loudly if the tree has diverged.
        run([git, "-C", str(APP_DIR), "fetch", "--depth", "1", "origin"], log=log, check=False)
        rc = run([git, "-C", str(APP_DIR), "merge", "--ff-only", "FETCH_HEAD"],
                 log=log, check=False)
        if rc != 0:
            log("  Fast-forward declined (local edits present). Keeping current checkout.")
        return True

    if APP_DIR.exists() and any(APP_DIR.iterdir()):
        log(f"{APP_DIR} exists but is not a git checkout; leaving it alone.")
        return APP_DIR.is_dir()

    log(f"Cloning {UPSTREAM_URL} into {APP_DIR}")
    cmd = [git, "clone", "--depth", "1"]
    if ref:
        cmd += ["--branch", ref]
    cmd += [UPSTREAM_URL, str(APP_DIR)]
    try:
        run(cmd, log=log)
    except RuntimeError as exc:
        log(f"  clone failed: {exc}")
        return False
    return True


def pipeline_version() -> str:
    vf = APP_DIR / "VERSION"
    version = vf.read_text(encoding="utf-8").strip() if vf.is_file() else "unknown"
    commit = ""
    git = shutil.which("git")
    if git and (APP_DIR / ".git").is_dir():
        try:
            commit = subprocess.run(
                [git, "-C", str(APP_DIR), "rev-parse", "--short", "HEAD"],
                capture_output=True, text=True, timeout=15,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return f"{version}-{commit}" if commit else version


# --------------------------------------------------------------------------
# Dependencies
# --------------------------------------------------------------------------

# Import name -> pip name for the pipeline's runtime dependencies.
ARP_DEPS: dict[str, str] = {
    "cv2": "opencv-python",
    "numpy": "numpy",
    "PIL": "pillow",
    "imageio_ffmpeg": "imageio-ffmpeg",
    "yaml": "pyyaml",
    "torch": "torch (CUDA build)",
    "sam2": "sam2",
}

_DEP_PROBE = r"""
import importlib, json, sys
out = {}
for name in %(names)r:
    try:
        importlib.import_module(name)
        out[name] = True
    except Exception:
        out[name] = False
print(json.dumps(out))
"""


def check_backend_requirements(backend_python: Path, log=print) -> dict[str, bool]:
    """Verify the interpreter that will actually run the pipeline stages.

    The GUI and every stage script run on the *backend* interpreter, not on the
    app runtime: DeVignette drives PyTorch CUDA in-process, and the SAM mask
    helper needs sam2.  So this is the environment whose packages matter.
    Nothing is installed into it automatically - it is the user's ComfyUI
    environment, and silently mutating it would be rude and risky.
    """
    probe = _DEP_PROBE % {"names": list(ARP_DEPS)}
    try:
        proc = subprocess.run([str(backend_python), "-c", probe],
                              capture_output=True, text=True, timeout=180)
        line = next((ln for ln in reversed(proc.stdout.splitlines())
                     if ln.strip().startswith("{")), "")
        status = json.loads(line) if line else {}
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        log(f"  could not probe the backend interpreter: {exc}")
        return {}
    for name, ok in status.items():
        log(f"  {'ok  ' if ok else 'MISS'} {name} ({ARP_DEPS[name]})")
    missing = [ARP_DEPS[n] for n, ok in status.items() if not ok]
    if missing:
        log("  The pipeline runs on this interpreter, so these must be installed there:")
        log(f'    "{backend_python}" -m pip install ' +
            " ".join(m for m in missing if not m.startswith("torch")))
        if any(m.startswith("torch") for m in missing):
            log("    torch must be the CUDA build matching your driver; see "
                "https://pytorch.org/get-started/locally/")
    return status


def install_runtime_tools(python: Path, log=print) -> bool:
    """Install what ARP-X itself needs. The package is otherwise stdlib-only."""
    run([python, "-m", "pip", "install", "--upgrade", "pip", "--quiet"], log=log, check=False)
    # huggingface_hub gives resumable, cached downloads for missing weights.
    rc = run([python, "-m", "pip", "install", "huggingface_hub", "--quiet"],
             log=log, check=False)
    if rc != 0:
        log("  huggingface_hub install failed; downloads will fall back to plain HTTP.")
    return True


def install_pipeline_requirements(python: Path, log=print) -> bool:
    """Install the ARP pipeline's own dependencies into the app runtime.

    The runtime is the interpreter that runs the GUI and every stage script, so
    these have to live there rather than in some other environment.
    """
    req = APP_DIR / "requirements.txt"
    if not req.is_file():
        log(f"  no requirements.txt at {req}")
        return False
    wanted = [ln.strip() for ln in req.read_text(encoding="utf-8").splitlines()
              if ln.strip() and not ln.strip().startswith("#")]
    if not wanted:
        return True
    log("  installing pipeline requirements: " + ", ".join(wanted))
    rc = run([python, "-m", "pip", "install", *wanted], log=log, check=False)
    if rc != 0:
        log("  some pipeline requirements did not install cleanly; see above.")
    return rc == 0


# --------------------------------------------------------------------------
# ARP configuration
# --------------------------------------------------------------------------

def write_arp_config(settings: dict, comfy_dir: Path, log=print) -> Path:
    """Write .ai_remaster_config.json so ARP talks to the ARP-X backend.

    comfy_managed_by_arp is false on purpose: ARP-X owns the backend's lifetime
    and its flags, so ARP must not try to update or relaunch it.
    """
    host = settings.get("comfy_host", "127.0.0.1")
    port = int(settings.get("comfy_port", 8188))
    cfg = {
        "comfy_dir": str(comfy_dir),
        "comfy_url": f"http://{host}:{port}",
        "comfy_host": host,
        "comfy_port": str(port),
        "comfy_managed_by_arp": "false",
    }
    dest = APP_DIR / ".ai_remaster_config.json"
    if dest.exists():
        import time
        shutil.copy2(dest,dest.with_name(dest.name+"."+str(time.time_ns())+".bak"))
    dest.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    log(f"  wrote {dest}")
    return dest


# --------------------------------------------------------------------------
# Whole setup
# --------------------------------------------------------------------------

def setup(log=print, skip_clone: bool = False, skip_deps: bool = False,
          download: bool = True, python: Path | None = None,
          rescan: bool = False) -> dict:
    """Full provisioning pass. Returns a report dict."""
    from . import backend as backendmod
    from . import comfyui as comfybundle
    from . import download as dl
    from . import gpu as gpumod

    ensure_tree()
    settings = load_settings()
    report: dict = {"steps": [], "ok": True}

    def step(name: str, ok: bool, detail: str = "") -> None:
        report["steps"].append({"name": name, "ok": ok, "detail": detail})
        if not ok:
            report["ok"] = False

    log("=" * 70)
    log("ARP-X setup")
    log("=" * 70)

    # 1. pipeline source
    log("\n[1/7] Pipeline source")
    if skip_clone:
        log("  skipped by request")
        step("pipeline source", APP_DIR.is_dir(), "skipped by request")
    else:
        ok = clone_or_update(log=log)
        step("pipeline source", ok, pipeline_version() if ok else "clone/update failed")
        if not ok:
            return report

    # 2. self-contained backend
    log("\n[2/7] Inference backend")
    py = Path(python) if python else Path(sys.executable)
    external = settings.get("comfy_dir") or os.environ.get("ARPX_COMFY_DIR")
    if external:
        log(f"  Using the ComfyUI you pointed at: {external}")
        log("  (clear comfy_dir in config/arpx.json to use the app's own copy)")
    elif skip_deps:
        log("  skipped by request")
    else:
        log(f"  Installing a self-contained backend under {comfybundle.COMFY_DIR}")
        rep = comfybundle.ensure_backend(
            py, log=log,
            torch_index=settings.get("torch_index_url", ""),
            include_optional_nodes=bool(settings.get("install_optional_nodes", True)),
            accelerators=bool(settings.get("install_accelerators", True)),
            ref=comfybundle.comfy_ref(settings),
        )
        if not rep["ok"]:
            log(f"  backend install incomplete: {rep['steps']}")

    target = backendmod.locate(settings)
    if not target:
        log("  No ComfyUI backend available.")
        log("  Re-run installer.bat, or set comfy_dir in config/arpx.json to a "
            "folder containing main.py.")
        step("backend", False, "no ComfyUI found")
        return report
    log(f"  ComfyUI : {target.comfy_dir} ({'bundled' if target.bundled else 'external'})")
    log(f"  python  : {target.python}")
    if target.missing_required_nodes:
        log(f"  MISSING required custom nodes: {', '.join(target.missing_required_nodes)}")
        if target.bundled:
            log("    Re-run installer.bat; if it keeps failing, check your network.")
        else:
            log("    This is an external ComfyUI, so ARP-X will not modify it. "
                "Install them yourself, or clear comfy_dir to use the bundled backend.")
    else:
        log("  all required custom nodes present")
    if target.missing_optional_nodes:
        for n in target.missing_optional_nodes:
            log(f"  optional node absent: {n} ({backendmod.OPTIONAL_NODES.get(n, '')})")
    settings["comfy_python"] = str(target.python)
    step("backend", not target.missing_required_nodes,
         f"{target.comfy_dir} (missing: {target.missing_required_nodes or 'none'})")

    # 3. dependencies
    log("\n[3/7] Dependencies")
    if skip_deps:
        step("dependencies", True, "skipped by request")
    else:
        install_runtime_tools(py, log=log)
        install_pipeline_requirements(py, log=log)
        log(f"  Pipeline interpreter: {target.python}")
        status = check_backend_requirements(target.python, log=log)
        missing = [n for n, ok in status.items() if not ok]
        step("dependencies", not missing,
             "all present" if not missing else f"missing: {', '.join(missing)}")

    # 4. GPU profile
    log("\n[4/7] GPU profile")
    prof = gpumod.detect(target.python)
    ram = gpumod.system_ram_gb()
    if prof.ok:
        log(f"  {prof.device} | {prof.arch} sm_{prof.cc[0]}{prof.cc[1]} | "
            f"{prof.vram_total_gb:g} GB VRAM | torch {prof.torch} cu{prof.cuda_build}")
        log(f"  FP8 tensor cores: {'yes' if prof.fp8_native else 'no'} | system RAM {ram:g} GB")
    else:
        log(f"  GPU detection failed: {prof.error}")
    plan = gpumod.build_plan(prof, settings, ram)
    (CONFIG_DIR / "gpu-profile.json").write_text(
        json.dumps({"profile": prof.to_dict(), "plan": plan.to_dict()}, indent=2),
        encoding="utf-8")
    step("gpu profile", prof.ok, prof.device if prof.ok else prof.error)

    # 5. models
    log("\n[5/7] Model resolution")
    reuse = bool(settings.get("reuse_external_models", True))
    if not reuse:
        log("  reuse_external_models is off; only the app's own models/ is searched")
    # Scanning every fixed drive takes tens of seconds, so it is done once and
    # remembered. `setup --rescan` forces a fresh look after moving models.
    cached = [r for r in (settings.get("model_roots") or []) if Path(r).is_dir()]
    if cached and not rescan:
        log(f"  using {len(cached)} remembered model root(s); "
            "run 'setup --rescan' to search again")
    elif reuse:
        log("  searching fixed drives for existing ComfyUI model folders...")
    roots = modelmod.discover_model_roots(
        (settings.get("extra_model_roots") or []) + cached,
        reuse_external=reuse and not (cached and not rescan),
    )
    for r in roots:
        log(f"  search root: {r}")
    index = modelmod.scan(roots)
    log(f"  indexed {len(index)} model filenames")
    resolutions = modelmod.resolve(
        index,
        weight_format=plan.weight_format,
        mxfp8_native=prof.mxfp8_native,
        prefer_distilled=plan.prefer_distilled,
    )
    for name, path, why in getattr(modelmod.resolve, "last_corrupt", []) or []:
        log(f"    BAD  {name}: unreadable ({why})")
        log(f"         {path}")
    for res in resolutions:
        if res.status == "found":
            flag = "" if res.rank == 0 else "  (not the preferred pick)"
            log(f"    OK   {res.title}: [{res.kind}] {res.comfy_name} "
                f"({res.size_gb:g} GB){flag}")
        else:
            log(f"    MISS {res.title}: {res.hf_source or 'no known source'}")
    settings["model_roots"] = [str(r) for r in roots]
    modelmod.write_extra_model_paths(roots)
    log(f"  wrote {EXTRA_MODEL_PATHS}")

    # The pipeline's dependency manager resolves "do I already have this model?"
    # by reading <comfy_dir>/extra_model_paths.yaml - not the path we pass to
    # ComfyUI on the command line. Without a copy there it cannot see the
    # weights and re-downloads tens of GB it already has.
    if target.bundled:
        dest = target.comfy_dir / "extra_model_paths.yaml"
        try:
            shutil.copyfile(EXTRA_MODEL_PATHS, dest)
            log(f"  wrote {dest} (so the pipeline sees the same model roots)")
        except OSError as exc:
            log(f"  could not write {dest}: {exc}")
    else:
        log("  note: external ComfyUI - ARP-X will not write "
            "extra_model_paths.yaml into it. If the pipeline re-downloads models "
            "you already have, copy config/extra_model_paths.yaml there yourself.")

    # 6. downloads
    log("\n[6/7] Missing weights")
    if download:
        dl.fetch_all(resolutions, include_optional=True, log=log)
        # Re-scan so freshly downloaded files resolve.
        roots = modelmod.discover_model_roots(
            [str(r) for r in roots], reuse_external=False)
        index = modelmod.scan(roots)
        resolutions = modelmod.resolve(
            index, weight_format=plan.weight_format,
            mxfp8_native=prof.mxfp8_native,
            prefer_distilled=plan.prefer_distilled,
        )
        # Weights a node pack would otherwise fetch lazily mid-render.
        if settings.get("prefetch_node_weights", True):
            res = dl.fetch_node_weights(target.comfy_dir, "flashvsr", log=log)
            log(f"  {'ok' if res.ok else 'FAILED'}: FlashVSR weights - {res.message}")
            if not res.ok:
                log("    The Upscale stage will not run until these are present.")
                log("    Re-run installer.bat to retry; the download resumes.")
    else:
        log("  downloads skipped by request")
    modelmod.save_resolution(resolutions, roots)
    missing = modelmod.missing_required(resolutions)
    for m in missing:
        log(f"  STILL MISSING (required): {m.title} <- {m.hf_source or 'unknown source'}")
    step("models", not missing or not download,
         f"{sum(1 for r in resolutions if r.status == 'found')}/{len(resolutions)} resolved")

    # 7. patches + config
    log("\n[7/7] FP8 patches and configuration")
    wf_records = patcher.patch_all_workflows(APP_DIR, resolutions)
    src_records = patcher.apply_source_patches(
        APP_DIR, patcher.build_source_patches(resolutions))
    # Custom-node fixes. Only applied to the bundled backend: an external
    # ComfyUI belongs to the user and is never modified.
    if target.bundled:
        src_records += patcher.apply_source_patches(
            target.comfy_dir / "custom_nodes", patcher.build_node_patches())
    for rec in wf_records + src_records:
        if rec.status in {"applied", "failed", "skipped"}:
            log(f"  [{rec.status:7}] {rec.target}: {rec.change} {rec.detail}")
    log(f"  workflow patches: {patcher.summarise(wf_records)}")
    log(f"  source patches  : {patcher.summarise(src_records)}")
    # A failure on either side means the pipeline will not render, so both are
    # blocking. Workflow JSON that will not parse usually means a damaged
    # checkout rather than an upstream change.
    bad = [r for r in wf_records + src_records if r.status == "failed"]
    if bad:
        log(f"  {len(bad)} patch target(s) unusable. If the checkout is damaged, "
            f"restore it with:")
        log(f"    git -C \"{APP_DIR}\" checkout -- .")
        log("  then re-run installer.bat.")
    step("patches", not bad,
         f"{len(wf_records)} workflow, {len(src_records)} source, {len(bad)} failed")

    write_arp_config(settings, target.comfy_dir, log=log)
    settings_path=CONFIG_DIR/"arpx.json"
    if settings_path.is_file():
        import time
        shutil.copy2(settings_path,settings_path.with_name(settings_path.name+"."+str(time.time_ns())+".bak"))
    save_settings(settings)
    log(f"  wrote {CONFIG_DIR / 'arpx.json'}")

    log("\n" + "=" * 70)
    log("Setup complete" if report["ok"] else "Setup finished WITH PROBLEMS")
    for s in report["steps"]:
        log(f"  {'ok  ' if s['ok'] else 'FAIL'} {s['name']}: {s['detail']}")
    log("=" * 70)
    if report["ok"]:
        log("\nStart the app with:  run.bat")
    return report
