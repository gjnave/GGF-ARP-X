"""Provision a ComfyUI backend that belongs to this app.

The point of this module is portability: ARP-X must install and run on a machine
that has never seen ComfyUI.  Everything lands under APP_ROOT - the checkout in
`comfyui/`, the custom nodes in `comfyui/custom_nodes/`, the Python packages in
`runtime/`, the weights in `models/`.  Nothing outside the app folder is
created or modified.

An existing ComfyUI elsewhere on the machine can still be used, but only when
the user explicitly points `comfy_dir` at it. It is never a requirement.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .paths import APP_ROOT

COMFY_DIR = APP_ROOT / "comfyui"
COMFY_REPO = "https://github.com/comfyanonymous/ComfyUI"

# Pin to a ComfyUI *release*, never to master.
#
# ComfyUI's master moves daily and the custom nodes lag it. Cloning master once
# produced a backend where ComfyUI-LTXVideo would not import at all:
#
#   ImportError: cannot import name 'interleaved_freqs_cis'
#       from 'comfy.ldm.lightricks.model'
#
# because post-0.28.0 master had refactored that symbol away while the node pack
# still expected it. Every tagged release from v0.26.0 to v0.28.0 has it. A
# bundled backend has to be reproducible, so it tracks a tag.
COMFY_REF = "v0.28.0"

# PyTorch CUDA wheel index. cu129 matches current driver branches; the fallback
# is tried when the primary index has no wheel for this Python version.
TORCH_INDEX_PRIMARY = "https://download.pytorch.org/whl/cu129"
TORCH_INDEX_FALLBACK = "https://download.pytorch.org/whl/cu128"


@dataclass(frozen=True)
class NodePack:
    """A ComfyUI custom-node repository the pipeline depends on."""
    folder: str                 # directory name under custom_nodes/
    repo: str
    required: bool
    provides: tuple[str, ...]   # node classes, for reporting
    why: str = ""
    aliases: tuple[str, ...] = ()   # other folder names that also satisfy it

    @property
    def names(self) -> tuple[str, ...]:
        return (self.folder,) + self.aliases


NODE_PACKS: tuple[NodePack, ...] = (
    NodePack(
        "ComfyUI-LTXVideo", "https://github.com/Lightricks/ComfyUI-LTXVideo", True,
        ("LTXVImgToVideoConditionOnly", "LTXAddVideoICLoRAGuide",
         "LTXICLoRALoaderModelOnly"),
        "LTX outpainting and Dearchive",
    ),
    NodePack(
        "ComfyUI-VideoHelperSuite",
        "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite", True,
        ("VHS_LoadVideo", "VHS_VideoCombine", "VHS_VideoInfo"),
        "video load/combine in every stage",
    ),
    NodePack(
        "ComfyUI-KJNodes", "https://github.com/kijai/ComfyUI-KJNodes", True,
        ("ImagePadKJ", "ResizeImageMaskNode"),
        "canvas padding and resize",
    ),
    NodePack(
        "ComfyUI-Crystools", "https://github.com/crystian/ComfyUI-Crystools", True,
        ("Switch image [Crystools]", "Switch latent [Crystools]"),
        "branch switches in the LTX graphs",
    ),
    NodePack(
        "ComfyMath", "https://github.com/evanspearman/ComfyMath", True,
        ("CM_FloatToInt",),
        "numeric conversion in the LTX graphs",
    ),
    NodePack(
        "comfy_mtb", "https://github.com/melMass/comfy_mtb", True,
        ("Color Correct (mtb)",),
        "colour correction in the outpaint graph",
        aliases=("comfy-mtb",),
    ),
    NodePack(
        "reference-video-colorization",
        "https://github.com/jonstreeter/ComfyUI-Reference-Based-Video-Colorization",
        True,
        ("DeepExColorVideoNode", "ColorMNetVideo"),
        "the Colorization stage (Deep Exemplar / ColorMNet)",
        aliases=("ComfyUI-Reference-Based-Video-Colorization",),
    ),
    NodePack(
        "ComfyUI-FlashVSR_Ultra_Fast",
        "https://github.com/lihaoyun6/ComfyUI-FlashVSR_Ultra_Fast", True,
        ("FlashVSRInitPipe", "FlashVSRNodeAdv"),
        "the Upscale stage (FlashVSR)",
    ),
    NodePack(
        "ComfyUI-MMAudio", "https://github.com/kijai/ComfyUI-MMAudio", False,
        ("MMAudioModelLoader", "MMAudioSampler"),
        "generated sound effects in the Create Audio Track stage",
    ),
    NodePack(
        "ComfyUI_ProPainter_Nodes",
        "https://github.com/daniabib/ComfyUI_ProPainter_Nodes", False,
        ("ProPainterInpaint",),
        "AI DeScratch in the Clean Up stage (non-commercial licence)",
    ),
    NodePack(
        "ComfyUI-GGUF", "https://github.com/city96/ComfyUI-GGUF", False,
        ("UnetLoaderGGUF",),
        "GGUF fallback weights; unused on the FP8 path",
    ),
)

REQUIRED_PACKS = tuple(p for p in NODE_PACKS if p.required)
OPTIONAL_PACKS = tuple(p for p in NODE_PACKS if not p.required)


# Version ceilings applied *after* the node packs install their own
# requirements. The node packs pin almost nothing, so a fresh install picks up
# whatever is newest on PyPI that day - and a newer release that drops a symbol
# takes the whole backend down with an ImportError at startup.
#
# Each entry records the symptom, so a future maintainer can tell whether the
# ceiling is still needed or the upstream node has caught up.
COMPAT_PINS: tuple[tuple[str, str], ...] = (
    (
        "kornia<0.8.3",
        "kornia 0.8.3 stopped re-exporting `pad` from "
        "kornia.geometry.transform.pyramid; ComfyUI-LTXVideo imports it there, "
        "so 0.8.3 makes the whole node pack fail to import.",
    ),
)


def apply_compat_pins(python: Path, log=print) -> bool:
    """Constrain dependencies that break the bundled backend when unpinned."""
    ok = True
    for spec, why in COMPAT_PINS:
        log(f"  pinning {spec}")
        log(f"    reason: {why}")
        if _run([python, "-m", "pip", "install", spec], log=log) != 0:
            log(f"    FAILED to apply {spec}")
            ok = False
    return ok


def _run(cmd: list, log=print, cwd: Path | None = None, check: bool = False) -> int:
    log("  $ " + " ".join(str(c) for c in cmd))
    proc = subprocess.run([str(c) for c in cmd], cwd=str(cwd) if cwd else None)
    if check and proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode})")
    return proc.returncode


def is_installed(comfy_dir: Path = COMFY_DIR) -> bool:
    return (comfy_dir / "main.py").is_file()


def installed_packs(comfy_dir: Path = COMFY_DIR) -> dict[str, bool]:
    """Which node packs are present, by folder name or alias."""
    nodes_dir = comfy_dir / "custom_nodes"
    present = set()
    if nodes_dir.is_dir():
        present = {p.name.lower() for p in nodes_dir.iterdir() if p.is_dir()}
    return {p.folder: any(n.lower() in present for n in p.names) for p in NODE_PACKS}


def missing_packs(comfy_dir: Path = COMFY_DIR, required_only: bool = True
                  ) -> list[NodePack]:
    state = installed_packs(comfy_dir)
    return [p for p in NODE_PACKS
            if not state.get(p.folder) and (p.required or not required_only)]


# --------------------------------------------------------------------------
# Installation steps
# --------------------------------------------------------------------------

def install_torch(python: Path, log=print, index_url: str = "") -> bool:
    """Install a CUDA build of PyTorch into the app runtime.

    Done before ComfyUI's own requirements so that the unpinned `torch` entry
    there is already satisfied and pip does not pull a CPU-only wheel over it.
    """
    if torch_cuda_ok(python):
        log("  CUDA PyTorch already present in the runtime.")
        return True
    for idx in ([index_url] if index_url else [TORCH_INDEX_PRIMARY, TORCH_INDEX_FALLBACK]):
        log(f"  installing torch from {idx} (this is a ~3 GB download)")
        rc = _run([python, "-m", "pip", "install", "torch", "torchvision", "torchaudio",
                   "--index-url", idx], log=log)
        if rc == 0 and torch_cuda_ok(python):
            return True
        log(f"  {idx} did not yield a working CUDA build; trying the next index")
    log("  ERROR: could not install a CUDA build of PyTorch.")
    log("    Install it manually into the runtime, then re-run installer.bat:")
    log(f'    "{python}" -m pip install torch torchvision torchaudio '
        f"--index-url {TORCH_INDEX_PRIMARY}")
    return False


def torch_cuda_ok(python: Path) -> bool:
    probe = ("import json,sys\n"
             "try:\n"
             "    import torch; print(json.dumps({'ok': bool(torch.cuda.is_available())}))\n"
             "except Exception:\n"
             "    print(json.dumps({'ok': False}))\n")
    try:
        proc = subprocess.run([str(python), "-c", probe],
                              capture_output=True, text=True, timeout=300)
        line = next((ln for ln in reversed(proc.stdout.splitlines())
                     if ln.strip().startswith("{")), "")
        return bool(json.loads(line).get("ok")) if line else False
    except Exception:
        return False


def comfy_ref(settings: dict | None = None) -> str:
    return (settings or {}).get("comfy_ref") or COMFY_REF


def clone_comfyui(log=print, comfy_dir: Path = COMFY_DIR, ref: str = "") -> bool:
    """Clone the bundled ComfyUI at a pinned release tag, or move an existing
    checkout onto that tag."""
    git = shutil.which("git")
    if not git:
        log("  git not found on PATH; cannot install ComfyUI.")
        return False
    ref = ref or COMFY_REF

    if (comfy_dir / ".git").is_dir():
        current = _describe(git, comfy_dir)
        if current == ref:
            log(f"  {comfy_dir} already at {ref}")
            return is_installed(comfy_dir)
        log(f"  moving {comfy_dir} from {current or 'untagged'} to {ref}")
        # Explicit refspec: a shallow clone has no tag refs, so a bare
        # "fetch origin tag <name>" finds nothing to check out.
        _run([git, "-C", str(comfy_dir), "fetch", "--depth", "1", "origin",
              f"refs/tags/{ref}:refs/tags/{ref}"], log=log)
        rc = _run([git, "-C", str(comfy_dir), "checkout", "--force", ref], log=log)
        if rc != 0:
            log(f"  could not check out {ref}. Rename {comfy_dir} and re-run "
                "installer.bat for a clean clone.")
            return False
        return is_installed(comfy_dir)

    if comfy_dir.exists() and any(comfy_dir.iterdir()):
        if is_installed(comfy_dir):
            log(f"  {comfy_dir} already present (not a git checkout); leaving it.")
            return True
        log(f"  {comfy_dir} exists but has no main.py and is not a git checkout.")
        log("    Rename or remove that folder yourself, then re-run installer.bat.")
        return False

    log(f"  cloning ComfyUI {ref} into {comfy_dir}")
    rc = _run([git, "clone", "--depth", "1", "--branch", ref,
               COMFY_REPO, str(comfy_dir)], log=log)
    return rc == 0 and is_installed(comfy_dir)


def _describe(git: str, repo: Path) -> str:
    try:
        out = subprocess.run([git, "-C", str(repo), "describe", "--tags", "--exact-match"],
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip()
    except Exception:
        return ""


def install_comfy_requirements(python: Path, log=print,
                               comfy_dir: Path = COMFY_DIR) -> bool:
    req = comfy_dir / "requirements.txt"
    if not req.is_file():
        log(f"  no requirements.txt at {req}")
        return False
    rc = _run([python, "-m", "pip", "install", "-r", str(req)], log=log)
    if rc != 0:
        log("  ComfyUI requirements reported errors; see output above.")
    return rc == 0


def install_nodes(python: Path, log=print, comfy_dir: Path = COMFY_DIR,
                  include_optional: bool = True) -> list[str]:
    """Clone each custom-node pack and install its requirements.

    Returns the folder names that could not be installed.
    """
    git = shutil.which("git")
    nodes_dir = comfy_dir / "custom_nodes"
    nodes_dir.mkdir(parents=True, exist_ok=True)
    # The pipeline repo vendors several node packs at the revisions it was
    # actually tested against; its own installer prefers those over cloning.
    # Follow suit: a vendored copy needs no network and cannot drift.
    vendor = APP_ROOT / "app" / "vendor" / "comfyui_custom_nodes"
    state = installed_packs(comfy_dir)
    failed: list[str] = []

    for pack in NODE_PACKS:
        if not pack.required and not include_optional:
            continue
        if state.get(pack.folder):
            log(f"  ok   {pack.folder} already present")
            continue
        dest = nodes_dir / pack.folder
        vendored = vendor / pack.folder
        if vendored.is_dir() and any(vendored.iterdir()):
            log(f"  installing {pack.folder} from the pipeline's vendored copy")
            try:
                shutil.copytree(vendored, dest,
                                ignore=shutil.ignore_patterns(".git", "__pycache__"))
            except OSError as exc:
                log(f"  vendored copy failed ({exc}); falling back to clone")
        if not dest.is_dir():
            if not git:
                log(f"  FAILED: no vendored copy and git is not on PATH ({pack.folder})")
                if pack.required:
                    failed.append(pack.folder)
                continue
            log(f"  installing {pack.folder} ({pack.why})")
            rc = _run([git, "clone", "--depth", "1", pack.repo, str(dest)], log=log)
            if rc != 0 or not dest.is_dir():
                log(f"  FAILED to clone {pack.repo}")
                if pack.required:
                    failed.append(pack.folder)
                continue
        node_req = dest / "requirements.txt"
        if node_req.is_file():
            rc = _run([python, "-m", "pip", "install", "-r", str(node_req)], log=log)
            if rc != 0:
                log(f"  warning: requirements for {pack.folder} did not install cleanly")
    return failed


def install_accelerators(python: Path, log=print) -> dict[str, bool]:
    """Best-effort install of the optional speed kernels.

    SageAttention is the single largest kernel win on video DiT blocks, but on
    Windows it often needs a compiler and a matching CUDA toolkit. Failure here
    is not fatal: the speed plan falls back to FlashAttention, then to PyTorch
    SDPA, and reports which one it picked.
    """
    results: dict[str, bool] = {}
    for pip_name, import_name in (("triton-windows", "triton"),
                                  ("sageattention", "sageattention")):
        if _importable(python, import_name):
            log(f"  ok   {import_name} already available")
            results[import_name] = True
            continue
        log(f"  attempting {pip_name} (optional accelerator)")
        _run([python, "-m", "pip", "install", pip_name], log=log)
        ok = _importable(python, import_name)
        results[import_name] = ok
        log(f"  {'ok  ' if ok else 'skip'} {import_name}"
            + ("" if ok else " - not available; a slower attention kernel will be used"))
    return results


def _importable(python: Path, module: str) -> bool:
    try:
        proc = subprocess.run(
            [str(python), "-c", f"import {module}"],
            capture_output=True, text=True, timeout=180)
        return proc.returncode == 0
    except Exception:
        return False


def ensure_backend(python: Path, log=print, comfy_dir: Path = COMFY_DIR,
                   torch_index: str = "", include_optional_nodes: bool = True,
                   accelerators: bool = True, ref: str = "") -> dict:
    """Install everything needed for a self-contained backend."""
    report: dict = {"ok": True, "steps": {}}

    def mark(name: str, ok: bool) -> None:
        report["steps"][name] = ok
        if not ok:
            report["ok"] = False

    log("  [a] CUDA PyTorch")
    mark("torch", install_torch(python, log=log, index_url=torch_index))

    log(f"  [b] ComfyUI checkout ({ref or COMFY_REF})")
    mark("comfyui", clone_comfyui(log=log, comfy_dir=comfy_dir, ref=ref))
    if not report["steps"].get("comfyui"):
        return report

    log("  [c] ComfyUI requirements")
    mark("comfy_requirements", install_comfy_requirements(python, log=log,
                                                          comfy_dir=comfy_dir))

    log("  [d] Custom nodes")
    failed = install_nodes(python, log=log, comfy_dir=comfy_dir,
                           include_optional=include_optional_nodes)
    mark("nodes", not failed)
    if failed:
        log(f"  required node packs failed: {', '.join(failed)}")

    log("  [e] Compatibility pins")
    mark("compat_pins", apply_compat_pins(python, log=log))

    if accelerators:
        log("  [f] Optional accelerators")
        report["accelerators"] = install_accelerators(python, log=log)

    return report
