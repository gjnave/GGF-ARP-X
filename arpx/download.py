"""Fetch only the weights that are genuinely absent.

Downloads land in APP_ROOT/models so the app stays self-contained and never
writes into an adopted ComfyUI checkout. Uses huggingface_hub when available
(resumable, cached) and falls back to a plain streaming HTTP GET.
"""

from __future__ import annotations

import os
import shutil
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .models import Resolution, safetensors_header_ok
from .paths import MODELS_DIR

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


@dataclass
class DownloadResult:
    role: str
    ok: bool
    dest: str = ""
    message: str = ""
    skipped: bool = False


def target_path(res: Resolution) -> Path:
    """Where a downloaded file for this role belongs inside the app."""
    return MODELS_DIR / res.comfy_folder / res.filename


def plan_downloads(resolutions: list[Resolution], include_optional: bool = False
                   ) -> list[Resolution]:
    out = []
    for r in resolutions:
        if r.status != "missing" or not r.hf_source:
            continue
        if not r.required and not include_optional:
            continue
        out.append(r)
    return out


def fetch(res: Resolution, log=print) -> DownloadResult:
    dest = target_path(res)
    if dest.is_file() and dest.stat().st_size > 0:
        # A file being present is not the same as it being usable. Validate
        # before trusting it, or a truncated or damaged download silently
        # survives every future install and only fails mid-render.
        ok, why = safetensors_header_ok(dest)
        if ok:
            return DownloadResult(res.role, True, str(dest), "already present", skipped=True)
        log(f"  {dest.name} is present but unreadable ({why}); re-downloading")
        try:
            dest.replace(dest.with_suffix(dest.suffix + ".corrupt"))
            log(f"    moved the bad copy aside as {dest.name}.corrupt")
        except OSError as exc:
            log(f"    could not move the bad copy aside: {exc}")
    if not res.hf_source:
        return DownloadResult(res.role, False, message="no download source known")

    # hf_source is "<owner>/<repo>/<path/in/repo>"
    parts = res.hf_source.split("/")
    owner_repo = "/".join(parts[:2])
    rel_path = "/".join(parts[2:])
    if not rel_path:
        return DownloadResult(res.role, False, message=f"malformed source {res.hf_source!r}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    log(f"  downloading {res.title}")
    log(f"    from {owner_repo} :: {rel_path}")
    log(f"    to   {dest}")

    ok, msg = _hf_download(owner_repo, rel_path, dest, log)
    if not ok:
        log(f"    huggingface_hub path unavailable ({msg}); using direct HTTP")
        ok, msg = _http_download(owner_repo, rel_path, dest, log)
    return DownloadResult(res.role, ok, str(dest) if ok else "", msg)


def _hf_download(repo: str, rel_path: str, dest: Path, log) -> tuple[bool, str]:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        return False, str(exc)
    try:
        cached = hf_hub_download(
            repo_id=repo,
            filename=rel_path,
            token=os.environ.get("HF_TOKEN") or None,
        )
    except Exception as exc:  # network, auth, 404, gated repo
        return False, f"{type(exc).__name__}: {exc}"
    try:
        # Copy rather than symlink: ComfyUI reads these through folder_paths and
        # Windows symlinks need elevation.
        shutil.copyfile(cached, dest)
    except OSError as exc:
        return False, f"copy failed: {exc}"
    return True, "downloaded via huggingface_hub"


def _http_download(repo: str, rel_path: str, dest: Path, log) -> tuple[bool, str]:
    url = f"{HF_ENDPOINT}/{repo}/resolve/main/{rel_path}?download=true"
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ARP-X/1.0"})
        token = os.environ.get("HF_TOKEN")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(req, timeout=60) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            step = max(total // 20, 8 << 20) if total else (32 << 20)
            next_mark = step
            with open(tmp, "wb") as fh:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
                    done += len(chunk)
                    if done >= next_mark:
                        pct = f"{done / total * 100:.0f}%" if total else f"{done / 1024**2:.0f} MB"
                        log(f"    {pct}")
                        next_mark += step
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return False, f"{type(exc).__name__}: {exc}"
    tmp.replace(dest)
    return True, "downloaded via HTTP"


# --------------------------------------------------------------------------
# Weights that a node pack fetches for itself
# --------------------------------------------------------------------------

# FlashVSR is the one node pack that downloads its own weights, and it does so
# lazily on the first Upscale run: ~7 GB pulled in the middle of a render, with
# no progress in the GUI and no verification. If anything interrupts it the user
# gets an opaque '"...safetensors" does not exist!' and, before the guard patch,
# was stuck permanently. Fetching it at install time instead makes it a visible,
# resumable, verified step like every other weight in the plan.
NODE_WEIGHT_SETS: dict[str, dict] = {
    "flashvsr": {
        "repo": "JunhaoZhuang/FlashVSR-v1.1",
        "subdir": "FlashVSR-v1.1",
        "title": "FlashVSR v1.1 (Upscale stage)",
        "approx_gb": 7.0,
        "required_files": (
            "diffusion_pytorch_model_streaming_dmd.safetensors",
            "Wan2.1_VAE.pth",
            "LQ_proj_in.ckpt",
            "TCDecoder.ckpt",
        ),
    },
}


def node_weights_status(comfy_dir: Path, key: str = "flashvsr") -> tuple[bool, list[str], Path]:
    """(complete, unusable_files, destination) for a node-managed weight set.

    Existence alone is not enough: a truncated download leaves a full-looking
    file that fails only when a render tries to load it. Any .safetensors in the
    set is header-checked, which costs the same for a 5 GB file as a small one
    and catches truncation. The .pth/.ckpt files are pickles with no cheap
    integrity check, so those are existence-only.
    """
    spec = NODE_WEIGHT_SETS[key]
    dest = comfy_dir / "models" / spec["subdir"]
    bad: list[str] = []
    for name in spec["required_files"]:
        path = dest / name
        if not path.is_file():
            bad.append(name)
            continue
        if path.suffix.lower() == ".safetensors":
            ok, why = safetensors_header_ok(path)
            if not ok:
                bad.append(f"{name} (unreadable: {why})")
    return (not bad), bad, dest


def fetch_node_weights(comfy_dir: Path, key: str = "flashvsr",
                       log=print) -> DownloadResult:
    """Download a node pack's own weight set, resumably and verified."""
    spec = NODE_WEIGHT_SETS[key]
    complete, missing, dest = node_weights_status(comfy_dir, key)
    if complete:
        return DownloadResult(key, True, str(dest), "already complete", skipped=True)

    if dest.exists():
        log(f"  {spec['title']}: present but incomplete, resuming")
        for f in missing:
            log(f"    missing {f}")
    else:
        log(f"  {spec['title']}: not present")
    log(f"    fetching {spec['repo']} (~{spec['approx_gb']:g} GB) -> {dest}")
    log("    doing this now so it does not happen mid-render")

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        return DownloadResult(
            key, False, message="huggingface_hub is not installed in the runtime")

    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        snapshot_download(
            repo_id=spec["repo"],
            local_dir=str(dest),
            resume_download=True,
            token=os.environ.get("HF_TOKEN") or None,
        )
    except Exception as exc:
        return DownloadResult(key, False, message=f"{type(exc).__name__}: {exc}")

    complete, missing, _ = node_weights_status(comfy_dir, key)
    if not complete:
        return DownloadResult(
            key, False,
            message="download finished but these are still absent: " + ", ".join(missing))
    return DownloadResult(key, True, str(dest), "downloaded and verified")


def fetch_all(resolutions: list[Resolution], include_optional: bool = True,
              log=print) -> list[DownloadResult]:
    todo = plan_downloads(resolutions, include_optional=include_optional)
    if not todo:
        log("All required weights already present; nothing to download.")
        return []
    log(f"{len(todo)} weight file(s) missing locally.")
    results = []
    for res in todo:
        results.append(fetch(res, log=log))
    for r in results:
        state = "ok" if r.ok else "FAILED"
        log(f"  {state}: {r.role} - {r.message}")
    return results
