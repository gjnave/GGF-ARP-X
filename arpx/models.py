"""Model discovery and role resolution.

Scans every known ComfyUI model root once, indexes files by basename, then walks
`modelspec.ROLES` in priority order to pick the fastest weights already present.
Anything genuinely missing is reported with its Hugging Face source so the app
downloads only the gap, not the whole 90 GB set.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from . import modelspec
from .modelspec import Candidate, Role
from .paths import EXTRA_MODEL_PATHS, RESOLVED_FILE, MODELS_DIR

SCAN_EXTENSIONS = {".safetensors", ".gguf", ".sft", ".ckpt", ".pth", ".pt", ".bin"}

# Directories never worth descending into when looking for a ComfyUI install.
_SKIP_DIRS = {
    "windows", "program files", "program files (x86)", "programdata",
    "$recycle.bin", "system volume information", "appdata", "recovery",
    "perflogs", "node_modules", ".git", "__pycache__", "site-packages",
    "winsxs", "temp", "tmp", "cache",
}


def _drive_roots() -> list[Path]:
    """Fixed drives to search. No drive letters are assumed."""
    roots: list[Path] = []
    if os.name == "nt":
        import ctypes
        try:
            bits = ctypes.windll.kernel32.GetLogicalDrives()
        except Exception:
            bits = 0
        for i in range(26):
            if not (bits >> i) & 1:
                continue
            letter = f"{chr(ord('A') + i)}:\\"
            try:
                # 3 == DRIVE_FIXED: skip optical, network and removable media.
                if ctypes.windll.kernel32.GetDriveTypeW(letter) == 3:
                    roots.append(Path(letter))
            except Exception:
                continue
    else:
        for p in (Path.home(), Path("/opt"), Path("/srv"), Path("/mnt")):
            if p.is_dir():
                roots.append(p)
    return roots


def looks_like_comfy(path: Path) -> bool:
    return (path / "main.py").is_file() and (path / "models").is_dir()


def discover_comfy_installs(max_depth: int = 4, log=None) -> list[Path]:
    """Find ComfyUI installations anywhere on the machine's fixed drives.

    Replaces a hardcoded list of drive letters, which only ever described the
    machine this was written on. Search is bounded and name-guided: it walks a
    few levels down each fixed drive, skipping system directories, and only
    inspects folders whose name mentions "comfy". That keeps a full-machine
    search to a couple of seconds instead of a filesystem crawl.

    Purely an optimisation - it exists so a user who already has 50 GB of
    weights does not download them again. Finding nothing is a normal outcome.
    """
    found: list[Path] = []
    seen: set[str] = set()

    def consider(d: Path) -> None:
        for cand in (d, d / "ComfyUI", d / "comfyui"):
            if looks_like_comfy(cand):
                key = str(cand).lower()
                if key not in seen:
                    seen.add(key)
                    found.append(cand)
                return

    def walk(d: Path, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            entries = [e for e in d.iterdir() if e.is_dir()]
        except (OSError, PermissionError):
            return
        for e in entries:
            name = e.name.lower()
            if name in _SKIP_DIRS or name.startswith((".", "$")):
                continue
            if "comfy" in name:
                consider(e)
            walk(e, depth + 1)

    for root in _drive_roots():
        if log:
            log(f"    scanning {root}")
        walk(root, 1)
    return found


@dataclass
class FoundFile:
    path: str
    size_gb: float
    root: str

    @property
    def name(self) -> str:
        return Path(self.path).name


@dataclass
class Resolution:
    role: str
    title: str
    comfy_folder: str
    required: bool
    stages: list[str]
    status: str                 # "found" | "missing"
    filename: str = ""
    comfy_name: str = ""        # name as ComfyUI lists it (may include subdirs)
    path: str = ""
    kind: str = ""
    size_gb: float = 0.0
    rank: int = -1              # index into the candidate list; 0 == fastest
    note: str = ""
    hf_source: str = ""
    alternatives: list[str] = None  # other candidates also present on disk

    def to_dict(self) -> dict:
        d = asdict(self)
        d["alternatives"] = self.alternatives or []
        return d


def discover_model_roots(extra: list[str] | None = None,
                         reuse_external: bool = True) -> list[Path]:
    """Model directories to search, app-owned first.

    The app's own `models/` directory is always included and is where downloads
    land, so a fresh machine works with no external roots at all. Scanning other
    ComfyUI installs is an optimisation that saves re-downloading tens of GB on
    a machine that already has the weights - never a requirement.
    """
    seen: dict[str, Path] = {}
    # ARP-X's own models/ dir goes first: it is where downloads land, and it is
    # the is_default section in the generated extra_model_paths.yaml.
    candidates: list[str] = [str(MODELS_DIR)]
    candidates += list(extra or [])
    if reuse_external:
        # Explicit hints win over searching, and let a scripted install skip the
        # scan entirely.
        for var in ("ARPX_MODEL_ROOTS", "COMFYUI_PATH", "COMFYUI_MODEL_PATH",
                    "ARPX_COMFY_DIR"):
            value = os.environ.get(var)
            if value:
                candidates += [v for v in value.split(os.pathsep) if v.strip()]
        candidates += [str(p) for p in discover_comfy_installs()]

    for raw in candidates:
        if not raw:
            continue
        p = Path(raw).expanduser()
        # Accept either the checkout or the models dir itself.
        models = p / "models" if p.name.lower() != "models" else p
        if not models.is_dir():
            continue
        # Dedupe on the resolved path so a junction and its target count once,
        # but keep the path as written: resolving can hop outside the checkout
        # (E:\comfyUI\ComfyUI\models -> E:\models) and we do not want the YAML
        # to depend on where a junction happens to land.
        try:
            key = str(models.resolve()).lower()
        except OSError:
            key = str(models).lower()
        if key not in seen:
            seen[key] = models
    return list(seen.values())


def scan(roots: list[Path]) -> dict[str, list[FoundFile]]:
    """Index every model-ish file under `roots` by lowercased basename."""
    index: dict[str, list[FoundFile]] = {}
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            # Skip HF blob caches and node-internal junk; they hold no
            # human-named weights we can reference by filename.
            dirnames[:] = [
                d for d in dirnames
                if d.lower() not in {"blobs", ".cache", "__pycache__", ".git", ".locks"}
            ]
            for fn in filenames:
                if Path(fn).suffix.lower() not in SCAN_EXTENSIONS:
                    continue
                full = Path(dirpath) / fn
                try:
                    size = full.stat().st_size
                except OSError:
                    continue
                index.setdefault(fn.lower(), []).append(
                    FoundFile(str(full), round(size / 1024**3, 2), str(root))
                )
    return index


def safetensors_header_ok(path: str | Path) -> tuple[bool, str]:
    """Cheap integrity check for a .safetensors file.

    Reads only the 8-byte length prefix and the JSON header, so it costs the
    same for a 1 GB LoRA and a 27 GB checkpoint. It catches the failure modes
    that matter here - a truncated download, or a file damaged in place - which
    otherwise surface only when a render dies mid-job with

        json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)

    from deep inside a loader node. Returns (ok, reason).
    """
    p = Path(path)
    if p.suffix.lower() != ".safetensors":
        return True, "not a safetensors file"
    try:
        with open(p, "rb") as fh:
            raw = fh.read(8)
            if len(raw) < 8:
                return False, "file shorter than the 8-byte header prefix"
            size = int.from_bytes(raw, "little")
            if not (0 < size < (100 << 20)):
                return False, f"implausible header length ({size})"
            header = fh.read(size)
            if len(header) < size:
                return False, "truncated before the end of the header"
            json.loads(header.decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        return False, f"{type(exc).__name__}: {str(exc)[:80]}"
    return True, ""


def comfy_listing_name(full_path: str, comfy_folder: str) -> str:
    """The string ComfyUI will show for this file in a loader dropdown.

    ComfyUI walks a category directory recursively and lists entries relative to
    it, so a file in models/diffusion_models/LTXVideo/v2/ is listed as
    "LTXVideo\\v2\\name.safetensors", not "name.safetensors". Workflow nodes must
    be given that exact string or the loader raises a validation error.
    """
    p = Path(full_path)
    parts = [x.lower() for x in p.parts]
    target = comfy_folder.lower()
    # Search from the right: the deepest matching category dir is the anchor.
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == target:
            rel = p.relative_to(Path(*p.parts[: i + 1]))
            return str(rel)
    return p.name


def _pick_best(matches: list[FoundFile]) -> FoundFile:
    """Prefer the largest file (guards against truncated partial downloads)."""
    return max(matches, key=lambda f: f.size_gb)


def resolve(
    index: dict[str, list[FoundFile]],
    weight_format: str = "fp8",
    mxfp8_native: bool = False,
    prefer_distilled: bool = True,
) -> list[Resolution]:
    """Resolve every role against the scanned index.

    `weight_format` comes from the GPU speed plan rather than being re-derived
    here. Deciding it twice is how the planner ends up announcing FP8 while the
    resolver quietly loads BF16.
    """
    results: list[Resolution] = []
    corrupt: list[tuple[str, str, str]] = []
    for role in modelspec.ROLES:
        ordered = _order_candidates(
            role, weight_format=weight_format,
            mxfp8_native=mxfp8_native, prefer_distilled=prefer_distilled,
        )
        present = [(i, c) for i, c in enumerate(ordered) if c.filename.lower() in index]
        # Drop candidates whose file is on disk but unreadable, so a damaged
        # copy never gets picked over a good one elsewhere.
        usable: list[tuple[int, Candidate]] = []
        for rank_i, cand in present:
            best = _pick_best(index[cand.filename.lower()])
            ok, why = safetensors_header_ok(best.path)
            if ok:
                usable.append((rank_i, cand))
            else:
                corrupt.append((cand.filename, best.path, why))
        present = usable
        base = Resolution(
            role=role.key, title=role.title, comfy_folder=role.comfy_folder,
            required=role.required, stages=list(role.stages), status="missing",
            note=role.note,
        )
        if present:
            rank, chosen = present[0]
            found = _pick_best(index[chosen.filename.lower()])
            base.status = "found"
            base.filename = chosen.filename
            base.path = found.path
            base.comfy_name = comfy_listing_name(found.path, role.comfy_folder)
            base.kind = chosen.kind
            base.size_gb = found.size_gb
            base.rank = rank
            base.note = chosen.note or role.note
            base.alternatives = [c.filename for _, c in present[1:]]
        else:
            first_with_source = next((c for c in ordered if c.hf_repo), None)
            if first_with_source:
                base.hf_source = first_with_source.hf_path
                base.filename = first_with_source.filename
                base.kind = first_with_source.kind
                base.note = first_with_source.note or role.note
        results.append(base)
    resolve.last_corrupt = corrupt  # type: ignore[attr-defined]
    return results


def _order_candidates(
    role: Role, weight_format: str,
    mxfp8_native: bool, prefer_distilled: bool,
) -> list[Candidate]:
    """Re-rank a role's candidates for the chosen weight format.

    The spec lists candidates fastest-first for an FP8 card; this adjusts that
    ordering when the plan asked for BF16 instead. GGUF is always last: it
    dequantises on every forward pass, which is the cost this build exists to
    avoid.
    """
    cands = list(role.candidates)
    want_fp8 = weight_format == "fp8"

    def penalty(c: Candidate) -> tuple[int, int]:
        p = 0
        if c.kind == "fp8":
            p += 0 if want_fp8 else 20
        elif c.kind == "mxfp8":
            # Block-scaled FP8 is native only from sm_100; emulated below that.
            p += 5 if mxfp8_native else (25 if want_fp8 else 30)
        elif c.kind == "fp4":
            p += 10 if mxfp8_native else 35
        elif c.kind == "bf16":
            p += 15 if want_fp8 else 0
        elif c.kind == "gguf":
            p += 40
        if not prefer_distilled and "distilled" in c.filename.lower():
            p += 12
        return (p, cands.index(c))

    return sorted(cands, key=penalty)


# --------------------------------------------------------------------------
# extra_model_paths.yaml
# --------------------------------------------------------------------------

# ComfyUI folder_paths categories worth exposing from every discovered root.
YAML_CATEGORIES = (
    "checkpoints", "diffusion_models", "unet", "text_encoders", "clip",
    "clip_vision", "vae", "vae_approx", "loras", "upscale_models",
    "latent_upscale_models", "controlnet", "embeddings", "style_models",
    "model_patches", "sams", "ultralytics",
)


def write_extra_model_paths(roots: list[Path], dest: Path = EXTRA_MODEL_PATHS) -> Path:
    """Emit a ComfyUI extra_model_paths.yaml covering every discovered root.

    This is how the app reuses ~90 GB of already-downloaded weights instead of
    fetching its own copies.  ARP-X's own download directory is listed first and
    marked default, so anything the app *does* fetch lands inside the app folder.
    """
    lines = [
        "# Generated by ARP-X. Edit config/arpx.json instead of this file;",
        "# it is rewritten on every launch.",
        "",
        "arpx:",
        f"    base_path: {MODELS_DIR}",
        "    is_default: true",
    ]
    for cat in YAML_CATEGORIES:
        lines.append(f"    {cat}: {cat}")
    lines.append("")

    # MODELS_DIR is already emitted above as the default section.
    external = [r for r in roots if str(r).lower() != str(MODELS_DIR).lower()]
    for i, models_dir in enumerate(external):
        # base_path points at the models directory itself, and each category is
        # a bare child name. Anchoring on the checkout instead would break for
        # roots reached through a junction.
        lines.append(f"arpx_root_{i}:")
        lines.append(f"    base_path: {models_dir}")
        for cat in YAML_CATEGORIES:
            if (models_dir / cat).is_dir():
                lines.append(f"    {cat}: {cat}")
        lines.append("")

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines), encoding="utf-8")
    return dest


def save_resolution(resolutions: list[Resolution], roots: list[Path],
                    dest: Path = RESOLVED_FILE) -> Path:
    payload = {
        "roots": [str(r) for r in roots],
        "models": [r.to_dict() for r in resolutions],
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return dest


def load_resolution(src: Path = RESOLVED_FILE) -> dict | None:
    if not src.is_file():
        return None
    try:
        return json.loads(src.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def by_role(resolutions: list[Resolution]) -> dict[str, Resolution]:
    return {r.role: r for r in resolutions}


def missing_required(resolutions: list[Resolution]) -> list[Resolution]:
    return [r for r in resolutions if r.required and r.status == "missing"]


def slow_picks(resolutions: list[Resolution]) -> list[Resolution]:
    """Roles resolved to something slower than the ideal FP8 pick."""
    out = []
    for r in resolutions:
        if r.status != "found":
            continue
        if r.kind in {"gguf", "fp4"} or (r.kind == "bf16" and r.role in {
            "ltx_checkpoint", "qwen_transformer", "ltx_text_encoder", "qwen_text_encoder",
        }):
            out.append(r)
    return out
