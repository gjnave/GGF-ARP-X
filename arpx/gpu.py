"""GPU detection and the FP8 speed plan.

The plan answers three questions the rest of the app depends on:

1. Can this GPU do *native* FP8 matrix multiplies?  Only sm_89 (Ada) and newer
   have FP8 tensor cores.  On anything older an FP8 checkpoint still saves VRAM
   but every matmul is emulated, so BF16 weights are the faster choice.
2. Which attention kernel is available?  SageAttention beats FlashAttention
   beats PyTorch SDPA on video DiTs by a wide margin.
3. How should ComfyUI be told to manage VRAM, given that the LTX 2.3 22B
   checkpoint is larger than a 24 GB card?

Detection runs inside the *backend* interpreter (the one with torch installed),
because that is the environment whose capabilities actually matter.  A
subprocess probe keeps the launcher itself free of a torch dependency.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Compute capability at which NVIDIA exposes real FP8 (e4m3/e5m2) tensor cores.
FP8_NATIVE_CC = (8, 9)
# Compute capability for native MX block-scaled FP8 (Blackwell and newer).
MXFP8_NATIVE_CC = (10, 0)

_PROBE = r"""
import json, sys
out = {"python": sys.version.split()[0], "ok": False}
try:
    import torch
except Exception as exc:
    out["error"] = "torch import failed: %s" % exc
    print(json.dumps(out)); raise SystemExit(0)

out["torch"] = torch.__version__
out["cuda_build"] = torch.version.cuda
out["has_fp8_dtype"] = hasattr(torch, "float8_e4m3fn")
try:
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        out.update(
            ok=True,
            device=props.name,
            cc=[props.major, props.minor],
            vram_total_gb=round(total / 1024**3, 2),
            vram_free_gb=round(free / 1024**3, 2),
            device_count=torch.cuda.device_count(),
        )
    else:
        out["error"] = "torch.cuda.is_available() is False"
except Exception as exc:
    out["error"] = "cuda query failed: %s" % exc

for name in ("sageattention", "flash_attn", "xformers", "triton"):
    try:
        mod = __import__(name)
        out.setdefault("libs", {})[name] = str(getattr(mod, "__version__", "present"))
    except Exception:
        out.setdefault("libs", {})[name] = None

print(json.dumps(out))
"""


@dataclass
class GPUProfile:
    ok: bool = False
    device: str = "unknown"
    cc: tuple[int, int] = (0, 0)
    vram_total_gb: float = 0.0
    vram_free_gb: float = 0.0
    device_count: int = 0
    torch: str = ""
    cuda_build: str = ""
    python: str = ""
    libs: dict[str, str | None] = field(default_factory=dict)
    error: str = ""

    # --- capability questions -------------------------------------------------
    @property
    def fp8_native(self) -> bool:
        return self.ok and self.cc >= FP8_NATIVE_CC

    @property
    def mxfp8_native(self) -> bool:
        return self.ok and self.cc >= MXFP8_NATIVE_CC

    @property
    def arch(self) -> str:
        if self.cc >= (12, 0):
            return "Blackwell"
        if self.cc >= (10, 0):
            return "Blackwell"
        if self.cc >= (9, 0):
            return "Hopper"
        if self.cc >= (8, 9):
            return "Ada"
        if self.cc >= (8, 0):
            return "Ampere"
        if self.cc >= (7, 5):
            return "Turing"
        if self.cc >= (7, 0):
            return "Volta"
        if self.cc >= (6, 0):
            return "Pascal"
        if self.cc >= (5, 0):
            return "Maxwell"
        return "unknown"

    def attention_backend(self, preference: str = "auto") -> str:
        libs = self.libs or {}
        if preference != "auto":
            if preference == "sage" and not libs.get("sageattention"):
                return "pytorch"
            if preference == "flash" and not libs.get("flash_attn"):
                return "pytorch"
            return preference
        if libs.get("sageattention"):
            return "sage"
        if libs.get("flash_attn"):
            return "flash"
        return "pytorch"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cc"] = list(self.cc)
        d["fp8_native"] = self.fp8_native
        d["mxfp8_native"] = self.mxfp8_native
        d["arch"] = self.arch
        return d


def detect(python_exe: str | Path | None = None) -> GPUProfile:
    """Probe a Python interpreter for GPU capabilities.

    `python_exe` should be the backend interpreter (the one with torch).  Falls
    back to the current interpreter, then to an nvidia-smi-only profile.
    """
    exe = str(python_exe) if python_exe else sys.executable
    try:
        proc = subprocess.run(
            [exe, "-c", _PROBE],
            capture_output=True,
            text=True,
            timeout=180,
        )
        # torch prints warnings to stderr; the probe's JSON is the last stdout line.
        line = next(
            (ln for ln in reversed(proc.stdout.splitlines()) if ln.strip().startswith("{")),
            "",
        )
        data = json.loads(line) if line else {}
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        data = {"error": f"probe failed: {exc}"}

    if not data.get("ok"):
        smi = _nvidia_smi_profile()
        if smi:
            data = {**smi, **{k: v for k, v in data.items() if k not in smi or v}}

    cc = data.get("cc") or [0, 0]
    return GPUProfile(
        ok=bool(data.get("ok")),
        device=data.get("device", "unknown"),
        cc=(int(cc[0]), int(cc[1])),
        vram_total_gb=float(data.get("vram_total_gb") or 0.0),
        vram_free_gb=float(data.get("vram_free_gb") or 0.0),
        device_count=int(data.get("device_count") or 0),
        torch=data.get("torch", ""),
        cuda_build=data.get("cuda_build") or "",
        python=data.get("python", ""),
        libs=data.get("libs") or {},
        error=data.get("error", ""),
    )


def _nvidia_smi_profile() -> dict | None:
    """Last-resort detection when torch is unavailable."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=name,memory.total,memory.free,compute_cap",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    row = proc.stdout.strip().splitlines()
    if not row:
        return None
    parts = [p.strip() for p in row[0].split(",")]
    if len(parts) < 4:
        return None
    try:
        cap = [int(x) for x in parts[3].split(".")]
    except ValueError:
        cap = [0, 0]
    return {
        "ok": True,
        "device": parts[0],
        "vram_total_gb": round(float(parts[1]) / 1024, 2),
        "vram_free_gb": round(float(parts[2]) / 1024, 2),
        "cc": cap,
        "device_count": len(row),
        "error": "detected via nvidia-smi (torch unavailable)",
    }


# --------------------------------------------------------------------------
# Speed plan
# --------------------------------------------------------------------------

@dataclass
class SpeedPlan:
    profile_name: str
    weight_format: str          # "fp8" | "bf16"
    prefer_distilled: bool
    attention: str
    comfy_args: list[str]
    env: dict[str, str]
    ltx_steps: int
    ltx_cfg: float
    qwen_steps: int
    qwen_cfg: float
    reserve_vram_gb: float
    notes: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def build_plan(profile: GPUProfile, settings: dict, system_ram_gb: float = 0.0) -> SpeedPlan:
    """Turn a detected GPU into concrete ComfyUI flags and sampler settings."""
    name = settings.get("speed_profile", "turbo")
    notes: list[str] = []
    args: list[str] = []
    env: dict[str, str] = {}

    # --- weight format -----------------------------------------------------
    want_fp8 = bool(settings.get("prefer_fp8", True))
    if want_fp8 and profile.fp8_native:
        weight_format = "fp8"
        notes.append(
            f"FP8 tensor cores available (sm_{profile.cc[0]}{profile.cc[1]}); "
            "using FP8 weights with native FP8 matmul."
        )
    elif want_fp8 and profile.ok and not profile.fp8_native:
        # FP8 storage still halves VRAM, but every matmul would be emulated.
        weight_format = "bf16" if profile.vram_total_gb >= 40 else "fp8"
        notes.append(
            f"sm_{profile.cc[0]}{profile.cc[1]} has no FP8 tensor cores. "
            + ("Falling back to BF16 weights (faster here)."
               if weight_format == "bf16"
               else "Keeping FP8 weights for VRAM reasons; matmul will be emulated.")
        )
    else:
        weight_format = "bf16"
        notes.append("FP8 disabled by settings; using BF16 weights.")

    # --- FP8 / accumulation fast paths -------------------------------------
    fast: list[str] = []
    if name != "quality":
        fast.append("fp16_accumulation")
        if weight_format == "fp8" and profile.fp8_native:
            fast.append("fp8_matrix_mult")
    if fast:
        args += ["--fast", *fast]
        notes.append("ComfyUI --fast: " + " ".join(fast))

    # --- attention ---------------------------------------------------------
    attention = profile.attention_backend(settings.get("attention", "auto"))
    if attention == "sage":
        args.append("--use-sage-attention")
        notes.append("SageAttention enabled (largest single win on video DiT blocks).")
    elif attention == "flash":
        args.append("--use-flash-attention")
        notes.append("FlashAttention enabled (SageAttention not installed).")
    else:
        args.append("--use-pytorch-cross-attention")
        notes.append("Falling back to PyTorch SDPA attention.")

    # --- VRAM strategy -----------------------------------------------------
    # The LTX 2.3 22B FP8 checkpoint is ~27 GB, i.e. larger than a 24 GB card
    # once activations are counted.  Dynamic VRAM plus async offload lets
    # ComfyUI stream the overflow from pinned system RAM instead of failing,
    # and smart memory keeps the model resident between chunks.
    vram = profile.vram_total_gb or 24.0
    reserve = settings.get("reserve_vram_gb")
    if reserve is None:
        if vram >= 40:
            reserve = 1.0
        elif vram >= 20:
            reserve = 0.6
        else:
            reserve = 0.4
    reserve = float(reserve)
    args += ["--reserve-vram", f"{reserve:g}"]

    if vram >= 20:
        args.append("--enable-dynamic-vram")
        notes.append(
            f"Dynamic VRAM on with {reserve:g} GB reserved; the 22B FP8 checkpoint "
            "overflows a 24 GB card and is streamed from pinned RAM."
        )
    else:
        args.append("--lowvram")
        notes.append(f"{vram:g} GB VRAM detected; running ComfyUI in lowvram mode.")

    # Never pass --disable-smart-memory: models must stay resident so a 200-chunk
    # outpaint does not reload 27 GB of weights 200 times.

    # --- RAM caching -------------------------------------------------------
    if system_ram_gb >= 64:
        # --cache-ram belongs to a mutually exclusive group with --high-ram,
        # --cache-classic, --cache-lru and --cache-none: pass exactly one.
        # Explicit thresholds beat --high-ram here because the inactive-cache
        # ceiling is what decides whether a 20-27 GB model stays in RAM.
        inactive = min(96.0, round(system_ram_gb * 0.6))
        args += ["--cache-ram", "12", f"{inactive:g}"]
        notes.append(
            f"{system_ram_gb:g} GB system RAM: caching up to {inactive:g} GB of "
            "inactive weights so model switches never touch disk."
        )
    elif system_ram_gb:
        notes.append(
            f"Only {system_ram_gb:g} GB system RAM; leaving ComfyUI's default cache "
            "thresholds in place."
        )

    # --- misc --------------------------------------------------------------
    args += ["--disable-auto-launch", "--disable-api-nodes"]
    if name == "turbo":
        args += ["--preview-method", "none"]
        notes.append("Latent previews off (they cost a decode per step).")
    else:
        args += ["--preview-method", "latent2rgb"]

    if settings.get("torch_compile") and (profile.libs or {}).get("triton"):
        args.append("--enable-triton-backend")
        notes.append("Triton backend enabled (first run pays a compile cost).")

    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["CUDA_MODULE_LOADING"] = "LAZY"
    notes.append("expandable_segments allocator on to limit fragmentation across chunks.")

    # --- sampler budgets ---------------------------------------------------
    prefer_distilled = bool(settings.get("prefer_distilled", True)) and name != "quality"
    if name == "turbo":
        ltx_steps, ltx_cfg = (8, 1.0) if prefer_distilled else (20, 3.0)
        qwen_steps, qwen_cfg = 4, 1.0
    elif name == "balanced":
        ltx_steps, ltx_cfg = (12, 1.0) if prefer_distilled else (30, 3.0)
        qwen_steps, qwen_cfg = 8, 1.0
    else:
        ltx_steps, ltx_cfg = 40, 3.5
        qwen_steps, qwen_cfg = 20, 4.0
    if prefer_distilled:
        notes.append(
            f"Distilled LTX at {ltx_steps} steps / CFG {ltx_cfg:g} and Lightning Qwen "
            f"at {qwen_steps} steps. This matches what the bundled graphs are already "
            f"tuned for; the 'quality' profile is the slow non-distilled comparison "
            f"(40 steps)."
        )

    return SpeedPlan(
        profile_name=name,
        weight_format=weight_format,
        prefer_distilled=prefer_distilled,
        attention=attention,
        comfy_args=args,
        env=env,
        ltx_steps=ltx_steps,
        ltx_cfg=ltx_cfg,
        qwen_steps=qwen_steps,
        qwen_cfg=qwen_cfg,
        reserve_vram_gb=reserve,
        notes=notes,
    )


def system_ram_gb() -> float:
    """Total physical RAM in GB, without requiring psutil."""
    try:
        if sys.platform == "win32":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return round(stat.ullTotalPhys / 1024**3, 1)
        import os
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3, 1)
    except Exception:
        return 0.0
