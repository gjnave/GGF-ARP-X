"""Filesystem layout for the standalone app.

Everything the app owns lives under APP_ROOT. Nothing is written to the user's
home directory, to the adopted ComfyUI checkout, or to the upstream ARP repo
outside of APP_ROOT/app.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent / "runtime" / "engine"

APP_DIR = APP_ROOT / "app"                 # upstream ARP checkout
RUNTIME_DIR = APP_ROOT / "runtime"         # private venv
CONFIG_DIR = APP_ROOT / "config"
LOG_DIR = APP_ROOT / "logs"
MODELS_DIR = APP_ROOT / "models"           # only for weights ARP-X downloads itself
LORA_DIR = MODELS_DIR / "loras"
WORKSPACE = APP_ROOT / "workspace"
DOCS_DIR = APP_ROOT / "docs"

SETTINGS_FILE = CONFIG_DIR / "arpx.json"
RESOLVED_FILE = CONFIG_DIR / "resolved-models.json"
EXTRA_MODEL_PATHS = CONFIG_DIR / "extra_model_paths.yaml"
PROFILE_FILE = CONFIG_DIR / "gpu-profile.json"

VENV_PYTHON = RUNTIME_DIR / "Scripts" / "python.exe"
if os.name != "nt":
    VENV_PYTHON = RUNTIME_DIR / "bin" / "python"


def ensure_tree() -> None:
    for d in (
        CONFIG_DIR,
        LOG_DIR,
        LORA_DIR,
        DOCS_DIR,
        WORKSPACE / "input",
        WORKSPACE / "intermediate",
        WORKSPACE / "manifests",
        WORKSPACE / "output",
    ):
        d.mkdir(parents=True, exist_ok=True)


DEFAULT_SETTINGS: dict = {
    # Backend. Blank means "use the bundled checkout under comfyui/".
    # Set comfy_dir only to deliberately reuse a ComfyUI installed elsewhere;
    # the app never goes looking for one, because that is what makes an install
    # work on the developer's machine and nowhere else.
    "comfy_dir": "",
    "comfy_python": "",         # blank => the app runtime
    "comfy_ref": "",            # blank => the pinned release in comfyui.py
    "torch_index_url": "https://download.pytorch.org/whl/cu130",      # blank => cu129, then cu128
    "install_optional_nodes": True,
    "install_accelerators": False,
    # Fetch weights that node packs would otherwise download lazily during a
    # render (FlashVSR, ~7 GB). Set false to defer them to first use.
    "prefetch_node_weights": False,
    # Reuse weights already on this machine instead of re-downloading them.
    # Purely an optimisation: with no external roots the app downloads its own.
    "reuse_external_models": False,
    "extra_model_roots": [],
    "comfy_host": "127.0.0.1",
    "comfy_port": 8197,
    "adopt_running_comfy": False,
    "shutdown_comfy_on_exit": True,
    # GUI
    "gui_host": "127.0.0.1",
    "gui_port": 7870,
    "open_browser": True,
    # Speed
    "speed_profile": "turbo",   # turbo | balanced | quality
    "prefer_fp8": True,
    "prefer_distilled": True,
    "attention": "auto",        # auto | sage | flash | pytorch
    "torch_compile": False,     # opt-in: first-run compile cost is large
    "reserve_vram_gb": None,    # None => derived from the GPU profile
    # Model search roots; auto-populated on first run
    "model_roots": [],
}


def load_settings() -> dict:
    settings = dict(DEFAULT_SETTINGS)
    if SETTINGS_FILE.is_file():
        try:
            settings.update(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            pass
    return settings


def save_settings(settings: dict) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(settings, indent=2), encoding="utf-8")
