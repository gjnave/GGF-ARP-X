"""Embedded ComfyUI inference backend.

ComfyUI is treated as an inference engine the app owns, not as an application
the user has to install, launch, or think about.  This module locates a
checkout, starts it headless with the tuned flags from the speed plan, waits for
it to become healthy, and shuts it down on exit.

The one thing this deliberately does *not* do is pass --disable-smart-memory.
Outpainting a feature-length source queues hundreds of chunk jobs against the
same 27 GB checkpoint; smart memory is what keeps those weights resident
instead of reloading them per chunk.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from .gpu import SpeedPlan
from .paths import EXTRA_MODEL_PATHS, LOG_DIR

# The node packs are defined once, in comfyui.py, because that module both
# installs them and reports on them.
from . import comfyui as comfybundle
from .paths import VENV_PYTHON

REQUIRED_NODES: dict[str, tuple[str, ...]] = {
    p.folder: p.provides for p in comfybundle.REQUIRED_PACKS
}
OPTIONAL_NODES: dict[str, str] = {
    p.folder: p.why for p in comfybundle.OPTIONAL_PACKS
}


@dataclass
class ComfyTarget:
    comfy_dir: Path
    python: Path
    has_main: bool = True
    bundled: bool = False       # True when this is the app's own checkout
    node_status: dict[str, bool] = field(default_factory=dict)
    missing_required_nodes: list[str] = field(default_factory=list)
    missing_optional_nodes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "comfy_dir": str(self.comfy_dir),
            "python": str(self.python),
            "bundled": self.bundled,
            "missing_required_nodes": self.missing_required_nodes,
            "missing_optional_nodes": self.missing_optional_nodes,
        }


def find_comfy_python(comfy_dir: Path) -> Path | None:
    names = ("venv", ".venv", "env")
    sub = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    for n in names:
        p = comfy_dir / n / sub
        if p.is_file():
            return p
        p = comfy_dir.parent / n / sub
        if p.is_file():
            return p
    # ComfyUI portable layout
    for rel in ("../python_embeded/python.exe", "../../python_embeded/python.exe"):
        p = (comfy_dir / rel).resolve()
        if p.is_file():
            return p
    return None


def locate(settings: dict) -> ComfyTarget | None:
    """Find the ComfyUI backend to drive.

    Order of preference:

    1. An explicit `comfy_dir` in settings (or ARPX_COMFY_DIR) - the escape
       hatch for someone who wants to reuse an existing install.
    2. The bundled checkout under APP_ROOT/comfyui.

    There is deliberately no search of common install locations. Silently
    binding to some other ComfyUI on the machine is what stops the app being
    portable: it works on the developer's box and fails everywhere else.
    """
    candidates: list[tuple[str, Path | None]] = []
    if os.environ.get("ARPX_COMFY_DIR"):
        candidates.append((os.environ["ARPX_COMFY_DIR"], None))
    if settings.get("comfy_dir"):
        candidates.append((settings["comfy_dir"], None))
    # The bundled backend uses the app's own runtime interpreter.
    candidates.append((str(comfybundle.COMFY_DIR), VENV_PYTHON))

    for raw, preferred_python in candidates:
        d = Path(raw).expanduser()
        # Accept a portable parent that contains ComfyUI/main.py
        if not (d / "main.py").is_file() and (d / "ComfyUI" / "main.py").is_file():
            d = d / "ComfyUI"
        if not (d / "main.py").is_file():
            continue

        py = Path(settings["comfy_python"]) if settings.get("comfy_python") else None
        if not (py and py.is_file()):
            py = preferred_python if (preferred_python and preferred_python.is_file()) else None
        if not py:
            py = find_comfy_python(d)
        if not py and VENV_PYTHON.is_file():
            # A checkout without its own venv can still be driven by our runtime,
            # which carries the CUDA stack.
            py = VENV_PYTHON
        if not py:
            continue

        target = ComfyTarget(comfy_dir=d, python=py,
                             bundled=_same_path(d, comfybundle.COMFY_DIR))
        _check_nodes(target)
        return target
    return None


def _same_path(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return str(a).lower() == str(b).lower()


def _check_nodes(target: ComfyTarget) -> None:
    state = comfybundle.installed_packs(target.comfy_dir)
    for pack in comfybundle.NODE_PACKS:
        ok = bool(state.get(pack.folder))
        target.node_status[pack.folder] = ok
        if ok:
            continue
        if pack.required:
            target.missing_required_nodes.append(pack.folder)
        else:
            target.missing_optional_nodes.append(pack.folder)


# --------------------------------------------------------------------------
# Health / lifecycle
# --------------------------------------------------------------------------

def base_url(settings: dict) -> str:
    return f"http://{settings.get('comfy_host', '127.0.0.1')}:{int(settings.get('comfy_port', 8188))}"


def is_running(url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/system_stats", timeout=timeout) as r:
            return 200 <= r.status < 300
    except (urllib.error.URLError, OSError, TimeoutError):
        return False


def system_stats(url: str, timeout: float = 5.0) -> dict | None:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/system_stats", timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError):
        return None


def object_info(url: str, timeout: float = 120.0) -> dict:
    """Full node schema from the running backend."""
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/object_info", timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError):
        return {}


def object_info_keys(url: str, timeout: float = 120.0) -> set[str]:
    """Node classes the running backend actually exposes."""
    return set(object_info(url, timeout).keys())


def input_options(spec) -> list | None:
    """Options for a node input, across both ComfyUI COMBO schema forms.

    Older builds encode an enum as `[[opt, ...], {...}]`; current builds use
    `["COMBO", {"options": [opt, ...]}]`. Handling only one silently reports
    every model as missing on the other.
    """
    if not isinstance(spec, list) or not spec:
        return None
    if isinstance(spec[0], list):
        return spec[0]
    if spec[0] == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
        opts = spec[1].get("options")
        return opts if isinstance(opts, list) else None
    return None


def loader_lists(info: dict, node_class: str) -> dict[str, list]:
    """Every enum input of a node class, as {input_name: options}."""
    node = info.get(node_class)
    if not node:
        return {}
    out: dict[str, list] = {}
    for grp in ("required", "optional"):
        for name, spec in (node.get("input", {}).get(grp) or {}).items():
            opts = input_options(spec)
            if opts is not None:
                out[name] = opts
    return out


def backend_can_load(info: dict, node_class: str, filename: str,
                     input_name: str | None = None) -> tuple[bool, str | None]:
    """True when the backend lists `filename` for this loader node.

    A mismatch here is exactly the failure that aborts a queued job at
    validation time, so checking it up front is worth the round trip.
    """
    lists = loader_lists(info, node_class)
    if not lists:
        return False, None
    for name, opts in lists.items():
        if input_name and name != input_name:
            continue
        if filename in opts:
            return True, name
    return False, None


class ComfyBackend:
    """Supervises the ComfyUI process for the lifetime of the app."""

    def __init__(self, target: ComfyTarget, settings: dict, plan: SpeedPlan):
        self.target = target
        self.settings = settings
        self.plan = plan
        self.url = base_url(settings)
        self.proc: subprocess.Popen | None = None
        self.adopted = False
        self.log_path = LOG_DIR / "comfyui.log"
        self._log_handle = None

    # -- command construction ------------------------------------------------
    def build_command(self) -> list[str]:
        # ComfyUI's input/output/temp directories are deliberately left at their
        # defaults inside the checkout. The pipeline stages copy chunk media to
        # `<comfy_dir>/input/...` and read results from `<comfy_dir>/output`,
        # derived from their own --comfy-dir argument. Redirecting the backend's
        # directories makes it look in a place nothing was written to, and the
        # job dies at validation with "Invalid video file".
        cmd = [
            str(self.target.python), "-s", str(self.target.comfy_dir / "main.py"),
            "--listen", str(self.settings.get("comfy_host", "127.0.0.1")),
            "--port", str(int(self.settings.get("comfy_port", 8188))),
            "--extra-model-paths-config", str(EXTRA_MODEL_PATHS),
        ]
        cmd += self.plan.comfy_args
        return cmd

    def build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env.update(self.plan.env)

        # Force UTF-8 on the backend's stdout/stderr.
        #
        # Its output goes to a file, so Python picks the Windows locale encoding
        # (cp1252) unless told otherwise. Custom nodes print banners and progress
        # in box-drawing characters and emoji, none of which cp1252 can encode -
        # and a print() that raises UnicodeEncodeError inside a node aborts the
        # whole job. FlashVSR does exactly this, killing an upscale at the
        # pipeline-construction step:
        #     UnicodeEncodeError: 'charmap' codec can't encode characters ...
        #     File "...flashvsr_tiny.py", line 168, in __init__  print(r\"\"\"
        # ':replace' guarantees that no unprintable character can ever take down
        # a render - the log is not worth failing a job over.
        env["PYTHONIOENCODING"] = "utf-8:replace"

        # Do not let a stray parent-process CUDA_VISIBLE_DEVICES hide the GPU.
        env.pop("CUDA_VISIBLE_DEVICES", None)
        return env

    # -- lifecycle -----------------------------------------------------------
    def start(self, log=print, wait_seconds: int = 600) -> bool:
        if is_running(self.url):
            if self.settings.get("adopt_running_comfy", True):
                self.adopted = True
                log(f"Adopting the ComfyUI already listening on {self.url}.")
                log("  Note: its flags are whatever it was started with, so the "
                    "ARP-X speed profile is not applied to this process.")
                return True
            log(f"Something is already listening on {self.url}. "
                "Change comfy_port in config/arpx.json or stop that process.")
            return False

        LOG_DIR.mkdir(parents=True, exist_ok=True)

        cmd = self.build_command()
        log("Starting embedded ComfyUI backend:")
        log("  " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
        log(f"  log: {self.log_path}")

        self._log_handle = open(self.log_path, "w", encoding="utf-8", errors="replace")
        self._log_handle.write("$ " + " ".join(cmd) + "\n\n")
        self._log_handle.flush()

        creationflags = 0
        if os.name == "nt":
            # Own process group so Ctrl-C in the launcher does not kill the
            # backend mid-render before we can shut it down cleanly.
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(self.target.comfy_dir),
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            env=self.build_env(),
            creationflags=creationflags,
        )
        return self.wait_healthy(wait_seconds, log=log)

    def wait_healthy(self, seconds: int, log=print) -> bool:
        deadline = time.time() + seconds
        last_note = 0.0
        while time.time() < deadline:
            if self.proc and self.proc.poll() is not None:
                log(f"ComfyUI exited during startup (code {self.proc.returncode}).")
                log(f"  See {self.log_path} for the traceback.")
                log(self.log_tail(40))
                return False
            if is_running(self.url, timeout=2.0):
                log(f"Backend healthy at {self.url}")
                return True
            now = time.time()
            if now - last_note > 15:
                log(f"  waiting for backend... ({int(deadline - now)}s left)")
                last_note = now
            time.sleep(1.5)
        log(f"Backend did not become healthy within {seconds}s. See {self.log_path}")
        log(self.log_tail(40))
        return False

    def log_tail(self, lines: int = 40) -> str:
        try:
            content = self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return "(no log)"
        tail = content.splitlines()[-lines:]
        return "\n".join("  | " + ln for ln in tail)

    def stop(self, log=print) -> None:
        if self.adopted or not self.proc:
            return
        if not self.settings.get("shutdown_comfy_on_exit", True):
            log("Leaving the backend running (shutdown_comfy_on_exit is false).")
            return
        if self.proc.poll() is not None:
            return
        log("Stopping embedded ComfyUI backend...")
        self.proc.terminate()
        try:
            self.proc.wait(timeout=25)
        except subprocess.TimeoutExpired:
            log("  backend did not exit in time; killing.")
            self.proc.kill()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        if self._log_handle:
            try:
                self._log_handle.close()
            except OSError:
                pass
            self._log_handle = None

    def __enter__(self) -> "ComfyBackend":
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
