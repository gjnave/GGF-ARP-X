"""Run the app: preflight, start the backend, start the GUI, clean up on exit."""

from __future__ import annotations

import os
import queue
import re
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

from . import backend as backendmod
from . import gpu as gpumod
from . import models as modelmod
from .paths import APP_DIR, LOG_DIR, load_settings

BANNER = r"""
   _   ___ ___    __  __
  /_\ | _ \ _ \___\ \/ /   FP8-first film remaster studio
 / _ \|   /  _/___|>  <    standalone build
/_/ \_\_|_\_|     /_/\_\
"""

GUI_URL_RE = re.compile(r"running at (http://\S+)")


class SingleInstance:
    """Prevents two ARP-X instances driving the same app folder.

    Two instances share one `app/.cache` tree, so both stages write the same
    `<chunk>.partial.mp4` and rename it into place. That silently destroys work:
    one process renames the file while the other is still writing it, producing
    either a chunk that decodes to garbage or

        FileNotFoundError: ... '<chunk>.partial.mp4' -> '<chunk>.mp4'

    when the loser's rename finds the file already moved. Both were observed in
    the field, and neither points at the real cause, so the guard belongs here
    rather than in a message telling people not to do it.

    The lock is an exclusively-held file. It dies with the process, so a crash
    or a hard kill cannot leave a stale lock behind.
    """

    def __init__(self, path: Path):
        self.path = path
        self._handle = None

    # Fixed-width payload so the record can be rewritten in place. Truncating
    # would fight the byte-range lock we are holding.
    _SLOT = 48

    def acquire(self) -> tuple[bool, str]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if not self.path.exists():
                with open(self.path, "w") as seed:
                    seed.write(" " * self._SLOT)
            handle = open(self.path, "r+")
        except OSError as exc:
            return True, f"could not open the lock file ({exc}); continuing unguarded"

        # Lock byte 0 specifically. Opening in append mode would put every
        # process at a different offset, so each would lock a different byte and
        # they would all think they had exclusive access.
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            owner = "unknown"
            try:
                # Byte 0 is the locked one, so read from byte 1 where the
                # holder's pid was recorded.
                with open(self.path, "r") as reader:
                    reader.seek(1)
                    owner = reader.read(self._SLOT).strip() or "unknown"
            except OSError:
                pass
            return False, owner

        try:
            handle.seek(1)
            handle.write(f" pid={os.getpid()}".ljust(self._SLOT - 1)[: self._SLOT - 1])
            handle.flush()
        except OSError:
            pass  # the lock is what matters; the label is a convenience
        self._handle = handle
        return True, ""

    def release(self) -> None:
        if not self._handle:
            return
        try:
            if os.name == "nt":
                import msvcrt
                self._handle.seek(0)
                msvcrt.locking(self._handle.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        try:
            self._handle.close()
        except OSError:
            pass
        self._handle = None


def preflight(settings: dict, log=print) -> tuple[bool, dict]:
    """Verify everything needed to render before starting anything heavy."""
    ok = True
    info: dict = {}

    log("Preflight")
    log("-" * 70)

    # Pipeline
    if not (APP_DIR / "ai_remaster_gui" / "__main__.py").is_file():
        log(f"  FAIL pipeline not installed at {APP_DIR}. Run installer.bat.")
        return False, info
    log(f"  ok   pipeline at {APP_DIR}")

    # Backend
    target = backendmod.locate(settings)
    if not target:
        log("  FAIL no ComfyUI backend found. Set comfy_dir in config/arpx.json.")
        return False, info
    info["target"] = target
    log(f"  ok   backend {target.comfy_dir}")
    if target.missing_required_nodes:
        ok = False
        log(f"  FAIL missing required custom nodes: {', '.join(target.missing_required_nodes)}")
        log(f"       install them into {target.comfy_dir / 'custom_nodes'}")
    if target.missing_optional_nodes:
        log(f"  warn optional nodes absent: {', '.join(target.missing_optional_nodes)}")

    # The stage scripts run on this interpreter, so its packages are the ones
    # that matter (DeVignette needs CUDA torch in-process).
    from .provision import ARP_DEPS, check_backend_requirements
    status = check_backend_requirements(target.python, log=lambda m: None)
    dep_missing = [ARP_DEPS[n] for n, present in status.items() if not present]
    if not status:
        log("  warn could not probe the pipeline interpreter for dependencies")
    elif dep_missing:
        ok = False
        log(f"  FAIL pipeline interpreter is missing: {', '.join(dep_missing)}")
        log(f"       install them into {target.python}")
    else:
        log("  ok   pipeline interpreter has all dependencies")
        log(f"       {target.python}")

    # GPU
    prof = gpumod.detect(target.python)
    info["profile"] = prof
    if not prof.ok:
        ok = False
        log(f"  FAIL GPU unavailable: {prof.error}")
    else:
        log(f"  ok   {prof.device} ({prof.arch}) {prof.vram_total_gb:g} GB, "
            f"{prof.vram_free_gb:g} GB free")
        if prof.fp8_native:
            log("  ok   native FP8 tensor cores")
        else:
            log(f"  warn sm_{prof.cc[0]}{prof.cc[1]} has no FP8 tensor cores")
        # A busy desktop is the most common cause of mid-render OOM here.
        if prof.vram_free_gb and prof.vram_free_gb < prof.vram_total_gb * 0.7:
            used = prof.vram_total_gb - prof.vram_free_gb
            log(f"  warn {used:.1f} GB of VRAM is already in use by other apps. "
                "The LTX checkpoint needs nearly all 24 GB; close browsers and "
                "other GPU apps before a long outpaint run.")

    # Models
    resolved = modelmod.load_resolution()
    if not resolved:
        ok = False
        log("  FAIL no resolved-models.json. Run installer.bat.")
    else:
        found = [m for m in resolved["models"] if m["status"] == "found"]
        missing = [m for m in resolved["models"]
                   if m["status"] == "missing" and m.get("required")]
        log(f"  {'ok  ' if not missing else 'FAIL'} models {len(found)}/"
            f"{len(resolved['models'])} resolved")
        for m in missing:
            ok = False
            log(f"       missing required: {m['title']}")
        for m in found:
            if m["kind"] in {"gguf", "fp4"}:
                log(f"  warn {m['title']} resolved to {m['kind']}: {m['comfy_name']}")
        info["resolved"] = resolved

    log("-" * 70)
    return ok, info


def describe_plan(plan: gpumod.SpeedPlan, log=print) -> None:
    log(f"Speed profile: {plan.profile_name}  (weights: {plan.weight_format}, "
        f"attention: {plan.attention})")
    for n in plan.notes:
        log(f"  - {n}")
    log("")


def start_gui(settings: dict, python: Path, log=print
              ) -> tuple[subprocess.Popen, "queue.Queue[str]"]:
    """Launch the ARP GUI as a child process bound to our backend.

    `python` is the *backend* interpreter on purpose.  The GUI spawns every
    stage script with `sys.executable`, and some stages need the CUDA stack
    in-process rather than through ComfyUI - DeVignette drives PyTorch directly,
    and the mask helper imports sam2.  Running the GUI on the app runtime would
    give those stages a CPU-only interpreter.

    The GUI takes no CLI arguments: it is configured entirely through the
    environment, and it picks a different port if the requested one is busy.
    So the real URL is scraped from its startup line rather than assumed.
    """
    env = dict(os.environ)
    # ARP-X owns the backend lifetime; ARP must not spawn a second ComfyUI.
    env["AI_REMASTER_NO_COMFY_AUTOSTART"] = "1"
    # Our launcher opens the browser once it knows the bound port.
    env["AI_REMASTER_NO_BROWSER"] = "1"
    env["AI_REMASTER_GUI_PORT"] = str(int(settings.get("gui_port", 7870)))
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    cmd = [str(python), "-u", "-m", "ai_remaster_gui"]
    log(f"Starting GUI: {' '.join(cmd)}")
    log(f"  cwd: {APP_DIR}  (AI_REMASTER_GUI_PORT={env['AI_REMASTER_GUI_PORT']})")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    handle = open(LOG_DIR / "gui.log", "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        cmd, cwd=str(APP_DIR), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    urls: "queue.Queue[str]" = queue.Queue()

    def pump() -> None:
        try:
            for line in proc.stdout:  # type: ignore[union-attr]
                handle.write(line)
                handle.flush()
                sys.stdout.write("  [gui] " + line)
                m = GUI_URL_RE.search(line)
                if m:
                    urls.put(m.group(1).rstrip("/"))
        except (OSError, ValueError):
            pass
        finally:
            try:
                handle.close()
            except OSError:
                pass

    threading.Thread(target=pump, daemon=True).start()
    return proc, urls


def run(log=print) -> int:
    settings = load_settings()
    print(BANNER)

    lock = SingleInstance(LOG_DIR / "arpx.lock")
    acquired, detail = lock.acquire()
    if not acquired:
        log("Another ARP-X instance is already running for this folder "
            f"({detail}).")
        log("")
        log("  Two instances share one cache, so both would write the same")
        log("  chunk files and corrupt each other's work. Close the other")
        log("  window and try again.")
        log("")
        log(f"  If nothing else is really running, delete {LOG_DIR / 'arpx.lock'}")
        return 5
    if detail:
        log(f"  note: {detail}")

    ok, info = preflight(settings, log=log)
    if not ok:
        log("\nPreflight failed. Fix the items above, then run installer.bat or run.bat again.")
        lock.release()
        return 2

    target = info["target"]
    prof = info["profile"]
    plan = gpumod.build_plan(prof, settings, gpumod.system_ram_gb())
    describe_plan(plan, log=log)

    manager=None
    if (Path(__file__).resolve().parent.parent/'owned_engine.py').is_file():
        from owned_engine import manager
        try:
            backend=manager.acquire(target,settings,plan,log)
        except Exception:
            lock.release()
            raise
    else:
        backend=backendmod.ComfyBackend(target,settings,plan)
        if not backend.start(log=log):
            backend.stop(log=log)
            lock.release()
            return 3

    stats = backendmod.system_stats(backend.url)
    if stats:
        devs = stats.get("devices") or []
        if devs:
            d = devs[0]
            log(f"Backend reports device: {d.get('name')} | "
                f"vram_total {round(d.get('vram_total', 0) / 1024**3, 1)} GB | "
                f"vram_free {round(d.get('vram_free', 0) / 1024**3, 1)} GB")

    # Confirm the graph node classes actually exist in this backend.
    classes = backendmod.object_info_keys(backend.url)
    if classes:
        needed = {n for names in backendmod.REQUIRED_NODES.values() for n in names}
        absent = sorted(needed - classes)
        if absent:
            log(f"WARNING: backend does not expose: {', '.join(absent)}")
            log("  Those stages will fail validation until the custom nodes load "
                "cleanly. Check logs/comfyui.log for import errors.")
        else:
            log(f"All {len(needed)} required node classes present in the backend.")

    try:
        gui, urls = start_gui(settings, target.python, log=log)
    except BaseException:
        if manager:manager.close(log)
        else:backend.stop(log=log)
        lock.release()
        raise

    # Wait briefly for the GUI to report the port it actually bound.
    url = f"http://{settings.get('gui_host', '127.0.0.1')}:{int(settings.get('gui_port', 7870))}"
    try:
        url = urls.get(timeout=45)
    except queue.Empty:
        log(f"  (GUI did not print its URL within 45s; assuming {url})")
    log(f"\nGUI:     {url}")
    log(f"Backend: {backend.url}")
    log("Press Ctrl-C to stop both.\n")

    if settings.get("open_browser", True):
        webbrowser.open(url)

    code = 0
    try:
        while True:
            if gui.poll() is not None:
                log(f"\nGUI exited (code {gui.returncode}).")
                code = gui.returncode or 0
                break
            if backend.proc and backend.proc.poll() is not None and not backend.adopted:
                log(f"\nBackend exited unexpectedly (code {backend.proc.returncode}). "
                    f"See {backend.log_path}")
                log(backend.log_tail(30))
                code = 4
                break
            time.sleep(1.0)
    except KeyboardInterrupt:
        log("\nShutting down...")
    finally:
        if gui.poll() is None:
            gui.terminate()
            try:
                gui.wait(timeout=15)
            except subprocess.TimeoutExpired:
                gui.kill()
        if manager:manager.close(log)
        else:backend.stop(log=log)
        lock.release()
    log("Stopped.")
    return code
