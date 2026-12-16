"""Build each bundled workflow into an API prompt and validate it offline.

Run by `arpx doctor --start-backend` under the *backend* interpreter, because it
imports the pipeline's own converter (`scripts/comfy_api.py`) so the check tests
the real code path rather than a reimplementation of it.

This exists because of a concrete failure: the pipeline wires the widget inputs
for three LTX loader classes only on its GGUF code path, so the FP8 checkpoint
path shipped a prompt with `lora_name`, `ckpt_name` and `text_encoder` unset and
died at ComfyUI validation. Model files being present on disk and visible to the
backend was not enough to catch it - the prompt itself has to be built.

Usage:  python _promptprobe.py <app_dir> <comfy_url>
Prints one JSON object on stdout.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Node classes that terminate a graph; used to pick an output node.
OUTPUT_CLASSES = ("VHS_VideoCombine", "SaveImage", "SaveAnimatedWEBP",
                  "PreviewImage", "SaveAudio")

# Only these inputs are worth value-checking against the backend's enum. They
# name weights, which must exist before the job is queued.
#
# Media inputs (LoadImage.image, VHS_LoadVideo.video) are deliberately excluded:
# the bundled graphs carry the author's sample filenames as placeholders, and
# the stage scripts copy the real chunk media into ComfyUI's input directory and
# rewrite these values at queue time. Checking them statically reports failures
# for jobs that are perfectly valid when actually run.
MODEL_INPUTS = frozenset({
    "ckpt_name", "unet_name", "lora_name", "vae_name", "clip_name",
    "text_encoder", "model_name", "control_net_name", "style_model_name",
    "upscale_model_name", "gguf_name",
})


def enum_options(spec):
    if not isinstance(spec, list) or not spec:
        return None
    if isinstance(spec[0], list):
        return spec[0]
    if spec[0] == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
        opts = spec[1].get("options")
        return opts if isinstance(opts, list) else None
    return None


def spec_has_default(spec) -> bool:
    if isinstance(spec, list):
        for part in spec:
            if isinstance(part, dict) and "default" in part:
                return True
    return False


def main() -> int:
    app_dir = Path(sys.argv[1])
    comfy_url = sys.argv[2].rstrip("/")

    sys.path.insert(0, str(app_dir / "scripts"))
    result: dict = {"workflows": [], "error": ""}

    try:
        from comfy_api import workflow_to_prompt
    except Exception as exc:
        result["error"] = f"cannot import the pipeline converter: {exc}"
        print(json.dumps(result))
        return 0

    try:
        import urllib.request
        with urllib.request.urlopen(comfy_url + "/object_info", timeout=180) as r:
            info = json.loads(r.read().decode("utf-8"))
    except Exception as exc:
        result["error"] = f"cannot read /object_info: {exc}"
        print(json.dumps(result))
        return 0

    wf_dir = app_dir / "workflows"
    for path in sorted(wf_dir.rglob("*.json")):
        entry: dict = {"file": str(path.relative_to(app_dir)), "status": "",
                       "missing": [], "unknown_classes": [], "bad_values": []}
        try:
            wf = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            entry["status"] = f"unreadable: {exc}"
            result["workflows"].append(entry)
            continue

        nodes = wf.get("nodes")
        if not isinstance(nodes, list) or not nodes:
            entry["status"] = "skipped (no top-level nodes)"
            result["workflows"].append(entry)
            continue

        # Frontend-subgraph workflows are assembled by a different pipeline code
        # path that needs stage arguments; out of scope for a static check.
        if (wf.get("definitions") or {}).get("subgraphs"):
            entry["status"] = "skipped (frontend subgraph)"
            result["workflows"].append(entry)
            continue

        out_node = next(
            (str(n["id"]) for n in nodes if n.get("type") in OUTPUT_CLASSES), None)
        if not out_node:
            entry["status"] = "skipped (no output node)"
            result["workflows"].append(entry)
            continue

        try:
            prompt = workflow_to_prompt(wf, out_node)
        except Exception as exc:
            entry["status"] = f"convert failed: {type(exc).__name__}: {exc}"
            result["workflows"].append(entry)
            continue

        for nid, node in prompt.items():
            cls = node.get("class_type")
            schema = info.get(cls)
            if not schema:
                entry["unknown_classes"].append(f"{nid}:{cls}")
                continue
            required = schema.get("input", {}).get("required") or {}
            for name, spec in required.items():
                if name in node.get("inputs", {}):
                    # Confirm model-name enums resolve. Media inputs are left
                    # alone; the stage scripts rewrite those at queue time.
                    if name not in MODEL_INPUTS:
                        continue
                    opts = enum_options(spec)
                    val = node["inputs"][name]
                    if opts and isinstance(val, str) and val not in opts:
                        entry["bad_values"].append(
                            f"{nid}:{cls}.{name} = {val!r} not offered by the backend")
                    continue
                if spec_has_default(spec):
                    continue
                entry["missing"].append(f"{nid}:{cls}.{name}")

        entry["status"] = ("ok" if not (entry["missing"] or entry["bad_values"])
                           else "PROBLEMS")
        entry["node_count"] = len(prompt)
        result["workflows"].append(entry)

    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
