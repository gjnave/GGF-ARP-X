"""Point the pipeline at the FP8 weights that actually exist on this machine.

Two kinds of change, both idempotent, both re-appliable after an upstream pull:

**Workflow JSON** - the bundled graphs hardcode model filenames from the
author's machine (`LTX-2\\ltx-2.3-22b-dev-fp8.safetensors`, a deeply nested
`prodigy\\dearchive\\lora_weights_step_05000.safetensors`).  Those paths do not
exist here, so every loader widget is rewritten to the name ComfyUI will
actually list for the resolved file.

**Source defaults** - upstream defaults every LTX and Qwen stage to `gguf`.
A Q4_K_M GGUF dequantises on every forward pass, so on a card with real FP8
tensor cores it is *slower* than the FP8 checkpoint while also being lower
quality.  Upstream picks it to fit small GPUs; these patches flip the defaults
to the FP8 path.  Each patch is an exact-match replacement that reports when it
is already applied, so nothing is silently clobbered.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from .models import Resolution, by_role

# --------------------------------------------------------------------------
# Workflow JSON
# --------------------------------------------------------------------------

# Widget slot -> role, per node class. Slot indexes match widgets_values order.
WORKFLOW_NODE_MAP: dict[str, list[tuple[int, str]]] = {
    # LTX graphs (outpaint + DeArchive)
    "CheckpointLoaderSimple": [(0, "ltx_checkpoint")],
    "LTXVAudioVAELoader": [(0, "ltx_checkpoint")],
    # [text_encoder, checkpoint_for_text_projection, device]
    "LTXAVTextEncoderLoader": [(0, "ltx_text_encoder"), (1, "ltx_checkpoint")],
    "LoraLoaderModelOnly": [(0, "__lora_by_context__")],
    "LTXICLoRALoaderModelOnly": [(0, "__ic_lora_by_context__")],
    # Qwen subgraph
    "UNETLoader": [(0, "qwen_transformer")],
    "CLIPLoader": [(0, "qwen_text_encoder")],
    "VAELoader": [(0, "qwen_vae")],
}


@dataclass
class PatchRecord:
    target: str
    change: str
    status: str          # applied | already | skipped | failed
    detail: str = ""


def _iter_all_nodes(wf: dict):
    """Yield every node, including those inside frontend subgraph definitions."""
    for n in wf.get("nodes") or []:
        yield n
    for sg in (wf.get("definitions") or {}).get("subgraphs") or []:
        for n in sg.get("nodes") or []:
            yield n


def _lora_role_for(workflow_name: str) -> str:
    return "ltx_distill_lora"


def _ic_lora_role_for(workflow_name: str) -> str:
    lower = workflow_name.lower()
    if "dearchive" in lower or "cleanup" in lower:
        return "ltx_dearchive_lora"
    return "ltx_outpaint_lora"


def patch_workflow_file(path: Path, resolutions: list[Resolution],
                        backup: bool = True) -> list[PatchRecord]:
    """Rewrite loader widget values in one workflow JSON."""
    records: list[PatchRecord] = []
    roles = by_role(resolutions)
    try:
        raw = path.read_text(encoding="utf-8-sig")
        wf = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return [PatchRecord(
            path.name, "load", "failed",
            f"{type(exc).__name__}: {exc} - the checkout may be corrupt; "
            f"restore it with: git -C app checkout -- .",
        )]

    changed = False
    for node in _iter_all_nodes(wf):
        cls = node.get("type") or node.get("class_type") or ""
        slots = WORKFLOW_NODE_MAP.get(cls)
        if not slots:
            continue
        wv = node.get("widgets_values")
        if not isinstance(wv, list):
            continue
        for idx, role_key in slots:
            if idx >= len(wv):
                continue
            if role_key == "__lora_by_context__":
                # A Qwen subgraph also uses LoraLoaderModelOnly for Lightning.
                current = str(wv[idx])
                key = ("qwen_lightning_lora" if "qwen" in current.lower()
                       else _lora_role_for(path.name))
            elif role_key == "__ic_lora_by_context__":
                key = _ic_lora_role_for(path.name)
            else:
                key = role_key

            res = roles.get(key)
            if not res or res.status != "found":
                records.append(PatchRecord(
                    f"{path.name}:{cls}", f"{key} widget[{idx}]", "skipped",
                    "no local file resolved for this role",
                ))
                continue
            want = res.comfy_name
            if str(wv[idx]) == want:
                records.append(PatchRecord(
                    f"{path.name}:{cls}", f"{key} widget[{idx}]", "already", want))
                continue
            records.append(PatchRecord(
                f"{path.name}:{cls}", f"{key} widget[{idx}]", "applied",
                f"{wv[idx]!r} -> {want!r}",
            ))
            wv[idx] = want
            changed = True

    if changed:
        if backup:
            bak = path.with_suffix(path.suffix + ".arpx-orig")
            if not bak.exists():
                shutil.copyfile(path, bak)
        path.write_text(json.dumps(wf, indent=2), encoding="utf-8")
    return records


def patch_all_workflows(app_dir: Path, resolutions: list[Resolution]) -> list[PatchRecord]:
    wf_dir = app_dir / "workflows"
    if not wf_dir.is_dir():
        return [PatchRecord("workflows", "scan", "failed", f"missing {wf_dir}")]
    records: list[PatchRecord] = []
    for path in sorted(wf_dir.rglob("*.json")):
        records += patch_workflow_file(path, resolutions)
    return records


# --------------------------------------------------------------------------
# Source defaults
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class SourcePatch:
    rel_path: str
    find: str
    replace: str
    why: str
    count: int = 1          # expected occurrences; 0 means "all"


# Injected into scripts/upscale_video.py. Kept as one literal block rather than
# concatenated fragments - assembling Python source from string pieces is how a
# stray quote becomes a SyntaxError in someone else's install.
_CHUNK_DECODE_HELPER = '''\
def _arpx_chunk_decodes(path: Path) -> bool:
    """Added by ARP-X. False only when the chunk is provably undecodable.

    Returns True whenever it cannot check, so a missing ffprobe never blocks a
    working pipeline. A corrupt h264 chunk reports pix_fmt "unknown"; a healthy
    one reports e.g. yuv420p. Header-only, so it costs milliseconds.
    """
    import os as _os
    import shutil as _sh
    import subprocess as _sp

    probe = _sh.which("ffprobe")
    if not probe:
        try:
            _dir = _os.path.dirname(str(find_ffmpeg(None)))
            _cand = _os.path.join(_dir, "ffprobe.exe" if _os.name == "nt" else "ffprobe")
            probe = _cand if _os.path.exists(_cand) else None
        except Exception:
            probe = None
    if not probe:
        return True
    try:
        _res = _sp.run(
            [probe, "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=pix_fmt", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=180)
        _out = (_res.stdout or "").strip()
        _fmt = _out.splitlines()[0].strip() if _out else ""
    except Exception:
        return True
    if not _fmt or _fmt == "unknown":
        print("Upscale chunk is unreadable (pix_fmt=%s): %s" % (_fmt or "none", path),
              flush=True)
        return False
    return True


'''


def build_source_patches(resolutions: list[Resolution]) -> list[SourcePatch]:
    roles = by_role(resolutions)
    qwen = roles.get("qwen_transformer")
    qwen_name = qwen.comfy_name if qwen and qwen.status == "found" else ""

    patches: list[SourcePatch] = [
        SourcePatch('scripts/qwen_colorize_references.py', '    return workflow_to_prompt(flat, save_id)\n', "    prompt_graph = workflow_to_prompt(flat, save_id)\n    for entry in prompt_graph.values():\n        if entry.get('class_type') == 'UNETLoader':\n            entry['inputs'].setdefault('weight_dtype', 'default')\n    return prompt_graph\n", 'Keep the checkpoint dtype when the Qwen subgraph omits the required UNETLoader widget.'),
        # --- Make the checkpoint backend actually buildable ----------------
        # ARP converts its UI-format graphs to ComfyUI API prompts by mapping
        # widgets_values positionally, using two hardcoded name tables. Three
        # LTX loader classes are in neither table; their widget inputs are only
        # wired up inside patch_lightweight_gguf(), which runs *only* for
        # --model-backend gguf. So on the checkpoint path the prompt reaches
        # ComfyUI with lora_name / ckpt_name / text_encoder unset and the job
        # dies with "required_input_missing" before a single step runs.
        #
        # Registering the three classes in the shared table fixes the
        # checkpoint path and is a no-op for gguf, where the main loop has
        # already populated those inputs (fallbacks only fill what is absent).
        # Input orders verified against the node schemas:
        #   LTXAVTextEncoderLoader(text_encoder, ckpt_name, device)
        #   LTXVAudioVAELoader(ckpt_name)
        #   LTXICLoRALoaderModelOnly(model, lora_name, strength_model)
        SourcePatch(
            "scripts/comfy_api.py",
            "        'LoraLoaderModelOnly': ('lora_name', 'strength_model'),\n",
            "        'LoraLoaderModelOnly': ('lora_name', 'strength_model'),\n"
            "        # Added by ARP-X: required for --model-backend checkpoint.\n"
            "        'LTXAVTextEncoderLoader': ('text_encoder', 'ckpt_name', 'device'),\n"
            "        'LTXVAudioVAELoader': ('ckpt_name',),\n"
            "        'LTXICLoRALoaderModelOnly': ('lora_name', 'strength_model'),\n",
            "Without this the FP8 checkpoint path cannot build a valid prompt.",
        ),
        # --- LTX stages: gguf -> full FP8 checkpoint -----------------------
        SourcePatch(
            "scripts/outpaint_video.py",
            'parser.add_argument("--model-backend", choices=["gguf", "checkpoint"], default="gguf")',
            'parser.add_argument("--model-backend", choices=["gguf", "checkpoint"], default="checkpoint")',
            "Outpainting is the slowest stage; run it on the FP8 checkpoint "
            "instead of a Q4_K_M GGUF that dequantises every forward pass.",
        ),
        SourcePatch(
            "scripts/cleanup_video.py",
            'parser.add_argument("--model-backend", choices=["gguf", "checkpoint"], default="gguf")',
            'parser.add_argument("--model-backend", choices=["gguf", "checkpoint"], default="checkpoint")',
            "Same for the Dearchive cleanup pass, which shares the LTX model.",
        ),
        # --- Qwen stages: gguf -> FP8 safetensors --------------------------
        SourcePatch(
            "scripts/qwen_colorize_references.py",
            "parser.add_argument('--model-backend', choices=['gguf', 'safetensors'], default='gguf')",
            "parser.add_argument('--model-backend', choices=['gguf', 'safetensors'], default='safetensors')",
            "Reference colorization defaults to the FP8 Qwen checkpoint.",
        ),
        SourcePatch(
            "scripts/edit_reference_image.py",
            'parser.add_argument("--model-backend", choices=["gguf", "safetensors"], default="gguf")',
            'parser.add_argument("--model-backend", choices=["gguf", "safetensors"], default="safetensors")',
            "Single-reference edits follow the same FP8 path.",
        ),
        # --- GUI default so the References tab agrees with the scripts -----
        SourcePatch(
            "ai_remaster_gui/runtime_settings.py",
            'defaults["references"].setdefault("model_backend", "gguf")',
            'defaults["references"].setdefault("model_backend", "safetensors")',
            "The References tab must default to the same backend as the CLI.",
        ),
    ]

    # --- Validate upscale chunks instead of trusting them ------------------
    # A chunk can be written, reported as "Wrote upscaled chunk", and still be
    # undecodable - seen in the field: 45 MB of h264 with 832 NAL errors and
    # pix_fmt "unknown", while its siblings were clean yuv420p. Two consequences,
    # both bad:
    #   1. Nothing notices until the final concat, after every remaining chunk
    #      has been rendered - so a 4-chunk 4K job wastes ~12 min of GPU before
    #      failing with an opaque "Invalid data found when processing input".
    #   2. The resume check only compares signature + dimensions, and a corrupt
    #      file still reports 3840x2160 - so re-running silently reuses it and
    #      the job can never succeed again.
    # A pix_fmt probe distinguishes the two cases for a few milliseconds, with
    # no full decode. It deliberately returns True when ffprobe is unavailable:
    # this must never block a working pipeline.
    patches += [
        SourcePatch(
            "scripts/upscale_video.py",
            "def resumable_upscale_chunk(path: Path, expected_signature: dict[str, Any], width: int, height: int) -> bool:\n",
            _CHUNK_DECODE_HELPER
            + "def resumable_upscale_chunk(path: Path, expected_signature: dict[str, Any], width: int, height: int) -> bool:\n",
            "Adds a decode check so a corrupt upscale chunk is never trusted.",
        ),
        SourcePatch(
            "scripts/upscale_video.py",
            "    return resumable_output(path, stored, width=width, height=height)\n",
            "    if not _arpx_chunk_decodes(path):\n"
            "        return False\n"
            "    return resumable_output(path, stored, width=width, height=height)\n",
            "Stops a corrupt cached chunk being reused forever on re-run.",
        ),
        SourcePatch(
            "scripts/upscale_video.py",
            "        write_signature(chunk_final, chunk_sig)\n"
            '        print(f"Wrote upscaled chunk: {chunk_final}", flush=True)\n',
            "        if not _arpx_chunk_decodes(chunk_final):\n"
            "            chunk_final.unlink(missing_ok=True)\n"
            "            raise RuntimeError(\n"
            '                f"Upscale chunk {chunk_final.name} was written but cannot be "\n'
            '                "decoded, so it has been discarded. Re-run the Upscale stage: "\n'
            '                "completed chunks are reused and only this one is redone.")\n'
            "        write_signature(chunk_final, chunk_sig)\n"
            '        print(f"Wrote upscaled chunk: {chunk_final}", flush=True)\n',
            "Fails fast on a bad chunk instead of at the final concat.",
        ),
    ]

    # --- Stop pre-fetching GGUF weights the FP8 path never loads -----------
    # The dependency manager's model lists are not backend-aware: every LTX
    # stage pre-downloads a 16.5 GB LTX GGUF and every reference run a ~13 GB
    # Qwen GGUF, regardless of --model-backend. On the FP8 path that is ~30 GB
    # of downloads that are then never opened, paid by every fresh install.
    # Commenting the entries out leaves them one edit away for anyone who
    # deliberately switches back to the GGUF backend, and `arpx revert` restores
    # the file wholesale.
    patches += [
        SourcePatch(
            "scripts/dependency_manager.py",
            '    HfModel("QuantStack/LTX-2.3-GGUF", "LTX-2.3-distilled/LTX-2.3-distilled-Q4_K_M.gguf", "models/unet/LTX-2.3-distilled-Q4_K_M.gguf"),\n',
            "    # Disabled by ARP-X: unused on the FP8 checkpoint path (16.5 GB).\n"
            '    # HfModel("QuantStack/LTX-2.3-GGUF", "LTX-2.3-distilled/LTX-2.3-distilled-Q4_K_M.gguf", "models/unet/LTX-2.3-distilled-Q4_K_M.gguf"),\n',
            "Skips a 16.5 GB LTX GGUF download that the FP8 path never loads.",
        ),
        SourcePatch(
            "scripts/dependency_manager.py",
            '    HfModel("unsloth/Qwen-Image-Edit-2511-GGUF", QWEN_IMAGE_EDIT_MODEL, f"models/diffusion_models/{QWEN_IMAGE_EDIT_MODEL}"),\n',
            "    # Disabled by ARP-X: unused on the FP8 Qwen path (~13 GB).\n"
            '    # HfModel("unsloth/Qwen-Image-Edit-2511-GGUF", QWEN_IMAGE_EDIT_MODEL, f"models/diffusion_models/{QWEN_IMAGE_EDIT_MODEL}"),\n',
            "Skips a ~13 GB Qwen GGUF download that the FP8 path never loads.",
        ),
    ]

    # The 'safetensors' branch hardcodes a 38 GB BF16 filename. Point it at the
    # resolved FP8 file, which is half the size and uses native FP8 matmul.
    if qwen_name:
        patches.append(SourcePatch(
            "scripts/qwen_colorize_references.py",
            "'qwen_image_edit_2511_bf16.safetensors'",
            f"'{qwen_name}'",
            "Upstream hardcodes the 38 GB BF16 Qwen weights here; the FP8 "
            "checkpoint is 19 GB and runs on Ada FP8 tensor cores.",
            count=0,
        ))

    # GUI call sites fall back to "gguf" when the setting is absent.
    for rel in ("ai_remaster_gui/references.py", "ai_remaster_gui/outpaint_guides.py"):
        patches.append(SourcePatch(
            rel,
            'values.get("model_backend", "gguf")',
            'values.get("model_backend", "safetensors")',
            "Align the fallback with the FP8 default.",
            count=0,
        ))

    return patches


# Files FlashVSR's init_pipeline requires before it will build a pipeline.
FLASHVSR_REQUIRED = (
    "diffusion_pytorch_model_streaming_dmd.safetensors",
    "Wan2.1_VAE.pth",
    "LQ_proj_in.ckpt",
    "TCDecoder.ckpt",
)


def build_node_patches() -> list[SourcePatch]:
    """Patches applied to the ComfyUI custom-node packs, not the pipeline.

    Paths are relative to <comfy_dir>/custom_nodes.
    """
    return [
        SourcePatch(
            "ComfyUI-FlashVSR_Ultra_Fast/nodes.py",
            "    model_dir = os.path.join(folder_paths.models_dir, model_name.split(\"/\")[-1])\n"
            "    if not os.path.exists(model_dir):\n",
            "    model_dir = os.path.join(folder_paths.models_dir, model_name.split(\"/\")[-1])\n"
            "    # Patched by ARP-X: the original guard only tested whether the\n"
            "    # directory existed. Its download is ~7 GB and the largest file\n"
            "    # arrives last, so any interruption leaves a directory that exists\n"
            "    # but is unusable - and the guard then skips the download forever,\n"
            "    # failing with '...safetensors does not exist!' on every later run.\n"
            "    # Checking for the files snapshot_download must produce makes the\n"
            "    # call self-repairing; it already passes resume_download=True.\n"
            "    _arpx_required = (\n"
            "        \"diffusion_pytorch_model_streaming_dmd.safetensors\",\n"
            "        \"Wan2.1_VAE.pth\", \"LQ_proj_in.ckpt\", \"TCDecoder.ckpt\",\n"
            "    )\n"
            "    _arpx_incomplete = any(\n"
            "        not os.path.exists(os.path.join(model_dir, _f)) for _f in _arpx_required\n"
            "    )\n"
            "    if not os.path.exists(model_dir) or _arpx_incomplete:\n",
            "Makes the FlashVSR weight download resume instead of failing forever "
            "after an interrupted first attempt.",
        ),
    ]


def apply_source_patches(app_dir: Path, patches: list[SourcePatch],
                         backup: bool = True) -> list[PatchRecord]:
    records: list[PatchRecord] = []
    for p in patches:
        target = app_dir / p.rel_path
        if not target.is_file():
            records.append(PatchRecord(p.rel_path, p.find[:60], "failed", "file not found"))
            continue
        try:
            text = target.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            # A source file that is not valid UTF-8 is damaged, not merely
            # unpatchable. Report it and keep going so setup can finish and
            # tell the user everything that is wrong in one pass.
            records.append(PatchRecord(
                p.rel_path, p.find[:60], "failed",
                f"unreadable ({type(exc).__name__}); the checkout may be corrupt - "
                f"restore it with: git -C app checkout -- .",
            ))
            continue

        # Presence of the replacement is the only safe "already applied" test.
        # Insertion-style patches keep `find` inside `replace`, so also requiring
        # `find not in text` would re-apply them on every run and duplicate the
        # inserted lines.
        if p.replace in text:
            records.append(PatchRecord(p.rel_path, p.find[:60], "already", p.why))
            continue
        occurrences = text.count(p.find)
        if occurrences == 0:
            records.append(PatchRecord(
                p.rel_path, p.find[:60], "skipped",
                "anchor not found (upstream may have changed this line)",
            ))
            continue
        if p.count and occurrences != p.count:
            records.append(PatchRecord(
                p.rel_path, p.find[:60], "skipped",
                f"expected {p.count} occurrence(s), found {occurrences}; not guessing",
            ))
            continue

        if backup:
            bak = target.with_suffix(target.suffix + ".arpx-orig")
            if not bak.exists():
                shutil.copyfile(target, bak)
        target.write_text(text.replace(p.find, p.replace), encoding="utf-8")
        records.append(PatchRecord(
            p.rel_path, p.find[:60], "applied", f"{occurrences}x - {p.why}"))
    return records


def revert(app_dir: Path) -> list[PatchRecord]:
    """Restore every .arpx-orig backup, undoing all patches.

    Only files ARP-X itself backed up are touched, and only the backup file is
    removed afterwards. Nothing else is deleted.
    """
    records: list[PatchRecord] = []
    for bak in sorted(app_dir.rglob("*.arpx-orig")):
        target = bak.with_suffix("")
        try:
            shutil.copyfile(bak, target)
            bak.unlink()
            records.append(PatchRecord(str(target.relative_to(app_dir)), "revert", "applied"))
        except OSError as exc:
            records.append(PatchRecord(str(bak), "revert", "failed", str(exc)))
    return records


def summarise(records: list[PatchRecord]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in records:
        out[r.status] = out.get(r.status, 0) + 1
    return out
