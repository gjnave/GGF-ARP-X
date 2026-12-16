"""The FP8-first model plan.

Each `Role` is something the pipeline needs (an LTX checkpoint, a text encoder,
a VAE, a LoRA).  Every role carries an ordered candidate list: the first entry
that exists on disk wins.  Ordering encodes the speed policy, so "which weights
do we run" is data rather than scattered logic.

Ordering policy, fastest first for an FP8-capable card:

* **FP8** - native Ada FP8 tensor cores, half the bytes of BF16.
* **BF16** - correct everywhere, but twice the streaming on a 24 GB card.
* **GGUF** - last resort.  Q4_K_M dequantises on every forward pass, so on an
  FP8-capable card it is *slower* than FP8 despite being smaller; upstream
  reaches for it to fit small cards, which is the wrong trade here.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    """One acceptable file for a role."""
    filename: str
    kind: str = "fp8"          # fp8 | mxfp8 | fp4 | bf16 | gguf
    subdir: str = ""           # preferred ComfyUI models/ subdirectory
    hf_repo: str = ""          # download source when absent locally
    hf_file: str = ""
    note: str = ""

    @property
    def hf_path(self) -> str:
        return f"{self.hf_repo}/{self.hf_file or self.filename}" if self.hf_repo else ""


@dataclass(frozen=True)
class Role:
    key: str
    title: str
    comfy_folder: str          # ComfyUI folder_paths category
    candidates: tuple[Candidate, ...]
    required: bool = True
    stages: tuple[str, ...] = ()
    note: str = ""


# --------------------------------------------------------------------------
# LTX 2.3 - outpainting and Dearchive cleanup
# --------------------------------------------------------------------------

LTX_CHECKPOINT = Role(
    key="ltx_checkpoint",
    title="LTX 2.3 22B checkpoint",
    comfy_folder="checkpoints",
    stages=("outpaint", "cleanup"),
    note=(
        "Largest model in the pipeline; dominates outpaint wall-clock time. "
        "Must be a FULL checkpoint: the bundled graphs draw the video VAE, the "
        "audio VAE and the text projection from this same file, so the smaller "
        "'transformer_only' releases are not drop-in replacements here."
    ),
    candidates=(
        Candidate(
            "ltx-2.3-22b-dev-fp8.safetensors",
            kind="fp8", subdir="checkpoints",
            hf_repo="Lightricks/LTX-2.3-fp8",
            note="Full FP8 checkpoint. Paired with the distilled LoRA this is the "
                 "fastest full-checkpoint option: native Ada FP8 matmul at 8 steps.",
        ),
        Candidate(
            "ltx-2.3-22b-distilled-1.1.safetensors", kind="bf16", subdir="checkpoints",
            note="BF16 distilled, 43 GB. Streams heavily on a 24 GB card.",
        ),
        Candidate(
            "ltx-2.3-22b-distilled.safetensors", kind="bf16", subdir="checkpoints",
        ),
    ),
)

# Transformer-only weights are faster still (distilled baked in at full strength,
# per-tensor FP8 scaling, ~4 GB less to stream) but require rewiring the graphs
# onto UNETLoader + separate VAE loaders. Tracked here for reporting only; see
# docs/SPEED.md. Not part of ROLES, so it never becomes an active pick.
LTX_TRANSFORMER_ONLY_ADVANCED = Role(
    key="ltx_transformer_only",
    title="LTX 2.3 transformer-only (advanced, not wired)",
    comfy_folder="diffusion_models",
    required=False,
    stages=(),
    note="Faster, but the bundled workflows take their VAE from the checkpoint.",
    candidates=(
        Candidate("ltx-2.3-22b-distilled-1.1_transformer_only_fp8_scaled.safetensors",
                  kind="fp8", subdir="diffusion_models"),
        Candidate("ltx-2.3-22b-distilled-1.1_transformer_only_mxfp8_block32.safetensors",
                  kind="mxfp8", subdir="diffusion_models"),
    ),
)

LTX_TEXT_ENCODER = Role(
    key="ltx_text_encoder",
    title="LTX 2.3 text encoder (Gemma 3 12B)",
    comfy_folder="text_encoders",
    stages=("outpaint", "cleanup"),
    candidates=(
        Candidate("gemma_3_12B_it_fp8_scaled.safetensors", kind="fp8", subdir="text_encoders",
                  hf_repo="Comfy-Org/ltx-2",
                  hf_file="split_files/text_encoders/gemma_3_12B_it_fp8_scaled.safetensors",
                  note="FP8 scaled: 12.3 GB instead of 22.7 GB, and it shares VRAM with a 27 GB checkpoint."),
        Candidate("gemma_3_12B_it_fp8_e4m3fn.safetensors", kind="fp8", subdir="text_encoders"),
        Candidate("gemma_3_12B_it_fp4_mixed.safetensors", kind="fp4", subdir="text_encoders",
                  note="FP4 mixed: smallest, native only on Blackwell."),
        Candidate("gemma_3_12B_it.safetensors", kind="bf16", subdir="text_encoders",
                  note="BF16: 22.7 GB. Competes with the checkpoint for VRAM."),
        Candidate("gemma-3-12b-it-UD-Q8_K_XL.gguf", kind="gguf", subdir="text_encoders"),
    ),
)

LTX_TEXT_PROJECTION = Role(
    key="ltx_text_projection",
    title="LTX 2.3 text projection",
    comfy_folder="text_encoders",
    stages=("outpaint", "cleanup"),
    candidates=(
        Candidate("ltx-2.3_text_projection_bf16.safetensors", kind="bf16", subdir="text_encoders",
                  hf_repo="Kijai/LTX2.3_comfy", hf_file="text_encoders/ltx-2.3_text_projection_bf16.safetensors",note="BF16 text projection."),
    ),
)

LTX_VIDEO_VAE = Role(
    key="ltx_video_vae",
    title="LTX 2.3 video VAE",
    comfy_folder="vae",
    stages=("outpaint", "cleanup"),
    candidates=(
        Candidate("LTX23_video_vae_bf16.safetensors", kind="bf16", subdir="vae",
                  hf_repo="Kijai/LTX2.3_comfy", hf_file="vae/LTX23_video_vae_bf16.safetensors"),
        Candidate("LTX23_video_vae_bf16_KJ.safetensors", kind="bf16", subdir="vae"),
    ),
)

LTX_AUDIO_VAE = Role(
    key="ltx_audio_vae",
    title="LTX 2.3 audio VAE",
    comfy_folder="vae",
    stages=("outpaint", "cleanup"),
    candidates=(
        Candidate("LTX23_audio_vae_bf16.safetensors", kind="bf16", subdir="vae",
                  hf_repo="Kijai/LTX2.3_comfy", hf_file="vae/LTX23_audio_vae_bf16.safetensors"),
        Candidate("LTX23_audio_vae_bf16_KJ.safetensors", kind="bf16", subdir="vae"),
    ),
)

LTX_DISTILL_LORA = Role(
    key="ltx_distill_lora",
    title="LTX 2.3 distilled LoRA",
    comfy_folder="loras",
    required=False,
    stages=("outpaint", "cleanup"),
    note="Only needed when the checkpoint is a dev model rather than a distilled one.",
    candidates=(
        Candidate("ltx-2.3-22b-distilled-lora-384-1.1.safetensors", kind="bf16", subdir="loras"),
        Candidate("ltx-2.3-22b-distilled-lora-384.safetensors", kind="bf16", subdir="loras",
                  hf_repo="Lightricks/LTX-2.3"),
        Candidate("ltx-2.3-22b-distilled-lora-1.1_fro90_ceil72_condsafe.safetensors",
                  kind="bf16", subdir="loras"),
    ),
)

LTX_OUTPAINT_LORA = Role(
    key="ltx_outpaint_lora",
    title="LTX 2.3 IC outpaint LoRA",
    comfy_folder="loras",
    stages=("outpaint",),
    note="Pipeline-critical: this is what makes LTX extend canvas instead of regenerating it.",
    candidates=(
        Candidate("ltx-2.3-22b-ic-lora-outpaint.safetensors", kind="bf16", subdir="loras",
                  hf_repo="oumoumad/LTX-2.3-22b-IC-LoRA-Outpaint"),
    ),
)

LTX_DEARCHIVE_LORA = Role(
    key="ltx_dearchive_lora",
    title="LTX 2.3 Dearchive IC-LoRA",
    comfy_folder="loras",
    required=False,
    stages=("cleanup",),
    note="Only needed when the Clean Up stage has Dearchive enabled.",
    candidates=(
        Candidate("ltx-2.3-dearchive-lora.safetensors", kind="bf16", subdir="loras",
                  hf_repo="oumoumad/ltx-2.3-dearchive-lora",
                  hf_file="lora_weights_step_05000.safetensors"),
    ),
)

LTX_SPATIAL_UPSCALER = Role(
    key="ltx_spatial_upscaler",
    title="LTX 2.3 spatial upscaler",
    comfy_folder="latent_upscale_models",
    required=False,
    stages=("upscale",),
    candidates=(
        Candidate("ltx-2.3-spatial-upscaler-x2-1.1.safetensors", kind="bf16",
                  subdir="latent_upscale_models"),
        Candidate("ltx-2.3-spatial-upscaler-x2-1.0.safetensors", kind="bf16",
                  subdir="latent_upscale_models"),
    ),
)

LTX_TAESD = Role(
    key="ltx_taesd",
    title="LTX 2.3 tiny preview decoder",
    comfy_folder="vae_approx",
    required=False,
    stages=("outpaint", "cleanup"),
    candidates=(Candidate("taeltx2_3.safetensors", kind="bf16", subdir="vae_approx"),),
)

# --------------------------------------------------------------------------
# Qwen Image Edit 2511 - colour reference stills
# --------------------------------------------------------------------------

QWEN_TRANSFORMER = Role(
    key="qwen_transformer",
    title="Qwen Image Edit 2511 transformer",
    comfy_folder="diffusion_models",
    stages=("references",),
    note=(
        "Upstream ARP pulls the Q4_K_M GGUF here. On an FP8-capable card the FP8 "
        "checkpoint is both faster and higher quality, so FP8 is preferred."
    ),
    candidates=(
        Candidate("qwen_image_edit_2511_fp8mixed.safetensors",kind="fp8",subdir="diffusion_models",hf_repo="Comfy-Org/Qwen-Image-Edit_ComfyUI",hf_file="split_files/diffusion_models/qwen_image_edit_2511_fp8mixed.safetensors"),
        Candidate("qwen_image_edit_2511_fp8_e4m3fn.safetensors", kind="fp8",
                  subdir="diffusion_models",
                  hf_repo="Comfy-Org/Qwen-Image-Edit_ComfyUI",
                  hf_file="split_files/diffusion_models/qwen_image_edit_2511_fp8_e4m3fn.safetensors",
                  note="FP8 e4m3fn. 19 GB, native Ada FP8 matmul."),
        Candidate("qwen_image_edit_2509_fp8_e4m3fn.safetensors", kind="fp8",
                  subdir="diffusion_models", note="Older 2509 revision."),
        Candidate("qwen_image_edit_2511_bf16.safetensors", kind="bf16", subdir="diffusion_models",
                  note="BF16: 38 GB, streams heavily on 24 GB."),
        Candidate("qwen-image-edit-2511-Q4_K_M.gguf", kind="gguf", subdir="unet",
                  hf_repo="unsloth/Qwen-Image-Edit-2511-GGUF",
                  note="Upstream default. Dequant overhead on every forward pass."),
    ),
)

QWEN_TEXT_ENCODER = Role(
    key="qwen_text_encoder",
    title="Qwen 2.5 VL 7B text encoder",
    comfy_folder="text_encoders",
    stages=("references",),
    candidates=(
        Candidate("qwen_2.5_vl_7b_fp8_scaled.safetensors", kind="fp8", subdir="text_encoders",
                  hf_repo="Comfy-Org/Qwen-Image_ComfyUI",
                  hf_file="split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors"),
        Candidate("qwen2.5vl-7b-bf16.safetensors", kind="bf16", subdir="text_encoders"),
    ),
)

QWEN_VAE = Role(
    key="qwen_vae",
    title="Qwen Image VAE",
    comfy_folder="vae",
    stages=("references",),
    candidates=(
        Candidate("qwen_image_vae.safetensors", kind="bf16", subdir="vae",
                  hf_repo="Comfy-Org/Qwen-Image_ComfyUI",
                  hf_file="split_files/vae/qwen_image_vae.safetensors"),
    ),
)

QWEN_LIGHTNING_LORA = Role(
    key="qwen_lightning_lora",
    title="Qwen Image Edit 2511 Lightning LoRA",
    comfy_folder="loras",
    stages=("references",),
    note="Cuts reference generation from ~20 steps to 4.",
    candidates=(
        Candidate("Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
                  kind="bf16", subdir="loras",
                  hf_repo="lightx2v/Qwen-Image-Edit-2511-Lightning"),
        Candidate("Qwen-Image-Edit-Lightning-4steps-V1.0.safetensors", kind="bf16", subdir="loras"),
        Candidate("Qwen-Image-Lightning-4steps-V2.0.safetensors", kind="bf16", subdir="loras",
                  note="Base-model Lightning LoRA; works but is not Edit-tuned."),
    ),
)

ROLES: tuple[Role, ...] = (
    LTX_CHECKPOINT,
    LTX_TEXT_ENCODER,
    LTX_TEXT_PROJECTION,
    LTX_VIDEO_VAE,
    LTX_AUDIO_VAE,
    LTX_DISTILL_LORA,
    LTX_OUTPAINT_LORA,
    LTX_DEARCHIVE_LORA,
    LTX_SPATIAL_UPSCALER,
    LTX_TAESD,
    QWEN_TRANSFORMER,
    QWEN_TEXT_ENCODER,
    QWEN_VAE,
    QWEN_LIGHTNING_LORA,
)

ROLES_BY_KEY = {r.key: r for r in ROLES}

# Which stages share a transformer. Used for reporting only: ARP-X does not
# reorder the pipeline. Grouping jobs by model would avoid reloading a 19-27 GB
# transformer when stages interleave, but stage order is ARP's to decide, and
# ComfyUI's RAM cache already absorbs most of that cost. See docs/SPEED.md.
MODEL_AFFINITY: dict[str, tuple[str, ...]] = {
    "ltx": ("cleanup", "outpaint", "upscale"),
    "qwen": ("references",),
    "cpu-or-comfy": ("shots", "colour", "recomp", "output"),
}

# Which speed tier a resolved candidate kind represents, for reporting.
KIND_RANK = {"fp8": 0, "mxfp8": 1, "fp4": 2, "bf16": 3, "gguf": 4}
