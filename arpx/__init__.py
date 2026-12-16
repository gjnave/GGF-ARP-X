"""ARP-X: a standalone, FP8-first film remaster studio.

Wraps the AI Remaster Pipeline (https://github.com/dtaddis/ai-remaster-pipeline)
in a self-contained app that provisions its own runtime, adopts a local ComfyUI
as an embedded inference backend, resolves FP8 weights already present on disk,
and tunes the whole stack for maximum GPU throughput.
"""

__version__ = "1.0.7"  # 1.0.7: single-instance lock; upscale chunks decode-verified
UPSTREAM = "https://github.com/dtaddis/ai-remaster-pipeline"
