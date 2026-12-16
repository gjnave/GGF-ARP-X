[![ARP-X Remaster Studio](https://getgoingfast.pro/assets/images/arpx.png)](https://getgoingfast.pro/tools/arpx/)

# ARP-X Remaster Studio

Restore film using the [AI Remaster Pipeline](https://github.com/dtaddis/ai-remaster-pipeline) and its dedicated [ComfyUI](https://github.com/Comfy-Org/ComfyUI) backend. Upstream tools, nodes and models have their own terms. Use video you have permission to restore.

## Manual Windows setup

Use Git for Windows, FFmpeg, Python 3.12 and a CUDA 13 compatible NVIDIA driver. Allow 90 GB for models plus 40 GB or more for runtime files and space for renders. Open Command Prompt in a writable folder containing this source.

    py -3.12 -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    .venv\Scripts\python.exe app.py

In Settings prepare the separate engine and its third-party nodes, then download the models. Use Studio to start the editor. Leave its console open until jobs complete. Configuration, models, video workspace and logs live in runtime\engine. Close the editor before changing models. Keep existing installations and user files separate.

For diagnostics after setup, use the private runtime from this folder.

    runtime\engine\runtime\Scripts\python.exe -m arpx doctor
    runtime\engine\runtime\Scripts\python.exe -m arpx plan
    runtime\engine\runtime\Scripts\python.exe -m arpx run

## Outpainting

The included LTX 2.3 model list targets the default Oumoumad adapter. Keep that selection for the first test. The official adapter and other engines have their own download and access requirements. The private engine uses port 8197 and the editor uses 7870 by default.
