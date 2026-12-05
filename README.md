# CaLLMe Champ – Hackathon on AI in Small Spaces

Team project — Politecnico di Torino, 5 Dec 2026.

## Idea
_TBD — fill in once chosen (problem, solution, who it helps)._

## How it works
_TBD — pipeline: camera/image → vision model → small LLM → output._

## Stack (everything runs locally)
- **Ollama** — local LLMs: `qwen2.5:3b` (text), `moondream` / `gemma3:4b` / `qwen2.5vl:3b` (vision)
- **Focoos** — computer vision (detection, segmentation, keypoints)
- **Gradio** — web UI
- Hardware: laptop, NVIDIA GTX 1650 Ti 4 GB

## Setup (Windows)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126 --force-reinstall --no-deps
```
Note: on GTX 16xx GPUs, `import gpu_fix` before `focoos` (forces fp32; fp16 returns empty detections).

## For the slides
Screenshots, results and numbers go in `docs/`.
