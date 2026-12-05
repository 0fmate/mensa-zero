# Mensa Zero — setup on MacBook Air M2 (8 GB)

Context: team project "Mensa Zero" (plate-waste scanner, CaLLMe Champ hackathon, today).
Repo: https://github.com/0fmate/callme-champ-hackathon
Goal of this machine: run Focoos (detector) + Ollama (VLM) on Apple Silicon and measure them,
as a stand-in for the 8 GB Jetson Orin Nano target. Python 3.12 only (Focoos does NOT support 3.13).

## Disk budget (check first)
- Minimum (2B VLM only): ~4.5–5 GB. With the 4B comparison model: ~8 GB.
- Keep at least ~5 GB extra free for macOS swap (8 GB RAM + a loaded model).
- Check: `df -h /` (column "Avail"). If less than ~12 GB free, skip `qwen3-vl:4b`.

## 1. Tools
```bash
git --version || xcode-select --install          # Command Line Tools (~1–2 GB) only if git is missing
curl -LsSf https://astral.sh/uv/install.sh | sh  # uv (Python + package manager)
```
Ollama: install the macOS app from https://ollama.com/download (or `brew install ollama`), open it once.

## 2. Models (~2 GB, +3.3 GB optional)
```bash
ollama pull qwen3-vl:2b
ollama pull qwen3-vl:4b      # OPTIONAL, quality comparison only, needs disk + RAM
```

## 3. Code + Python env (~1–1.5 GB)
```bash
git clone https://github.com/0fmate/callme-champ-hackathon.git
cd callme-champ-hackathon
uv venv --python 3.12
uv pip install -r requirements.txt pandas pyarrow
uv cache clean               # frees the duplicate download cache
```
Note: `gpu_fix.py` is only for NVIDIA GTX 16xx GPUs. Do not import it on the Mac.

## 4. Smoke tests (report the printed numbers)
```bash
# PyTorch sees the Apple GPU
uv run python -c "import torch; print('MPS:', torch.backends.mps.is_available())"

# Focoos Objects365 detector: weights (~0.2 GB, est.) download on first run; print class names + latency
uv run python - <<'EOF'
import time
from focoos import ModelManager
m = ModelManager.get("fai-detr-l-obj365")
names = list(m.model_info.classes)
print(len(names), "classes")
print([c for c in names if any(k in c.lower() for k in ["plate","bowl","napkin","pasta","rice","bread","meat","chicken","potato","fries","salad","lettuce","pizza","cake","dessert","sausage","egg","broccoli","carrot"])])
img = "https://public.focoos.ai/samples/motogp.jpg"
m.infer(img)                                  # warm-up
t = time.time(); d = m.infer(img, threshold=0.4); print(f"latency {time.time()-t:.3f}s", [(x.label, round(x.conf,2)) for x in d.detections][:8])
EOF

# VLM: answers about an image, prints speed
ollama run qwen3-vl:2b --verbose "Describe this image in one sentence: /full/path/to/a/photo.jpg"
```
If qwen3-vl prints a long reasoning block, call it from Python with `ollama.chat(..., think=False)`.

## 5. Dataset — OPTIONAL: the 32 evaluation photos, menu and labels are already in the repo
Only needed to regenerate them with `python scripts/prepare_dataset.py` (~128 MB download, CC BY 4.0).
```bash
mkdir -p data/raw && cd data/raw
curl -L -O https://huggingface.co/datasets/AI-ServicesBB/food-waste-dataset/resolve/main/data/train-00000-of-00001.parquet
curl -L -O https://huggingface.co/datasets/AI-ServicesBB/food-waste-dataset/resolve/main/data/test-00000-of-00001-64762f3000d1dde2.parquet
cd ../..
```
`data/raw/` and `*.parquet` are git-ignored: never commit the dataset.

## 6. Report back to the team
Free disk after install, MPS true/false, Focoos latency + matching class names,
qwen3-vl:2b eval rate (tokens/s) and total time, peak memory (Activity Monitor → Memory, watch "Swap Used").

## Rules
- Never commit `.venv/`, `data/raw/`, model weights.
- Commit messages: plain text, no AI co-author lines.
- Each person edits only their own files; `git pull` before every push.
