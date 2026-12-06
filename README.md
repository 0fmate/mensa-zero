# Mensa Zero

**An offline plate-waste scanner for university canteens: one photo of the tray, which dish was left and how much, with no cloud.**

🏆 **1st place** at [CaLLMe Champ – The Hackathon on AI in Small Spaces](https://www.eventbrite.it/e/callme-champ-the-hackathon-on-ai-in-small-spaces-tickets-2005006497407)
(Politecnico di Torino, 5 December 2026, organised by IEEE-HKN Mu Nu Chapter and MALTO with Focoos AI).
Built in one day by a team of three.

| Student view | Kitchen view |
|---|---|
| ![Student view: per-plate leftovers, grams, CO2e and cost](docs/screenshots/demo_student.png) | ![Kitchen view: daily waste report and benchmark](docs/screenshots/demo_kitchen.png) |

## The problem
- Food service accounts for 28% of the world's food waste: 290 Mt in 2022 (UNEP Food Waste Index Report 2024).
- A canteen knows how much goes in the bin, but not **which dish** comes back or why.
- Weighing by hand does not scale. Cloud camera systems cost a subscription and send photos of people's trays to external servers.

Mensa Zero runs on a small edge device next to the tray return. It recognises each dish of the day's menu,
estimates the leftover, and turns it into grams, euros and kg CO₂e. **No image leaves the device and there is no cloud cost.**

## How it works: a cascade
The large model is only called when it is needed, and only asked what it needs to answer.

```mermaid
flowchart LR
    A[Tray photo] --> B[Focoos DETR<br/>find and crop plates]
    B --> C{Residue check<br/>LAB colour vs plate rim}
    C -- clean --> F[Match to the order]
    C -- food left --> D[qwen3-vl 2B on Ollama<br/>dish + leftover %<br/>schema-constrained JSON]
    D --> F
    F --> G[Metrics<br/>g · € · kg CO2e]
    G --> H[Gradio app + SQLite<br/>student and kitchen views]
```

1. **Detection** (`src/detector.py`): Focoos `fai-detr-l-obj365` finds plates and bowls, crops them and spots napkins.
2. **Residue check** (`src/detector.py`): colour distance in LAB space between the centre and the rim of the plate.
   Clean plates skip the VLM. It was calibrated on our photos, because Objects365 does not detect mash and sauces.
3. **Vision-language model** (`src/vlm.py`): `qwen3-vl:2b-instruct` runs locally through Ollama. Its answer is forced into a JSON schema
   whose dish field only allows the dishes on the student's order plus `"unknown"`. It always parses and can never name a dish that is not on the tray.
4. **Matching** (`src/matcher.py`): assigns plates to ordered dishes, also by elimination. It flags uncertain plates as "to review" instead of guessing.
5. **Metrics** (`src/metrics.py`, `src/menu.py`): consumed %, wasted grams, euros and kg CO₂e per plate and per tray, plus the daily kitchen report.
6. **App** (`app.py`, `src/store.py`): Gradio UI with a student tab and a kitchen tab (report, manual labels, benchmark), stored in SQLite.

## Benchmark
10 trays (5 with leftovers, 5 clean) from `data/photos`, run with `qwen3-vl:2b-instruct` on a MacBook Air M2 8 GB.
The M2 stands in for an 8 GB edge device. The baseline sends the whole photo with the full 16-dish menu to the VLM in one call.
Source: [`docs/bench.json`](docs/bench.json), per tray in [`docs/bench_trays.csv`](docs/bench_trays.csv).

| Metric | Baseline (VLM on whole photo) | Cascade |
|---|---|---|
| Latency per tray, mean | 9.96 s | **3.86 s (−61%)** |
| Latency per tray, median | 9.98 s | **3.28 s** |
| VLM calls per tray | 1.0 | **0.7** |
| Trays with no VLM call | 0% | **30%** |
| Dish accuracy | 0% | **50%** |
| Leftover error (MAE, % points) | 32.3 | **20.1** |
| Invalid answers (unparseable JSON) | 6 / 10 | **0 / 10** |
| Peak RAM (Python + Ollama) | 2,759 MB | **2,573 MB** |
| Tokens per day (1,000 trays) | 722,900 | 934,800 (+29%) |

- **Dish accuracy, in detail:** in the cascade, 5 of 10 trays got the right dish. Three were clean plates assigned by elimination and two were plates with food named by the VLM.
  The other 5 answers were `"unknown"` and went to the kitchen's review queue: the VLM never named a wrong dish.
  The baseline produced no correct dish, and 6 of its 10 answers were malformed JSON.
- **The token trade-off:** the cascade makes one VLM call per plate with a cropped image, instead of one call per tray.
  Each call has a longer prompt (the crop plus the order), so total tokens grow by about 29%.
  In exchange it is 2.6× faster, more accurate and never returns an invalid answer. Every token is local, so the extra tokens cost compute, not money.
- `bench.py` also has a middle mode (VLM on every crop with the full menu). It was not part of the final run, so it is not reported here.

## Data and evaluation
- **Food photos:** 32 photos of plates after the meal (2 for each of 16 meals) from the
  [Food Waste Dataset](https://huggingface.co/datasets/AI-ServicesBB/food-waste-dataset) (CC BY 4.0).
  The true leftover is returned grams / served grams, weighed on a scale. `scripts/prepare_dataset.py` regenerates photos, menu and labels.
- **Clean plates:** 8 photos from Wikimedia Commons, because the dataset has none.
- **Edge cases:** two simulated napkins covering the food, and a real photo of a dish that is not on the menu.
- All sources and licences are listed in [`docs/SOURCES.md`](docs/SOURCES.md).

Full pipeline on the 40 labelled plates ([`docs/eval.json`](docs/eval.json), reproducible with `python eval.py pipeline`):

| Metric | Value |
|---|---|
| Plates found by the detector | 85% |
| Right dish, on plates the system was confident about | 50% |
| Plates with leftovers wrongly skipped as clean | **0** |
| Leftover error (MAE) | 19.1 % points |
| Leftover estimates within 25 points | 70% |
| Edge cases handled as expected | 2 / 3 |

VLM alone on hand-cropped plates ([`docs/eval_vlm_qwen3-vl_2b-instruct.json`](docs/eval_vlm_qwen3-vl_2b-instruct.json)):
- 34% dish accuracy on 32 plates with food;
- 100% of clean plates answered "0% left";
- 72.5% of answers sent to review rather than guessed.

The first evaluation run is what led to the prompt fix and the review rules now in `src/vlm.py`.

## Estimated hardware cost
One tray line, as an **estimate from list prices, not a quote** (sources in [`docs/SOURCES.md`](docs/SOURCES.md)):

| Item | Estimate |
|---|---|
| Edge device (NVIDIA Jetson Orin Nano Super, 8 GB) | ~€250 |
| Camera (1080p USB to industrial) | €70–150 |
| NVMe SSD | ~€30 |
| Mount, enclosure, cables, power supply | €40–70 |
| **Total** | **€390–500** |

Running costs: at 25 W for 4 h of service a day, the device uses 0.1 kWh/day.
- That is 36.5 kWh a year: a few euros of electricity.
- Emissions are about 19 g CO₂e/day with the ISPRA 2024 grid factor of 192.6 g CO₂/kWh.
- There are no cloud or subscription fees.

## Run it
Requirements:
- Python 3.11 or 3.12 (Focoos does not support 3.13);
- [Ollama](https://ollama.com/download);
- about 5 GB of free disk.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen3-vl:2b-instruct

python app.py                         # http://127.0.0.1:7860
```

The Focoos detector weights download on the first run.

**NVIDIA GPU on Windows:** reinstall PyTorch from the CUDA index:
`pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126 --force-reinstall --no-deps`

**macOS (Apple Silicon):** see [`docs/setup_mac.md`](docs/setup_mac.md).

Evaluation, benchmark and tests:

```bash
pip install -r requirements-dev.txt
pytest                                 # 22 tests, Ollama is faked: no model needed

python eval.py pipeline                # metrics from results/predictions.csv, no model needed
python predict.py                      # rerun the full pipeline on the labelled photos (needs the models)
python eval.py vlm                     # VLM alone on hand-cropped plates
python eval.py edge                    # edge cases
python bench.py --n 10 --modes baseline,cascade   # writes docs/bench.json and docs/bench_trays.csv
```

**Regenerate the dataset** (optional, ~128 MB download): put the two parquet files of the
[Food Waste Dataset](https://huggingface.co/datasets/AI-ServicesBB/food-waste-dataset/tree/main/data) in `data/raw/`,
then run `python scripts/prepare_dataset.py`.

## Repository layout
```
app.py                Gradio app (student and kitchen views)
src/detector.py       Focoos detection, crops, residue check
src/vlm.py            qwen3-vl through Ollama, schema-constrained JSON
src/matcher.py        plates -> ordered dishes, review rules
src/pipeline.py       end-to-end process_tray()
src/menu.py           menu and emission-factor loading
src/metrics.py        grams, euros, CO2e, nutrition, kitchen report
src/store.py          SQLite storage
src/mock.py           stand-in pipeline used by the app if src/pipeline.py is missing
predict.py, eval.py, bench.py   evaluation and benchmark
gpu_fix.py            fp32 workaround for GTX 16xx GPUs (see below)
data/                 menu, labels, photos, edge cases, emission factors
docs/                 benchmark and evaluation outputs, sources, screenshots, Mac setup
scripts/              dataset, demo trays and simulated edge cases
tests/                unit tests for menu, metrics, VLM and evaluation
```

`src/mock.py` let the app be built in parallel with the pipeline during the hackathon. The app still falls back to it,
with a visible banner, when `src/pipeline.py` is not present.

## Known issues and limits
- **Small evaluation:** the benchmark has 10 trays and the evaluation 40 plates. The numbers show the trend, not a production accuracy.
- **Real photos missing:** the photos come from a public dataset taken in another canteen, plus web photos. Nothing has been tested yet on a real tray line.
- **2B model limits:** the 2B VLM often answers "unknown" on plates with little food left. This is safe, because those plates go to review, but it means more work for the kitchen.
- **One napkin case missed:** one of the two napkin cases is not flagged for review.
- **Detector time:** it varies a lot with the image; see `detector_ms` in `docs/bench_trays.csv`.
- **Benchmark hardware label:** `bench.py` writes "MacBook Air M2 8GB" as the device label. Change it if you run the benchmark elsewhere.
- **GTX 16xx GPUs:** Focoos in fp16 returns no detections. `app.py` imports `gpu_fix.py` automatically to force fp32.
- **Plain `qwen3-vl:2b`:** it returns empty answers with `think=False`. Use the `-instruct` variant.

## Future work
- Collect and label photos on a real canteen line, then fine-tune the detector on plates and leftovers.
- Use kitchen corrections from the review queue as new training labels.
- Run the full pipeline on a Jetson Orin Nano and measure it there.
- Compare `qwen3-vl:4b-instruct`, and a quantised 2B, on accuracy against latency and RAM.

## Team
Team RAGù:
- [Davide D'Amico](https://github.com/0fmate): data, app and pitch
- [Luca Celentano](https://github.com/LucaCelentano3): detection, pipeline and benchmark
- [Gerardo Rainone](https://github.com/grainone28): VLM, metrics and evaluation


The choice of detector and VLM was made together, based on the hardware. Every part was reviewed by the whole team.

## Licence
Code: MIT (see [`LICENSE`](LICENSE)). Data, photos and models keep their own licences: see [`docs/SOURCES.md`](docs/SOURCES.md).
