# Sources, licences and assumptions

The code in this repository is MIT-licensed (see `LICENSE`). The data, photos and models below keep
their own licences.

## Evaluation data: Food Waste Dataset (CC BY 4.0)
- **Source:** AI-ServicesBB, *Food Waste Dataset*, Hugging Face.
  https://huggingface.co/datasets/AI-ServicesBB/food-waste-dataset
- **Licence:** Creative Commons Attribution 4.0 International, https://creativecommons.org/licenses/by/4.0/
- **Files derived from it:** `data/photos/mXX_Y.jpg`, `data/menu_today.json`, `data/labels.csv`,
  `data/crops_labels.csv`, `data/photos/edge_napkin_*.jpg`. The demo trays in `data/demo/` combine dataset
  photos with `clean_04.jpg` (see below), built by `scripts/make_demo_trays.py`.
- **Changes we made:** we kept 2 photos for each of the 16 meals (32 photos), resized them to 1280 px,
  translated dish names to English, and computed the true leftover % as returned grams / served grams.
  The CO₂e per portion is our own calculation: served grams per ingredient × the Poore & Nemecek factors below.
  `scripts/prepare_dataset.py` regenerates these files from the original parquet files.

## Clean plates (Wikimedia Commons)
The dataset has no clean plate (its minimum leftover is 6%), so we added 8 photos from Wikimedia Commons,
resized to max 1280 px. In `data/labels.csv` the dish_id is the dish assumed ordered (a clean plate shows no dish).
These files stay under their original licences; CC BY-SA files are shared under the same licence.

| File | Original | Author | Licence |
|---|---|---|---|
| clean_01.jpg | [A dirty plate.jpg](https://commons.wikimedia.org/wiki/File:A_dirty_plate.jpg) | 社会我佩奇 | CC0 |
| clean_02.jpg | [Finished meal empty plate at Highgate Cricket Club, Crouch End, plan view](https://commons.wikimedia.org/wiki/File:Finished_meal_empty_plate_at_Highgate_Cricket_Club,_Crouch_End,_plan_view.jpg) | Acabashi | CC BY-SA 4.0 |
| clean_03.jpg | [Empty breakfast plate Rose Café Philip Lane Tottenham London England 01](https://commons.wikimedia.org/wiki/File:Empty_breakfast_plate_Rose_Café_Philip_Lane_Tottenham_London_England_01.jpg) | Acabashi | CC BY-SA 4.0 |
| clean_04.jpg | [Empty plate.](https://commons.wikimedia.org/wiki/File:Empty_plate..jpg) | Brayandavidladino | CC BY-SA 4.0 |
| clean_05.jpg | [Copped Hall house and gardens open day event finished food plate, Essex, England 1](https://commons.wikimedia.org/wiki/File:Copped_Hall_house_and_gardens_open_day_event_finished_food_plate,_Essex,_England_1.jpg) | Acabashi | CC BY-SA 4.0 |
| clean_06.jpg | [Finished meal cutlery layout](https://commons.wikimedia.org/wiki/File:Finished_meal_cutlery_layout.jpg) | LunaEatsTuna | CC BY 4.0 |
| clean_07.jpg | [Empty Food plate with minimal food wastage](https://commons.wikimedia.org/wiki/File:Empty_Food_plate_with_minimal_food_wastage.jpg) | Mallikarjunasj | CC BY-SA 3.0 (black bars cropped) |
| clean_08.jpg | [Empty plate with fork](https://commons.wikimedia.org/wiki/File:Empty_plate_with_fork.jpg) | SWT666 | CC BY 4.0 |

## Edge cases (`data/photos/edge_*.jpg`, expected outcome in `data/edge_cases.csv`)
- `edge_napkin_1.jpg`, `edge_napkin_2.jpg`: **simulated** by `scripts/make_napkin_cases.py`, a synthetic napkin
  drawn over dataset photos m09_a and m12_a (Food Waste Dataset, CC BY 4.0).
- `edge_offmenu_spaghetti.jpg`: [Spaghetti-prepared.jpg](https://commons.wikimedia.org/wiki/File:Spaghetti-prepared.jpg),
  Wikimedia Commons, public domain.

## Models and libraries (not redistributed here)
- **Focoos** (detector SDK, `fai-detr-l-obj365` weights downloaded at first run): code under the MIT licence,
  https://github.com/FocoosAI/focoos. The weights are trained on Objects365 and are fetched from Focoos;
  check the Focoos terms before any commercial use.
- **Qwen3-VL 2B Instruct** (vision-language model, run through Ollama as `qwen3-vl:2b-instruct`):
  Apache License 2.0, https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct
- **Ollama** (MIT), **Gradio** (Apache 2.0), **PyTorch** (BSD-3-Clause), **OpenCV** (Apache 2.0).

## Food emission factors (`data/emission_factors.csv`)
- Poore, J., & Nemecek, T. (2018). *Reducing food's environmental impacts through producers and consumers.*
  Science, 360(6392), 987–992. Via Our World in Data: https://ourworldindata.org/grapher/ghg-per-kg-poore
  (kg CO₂e per kg of product, 2010 data).

## Italian electricity grid factor
- ISPRA (2026), *Settore elettrico: emissioni di CO2 e altri impatti. Edizione 2026*, Rapporti 430/2026,
  Table 1.7 (p. 29): **192.6 gCO₂/kWh** for electricity consumption in 2024 (includes grid losses and imports).
  https://www.isprambiente.gov.it/files2026/pubblicazioni/rapporti/r430-2026-2.pdf

## Food waste figures (problem statement)
- UNEP (2024), *Food Waste Index Report 2024*: 1.05 billion t wasted in 2022; food service 290 Mt = 28%,
  36 kg per person per year. https://www.unep.org/resources/publication/food-waste-index-report-2024
- Plate waste in Italian primary school canteens, 78 schools: about 90 g per pupil per day.
  Sustainability 17(17), 7836 (2025), https://doi.org/10.3390/su17177836 (figure from the abstract).

## Hardware cost estimate (README)
An estimate from list prices checked in December 2026, not a quote. Prices change with stock and tariffs.
- Edge device, NVIDIA Jetson Orin Nano Super Developer Kit (8 GB): US$249 launch price,
  https://blogs.nvidia.com/?p=76556 , about €250.
- Camera: a 1080p USB webcam such as the Logitech C920 lists at €94.99 (offers from about €60),
  https://www.logitech.com/it-it/shop/p/c920-pro-hd-webcam ; range €70–150 to allow for an industrial camera.
- NVMe SSD (~€30), mount, enclosure, cables and power supply (€40–70): our estimate, no single source.

## Assumptions used in the metrics
- Cost per portion: €2.50 (no real canteen price available).
- Device energy: 25 W × 4 h of service per day = 0.1 kWh/day (Jetson Orin Nano Super class).
- Sauces mapped to low-impact categories; raw-to-cooked weight ratios approximated per ingredient.
