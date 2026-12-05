# Sources to cite (slides + README)

## Evaluation data — Food Waste Dataset (licence CC BY 4.0)
- **Citation:** AI-ServicesBB, *Food Waste Dataset*, Hugging Face, licensed under CC BY 4.0.
  https://huggingface.co/datasets/AI-ServicesBB/food-waste-dataset
- **Licence:** Creative Commons Attribution 4.0 International — https://creativecommons.org/licenses/by/4.0/
- **What CC BY 4.0 requires from us:** credit the source, link the licence, and say what we changed.
- **Our changes:** we kept 2 photos for each of the 16 meals (32 photos), resized them to 1280 px,
  translated dish names to English, and computed the total leftover % as returned grams / served grams.
  The CO₂e per portion is our own calculation: served grams per ingredient × Poore & Nemecek factors.
- **Slide line (short):** "Evaluation data: Food Waste Dataset (AI-ServicesBB, Hugging Face), CC BY 4.0. Subset and labels derived by us."

## Food emission factors
- Poore, J., & Nemecek, T. (2018). *Reducing food's environmental impacts through producers and consumers.*
  Science, 360(6392), 987–992. Via Our World in Data: https://ourworldindata.org/grapher/ghg-per-kg-poore
  (kg CO₂e per kg of product, 2010 data).

## Italian electricity grid factor
- ISPRA (2026), *Rapporti 430/2026*, Tab. 1.7: 192.6 gCO₂/kWh (2024, electricity consumption).
  https://www.isprambiente.gov.it/files2026/pubblicazioni/rapporti/r430-2026-2.pdf
  (read from a secondary source: check the value in the PDF.)

## Assumptions (state them on the slide as assumptions)
- Cost per portion: €2.50 (no real canteen price available).
- Device: 25 W × 4 h of service per day = 0.1 kWh/day (Jetson Orin Nano Super class).
- Sauces mapped to low-impact categories; raw-to-cooked weight ratios approximated per ingredient.

## Clean plates (data/photos/clean_*.jpg, in labels.csv with leftover 0)
The dataset has no clean plate (minimum leftover 6%), so we added 8 real photos from Wikimedia Commons,
resized to max 1280 px. The dish_id in labels.csv is the dish assumed ordered (a clean plate shows no dish).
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

## Edge cases (data/photos/edge_*.jpg, expected outcome in data/edge_cases.csv, NOT in labels.csv)
- edge_napkin_1.jpg, edge_napkin_2.jpg: **simulated** by us (scripts/make_napkin_cases.py), a synthetic napkin drawn over dataset photos m09_a and m12_a (Food Waste Dataset, CC BY 4.0). Say "simulated" on the slide.
- edge_offmenu_spaghetti.jpg: [Spaghetti-prepared.jpg](https://commons.wikimedia.org/wiki/File:Spaghetti-prepared.jpg), Wikimedia Commons, public domain.

Slide line: "Clean plates and edge cases: photos from Wikimedia Commons (CC0, CC BY, CC BY-SA; authors in docs/SOURCES.md); napkin cases simulated."

## Food waste figures (slide 1)
- UNEP (2024), Food Waste Index Report 2024: 1.05 billion t wasted in 2022; food service 290 Mt = 28%, 36 kg/capita/year.
  https://www.unep.org/resources/publication/food-waste-index-report-2024
- Plate waste in Italian primary school canteens, 78 schools: ~90 g/day per pupil. Sustainability 17(17), 7836 (2025),
  https://doi.org/10.3390/su17177836 (figure from the abstract; check before quoting).
