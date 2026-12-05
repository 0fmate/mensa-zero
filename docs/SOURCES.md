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
