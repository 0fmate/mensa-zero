# Mensa Zero: pitch (3 min = 3 slides + 60 s video)

Timing: slide 1 30 s · slide 2 45 s · slide 3 45 s · video 60 s (aim for 50 s to keep a margin).
One example runs through everything: **Marco's tray** (3 plates: 55% of the chicken left, 12% of the roast beef, one clean plate; photo data/demo/tray_marco.jpg).
`[X]` = number still to fill in from docs/bench.json and docs/eval.json.
Scoring: Efficiency 30, Technical Quality 20, Presentation 20, Novelty & Impact 20.

---

## Slide 1: Problem (30 s)
**Title:** Canteens throw away food every day. Nobody knows which dish, or why.

- **28%** of the world's food waste happens in food service: 290 Mt in 2022, 36 kg per person per year
  (UNEP Food Waste Index Report 2024).
- Italian school canteens: about **90 g of plate waste per pupil per day** (Sustainability 17(17), 7836, 2025, 78 schools).
- Marco's tray (demo): 3 plates. He leaves 55% of the chicken (185 g, 0.72 kg CO2e) and only 12% of the
  roast beef: 44 g, but **1.53 kg CO2e**, twice the chicken. Which dish is wasted matters more than how much.
- Today: manual weighing, or bin-scale systems with a cloud dashboard. They measure the bin total:
  no dish, no reason, no feedback to the student.

## Slide 2: Solution and architecture (45 s)
- Pipeline: tray photo -> **Focoos** (fai-detr-l-obj365) finds and crops the plates -> clean plates skip the VLM ->
  **qwen3-vl 2B instruct** (Ollama) reads dish + leftover as forced JSON -> g, EUR, CO2e -> SQLite -> Student + Kitchen tabs.
- **100% offline**, on a canteen-side device (Jetson Orin Nano Super class: 8 GB, 25 W, ~$249).
- Why: the detector is cheap and always runs (~0.1-0.4 s); the VLM only runs when it is needed.
- Edge case: napkin over the food or off-menu dish -> VLM says "unknown" / low confidence -> `to_review` ->
  the kitchen fixes it in one click; uncertain plates never enter the totals. Measured: 3/3 edge cases sent to review.

## Slide 3: Efficiency and cost, measured (45 s)
Measured (docs/eval*.json, qwen3-vl:2b-instruct, 40 photos, MacBook Air M2 8 GB as stand-in for the Jetson):
- VLM: **7.7 s per plate** (p90 8.9 s), 1,339 prompt + 31 output tokens per plate.
- Clean plates: **8/8 read as 0% leftover**, 0 false "clean" on plates with food.
- Leftover error on recognised dishes: **18 points** (theoretical floor with 25% steps: 6.6 points).
- Honest limits: dish accuracy 34%: when unsure, the model says "unknown" and the plate goes to the kitchen.
  The detector still sends 98% of plates to the VLM: the clean-plate shortcut needs tuning.
- Baseline vs cascade table: [from docs/bench.json when ready].
- Device energy: 25 W x 4 h = 0.1 kWh/day = **19 g CO2e/day** (ISPRA 2026 Italian grid, 192.6 g/kWh):
  less than 1 g of wasted roast beef a day. Cost: one ~$249 device per tray line, no cloud fees.

---

## Demo video (~60 s)
| Time | On screen | Voice |
|---|---|---|
| 0–15 s | Student tab: upload Marco's photo, tick his order | "Marco puts down his tray…" |
| 15–25 s | Result: grams, CO₂e, €, plate crops | "…in seconds he knows what he wasted" |
| 25–35 s | Tray with a napkin → "the kitchen will check it" | "When the system is not sure, it does not guess" |
| 35–50 s | Kitchen tab: dish ranking, review queue, one-click fix, break-even sentence | "The kitchen sees which dishes to change" |
| 50–60 s | Text: future work | Fixed camera over the tray belt, recipes adjusted from the data, weekly report |

- Before recording: restart the app and press **Reset demo data**.
- A VLM call takes ~19 s on the GTX 1650 Ti: cut the wait and show "sped up" on screen.

## Sources line (from docs/SOURCES.md)
Evaluation data: Food Waste Dataset (AI-ServicesBB, Hugging Face), CC BY 4.0. Subset and labels derived by us.
Clean plates and edge cases: photos from Wikimedia Commons (CC0, CC BY, CC BY-SA); napkin cases simulated.
Emission factors: Poore & Nemecek 2018 via Our World in Data. Grid factor: ISPRA (verify value in the PDF).
