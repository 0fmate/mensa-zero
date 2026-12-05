# Mensa Zero: pitch (3 min = 3 slides + 60 s video)

Timing: slide 1 30 s · slide 2 45 s · slide 3 45 s · video 60 s (aim for 50 s to keep a margin).
One example runs through everything: **Marco's tray** (3 dishes, half the roast beef left).
`[X]` = number still to fill in from docs/bench.json and docs/eval.json.
Scoring: Efficiency 30, Technical Quality 20, Presentation 20, Novelty & Impact 20.

---

## Slide 1: Problem (30 s)
**Title:** Every day, a canteen throws away [X] kg of food. Nobody knows which dish, or why.

- Marco's tray: 3 dishes, half the roast beef left = [X] g of food, [X] kg CO₂e, €[X]
  (roast beef is the heaviest dish on the menu: 12.7 kg CO₂e per portion).
- Today: manual weighing, or bin-scale systems with a cloud dashboard.
  They measure the bin total: no dish, no reason, no feedback to the student.

## Slide 2: Solution and architecture (45 s)
- Pipeline: tray photo → **Focoos** finds the plates → **clean plates skip the VLM** →
  **qwen3-vl 2B** reads dish + leftover as JSON → g, €, CO₂e → SQLite → dashboard.
- **100% offline**, on a canteen-side device (Jetson Orin Nano class, 8 GB, 25 W).
- Why: the detector is cheap and always runs; the VLM only runs when it is needed.
- Edge case: napkin over the food or an off-menu dish → `to_review` → the kitchen fixes it
  in one click; uncertain plates never enter the totals.

## Slide 3: Efficiency and cost, measured (45 s)
- Table **baseline vs cascade**: latency per tray, VLM calls, tokens, peak RAM,
  % of trays with zero VLM calls. Values: [from docs/bench.json]
  (baseline = VLM on the whole photo with the full menu).
- Device: [GPU / Mac used] as a stand-in for the Jetson (~€250).
  Energy: 25 W × 4 h = 0.1 kWh/day ≈ [X] kg CO₂e/day.
- Quality cost: the VLM answers in 25% steps, so the minimum possible error is 6.6 points;
  ours is [X] points.
- Cost in one line: the device pays back its own emissions if plate waste drops by [X]%.
- Honest: measured on 16 dishes / 40 photos from a public dataset; napkin cases are simulated.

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
