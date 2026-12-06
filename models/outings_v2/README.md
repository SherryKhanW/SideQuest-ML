# SideQuest v2: outing plans (clustering + optimizer)

## What changed from v1

v1 made a deck of **single places**: each card was for one person's wish. If A wanted a restaurant and B wanted
the outdoors, the deck alternated restaurant, park, restaurant, and the group still had to stitch a plan together.

v2 makes a deck of **outing plans**: each card is a set of 1–3 activities that together cover **every** member.
There's no schedule, just the set.

> Khaosan (Thai, for A) + Brooklyn Heights Promenade (for B) · 356 m apart · covers A, B

| | v1 | v2 |
|---|---|---|
| Card | one place | a plan of 1–3 places covering everyone |
| Model family | k-means | k-means **+ combinatorial optimization** (search over plans) |
| Features | 21: category, price, 8 vibes | 24: those + **quality** (smoothed rating) + **location** (x/y km) |
| Data | 46,195 places | the same places **+ 4,830 dated events** (Ticketmaster, SeatGeek, NYC Parks) |
| k | 25 | 40 (location weight 1.0), chosen by v1's rule |
| Opening hours | open ≥ 90 min from the room's time | open at the time and not closing within **30 min** |
| Budget | everything ≤ the group's **lowest** budget | everything ≤ the group's **average** budget (rounded), each place fits the budget of the people it's for, and a soft penalty per person it's over |
| Distance | not considered | soft penalty per km between a plan's places (no cap) |

## How a deck is made (`outings.py`)

1. **Feasible places** (hard limits, never relaxed):
   - the room's boroughs;
   - open at the time and not closing within 30 minutes, or a dated event on that day that hasn't ended;
   - a confirmed accessible entrance if anyone needs one;
   - price within the **group budget**: the average of everyone's limit, rounded to the nearest level (2.5 rounds
     up). One tight budget doesn't cap the whole group, as the lowest-budget rule in v1 did, and one big spender
     doesn't lift it either. For example, budgets $, $$, $$$$ give a $$ group budget, and $, $$$$ give $$$.
2. **Candidates per wish** (member × category): take the clusters nearest that wish's query until there are 30
   places that suit the member, then rank by distance minus a rating bonus. The query is built from the category,
   the member's own budget, their toggles, quality and the room's area.
   - A place *suits* a member if it's in one of their categories, within their budget, matches their types and
     cuisines, and doesn't fail a toggle they switched on.
3. **Optimizer:** score every set of 1–3 candidates in which each place is the only one covering somebody:

   `Σ members' fit + 1.0 × worst-off member's fit + 0.5 × mean quality − 0.1 × km between places − 0.15 per extra place − 0.1 per person a place is over the budget of`

   Plans must cover everyone. If none can, the deck uses the plans covering the most people and names who is missing.
4. **Deck:** the 8 best plans (the product brief's cap), with no place in two plans and a small penalty for
   repeating an area.

## Results: v1 vs v2 on the same held-out data (`compare_v1_v2.py`)

The setup:
- The same **9,088 held-out test places** from v1's split (`output/split.csv` is byte-identical to v1's).
- The same **500 rooms** as v1's `compare_group.py` (same generator and seed).
- The same rules for every approach.

Places, ratings, hours and locations are real; who wants what in each room is synthetic, as it was in v1.

| approach | cards that suit **everyone** | members covered per card | rooms with a plan for everyone | cards for the least-covered member | breaks a limit | over someone's own budget | people over budget per place | km between places | avg rating | median ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 single places | 18% | 54% | 24% | 35% | 0% | 0% | 0.00 | – | 4.58 | 14 |
| v1 paired by user | 46% | 75% | 59% | 53% | 0% | 0% | 0.00 | 6.8 | 4.58 | 14 |
| popularity + nearest (baseline) | 67% | 85% | 79% | 68% | 0% | 25% | 0.31 | 2.4 | 4.40 | 4 |
| k=1 + optimizer (baseline) | 80% | 93% | 80% | 80% | 0% | 32% | 0.40 | 1.6 | 4.59 | 19 |
| **v2 outings** | **80%** | **93%** | **80%** | **80%** | 0% | 32% | 0.39 | 1.7 | 4.56 | 19 |

"Breaks a limit" includes going over the group's average budget.

- **v2 − v1, cards that suit everyone:** +62 percentage points (95% bootstrap CI +58 to +66). Against v1 read two
  cards at a time (what a group would do by hand), it's +34 points (CI +30 to +38).
- **Rooms of 3+ people:** v1 11% → v2 77%.
- **No limits broken** by any approach: borough, hours and wheelchair access.
- **Where v2 has no plan for everyone** (101 of 500 rooms):
  - 90 rooms: someone's wishes have nothing feasible at that time among the held-out places;
  - 11 rooms: the group needs more than 3 places.
- **Single-person check** (v1's 575 held-out queries): recall@10 against searching every place is v1 0.960 vs
  v2 0.931. Stability (ARI across seeds) is v1 0.856 vs v2 0.870.

**Decision:** v2 beats v1 on the headline metric and on the least-covered member, with no rise in limit
violations, so **v2 ships**.

What to say honestly on the slide:
- **The gain comes from the optimizer, not from more clusters.** k=1 + optimizer scores the same as v2, just as
  v1's k=25 matched k=1. The clusters keep candidate search cheap and give each place an explainable "kind of
  outing" label. They don't make the plans better.
- **Location barely shapes the clusters.** Stronger location weights (2, 4, 6) failed v1's stability gate
  (ARI < 0.85), so the chosen weight is 1.0 and most clusters are still citywide. Nearness is handled by the
  optimizer's distance penalty and the room-area query.
- **The budget is flexible, not the lowest.** Nothing goes over the group's average budget, but 32% of places are
  above at least one person's own limit: on average 0.4 people per place, usually by one price level. That's
  the trade for not letting one tight budget cap everyone. The rule is `group_budget()` in `outings.py`, so it's
  easy to switch to the median or to "average minus one level" after user testing.
- **The rooms are synthetic.** Real-swipe validation is the next step.

## How often to retrain

- **Clusters:** refit monthly, or when more than 5% of the catalog changes (new or closed places). Rerun
  `run_all.sh`, about 3 minutes, and check the selection gates still pass.
- **Events:** refresh weekly. They only need assigning to clusters, not a refit.
- **Optimizer:** no training. Its weights are fixed and documented above; revisit them once real swipes exist.

## Run it

```bash
cd models/outings_v2 && ./run_all.sh
```

This runs `prepare_v2.py` (v1's split, unchanged), `fit_v2.py` (sweep and selection, writing `model_v2.json`),
`outings.py` (the example rooms) and `compare_v1_v2.py`, then the tests.

`python export_for_app.py [path/to/SideQuest]` copies `model_v2.json` and `feature_spec_v2.json` into the app.

Files in `output/`:
- `model_v2.json`, `feature_spec_v2.json`
- `sweep_v2.csv`, `cluster_profiles_v2.md`
- `outings_demo.md`
- `v1_vs_v2.md` / `.csv` / `_rooms.csv`
- `split.csv` (a copy of v1's)

## Example decks (`output/outings_demo.md`)

**A: restaurant, $$ · B: outdoors, $$ · Brooklyn, Friday 7:30pm**
1. Khaosan (for A) + Brooklyn Heights Promenade (for B) · 356 m apart
2. Cobble Hill Park (for B) + Zabb PuTawn Brooklyn (for A) · 291 m apart
3. konya NYC (for A) + Domino Park (for B) · 279 m apart

Every card covers both people, and every place is open at 7:30pm and not closing before 8pm.

**Five friends, Friday 8pm in Manhattan (bars, restaurants, shows, mixed budgets)**
1. Wanglang NYC (for Ben, Chi, Eli) + The Murder Mystery Company (for Dev) + Winnie's Jazz Club (for Ana) · 1.7 km
