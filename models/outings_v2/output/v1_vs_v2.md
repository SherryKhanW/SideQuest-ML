# v1 vs v2 on the same held-out data

Same 9,088 held-out test places (v1's split), same 500 rooms (v1's generator and seed), same rules for every approach. Places are real NYC data; who-wants-what in each room is synthetic.

| approach | cards that suit **everyone** | avg members covered per card | rooms with a plan for everyone | cards for the least-covered member | breaks a limit | over someone's budget | people over budget per place | km between places | avg rating | median ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 single places | 18% | 54% | 24% | 35% | 0% | 0% | 0.00 | – | 4.58 | 15 |
| v1 paired by user | 46% | 75% | 59% | 53% | 0% | 0% | 0.00 | 6.8 | 4.58 | 15 |
| popularity + nearest | 67% | 85% | 79% | 68% | 0% | 25% | 0.31 | 2.4 | 4.40 | 5 |
| k=1 + optimizer | 80% | 93% | 80% | 80% | 0% | 32% | 0.40 | 1.6 | 4.59 | 21 |
| v2 outings | 80% | 93% | 80% | 80% | 0% | 32% | 0.39 | 1.7 | 4.56 | 20 |

**v2 − v1, cards that suit everyone:** +62 percentage points (95% bootstrap CI +58 to +66); vs v1 paired by hand +34 points (CI +30 to +38).
Rooms of 3+ people only, cards that suit everyone: v1 single places 11%, v1 paired by user 37%, popularity + nearest 61%, k=1 + optimizer 77%, v2 outings 77%.
Rooms where v2 has no plan for everyone: 101 of 500; 90 a member has nothing feasible, 11 needs more than 3 places (among the held-out places, at that time and in those boroughs).

Single-person check (v1's 575 held-out queries, nearest cluster(s) vs searching every place):
recall@10 v1 0.960 (k=25) · v2 0.931 (k=40, location weight 1.0); stability (ARI) v1 0.856 · v2 0.870.

Opening hours: every approach is judged by v2's rule (open at the time, not closing within 30 minutes). v1 itself requires 90 minutes, so it passes this too.
