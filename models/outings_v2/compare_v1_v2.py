#!/usr/bin/env python3
"""v1 vs v2 on the same held-out places, the same rooms and the same baselines.

Held-out data: only the 9,088 TEST places of v1's split (no model ever saw them while fitting); no events, since v1
has none. Rooms: the same 500 synthetic rooms as v1's compare_group.py (same generator, same seed). Places, ratings,
hours and locations are real; the rooms (who wants what) are synthetic, as in v1.

Every approach deals a deck for the same room; each card is a plan of 1+ places (a v1 card is a 1-place plan).
All decks are judged by the same rules (v2's suits(): a place covers a member if it's in one of their categories,
within their own budget, matches their types/cuisines and doesn't fail a toggle they set):

  all_cover            share of cards whose places together cover EVERY member          <- headline
  member_cover         average share of members a card covers
  rooms_full_plan      share of rooms with at least one card covering everyone
  worst_member_share   share of cards that cover the least-covered member
  breaks_limit         share of places outside the boroughs, closing within 30 min, no wheelchair entrance when
                       needed, or over the group budget (mean of members' limits, rounded) (must be 0)
  over_someones_budget share of places priced above at least one member's own limit (v2 allows it within the group
                       budget, with a soft penalty)
  people_over_per_place  how many members a place is over the limit of, on average
  max_levels_over      the most price levels any place in the deck is above the lowest budget
  km_between           average km between the places of multi-place cards
  avg_rating           Bayesian-smoothed Google rating of the places
  distinct_places      distinct places per deck;  ms  median time per room

Approaches:
  v1 single places      the shipped v1 room logic (k = 25), 10 one-place cards
  v1 paired by user     the same v1 deck read two cards at a time (1+2, 3+4, ...): what a group does by hand
  popularity + nearest  baseline: most-reviewed candidates per wish, each plan adds the nearest place for anyone
                        still uncovered (no model, no search)
  k=1 + optimizer       baseline: v2's optimizer with one cluster (no clustering)
  v2 outings            v2: the fitted clusters (model_v2.json) + the optimizer

Writes output/v1_vs_v2.csv (summary), output/v1_vs_v2_rooms.csv and output/v1_vs_v2.md (the slide table).
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from features_v2 import MODEL_PATH, OUTPUT, V1, load_places, load_spec, load_split
from outings import OPEN_MINUTES, OutingRecommender, group_budget
import compare_group
from group import GroupRecommender
from recommend import Recommender

ROOMS = 500
BOOT = 2000


def bootstrap_diff(a: np.ndarray, b: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """95% CI of mean(a - b) over rooms (paired)."""
    rng = np.random.default_rng(seed)
    d = a - b
    idx = rng.integers(0, len(d), size=(BOOT, len(d)))
    m = d[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    split = load_split()
    places = load_places()
    test = places[places["master_id"].map(split).eq("test")].reset_index(drop=True)
    print(f"held-out catalog: {len(test):,} test places (v1 split), no events")

    v1 = GroupRecommender(Recommender.load(V1 / "output" / "model_v1.json", places=test))
    v2 = OutingRecommender.load(MODEL_PATH, places=test, use_events=False)
    model = json.loads(MODEL_PATH.read_text())
    k1_model = {**model, "model": "k=1", "centroids": [list(np.asarray(model["centroids"]).mean(axis=0))],
                "clusters": [{"id": 0, "name": "all places", "places": len(test)}]}
    k1 = OutingRecommender(k1_model, load_spec(), test, None)
    pos = dict(zip(v2.P["master_id"], v2.P.index))
    bayes = v2.qual * 1.5 + 3.5

    def judge(room, members, plans: list[list[int]], ms: float) -> dict:
        M = len(members)
        vib = [v2.wishes(room, m)[1] for m in members]
        flat = np.array([s for p in plans for s in p], dtype=int)
        if len(flat) == 0:
            return {"cards": 0, "all_cover": 0.0, "member_cover": 0.0, "rooms_full_plan": 0.0,
                    "worst_member_share": 0.0, "breaks_limit": np.nan, "over_someones_budget": np.nan, "people_over_per_place": np.nan, "max_levels_over": np.nan,
                    "km_between": np.nan, "avg_rating": np.nan, "distinct_places": 0, "ms": ms}
        S = np.array([v2.suits(m, flat, v) for m, v in zip(members, vib)])          # (M, places)
        cover, k = [], 0
        for p in plans:
            cover.append(S[:, k:k + len(p)].any(axis=1)); k += len(p)
        cover = np.array(cover)                                                      # (cards, M)
        need_wheel = any(m.needs_wheelchair for m in members)
        bad = (~np.isin(v2.borough[flat], room.boroughs) | ~v2.available(room.when)[flat]
               | (need_wheel & ~v2.wheel[flat]) | ~v2.price_ok(group_budget(members))[flat])
        n_over = np.array([~v2.price_ok(m.max_price)[flat] for m in members]).sum(axis=0)
        over, over_level = n_over > 0, v2.price[flat] - min(m.max_price for m in members)
        kms = [np.linalg.norm(v2.xy[p][:, None] - v2.xy[p][None], axis=2)[np.triu_indices(len(p), 1)].min()
               if len(p) == 2 else
               np.sort(np.linalg.norm(v2.xy[p][:, None] - v2.xy[p][None], axis=2)[np.triu_indices(len(p), 1)])[:len(p) - 1].sum()
               for p in plans if len(p) >= 2]
        per_member = cover.sum(axis=0)
        return {"cards": len(plans), "all_cover": float(cover.all(axis=1).mean()),
                "member_cover": float(cover.mean()), "rooms_full_plan": float(cover.all(axis=1).any()),
                "worst_member_share": float(per_member.min() / len(plans)), "breaks_limit": float(bad.mean()),
                "over_someones_budget": float(over.mean()),
                "people_over_per_place": float(n_over.mean()), "max_levels_over": float(np.nanmax(over_level).clip(0)), "km_between": float(np.mean(kms)) if kms else np.nan,
                "avg_rating": float(bayes[flat].mean()), "distinct_places": int(len(set(flat.tolist()))), "ms": ms}

    def outing_plans(out):
        return [[pos[s["id"]] for s in c["stops"]] for c in out["deck"]]

    rows, gaps = [], []
    compare_group.rng = np.random.default_rng(11)              # the same 500 rooms as v1's compare_group.py
    for r in range(ROOMS):
        room, members = compare_group.random_room()
        t0 = time.perf_counter(); o1 = v1.recommend_room(room, members); t1 = (time.perf_counter() - t0) * 1000
        d1 = [pos[c["id"]] for c in o1["deck"]]
        t0 = time.perf_counter(); o2 = v2.recommend_outings(room, members); t2 = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter(); ok1 = k1.recommend_outings(room, members); tk = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        op = v2.recommend_outings(room, members, how="popularity", assemble="greedy")
        tp = (time.perf_counter() - t0) * 1000
        decks = {"v1 single places": ([[i] for i in d1], t1),
                 "v1 paired by user": ([d1[i:i + 2] for i in range(0, len(d1), 2)], t1),
                 "popularity + nearest": (outing_plans(op), tp),
                 "k=1 + optimizer": (outing_plans(ok1), tk),
                 "v2 outings": (outing_plans(o2), t2)}
        if not o2["deck"] or o2["deck"][0]["missing"]:
            cands = v2.candidates(room, members, v2.feasible(room, members))
            gaps.append("a member has nothing feasible" if any(len(c) == 0 for c in cands) else "needs more than 3 places")
        for name, (plans, ms) in decks.items():
            rows.append({"room": r, "size": len(members), "approach": name, **judge(room, members, plans, ms)})
        if (r + 1) % 100 == 0:
            print(f"  {r + 1} rooms", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT / "v1_vs_v2_rooms.csv", index=False, float_format="%.4g")
    order = ["v1 single places", "v1 paired by user", "popularity + nearest", "k=1 + optimizer", "v2 outings"]
    agg = {c: (c, "mean") for c in ["cards", "all_cover", "member_cover", "rooms_full_plan", "worst_member_share",
                                    "breaks_limit", "over_someones_budget", "people_over_per_place", "max_levels_over", "km_between", "avg_rating", "distinct_places"]}
    s = df.groupby("approach").agg(**agg, ms_median=("ms", "median")).loc[order]
    s.to_csv(OUTPUT / "v1_vs_v2.csv", float_format="%.4g")

    piv = df.pivot(index="room", columns="approach", values="all_cover")
    lo, hi = bootstrap_diff(piv["v2 outings"].to_numpy(), piv["v1 single places"].to_numpy())
    lo2, hi2 = bootstrap_diff(piv["v2 outings"].to_numpy(), piv["v1 paired by user"].to_numpy())
    multi = df[df["size"] >= 3].groupby("approach")["all_cover"].mean().loc[order]

    sweep = pd.read_csv(OUTPUT / "sweep_v2.csv")
    sel = sweep[(sweep.w_loc == model["w_loc"]) & (sweep.k == model["k"])].iloc[0]
    v1_short = pd.read_csv(V1 / "output" / "shortlist.csv").iloc[0]
    fmt = lambda x: "–" if pd.isna(x) else f"{x:.0%}" if abs(x) <= 1.0 else f"{x:.2f}"
    lines = [
        "# v1 vs v2 on the same held-out data\n",
        f"Same {len(test):,} held-out test places (v1's split), same {ROOMS} rooms (v1's generator and seed), "
        "same rules for every approach. Places are real NYC data; who-wants-what in each room is synthetic.\n",
        "| approach | cards that suit **everyone** | avg members covered per card | rooms with a plan for everyone "
        "| cards for the least-covered member | breaks a limit | over someone's budget | people over budget per place "
        "| km between places | avg rating | median ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in order:
        x = s.loc[a]
        lines.append(f"| {a} | {fmt(x.all_cover)} | {fmt(x.member_cover)} | {fmt(x.rooms_full_plan)} | "
                     f"{fmt(x.worst_member_share)} | {fmt(x.breaks_limit)} | {fmt(x.over_someones_budget)} | "
                     f"{x.people_over_per_place:.2f} | "
                     f"{'–' if pd.isna(x.km_between) else f'{x.km_between:.1f}'} | {x.avg_rating:.2f} | {x.ms_median:.0f} |")
    lines += [
        "",
        f"**v2 − v1, cards that suit everyone:** {100 * (s.loc['v2 outings','all_cover'] - s.loc['v1 single places','all_cover']):+.0f} "
        f"percentage points (95% bootstrap CI {100 * lo:+.0f} to {100 * hi:+.0f}); vs v1 paired by hand "
        f"{100 * (s.loc['v2 outings','all_cover'] - s.loc['v1 paired by user','all_cover']):+.0f} points "
        f"(CI {100 * lo2:+.0f} to {100 * hi2:+.0f}).",
        f"Rooms of 3+ people only, cards that suit everyone: " + ", ".join(f"{a} {multi[a]:.0%}" for a in order) + ".",
        f"Rooms where v2 has no plan for everyone: {len(gaps)} of {ROOMS}; "
        + ", ".join(f"{v} {k}" for k, v in pd.Series(gaps).value_counts().items())
        + " (among the held-out places, at that time and in those boroughs).",
        "",
        "Single-person check (v1's 575 held-out queries, nearest cluster(s) vs searching every place):",
        f"recall@10 v1 {v1_short['filtered_recall10']:.3f} (k=25) · v2 {sel['filtered_recall10']:.3f} "
        f"(k={model['k']}, location weight {model['w_loc']}); stability (ARI) v1 {v1_short['ari_mean']:.3f} · "
        f"v2 {sel['ari_mean']:.3f}.",
        "",
        f"Opening hours: every approach is judged by v2's rule (open at the time, not closing within {OPEN_MINUTES} "
        "minutes). v1 itself requires 90 minutes, so it passes this too.",
    ]
    (OUTPUT / "v1_vs_v2.md").write_text("\n".join(lines) + "\n")
    print(s.to_string(float_format=lambda x: f"{x:.3f}"))
    print("\n" + "\n".join(lines[-8:]))


if __name__ == "__main__":
    main()
