#!/usr/bin/env python3
"""v2 decision logic: a room + each member's private wishes -> a deck of OUTING PLANS that each suit everyone.

v1 dealt single places, one card for one person's wish at a time (A's restaurant, B's park, A's restaurant ...).
v2 deals plans of 1-3 activities (no schedule, just the set) chosen so that EVERY member is covered by one of them:
"Brooklyn Bridge Park + a Thai place 600 m away (A ✓, B ✓)".

  1. Feasible places (hard limits): the room's boroughs; open at `when` and not closing within OPEN_MINUTES (30);
     a dated event on that day that hasn't ended by then; a confirmed accessible entrance if anyone needs one;
     price within the group budget = the MEAN of members' limits, rounded (group_budget; v1 used the lowest).
  2. Candidates per wish (member x category), from the fitted clusters (model_v2.json): the clusters nearest the
     wish's query (category, the member's own budget, toggles, quality, the room's area) are taken until there are
     CANDIDATES_PER_WISH places that suit the member, then ranked by masked distance minus the rating bonus.
     A place suits a member if it's in one of their categories, within THEIR budget, matches their chosen types /
     cuisines and isn't known to fail a toggle they switched on.
  3. Optimizer: every set of 1-3 candidates where each activity covers someone new is scored
         sum of members' fit (their best activity) + WORST_OFF_WEIGHT x the worst-off member's fit
         + QUALITY_WEIGHT x mean quality - DISTANCE_WEIGHT x km between activities - EXTRA_STOP_PENALTY per extra stop
         - BUDGET_STRETCH_PENALTY x people each activity is over the budget of (soft)
     Plans must cover every member; if no plan can, the plans covering the most people are used and the missing
     members are named. Limits are never relaxed.
  4. Deck: DECK_SIZE plans, best first, no place in two plans, a small penalty for repeating an area.

    python outings.py      # example rooms -> output/outings_demo.md / .json
"""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd

from features_v2 import (BOROUGHS, CATEGORIES, MODEL_PATH, OUTPUT, load_events, load_places, load_spec, query_v2,
                         room_area, transform_v2, xy_km)
from category_config import TYPE_GROUPS, annotate
from group import GroupRecommender, Member, Room
from recommend import PRICE_LABEL, VIBE_TOGGLES, assign, quality

DECK_SIZE = 8                      # the product brief caps a deck at 8 cards
MAX_STOPS = 3
OPEN_MINUTES = 30                  # v1 used 90: a place qualifies if it isn't closing within 30 minutes
EVENT_DEFAULT_HOURS = 2            # most events list no end time
UNKNOWN_EVENT_PRICE_MIN = 3        # an event with no listed price suits a member only if their limit is $$$+
EVENT_VECTOR_PRICE = 3
CANDIDATES_PER_WISH = 30
WORST_OFF_WEIGHT = 1.0
QUALITY_WEIGHT = 0.5
DISTANCE_WEIGHT = 0.1              # per km between activities: a soft preference, there is no cap
EXTRA_STOP_PENALTY = 0.15          # one place everyone likes beats two
AREA_REPEAT_PENALTY = 0.1
BUDGET_STRETCH_PENALTY = 0.1       # per person a place is over the budget of (soft: prefer, don't forbid)


def group_budget(members: list[Member]) -> int:
    """The room's price limit: the MEAN of everyone's max price, rounded to the nearest level (halves round up).
    Flexible on purpose: one tight budget doesn't cap the whole group (v1 used the lowest), and one big spender
    doesn't lift it either. Each place must still fit the budget of the people it's for (suits())."""
    return int(np.floor(np.mean([m.max_price for m in members]) + 0.5))
BEAM = 400                         # partial plans extended to a third activity
RATING_FLOOR, RATING_FLOOR_MIN_COUNT = 3.5, 10
NEG = -1e9


class OutingRecommender(GroupRecommender):
    """Reuses v1's GroupRecommender helpers (opening hours, suits, cards); replaces the deck logic."""

    def __init__(self, model: dict, spec: dict, places: pd.DataFrame, events: pd.DataFrame | None = None):
        self.model, self.spec = model, spec
        self.w = (model["w_cat"], model["w_q"], model["w_loc"])
        self.centers = np.asarray(model["centroids"], dtype=float)
        self.names = [c["name"] for c in model["clusters"]]
        P = annotate(places)
        P["is_event"] = False
        if events is not None and len(events):
            E = events.copy()
            E["is_event"] = True
            E["subcategory"] = E["subcategory_label"] = E["type_group"]
            E["cuisine_group"] = None
            E["verified_by"] = E["source"]
            for col in P.columns:
                if col not in E.columns:
                    E[col] = np.nan
            for col in E.columns:
                if col not in P.columns:
                    P[col] = np.nan
            P = pd.concat([P, E[list(P.columns)]], ignore_index=True)
        self.P = P
        self.is_event = P["is_event"].to_numpy(dtype=bool)
        Xp = P.assign(price_final=P["price_final"].where(~self.is_event | P["price_final"].notna(), EVENT_VECTOR_PRICE))
        self.X = transform_v2(Xp, spec, *self.w)
        self.labels = assign(self.X, self.centers)
        self.qual = quality(P, spec["rating_prior_mean"])
        self.xy = xy_km(P["lat"].astype(float), P["lng"].astype(float))
        self.rec = SimpleNamespace(labels=self.labels, names=self.names)    # what v1's card() reads
        self.vib = __import__("features").raw_vibes(P)
        self.cat = P["activity_category"].to_numpy()
        self.price = P["price_final"].to_numpy(dtype=float)
        self.borough = P["borough"].to_numpy()
        self.type_group = P["type_group"].to_numpy()
        self.cuisine_group = P["cuisine_group"].to_numpy()
        self.name_key = P["name"].str.strip().str.lower().to_numpy()
        self.area = (P["neighborhood"].fillna(P["borough"])).to_numpy()
        self.wheel = P["wheelchair_entrance"].eq(True).fillna(False).to_numpy(dtype=bool)
        clearly_bad = ((P["rating"] < RATING_FLOOR) & (P["rating_count"] >= RATING_FLOOR_MIN_COUNT)).fillna(False)
        self.recommendable = (P["type_group"].notna() & ~clearly_bad).to_numpy(dtype=bool) | self.is_event
        rows, starts, ends = [], [], []
        for i, s in enumerate(P["open_intervals"]):
            if isinstance(s, str):
                for a, b in json.loads(s):
                    rows.append(i); starts.append(a); ends.append(b)
        self.iv_row, self.iv_start, self.iv_end = np.array(rows), np.array(starts), np.array(ends)
        self.has_hours = P["open_intervals"].notna().to_numpy() & ~self.is_event
        start = pd.to_datetime(P["start_local"], errors="coerce") if "start_local" in P else pd.Series(pd.NaT, index=P.index)
        end = pd.to_datetime(P["end_local"], errors="coerce") if "end_local" in P else pd.Series(pd.NaT, index=P.index)
        self.ev_start = start.to_numpy()
        self.ev_end = end.fillna(start + pd.Timedelta(hours=EVENT_DEFAULT_HOURS)).to_numpy()

    @classmethod
    def load(cls, model_path=MODEL_PATH, places: pd.DataFrame | None = None, events: pd.DataFrame | None = None,
             use_events: bool = True) -> "OutingRecommender":
        places = load_places() if places is None else places
        if use_events and events is None:
            events = load_events()
        return cls(json.loads(model_path.read_text()), load_spec(), places, events if use_events else None)

    # -- limits --------------------------------------------------------------------------------------
    def available(self, when: datetime) -> np.ndarray:
        """Places open at `when` and not closing within OPEN_MINUTES (unknown hours allowed, as in v1); events on
        that day that haven't ended by `when` + OPEN_MINUTES."""
        places_ok = self.open_at(when, OPEN_MINUTES) & ~self.is_event
        t = np.datetime64(when)
        day0 = np.datetime64(when.date())
        events_ok = (self.is_event & (self.ev_start >= day0) & (self.ev_start < day0 + np.timedelta64(1, "D"))
                     & (self.ev_end >= t + np.timedelta64(OPEN_MINUTES, "m")))
        return places_ok | events_ok

    def price_ok(self, cap: int) -> np.ndarray:
        known = ~np.isnan(self.price)
        return (known & (np.nan_to_num(self.price, nan=99) <= cap)) | (self.is_event & ~known & (cap >= UNKNOWN_EVENT_PRICE_MIN))

    def suits(self, m: Member, idx: np.ndarray, vibes: dict) -> np.ndarray:
        ok = np.isin(self.cat[idx], m.categories) & self.price_ok(m.max_price)[idx]
        for cat, groups in m.types.items():
            if groups:
                ok &= (self.cat[idx] != cat) | np.isin(self.type_group[idx], groups)
        if m.cuisines:
            ok &= (self.cat[idx] != "Restaurants") | np.isin(self.cuisine_group[idx], m.cuisines)
        for f in vibes:
            ok &= ~(self.vib[f].to_numpy()[idx] == 0)
        return ok

    def feasible(self, room: Room, members: list[Member], restrict: np.ndarray | None = None,
                 exclude: set[str] | None = None) -> np.ndarray:
        ok = (self.recommendable & np.isin(self.borough, room.boroughs) & self.available(room.when)
              & self.price_ok(group_budget(members)))
        if any(m.needs_wheelchair for m in members):
            ok &= self.wheel
        if restrict is not None:
            ok &= restrict
        if exclude:
            ok &= ~self.P["master_id"].isin(exclude).to_numpy()
        return ok

    # -- candidates ------------------------------------------------------------------------------------
    def wishes(self, room: Room, m: Member):
        vibes = {}
        for t in m.toggles:
            vibes.update(VIBE_TOGGLES.get(t, {}))
        area = room_area(room.boroughs, self.spec)
        return [(c, *query_v2([c], m.max_price, self.spec, *self.w, vibes, area)) for c in m.categories], vibes

    def candidates(self, room: Room, members: list[Member], ok: np.ndarray, how: str = "model") -> list[np.ndarray]:
        """Per member: candidate indexes for each of their wishes, best first.
        how='model': nearest clusters, then distance - rating bonus; how='popularity': most-reviewed first."""
        out = []
        for m in members:
            wishes, vibes = self.wishes(room, m)
            per = []
            for c, q, mask in wishes:
                good = np.flatnonzero(ok & (self.cat == c))
                good = good[self.suits(m, good, vibes)]
                if len(good) == 0:
                    continue
                if how == "popularity":
                    cnt = self.P["rating_count"].fillna(0).to_numpy()[good]
                    per.append(good[np.argsort(-cnt, kind="stable")[:CANDIDATES_PER_WISH]])
                    continue
                d = np.sqrt(((self.centers[:, mask] - q[mask]) ** 2).sum(axis=1))
                per_cluster = np.bincount(self.labels[good], minlength=len(self.centers))
                order = np.argsort(d, kind="stable")
                take = order[: int(np.searchsorted(np.cumsum(per_cluster[order]), CANDIDATES_PER_WISH)) + 1]
                pool = good[np.isin(self.labels[good], take)]
                score = np.sqrt(((self.X[pool][:, mask] - q[mask]) ** 2).sum(axis=1)) - QUALITY_WEIGHT * self.qual[pool]
                per.append(pool[np.argsort(score, kind="stable")[:CANDIDATES_PER_WISH]])
            out.append(np.unique(np.concatenate(per)) if per else np.array([], dtype=int))
        return out

    def fit_matrix(self, room: Room, members: list[Member], U: np.ndarray) -> np.ndarray:
        """F[m, u]: member m's fit to candidate u = -(masked distance to their nearest wish); NEG if it doesn't suit."""
        F = np.full((len(members), len(U)), NEG)
        for r, m in enumerate(members):
            wishes, vibes = self.wishes(room, m)
            d = np.min([np.sqrt(((self.X[U][:, mask] - q[mask]) ** 2).sum(axis=1)) for _, q, mask in wishes], axis=0)
            s = self.suits(m, U, vibes)
            F[r, s] = -d[s]
        return F

    # -- optimizer -------------------------------------------------------------------------------------
    def _score(self, F: np.ndarray, plans: np.ndarray, U: np.ndarray, D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """plans: (p, s) indexes into U, -1 = empty slot. Returns (score, members covered)."""
        valid = plans >= 0
        safe = np.where(valid, plans, 0)
        fit = np.where(valid[None, :, :], F[:, safe], NEG).max(axis=2)          # (M, p)
        covered = (fit > NEG / 2).sum(axis=0)
        fit_c = np.where(fit > NEG / 2, fit, 0.0)
        q = np.where(valid, self.qual[U][safe], 0).sum(axis=1) / valid.sum(axis=1)
        n = valid.sum(axis=1)
        a, b = safe[:, 0], safe[:, 1] if plans.shape[1] > 1 else safe[:, 0]
        km = np.zeros(len(plans))
        if plans.shape[1] >= 2:
            km += np.where(valid[:, 1], D[a, b], 0)
        if plans.shape[1] == 3:
            c = safe[:, 2]
            e = np.stack([D[a, b], D[a, c], D[b, c]], axis=1)
            km = np.where(valid[:, 2], e.sum(axis=1) - e.max(axis=1), km)     # two shortest links
        worst = np.where(fit > NEG / 2, fit, -5.0).min(axis=0)
        stretch = np.where(valid, self._stretch[safe], 0).sum(axis=1)        # people over their own budget
        score = (fit_c.sum(axis=0) + WORST_OFF_WEIGHT * worst + QUALITY_WEIGHT * q - DISTANCE_WEIGHT * km
                 - EXTRA_STOP_PENALTY * (n - 1) - BUDGET_STRETCH_PENALTY * stretch)
        return score, covered

    def plans(self, F: np.ndarray, U: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """All useful plans of 1-3 activities, scored. Each activity must cover a member the others don't."""
        M, n = F.shape
        bits = ((F > NEG / 2) * (1 << np.arange(M))[:, None]).sum(axis=0)
        full = (1 << M) - 1
        D = np.linalg.norm(self.xy[U][:, None, :] - self.xy[U][None, :, :], axis=2)
        names = self.name_key[U]
        singles = np.c_[np.arange(n), -np.ones((n, 2), dtype=int)]
        i, j = np.triu_indices(n, 1)
        both = bits[i] | bits[j]
        keep = (both != bits[i]) & (both != bits[j]) & (names[i] != names[j])
        pairs = np.c_[i[keep], j[keep], -np.ones(keep.sum(), dtype=int)]
        p_bits = both[keep]
        triples = []
        if MAX_STOPS >= 3 and len(pairs):
            s, cov = self._score(F, pairs, U, D)
            open_ = np.flatnonzero(p_bits != full)
            open_ = open_[np.lexsort((-s[open_], -cov[open_]))][:BEAM]
            for k in open_:
                a, b = pairs[k, :2]
                need = full & ~p_bits[k]
                c = np.flatnonzero((bits & need) > 0)
                c = c[(c != a) & (c != b) & (names[c] != names[a]) & (names[c] != names[b])]
                if len(c):
                    triples.append(np.c_[np.full(len(c), a), np.full(len(c), b), c])
        allp = np.vstack([singles, pairs] + triples) if triples else np.vstack([singles, pairs])
        allp = np.sort(np.where(allp < 0, n + 1, allp), axis=1)
        allp = np.unique(allp, axis=0)
        allp = np.where(allp > n, -1, allp)
        # every activity must be the only one covering someone: no stop that just duplicates another's job
        sb = np.where(allp >= 0, bits[np.where(allp >= 0, allp, 0)], 0)
        others = [sb[:, [b for b in range(MAX_STOPS) if b != s]].tolist() for s in range(MAX_STOPS)]
        need = np.ones(len(allp), dtype=bool)
        for s in range(MAX_STOPS):
            o = np.bitwise_or.reduce(np.array(others[s]), axis=1) if len(allp) else np.zeros(0, dtype=int)
            need &= (allp[:, s] < 0) | ((sb[:, s] & ~o) != 0)
        allp = allp[need]
        score, covered = self._score(F, allp, U, D)
        return allp, score, covered

    def pick_deck(self, plans, score, covered, U, M, n=DECK_SIZE) -> list[int]:
        target = covered.max() if len(covered) else 0
        order = np.lexsort((-score, -covered))
        deck, used, areas = [], set(), {}
        for _ in range(n):
            best, best_s = None, None
            for k in order[:5000]:
                if covered[k] < min(target, M) and deck and covered[deck[0]] == M:
                    break                                 # never mix in partial plans once full ones exist
                stops = [int(U[x]) for x in plans[k] if x >= 0]
                if any(s in used for s in stops) or k in deck:
                    continue
                key = tuple(sorted(self.area[s] for s in stops))
                s_ = score[k] - AREA_REPEAT_PENALTY * areas.get(key, 0) + 10 * covered[k]
                if best is None or s_ > best_s:
                    best, best_s = k, s_
                if best is not None and s_ < best_s - 1:
                    break
            if best is None:
                break
            deck.append(int(best))
            stops = [int(U[x]) for x in plans[best] if x >= 0]
            used.update(stops)
            key = tuple(sorted(self.area[s] for s in stops))
            areas[key] = areas.get(key, 0) + 1
        return deck

    # -- main ------------------------------------------------------------------------------------------
    def validate(self, room: Room, members: list[Member]) -> None:
        if not members:
            raise ValueError("no members yet")
        if len(members) > room.group_size:
            raise ValueError(f"room is for {room.group_size} people, got {len(members)}")
        if not room.boroughs or any(b not in BOROUGHS for b in room.boroughs):
            raise ValueError(f"pick 1+ boroughs from {BOROUGHS}")
        for m in members:
            bad = [c for c in m.categories if c not in CATEGORIES] + [t for t in m.toggles if t not in VIBE_TOGGLES]
            if bad or not m.categories or not 0 <= m.max_price <= 4:
                raise ValueError(f"{m.name}: bad or missing settings {bad}")

    def recommend_outings(self, room: Room, members: list[Member], n: int = DECK_SIZE, restrict=None,
                          exclude=None, how: str = "model", assemble: str = "optimizer") -> dict:
        self.validate(room, members)
        ok = self.feasible(room, members, restrict, exclude)
        limits = {"boroughs": room.boroughs, "when": room.when.strftime("%a %b %-d, %-I:%M %p"),
                  "group_budget": PRICE_LABEL[group_budget(members)],
                  "open_for_at_least_minutes": OPEN_MINUTES,
                  "wheelchair_access": any(m.needs_wheelchair for m in members)}
        base = {"model": self.model["model"], "room_limits": limits,
                "members_joined": f"{len(members)} of {room.group_size}"}
        cands = self.candidates(room, members, ok, how)
        U = np.unique(np.concatenate(cands)) if any(len(c) for c in cands) else np.array([], dtype=int)
        if len(U) == 0:
            return {**base, "deck": [], "message": "Nothing fits anyone's wishes at that time in those boroughs. "
                                                   "Try another time or more boroughs."}
        F = self.fit_matrix(room, members, U)
        self._stretch = np.array([~self.price_ok(m.max_price)[U] for m in members]).sum(axis=0)
        if assemble == "greedy":
            plans, score, covered = self.greedy_plans(F, U, n)
            deck = list(range(len(plans)))
        else:
            plans, score, covered = self.plans(F, U)
            deck = self.pick_deck(plans, score, covered, U, len(members), n)
        cards = []
        for k in deck:
            stops = [int(U[x]) for x in plans[k] if x >= 0]
            xs = [int(x) for x in plans[k] if x >= 0]
            stop_cards = []
            for s, x in zip(stops, xs):
                c = self.event_card(s) if self.is_event[s] else self.card(s, room.when)
                c["for"] = [m.name for r, m in enumerate(members) if F[r, x] > NEG / 2]
                stop_cards.append(c)
            covers = sorted({w for c in stop_cards for w in c["for"]}, key=[m.name for m in members].index)
            pts = self.xy[stops]
            km = 0.0 if len(stops) == 1 else float(np.sort(np.linalg.norm(pts[:, None] - pts[None], axis=2)[np.triu_indices(len(stops), 1)])[:len(stops) - 1].sum())
            cards.append({"stops": stop_cards, "covers": covers,
                          "missing": [m.name for m in members if m.name not in covers],
                          "walk_m": int(round(km * 1000)), "score": round(float(score[k]), 4)})
        out = {**base, "deck": cards, "plans_considered": int(len(plans)),
               "candidates": int(len(U)), "clusters_used": sorted({int(self.labels[u]) for u in U})}
        if cards and cards[0]["missing"]:
            out["message"] = ("No plan covers everyone at that time: these plans cover the most people. Missing: "
                              + ", ".join(cards[0]["missing"]) + ".")
        return out

    def greedy_plans(self, F, U, n):
        """Baseline assembly: plan r starts from the r-th candidate of the first member's list and adds, for each
        member still uncovered, the nearest candidate that covers them. No scoring or search."""
        M = F.shape[0]
        first = np.flatnonzero(F[0] > NEG / 2)
        plans, used = [], set()
        for a in first:
            if len(plans) == n:
                break
            if int(a) in used:
                continue
            plan = [int(a)]
            for r in range(M):
                if not any(F[r, x] > NEG / 2 for x in plan) and len(plan) < MAX_STOPS:
                    opts = [x for x in np.flatnonzero(F[r] > NEG / 2) if x not in used and x not in plan
                            and self.name_key[U[x]] not in {self.name_key[U[y]] for y in plan}]
                    if opts:
                        dist = [np.linalg.norm(self.xy[U[x]] - self.xy[U[plan[0]]]) for x in opts]
                        plan.append(int(opts[int(np.argmin(dist))]))
            used.update(plan)
            plans.append(plan + [-1] * (MAX_STOPS - len(plan)))
        plans = np.array(plans, dtype=int).reshape(-1, MAX_STOPS)
        D = np.linalg.norm(self.xy[U][:, None, :] - self.xy[U][None, :, :], axis=2)
        score, covered = self._score(F, plans, U, D) if len(plans) else (np.array([]), np.array([]))
        return plans, score, covered

    def event_card(self, i: int) -> dict:
        p = self.P.loc[i]
        start = pd.Timestamp(p["start_local"])
        price = ("Free" if p["price_final"] == 0 else f"From ${int(p['price_min'])}" if pd.notna(p.get("price_min"))
                 else "Price not listed: check tickets")
        fields = {"type": p["type_group"], "starts": start.strftime("%a %b %-d, %-I:%M %p"),
                  "venue": p["venue_name"] if isinstance(p["venue_name"], str) else None, "event_price": price,
                  "neighborhood": f"{p['neighborhood']}, {p['borough']}" if isinstance(p["neighborhood"], str) else p["borough"]}
        return {"id": p["master_id"], "name": p["name"], "category": p["activity_category"], "type_group": p["type_group"],
                "is_event": True, "fields": {k: v for k, v in fields.items() if v},
                "cluster": int(self.labels[i]), "cluster_name": self.names[int(self.labels[i])],
                "lat": float(p["lat"]), "lng": float(p["lng"]), "maps_uri": None,
                "url": p["url"] if isinstance(p["url"], str) else None,
                "image_url": p["image_url"] if isinstance(p["image_url"], str) else None}


EXAMPLES = {
    "A wants a restaurant, B wants the outdoors (Brooklyn, Friday 7:30pm)": (
        Room(["Brooklyn"], 2, datetime(2026, 12, 4, 19, 30)),
        [Member("A", 2, ["Restaurants"]), Member("B", 2, ["Parks & Outdoors"])]),
    "Friday night in Manhattan, mixed budgets": (
        Room(["Manhattan"], 5, datetime(2026, 12, 4, 20, 0)),
        [Member("Ana", 3, ["Bars & Nightlife"], ["nightlife"]),
         Member("Ben", 2, ["Restaurants"], cuisines=["Southeast Asian", "Japanese & sushi"]),
         Member("Chi", 2, ["Bars & Nightlife", "Restaurants"]),
         Member("Dev", 4, ["Shows & Live Events"]),
         Member("Eli", 2, ["Restaurants"], ["outdoors"])]),
    "Sunday morning with kids in Queens/Brooklyn": (
        Room(["Queens", "Brooklyn"], 4, datetime(2026, 12, 6, 10, 30)),
        [Member("Fay", 1, ["Parks & Outdoors"], ["kids"]),
         Member("Gus", 2, ["Museums & Galleries", "Parks & Outdoors"]),
         Member("Hal", 1, ["Cafes & Desserts"], ["kids"]),
         Member("Ivy", 1, ["Parks & Outdoors", "Games & Indoor Fun"], needs_wheelchair=True)]),
}


def describe(out: dict) -> list[str]:
    lines = []
    for k, c in enumerate(out["deck"], 1):
        stops = " + ".join(f"{s['name']} [{s['category']}{', event' if s.get('is_event') else ''}] "
                           f"(for {', '.join(s['for'])})" for s in c["stops"])
        lines.append(f"{k}. {stops} · {c['walk_m']:,} m apart · covers {', '.join(c['covers'])}"
                     + (f" · MISSING {', '.join(c['missing'])}" if c["missing"] else ""))
    return lines


def main() -> None:
    rec = OutingRecommender.load()
    md, js = ["# v2 outing decks (example rooms)\n"], {}
    for title, (room, members) in EXAMPLES.items():
        out = rec.recommend_outings(room, members)
        js[title] = {"room": {**asdict(room), "when": room.when.isoformat()}, "members": [asdict(m) for m in members], **out}
        print(f"\n== {title}")
        md += [f"## {title}\n", "| member | max price | categories | toggles |", "|---|---|---|---|"]
        md += [f"| {m.name} | {PRICE_LABEL[m.max_price]} | {', '.join(m.categories)} | {', '.join(m.toggles) or '–'} |"
               for m in members]
        md.append("")
        for line in describe(out):
            print("  " + line)
            md.append(line + "  ")
        md.append("")
    (OUTPUT / "outings_demo.md").write_text("\n".join(md) + "\n")
    (OUTPUT / "outings_demo.json").write_text(json.dumps(js, indent=2, default=str) + "\n")
    print("\nwrote outings_demo.md / .json")


if __name__ == "__main__":
    main()
