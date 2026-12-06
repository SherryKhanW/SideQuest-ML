"""Tests for the v2 model and outing optimizer.   ../../.venv/bin/python -m pytest models/outings_v2 -q"""
from __future__ import annotations

import filecmp
from datetime import datetime

import numpy as np
import pytest

import features_v2 as fv
from outings import DECK_SIZE, MAX_STOPS, OutingRecommender, group_budget
import compare_group
from group import Member, Room

AB_ROOM = Room(["Brooklyn"], 2, datetime(2026, 12, 4, 19, 30))
AB = [Member("A", 2, ["Restaurants"]), Member("B", 2, ["Parks & Outdoors"])]


@pytest.fixture(scope="module")
def rec() -> OutingRecommender:
    return OutingRecommender.load()


@pytest.fixture(scope="module")
def rooms():
    compare_group.rng = np.random.default_rng(123)
    return [compare_group.random_room() for _ in range(25)]


def positions(rec):
    return dict(zip(rec.P["master_id"], rec.P.index))


def test_split_is_v1s():
    assert filecmp.cmp(fv.OUTPUT / "split.csv", fv.V1_SPLIT, shallow=False)


def test_feature_shape_and_location_mask(rec):
    spec = fv.load_spec()
    assert rec.X.shape[1] == len(fv.feature_names()) == 24
    q, mask = fv.query_v2(["Restaurants"], 2, spec, *rec.w, area=None)
    assert q.shape == (24,) and not mask[fv.LOC_DIMS].any() and mask[fv.QUAL_DIM]
    q, mask = fv.query_v2(["Restaurants"], 2, spec, *rec.w, area=fv.room_area(["Brooklyn"], spec))
    assert mask[fv.LOC_DIMS].all()


def test_restaurant_plus_outdoors_room(rec):
    out = rec.recommend_outings(AB_ROOM, AB)
    pos = positions(rec)
    open_ok = rec.available(AB_ROOM.when)
    assert len(out["deck"]) == DECK_SIZE
    for card in out["deck"]:
        assert card["covers"] == ["A", "B"] and not card["missing"]
        for s in card["stops"]:
            i = pos[s["id"]]
            assert open_ok[i] and rec.borough[i] == "Brooklyn"


def check_deck(rec, room, members, out):
    pos = positions(rec)
    open_ok = rec.available(room.when)
    wheel = any(m.needs_wheelchair for m in members)
    seen = set()
    by_name = {m.name: m for m in members}
    for card in out["deck"]:
        stops = [pos[s["id"]] for s in card["stops"]]
        assert 1 <= len(stops) <= MAX_STOPS
        assert len({rec.name_key[i] for i in stops}) == len(stops)            # no chain twice in a plan
        assert not seen & set(stops)                                           # no place in two plans
        seen |= set(stops)
        for s, i in zip(card["stops"], stops):
            assert rec.borough[i] in room.boroughs and open_ok[i]
            assert not wheel or rec.wheel[i]
            assert rec.price_ok(group_budget(members))[i]                         # within the group's mean budget
            for who in s["for"]:                                               # within the budget of who it's for
                assert rec.price_ok(by_name[who].max_price)[i]
            assert set(s["for"]) - {w for t in card["stops"] if t is not s for w in t["for"]}   # not redundant
        assert set(card["covers"]) | set(card["missing"]) == set(by_name)


def test_limits_hold_on_random_rooms(rec, rooms):
    full = 0
    for room, members in rooms:
        out = rec.recommend_outings(room, members)
        check_deck(rec, room, members, out)
        full += bool(out["deck"]) and not out["deck"][0]["missing"]
    assert full >= len(rooms) // 2


def test_group_budget_is_the_rounded_mean():
    m = lambda p: Member("x", p, ["Restaurants"])
    assert group_budget([m(1), m(4)]) == 3            # 2.5 rounds up: one tight budget doesn't cap everyone
    assert group_budget([m(1), m(1), m(4)]) == 2      # 2.0
    assert group_budget([m(2), m(2), m(2), m(4)]) == 3  # 2.5 -> 3
    assert group_budget([m(1), m(2), m(2)]) == 2      # 1.67 -> 2


def test_deterministic(rec):
    a = rec.recommend_outings(AB_ROOM, AB)
    b = rec.recommend_outings(AB_ROOM, AB)
    assert [[s["id"] for s in c["stops"]] for c in a["deck"]] == [[s["id"] for s in c["stops"]] for c in b["deck"]]


def test_events_only_on_the_day_and_not_over(rec):
    room = Room(["Manhattan"], 2, datetime(2026, 12, 4, 20, 0))
    members = [Member("A", 4, ["Shows & Live Events"]), Member("B", 2, ["Restaurants"])]
    out = rec.recommend_outings(room, members)
    for card in out["deck"]:
        for s in card["stops"]:
            if s.get("is_event"):
                i = positions(rec)[s["id"]]
                assert str(rec.ev_start[i])[:10] == "2026-12-04"
                assert rec.ev_end[i] >= np.datetime64("2026-12-04T20:30")


def test_bad_input_rejected(rec):
    with pytest.raises(ValueError):
        rec.recommend_outings(Room(["Atlantis"], 2, AB_ROOM.when), AB)
    with pytest.raises(ValueError):
        rec.recommend_outings(AB_ROOM, [Member("A", 2, ["Skydiving"])])
