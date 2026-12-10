"""Deck selection: every member's chosen categories show up in the deck."""
from types import SimpleNamespace

import numpy as np

from app.ranking import cover_members, score_candidates


def test_without_member_categories_the_deck_is_the_top_of_the_ranking():
    ranked = list(range(20))
    assert cover_members(ranked, {}, ["a", "b"], None, 8) == list(range(8))


def test_each_member_gets_their_best_ranked_place_and_rank_order_is_kept():
    ranked = list(range(20))
    category_of = {i: "Restaurants" for i in ranked}
    category_of[15] = "Parks & Outdoors"
    category_of[18] = "Parks & Outdoors"
    deck = cover_members(ranked, category_of, ["a", "b"],
                         {"a": ["Restaurants"], "b": ["Parks & Outdoors"]}, 8)
    assert len(deck) == 8
    assert 15 in deck and 18 not in deck          # b's best-ranked park, not a lower one
    assert deck == sorted(deck)                   # still in ranking order
    assert deck[:7] == list(range(7))             # the rest follows the ranking


def test_scarce_picks_go_first_and_one_place_can_cover_several_members():
    ranked = list(range(30))
    category_of = {i: "Restaurants" for i in ranked}
    category_of.update({25: "Museums", 26: "Bars & Nightlife", 27: "Museums"})
    members = {"a": ["Restaurants"], "b": ["Museums"], "c": ["Bars & Nightlife"], "d": ["Museums", "Restaurants"]}
    deck = cover_members(ranked, category_of, list(members), members, 4)
    cats = {category_of[i] for i in deck}
    assert {"Restaurants", "Museums", "Bars & Nightlife"} <= cats
    assert len(deck) == 4 and len(set(deck)) == 4


def test_member_with_nothing_in_the_pool_is_skipped():
    ranked = list(range(10))
    category_of = {i: "Restaurants" for i in ranked}
    deck = cover_members(ranked, category_of, ["a", "b"], {"a": ["Restaurants"], "b": ["Museums"]}, 8)
    assert deck == list(range(8))


def test_deck_never_exceeds_the_pool_or_deck_size():
    ranked = [4, 2, 9]
    category_of = {4: "A", 2: "B", 9: "C"}
    assert cover_members(ranked, category_of, ["x"], {"x": ["C"]}, 8) == [4, 2, 9]
    assert cover_members(ranked, category_of, ["x"], {"x": ["C"]}, 1) == [9]


def _catalog(categories):
    rng = np.random.default_rng(0)
    rows = tuple({"master_id": f"p{i}", "activity_category": c} for i, c in enumerate(categories))
    return SimpleNamespace(rows=rows, by_id={r["master_id"]: i for i, r in enumerate(rows)},
                           features=rng.normal(size=(len(rows), 21)))


def test_cold_start_deck_covers_a_rare_category_every_time():
    categories = ["Restaurants"] * 400 + ["Parks & Outdoors"] * 4
    catalog = _catalog(categories)
    ids = [r["master_id"] for r in catalog.rows]
    picks = {"u1": ["Restaurants"], "u2": ["Parks & Outdoors"]}
    for seed in range(50):
        ordered, mode, needed = score_candidates(catalog, {}, ["u1", "u2"], ids, 0.75, 8, seed,
                                                 member_categories=picks)
        assert mode == "cold_start" and needed == 2 and len(ordered) == 8
        assert any(categories[i] == "Parks & Outdoors" for i in ordered)


def test_without_picks_score_candidates_is_unchanged():
    catalog = _catalog(["Restaurants"] * 50)
    ids = [r["master_id"] for r in catalog.rows]
    a, _, _ = score_candidates(catalog, {}, ["u1", "u2"], ids, 0.75, 8, 7)
    b, _, _ = score_candidates(catalog, {}, ["u1", "u2"], ids, 0.75, 8, 7, member_categories=None)
    assert a == b and len(a) == 8
