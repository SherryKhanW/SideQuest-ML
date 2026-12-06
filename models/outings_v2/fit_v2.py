#!/usr/bin/env python3
"""Step 2 (v2): sweep k and the location weight, choose with v1's rule, export model_v2.json.

Fits K-means on TRAINING places only (v1's split) for every (w_loc, k) in the grid with several seeds, and records:
  - fit:        held-out test SSE relative to k = 1
  - separation: silhouette on a 10k training sample (seed 0)
  - stability:  mean adjusted Rand index between the seeds' labelings
  - usefulness: filtered_recall10 on v1's 575 feasible user queries (borough x price x category, + vibe toggles):
                how much of the exhaustive top 10 the nearest cluster(s) return, as in v1's evaluate.py
Selection rule, unchanged from v1 (evaluate.py): k >= 12, ARI >= 0.85, smallest cluster >= 0.2%, then the highest
filtered_recall10. w_cat stays at v1's 1.5; w_q is fixed at 0.5 (rating mostly re-ranks; see README).

Writes output/sweep_v2.csv, output/model_v2.json, output/cluster_profiles_v2.md/.csv.
"""
from __future__ import annotations

import itertools
import json
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from features_v2 import (BOROUGHS, CATEGORIES, MODEL_PATH, OUTPUT, feature_names, load_places, load_spec,
                         load_split, query_v2, room_area, transform_v2)
from recommend import CLUSTER_TIE_BAND, VIBE_TOGGLES, assign, cluster_pool, hard_filter, quality, rank
from profile import profile

W_CAT, W_Q = 1.5, 0.5
W_LOC = [1.0, 2.0, 4.0, 6.0]
K_GRID = [25, 40, 60, 80]
SEEDS = [0, 1, 2, 3, 4]               # as v1
N_INIT = 3
TOP = 10
MIN_K, MIN_ARI, MIN_SHARE = 12, 0.85, 0.002


def queries(df: pd.DataFrame) -> list[tuple]:
    """v1's query grid (evaluate.py), keeping the ones with at least 10 matching places."""
    plain = [(b, p, c, None) for b, p, c in itertools.product(BOROUGHS + ["any"], range(5), CATEGORIES)]
    toggled = [("any", p, c, t) for p, c, t in itertools.product(range(1, 5), CATEGORIES, VIBE_TOGGLES)]
    out = []
    for g in plain + toggled:
        m = hard_filter(df, g[0], g[1], [g[2]])
        if m.sum() >= TOP:
            out.append((g, m))
    return out


def sse(X, centers) -> float:
    return float(((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2).min(axis=1).sum())


def main() -> None:
    spec = load_spec()
    df = load_places(fit_only=True)
    is_train = df["master_id"].map(load_split()).eq("train").to_numpy()
    grid = queries(df)
    print(f"{len(grid)} feasible user queries (v1 had 575)")
    ids = df["master_id"].to_numpy()
    qual = quality(df, spec["rating_prior_mean"])
    sil_idx = np.random.default_rng(0).choice(is_train.sum(), size=10_000, replace=False)

    rows, models, t0 = [], {}, time.time()
    for w_loc in W_LOC:
        X = transform_v2(df, spec, W_CAT, W_Q, w_loc)
        Xtr, Xte = X[is_train], X[~is_train]
        sse1 = sse(Xte, Xtr.mean(axis=0, keepdims=True))
        qs = []
        for g, m in grid:
            vibes = dict(VIBE_TOGGLES[g[3]]) if g[3] else {}
            area = room_area([g[0]], spec) if g[0] != "any" else None
            q, mask = query_v2([g[2]], g[1], spec, W_CAT, W_Q, w_loc, vibes, area)
            qs.append((q, mask, m, rank(X, q, mask, qual, np.flatnonzero(m), ids)[:TOP]))
        for k in K_GRID:
            fits = [KMeans(n_clusters=k, n_init=N_INIT, random_state=s).fit(Xtr) for s in SEEDS]
            m0 = fits[0]
            labels = assign(X, m0.cluster_centers_)
            sizes = np.bincount(m0.labels_, minlength=k) / len(m0.labels_)
            frec, needed = [], []
            for q, mask, m, exhaustive in qs:
                d = np.sqrt(((m0.cluster_centers_[:, mask] - q[mask]) ** 2).sum(axis=1))
                pool, used = cluster_pool(labels, m, d, TOP)
                got = rank(X, q, mask, qual, np.flatnonzero(pool), ids)[:TOP]
                frec.append(len(set(got) & set(exhaustive)) / TOP)
                needed.append(len(used))
            rows.append({"w_cat": W_CAT, "w_q": W_Q, "w_loc": w_loc, "k": k,
                         "sse_test_vs_k1": np.mean([sse(Xte, f.cluster_centers_) for f in fits]) / sse1,
                         "silhouette": silhouette_score(Xtr[sil_idx], m0.labels_[sil_idx]),
                         "ari_mean": np.mean([adjusted_rand_score(a.labels_, b.labels_)
                                              for a, b in itertools.combinations(fits, 2)]),
                         "smallest_cluster_share": sizes.min(), "largest_cluster_share": sizes.max(),
                         "filtered_recall10": np.mean(frec), "clusters_needed": np.mean(needed)})
            models[(w_loc, k)] = m0
            r = rows[-1]
            print(f"w_loc={w_loc} k={k:3d}  recall@10={r['filtered_recall10']:.3f}  ARI={r['ari_mean']:.3f}  "
                  f"sil={r['silhouette']:.3f}  SSE/k1={r['sse_test_vs_k1']:.3f}  smallest={r['smallest_cluster_share']:.4f}"
                  f"  [{time.time() - t0:.0f}s]", flush=True)

    sweep = pd.DataFrame(rows)
    sweep.to_csv(OUTPUT / "sweep_v2.csv", index=False, float_format="%.5g")
    cand = sweep[(sweep.k >= MIN_K) & (sweep.ari_mean >= MIN_ARI) & (sweep.smallest_cluster_share >= MIN_SHARE)]
    if cand.empty:
        raise SystemExit("no model passes the selection gates")
    best = cand.sort_values(["filtered_recall10", "silhouette"], ascending=False).iloc[0]
    w_loc, k = float(best.w_loc), int(best.k)
    print(f"\nselected: w_loc {w_loc}, k {k} (recall@10 {best.filtered_recall10:.3f}, ARI {best.ari_mean:.3f})")

    km = models[(w_loc, k)]
    X = transform_v2(df, spec, W_CAT, W_Q, w_loc)
    labels = assign(X, km.cluster_centers_)
    prof = profile(df, labels, k)
    area = [df.loc[labels == c, "neighborhood"].value_counts().index[0] if (labels == c).any() else "" for c in range(k)]
    boro = [df.loc[labels == c, "borough"].value_counts(normalize=True) for c in range(k)]
    prof["area"] = [(f"{a}, {b.index[0]}" if b.iloc[0] >= 0.6 else "Citywide") if len(b) else "" for a, b in zip(area, boro)]
    prof["name"] = prof["name"] + " · " + prof["area"]
    dup = prof["name"].duplicated(keep=False)
    prof.loc[dup, "name"] = prof.loc[dup, "name"] + " (" + prof.loc[dup, "cluster"].astype(str) + ")"
    model = {
        "model": "outings_v2", "algorithm": "KMeans (scikit-learn), Lloyd, n_init=3, random_state=0",
        "fit_on": f"{int(is_train.sum())} training places (v1's output/split.csv, unchanged)",
        "w_cat": W_CAT, "w_q": W_Q, "w_loc": w_loc, "k": k, "feature_names": feature_names(),
        "centroids": [[round(float(x), 6) + 0.0 for x in row] for row in km.cluster_centers_],
        "clusters": [{"id": int(r["cluster"]), "name": r["name"], "places": int(r["places"])}
                     for _, r in prof.sort_values("cluster").iterrows()],
        "feature_spec": "output/feature_spec_v2.json",
        "selection": {"rule": "k>=12, ARI>=0.85, smallest cluster>=0.2%, then best filtered_recall10 (as v1)",
                      **{c: round(float(best[c]), 4) for c in ["filtered_recall10", "ari_mean", "silhouette",
                                                                "sse_test_vs_k1", "smallest_cluster_share"]}},
    }
    MODEL_PATH.write_text(json.dumps(model, indent=2) + "\n")
    prof.to_csv(OUTPUT / "cluster_profiles_v2.csv", index=False)
    lines = [f"# v2 clusters: w_loc {w_loc}, k = {k}\n", "| # | name | places | categories | boroughs | examples |",
             "|---|---|---:|---|---|---|"]
    for _, r in prof.sort_values("places", ascending=False).iterrows():
        lines.append(f"| {r['cluster']} | {r['name']} | {r['places']:,} | {r['categories']} | {r['boroughs']} | {r['examples']} |")
    (OUTPUT / "cluster_profiles_v2.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {MODEL_PATH.name}, sweep_v2.csv, cluster_profiles_v2.md  [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
