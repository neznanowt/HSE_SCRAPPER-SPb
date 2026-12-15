# -*- coding: utf-8 -*-
"""
aggregation.py - combining_rules.md implementation: photo probabilities -> one
condition level per room per home.

Ported from marking/aggregate_condition.py with the cutoff parameterised (predict.py
passes config.PROB_CUTOFF). No I/O lives here: predict.py scans, infers and writes;
this module only transforms probability matrices into the home-level table.

Per photo: classes below the cutoff are zeroed, the rest renormalised, value =
sum(p_k * k). Per (home, room): mean of the surviving photo values (condition_raw),
rounded half-up to 1-5 (condition). A photo with every class below the cutoff is
dropped; a home with no usable photo of a room keeps has_<room> = 0 and an empty
condition - never imputed.
"""

import numpy as np
import pandas as pd


def round_half_up(x):
    """Rules doc says 'round to the nearest integer'; numpy/python round half to even."""
    return int(np.floor(x + 0.5))


def photo_value(probs_row, cutoff):
    """Condition level for one photo: cutoff, renormalise, then sum(p_k * k).

    Returns (value, used). A photo whose every probability sits below the cutoff has
    nothing left to normalise and is dropped (nan, False).
    """
    p = np.asarray(probs_row, dtype=float)
    if not np.isfinite(p).all():
        return np.nan, False
    if cutoff > 0:
        p = np.where(p < cutoff, 0.0, p)
    total = p.sum()
    if total <= 0:
        return np.nan, False
    levels = np.arange(1, len(p) + 1)
    return float((p / total * levels).sum()), True


def aggregate(df, cutoff, rooms):
    """One row per (home, room) with the rules doc's output columns.

    df needs: property_id, pred_room, room_conf, prob_1 .. prob_5.
    """
    prob_cols = [f"prob_{k}" for k in range(1, 6)]
    rows = []
    for (pid, room), grp in df[df["pred_room"].isin(rooms)].groupby(["property_id", "pred_room"]):
        vals = [photo_value(r, cutoff) for r in grp[prob_cols].to_numpy()]
        used = [v for v, ok in vals if ok and np.isfinite(v)]
        raw = float(np.mean(used)) if used else np.nan
        rows.append({
            "property_id": pid, "pred_room": room, "n_photos": len(grp),
            "n_used": len(used),
            "condition_raw": round(raw, 3) if used else "",
            "condition": round_half_up(raw) if used else "",
            "mean_room_conf": round(grp["room_conf"].astype(float).mean(), 3),
            "min_photo_value": round(min(used), 2) if used else "",
            "max_photo_value": round(max(used), 2) if used else "",
        })
    return pd.DataFrame(rows).sort_values(["property_id", "pred_room"])


def pivot(long, all_homes, rooms):
    """One row per home: presence + condition per room, missing rooms left empty.

    `all_homes` is every scored listing, so a home with no usable photo of a room
    appears with has_<room> = 0 and an empty condition instead of vanishing from
    the sheet.
    """
    homes = sorted(set(all_homes) | set(long["property_id"].unique()))
    rows = []
    for pid in homes:
        sub = long[long["property_id"] == pid]
        rec = {"property_id": pid}
        for room in rooms:
            hit = sub[sub["pred_room"] == room]
            rec[f"has_{room}"] = int(len(hit) > 0)
            rec[f"n_{room}"] = int(hit["n_photos"].iloc[0]) if len(hit) else 0
            rec[f"n_used_{room}"] = int(hit["n_used"].iloc[0]) if len(hit) else 0
            rec[f"cond_raw_{room}"] = hit["condition_raw"].iloc[0] if len(hit) else ""
            rec[f"cond_{room}"] = hit["condition"].iloc[0] if len(hit) else ""
        rec["rooms_missing"] = ";".join(r for r in rooms if rec[f"has_{r}"] == 0)
        rows.append(rec)
    return pd.DataFrame(rows)


def self_check():
    """The worked example from combining_rules.md, under both cutoff settings."""
    ex = np.array([[0.05, 0.05, 0.10, 0.70, 0.10],
                   [0.10, 0.20, 0.30, 0.30, 0.10],
                   [0.00, 0.10, 0.20, 0.50, 0.20]])
    cut = [photo_value(p, 0.4) for p in ex]
    vals = [v for v, ok in cut if ok]
    no_cut = [v for v, ok in [photo_value(p, 0.0) for p in ex] if ok]
    print(f"  worked example, cutoff 0.4 : photo values {[round(v, 2) for v, _ in cut]} "
          f"-> room {np.mean(vals):.2f} -> level {round_half_up(np.mean(vals))} "
          f"(rules doc says 4.0 / 4)")
    print(f"  worked example, no cutoff  : photo values {[round(v, 2) for v in no_cut]} "
          f"-> room {np.mean(no_cut):.2f} -> level {round_half_up(np.mean(no_cut))}")
    assert round(np.mean(vals), 1) == 4.0 and round_half_up(np.mean(vals)) == 4
