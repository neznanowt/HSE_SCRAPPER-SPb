# -*- coding: utf-8 -*-
"""
predict.py - entry point 2: listing folders in, one condition table out.

    python predict.py                              # scores config.PREDICT_INPUT_DIR
    python predict.py --input my_listings          # any folder of <listing>/<NN>_<hash>.jpg
    python predict.py --set PROB_CUTOFF=0.3        # override one parameter for this run

Scans the input folder, predicts a room type for every photo, runs the condition
model for that room, and combines the photos into one condition level per room per
home, following the combining rules: probabilities below the cutoff are zeroed and
the rest renormalised into an expected level per photo; per (home, room) the photo
levels are averaged (condition_raw) and rounded half-up to 1-5 (condition).

Writes condition_by_home.xlsx with sheets by_home (one row per listing),
by_home_room (long form), photos (per-photo probabilities) and readme.

Homes with no usable photo of a room stay missing: has_<room> = 0 and an empty
condition - never imputed. `has_<room> = 1` with an empty condition means the room
was photographed but every photo fell below the cutoff (n_used = 0).

Requires the checkpoints produced by train.py (room.pt + condition_<room>.pt).
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
from openpyxl.styles import Font

import config
import aggregation
from inference import load_trained, softmax_probs


def scan_input(input_dir):
    """One row per photo; <NN>_<anything>.jpg is required, anything else fails the scan."""
    rows, bad = [], []
    for pid in sorted(os.listdir(input_dir)):
        folder = os.path.join(input_dir, pid)
        if not os.path.isdir(folder):
            continue
        for f in sorted(os.listdir(folder)):
            if not f.lower().endswith(".jpg"):
                continue
            pos, sep, _ = f[:-4].partition("_")
            if not sep or not pos.isdigit():
                bad.append(f"{folder}/{f}")
                continue
            rows.append({"property_id": pid, "position": int(pos), "photo_name": f,
                         "image_path": f"{folder}/{f}".replace(os.sep, "/")})
    if bad:
        raise SystemExit(
            f"{len(bad)} photo name(s) do not match the required '<NN>_<hash>.jpg' pattern "
            f"(NN = gallery position, digits only). Rename or move them, then re-run:\n"
            + "\n".join(bad[:20]) + (f"\n... and {len(bad) - 20} more" if len(bad) > 20 else ""))
    return pd.DataFrame(rows)


def score(photos, ckpt_dir):
    """Room model over every photo, then the condition model per predicted room."""
    for k in range(1, 6):
        photos[f"prob_{k}"] = np.nan

    room_model, room_classes = load_trained(os.path.join(ckpt_dir, "room.pt"))
    rp = softmax_probs(room_model, room_classes, photos["image_path"].tolist(),
                       batch_size=config.INFER_BATCH)
    idx = rp.argmax(axis=1)
    photos["pred_room"] = [room_classes[i] for i in idx]
    photos["room_conf"] = np.round(rp[np.arange(len(photos)), idx], 4)

    for room in config.CONDITION_ROOMS:
        path = os.path.join(ckpt_dir, f"condition_{room}.pt")
        if not os.path.isfile(path):
            print(f"  no condition checkpoint for {room}, skipping")
            continue
        model, classes = load_trained(path)
        mask = photos["pred_room"] == room
        print(f"  condition model {room}: {int(mask.sum())} photos")
        if not mask.any():
            continue
        probs = softmax_probs(model, classes, photos.loc[mask, "image_path"].tolist(),
                              batch_size=config.INFER_BATCH)
        for k, cls in enumerate(classes):
            photos.loc[mask, f"prob_{cls}"] = np.round(probs[:, k], 4)
    return photos


def write_workbook(path, wide, long, photos, rooms, cutoff):
    readme = pd.DataFrame([
        ("cutoff", f"PROB_CUTOFF = {cutoff} - classes below it are zeroed and the rest "
                   "renormalised before averaging, so a diffuse prediction never pins the "
                   "level to 3 (the paper's value is 0.4)"),
        ("per photo", "value = sum(p_k * k) after the cutoff and renormalisation, using "
                      "the condition model of the room the photo was classified into"),
        ("per home+room", "condition_raw = mean of those photo values, condition = "
                          "rounded half-up to 1-5; prefer condition_raw for modelling"),
        ("missing rooms", "a home with no usable photo of a room has has_<room> = 0 and an "
                          "empty condition - never filled in"),
        ("has=1, cond empty", "the room WAS photographed but every photo fell below the "
                              "cutoff (n_used = 0): low evidence, not a hidden value"),
        ("bedroom", "no bedroom model exists unless the training data contained rated "
                    "bedroom photos"),
        ("caveat", "predictions, not labels; the models rate how a room looks in photos "
                   "(perceived appearance), not build quality or workmanship, and they "
                   "were trained without a held-out test set"),
    ], columns=["item", "meaning"])

    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        wide.to_excel(xw, sheet_name="by_home", index=False)
        long.to_excel(xw, sheet_name="by_home_room", index=False)
        photos.to_excel(xw, sheet_name="photos", index=False)
        readme.to_excel(xw, sheet_name="readme", index=False)
        for name in ("by_home", "by_home_room", "photos", "readme"):
            ws = xw.book[name]
            for cell in ws[1]:
                cell.font = Font(bold=True)
            ws.freeze_panes = "B2"
            ws.auto_filter.ref = ws.dimensions
            for i in range(1, ws.max_column + 1):
                head = str(ws.cell(row=1, column=i).value)
                ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = \
                    90 if head in ("meaning", "rooms_missing") else \
                    (34 if head in ("image_path", "photo_name") else max(10, min(20, len(head) + 2)))


def main():
    ap = argparse.ArgumentParser(
        description="score listing folders with the trained models into one condition "
                    "level per room per home (every parameter lives in config.py)")
    ap.add_argument("--input", default=None,
                    help=f"folder of <listing_id>/<NN>_<hash>.jpg listings "
                         f"(default config.PREDICT_INPUT_DIR = {config.PREDICT_INPUT_DIR})")
    ap.add_argument("--out", default=None,
                    help=f"output workbook (default <input>/{config.PREDICT_OUTPUT_NAME})")
    ap.add_argument("--checkpoints", default=None,
                    help=f"folder with room.pt + condition_<room>.pt "
                         f"(default config.CHECKPOINT_DIR = {config.CHECKPOINT_DIR})")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override one config.py value for this run, repeatable")
    a = ap.parse_args()
    config.apply_overrides(a.set)

    input_dir = a.input or config.PREDICT_INPUT_DIR
    ckpt_dir = a.checkpoints or config.CHECKPOINT_DIR
    out_path = a.out or os.path.join(input_dir, config.PREDICT_OUTPUT_NAME)

    if not os.path.isdir(input_dir):
        raise SystemExit(f"input folder {input_dir!r} not found")
    if not os.path.isfile(os.path.join(ckpt_dir, "room.pt")):
        raise SystemExit(f"{ckpt_dir}/room.pt not found - run train.py first "
                         f"(or pass --checkpoints)")
    rooms = [r for r in config.CONDITION_ROOMS
             if os.path.isfile(os.path.join(ckpt_dir, f"condition_{r}.pt"))]
    if not rooms:
        raise SystemExit(f"no condition_<room>.pt checkpoints in {ckpt_dir} - run train.py first")

    t0 = time.time()
    photos = scan_input(input_dir)
    if photos.empty:
        raise SystemExit(f"no .jpg files found under {input_dir}/<listing>/")
    print(f"{len(photos)} photos in {photos.property_id.nunique()} listings - scoring...")
    photos = score(photos, ckpt_dir)

    keep = photos["room_conf"] >= config.ROOM_CONF_MIN
    dropped = int((~keep).sum())
    if dropped:
        print(f"  ROOM_CONF_MIN = {config.ROOM_CONF_MIN}: {dropped} low-confidence photos dropped")
    photos = photos[keep].reset_index(drop=True)

    print("self-check against the rules doc:")
    aggregation.self_check()

    long = aggregation.aggregate(photos, cutoff=config.PROB_CUTOFF, rooms=rooms)
    wide = aggregation.pivot(long, photos["property_id"].unique(), rooms)
    write_workbook(out_path, wide, long, photos, rooms, config.PROB_CUTOFF)

    filled = sum(int((wide[f"cond_{r}"] != "").sum()) for r in rooms)
    lv = pd.to_numeric(long["condition"], errors="coerce").dropna().astype(int)
    print(f"\nwritten: {out_path}")
    print(f"  photos scored {len(photos)} | home-room pairs {len(long)} | homes {len(wide)}"
          f" | condition cells filled {filled} of {len(wide) * len(rooms)}")
    for r in rooms:
        sub = long[long["pred_room"] == r]
        if len(sub):
            print(f"  {r:<12} homes {len(sub):4} | with a condition "
                  f"{int((sub.condition != '').sum()):4} | raw mean "
                  f"{pd.to_numeric(sub.condition_raw, errors='coerce').mean():.2f}")
    print(f"  level distribution: {lv.value_counts().sort_index().to_dict()}")
    print(f"  homes missing at least one room: {int((wide['rooms_missing'] != '').sum())}"
          f" of {len(wide)}")
    print(f"  wall time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
