# -*- coding: utf-8 -*-
"""
train.py - entry point 1: a labelled folder in, trained models + statistics out.

    python train.py                              # config.py defaults
    python train.py --data my_listings           # any folder with marking.csv + images/
    python train.py --only condition:kitchen     # retrain a single model
    python train.py --set CONDITION_EPOCHS=40    # override one parameter for this run
    python train.py --force                      # replace existing checkpoints

Reads every parameter from config.py; --set KEY=VALUE overrides individual values
for this run. Trains the room classifier plus one condition model per rated room
found in the CSV, writes the checkpoints and one statistics workbook next to them
(with every epoch of every model and the epoch each checkpoint was taken from).

Refuses to run when the checkpoint folder already holds models this run would
overwrite, unless --force - a retrain overwrites in place, so back the old
generation up first. --only room / --only condition:<room> train a selection;
everything else in the folder is left untouched.
"""

import argparse
import hashlib
import os
import time

import pandas as pd

import config
from data_prep import load_data, split_data, build_loaders
from model_classif import train_model

CANONICAL_ROOMS = {"kitchen", "bathroom", "living_room", "bedroom", "other"}


def validate(df, csv_path):
    """The TRAINING_DATA.md contract, enforced before any GPU time is spent."""
    missing = {"image_path", "room", "condition", "property_id"} - set(df.columns)
    if missing:
        raise SystemExit(f"{csv_path} is missing required columns: {sorted(missing)}")
    unknown = sorted(set(df["room"]) - CANONICAL_ROOMS)
    if unknown:
        raise SystemExit(
            f"{csv_path} has room values outside the vocabulary {sorted(CANONICAL_ROOMS)}: "
            f"{unknown}. Classes are learned from the file, so a new spelling invents a "
            f"new class - fix the labels (see TRAINING_DATA.md).")
    if (df["property_id"] == "").any():
        n = int((df["property_id"] == "").sum())
        raise SystemExit(f"{csv_path} has {n} row(s) with an empty property_id - "
                         f"every photo must belong to a home.")


def csv_fingerprint(csv_path):
    h = hashlib.md5(open(csv_path, "rb").read()).hexdigest()
    return f"{os.path.basename(csv_path)} md5 {h[:12]}"


def train_room(df, ckpt_dir):
    splits = split_data(df, label_col="room", group_col="property_id",
                        train=config.SPLIT_TRAIN, val=config.SPLIT_VAL,
                        test=config.SPLIT_TEST, seed=config.SPLIT_SEED)
    data = build_loaders(splits, label_col="room",
                         batch_size=config.ROOM_BATCH, workers=config.ROOM_WORKERS,
                         weight_power=config.ROOM_WEIGHT_POWER)
    path = os.path.join(ckpt_dir, "room.pt")
    hist = []
    train_model(data, path, epochs=config.ROOM_EPOCHS, lr=config.ROOM_LR,
                weight_decay=config.WEIGHT_DECAY,
                label_smoothing=config.LABEL_SMOOTHING, history=hist)
    return {"name": "room", "sheet": "room", "task": "room type (4+ classes)",
            "rows": len(df), "classes": data["classes"], "hist": hist, "ckpt": path,
            "epochs": config.ROOM_EPOCHS, "lr": config.ROOM_LR,
            "batch": config.ROOM_BATCH, "weight_power": config.ROOM_WEIGHT_POWER}


def train_condition(df, room, ckpt_dir):
    sub = df[df["room"] == room]
    rated = sub[sub["condition"].isin(config.CONDITION_CLASSES)]

    # M3-style guard: a blank or malformed condition on a room we are about to train
    # stops training with the offending rows named, instead of KeyError: '' deep inside.
    bad = sub[~sub["condition"].isin(config.CONDITION_CLASSES)]
    if len(bad):
        shown = bad[["image_path", "room", "condition"]].head(20).to_string(index=False)
        raise SystemExit(
            f"{len(bad)} of {len(sub)} {room} rows have an empty or invalid condition "
            f"(allowed: {config.CONDITION_CLASSES}). Fill or remove them in the training "
            f"CSV, e.g.:\n{shown}")

    group = "property_id" if config.CONDITION_GROUP_BY_PROPERTY else None
    splits = split_data(rated, label_col="condition", group_col=group,
                        train=config.SPLIT_TRAIN, val=config.SPLIT_VAL,
                        test=config.SPLIT_TEST, seed=config.SPLIT_SEED)
    data = build_loaders(splits, label_col="condition", classes=config.CONDITION_CLASSES,
                         batch_size=config.CONDITION_BATCH, workers=config.CONDITION_WORKERS,
                         weight_power=config.CONDITION_WEIGHT_POWER)
    path = os.path.join(ckpt_dir, f"condition_{room}.pt")
    hist = []
    train_model(data, path, epochs=config.CONDITION_EPOCHS, lr=config.CONDITION_LR,
                weight_decay=config.WEIGHT_DECAY,
                label_smoothing=config.LABEL_SMOOTHING, history=hist)
    return {"name": f"condition_{room}", "sheet": f"condition_{room}"[:31],
            "task": f"condition 1-5 for {room}", "rows": len(rated),
            "classes": config.CONDITION_CLASSES, "hist": hist, "ckpt": path,
            "epochs": config.CONDITION_EPOCHS, "lr": config.CONDITION_LR,
            "batch": config.CONDITION_BATCH, "weight_power": config.CONDITION_WEIGHT_POWER}


def write_stats(path, models, df, csv_path, elapsed):
    """One workbook: summary + one sheet per model (every epoch, chosen flagged) + readme."""
    from openpyxl.styles import Font, PatternFill

    summary = pd.DataFrame([{
        "model": m["name"], "task": m["task"], "rows": m["rows"],
        "classes": ", ".join(m["classes"]), "epochs": m["epochs"], "lr": m["lr"],
        "batch": m["batch"], "weight_power": m["weight_power"],
        "checkpoint": m["ckpt"],
        "chosen_epoch": next((h["epoch"] for h in m["hist"] if h["chosen"]), ""),
        "chosen_val_loss": next((h["val_loss"] for h in m["hist"] if h["chosen"]), ""),
    } for m in models])

    readme = pd.DataFrame([
        ("what this is", "per-epoch training statistics produced by train.py; the chosen "
                         "row of each model sheet is the epoch whose weights became the "
                         "checkpoint (lowest validation loss, or training loss when a "
                         "split has no validation part)"),
        ("data", f"{csv_fingerprint(csv_path)}: {len(df)} photos, "
                 f"{df.property_id.nunique()} homes"),
        ("split", f"train {config.SPLIT_TRAIN} / val {config.SPLIT_VAL} / "
                  f"test {config.SPLIT_TEST}, seed {config.SPLIT_SEED}"
                  + ("; condition models split by photo, not by home (config.CONDITION_"
                     "GROUP_BY_PROPERTY = False)" if not config.CONDITION_GROUP_BY_PROPERTY else "")),
        ("generated", time.strftime("%Y-%m-%d %H:%M:%S")),
        ("wall time", f"{elapsed:.0f} s"),
        ("scope", "this workbook describes only the models trained by the run that wrote "
                  "it; a later --only run replaces it with its own models' stats"),
        ("caveat", "these are training/validation numbers on the labelled set; there is "
                   "no held-out test set (config.SPLIT_TEST = 0), so treat them as "
                   "indicative, not as generalisation"),
    ], columns=["item", "meaning"])

    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        summary.to_excel(xw, sheet_name="summary", index=False)
        for m in models:
            pd.DataFrame(m["hist"]).to_excel(xw, sheet_name=m["sheet"], index=False)
        readme.to_excel(xw, sheet_name="readme", index=False)

        green = PatternFill("solid", fgColor="C6EFCE")
        for ws in xw.book.worksheets:
            for cell in ws[1]:
                cell.font = Font(bold=True)
            ws.freeze_panes = "A2"
            for i in range(1, ws.max_column + 1):
                head = str(ws.cell(row=1, column=i).value)
                ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = \
                    90 if head in ("meaning", "task", "classes") else max(10, min(22, len(head) + 3))
        for m in models:                      # highlight the chosen epoch row
            ws = xw.book[m["sheet"]]
            cols = {str(c.value): i for i, c in enumerate(ws[1], start=1)}
            if "chosen" in cols:
                for row in range(2, ws.max_row + 1):
                    if ws.cell(row=row, column=cols["chosen"]).value is True:
                        for c in range(1, ws.max_column + 1):
                            ws.cell(row=row, column=c).fill = green


def main():
    ap = argparse.ArgumentParser(
        description="train the room + condition models from a labelled folder "
                    "(every parameter lives in config.py)")
    ap.add_argument("--data", default=None,
                    help=f"training folder with {config.TRAINING_CSV} + images/ "
                         f"(default config.DATA_DIR = {config.DATA_DIR})")
    ap.add_argument("--checkpoints", default=None,
                    help=f"output folder for .pt files (default {config.CHECKPOINT_DIR})")
    ap.add_argument("--stats", default=None,
                    help=f"statistics workbook (default <checkpoints>/{config.STATS_XLSX} - "
                         f"the stats live with the models they describe)")
    ap.add_argument("--force", action="store_true",
                    help="overwrite checkpoints that already exist")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override one config.py value for this run, repeatable")
    ap.add_argument("--only", action="append", default=[], metavar="TASK",
                    help="train only these models, repeatable: 'room' and/or "
                         "'condition:kitchen', 'condition:bathroom', ...; "
                         "default trains everything that qualifies")
    a = ap.parse_args()
    config.apply_overrides(a.set)

    data_dir = a.data or config.DATA_DIR
    ckpt_dir = a.checkpoints or config.CHECKPOINT_DIR
    stats_path = a.stats or os.path.join(ckpt_dir, config.STATS_XLSX)

    # --only selects which models to train; empty = everything that qualifies
    valid_tasks = {"room"} | {f"condition:{r}" for r in config.CONDITION_ROOMS}
    only = []
    for t in a.only:
        if t not in valid_tasks:
            raise SystemExit(f"unknown --only task {t!r}; valid tasks: {sorted(valid_tasks)}")
        if t not in only:
            only.append(t)
    planned = (["room"] if not only or "room" in only else []) + \
              [f"condition:{r}" for r in config.CONDITION_ROOMS
               if not only or f"condition:{r}" in only]

    # overwrite guard: only the files this run would actually write are checked
    targets = [os.path.join(ckpt_dir, "room.pt" if t == "room"
                            else f"condition_{t.split(':', 1)[1]}.pt") for t in planned]
    existing = sorted({os.path.basename(t) for t in targets if os.path.isfile(t)})
    if existing and not a.force:
        raise SystemExit(
            f"{ckpt_dir} already holds {len(existing)} of the model(s) this run would "
            f"write: {', '.join(existing)}.\n"
            f"A retrain overwrites them in place and the old generation is gone unless "
            f"backed up - copy them somewhere safe first, or re-run with --force.")

    csv_path = os.path.join(data_dir, config.TRAINING_CSV)
    if not os.path.isfile(csv_path):
        raise SystemExit(
            f"{csv_path} not found: the training folder needs a {config.TRAINING_CSV} with "
            f"columns image_path, room, condition, property_id next to its images/ "
            f"(see TRAINING_DATA.md), or pass --data.")

    t0 = time.time()
    df = load_data(csv_path)          # also verifies every image path exists and decodes
    validate(df, csv_path)
    print(f"data: {len(df)} photos, {df.property_id.nunique()} homes  ({csv_fingerprint(csv_path)})")
    print(f"rooms: {df.room.value_counts().to_dict()}")

    os.makedirs(ckpt_dir, exist_ok=True)
    models = []
    for t in planned:
        if t == "room":
            models.append(train_room(df, ckpt_dir))
            continue
        room = t.split(":", 1)[1]
        sub = df[df["room"] == room]
        rated = sub[sub["condition"].isin(config.CONDITION_CLASSES)]
        if len(rated) < config.CONDITION_MIN_PHOTOS:
            print(f"condition:{room:<12} {len(rated)} rated rows < "
                  f"{config.CONDITION_MIN_PHOTOS}, skipped (no model written)")
            continue
        models.append(train_condition(df, room, ckpt_dir))

    if not models:
        raise SystemExit("nothing trained: every selected model was skipped "
                         "(see the notes above)")

    for room in sorted(set(df["room"]) - set(config.CONDITION_ROOMS) - {"other"}):
        print(f"note: room '{room}' is in the data but not in config.CONDITION_ROOMS - "
              f"no condition model for it")
    if "other" in set(df["room"]):
        print("note: 'other' (corridor, exterior, floor plan) is not rateable - no condition model")

    elapsed = time.time() - t0
    write_stats(stats_path, models, df, csv_path, elapsed)

    print(f"\ntrained {len(models)} model(s) in {elapsed:.0f} s -> {ckpt_dir}")
    print(f"statistics: {stats_path} (one sheet per model, chosen epoch flagged)")
    for m in models:
        ch = next((h for h in m["hist"] if h["chosen"]), None)
        print(f"  {m['name']:<20} {m['rows']:4} rows  checkpoint = epoch "
              f"{ch['epoch'] if ch else '?'}/{m['epochs']}")


if __name__ == "__main__":
    main()
