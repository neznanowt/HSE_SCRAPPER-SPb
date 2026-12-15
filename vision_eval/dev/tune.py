# -*- coding: utf-8 -*-
"""
Batch-testing harness for the room and condition models.

    python tune.py --list
    python tune.py --dry-run
    python tune.py --only room --folds 2 --epochs 2 --configs baseline,lr_3e-4
    python tune.py                      # DEFAULT_GRID x (room + 3 condition rooms), 5 folds
    python tune.py --repeats 3          # 3 fold seeds: shows whether a gap beats run-to-run noise
    python tune.py --parity             # proof the custom path matches model_classif.train_model

**Nothing in the existing pipeline is modified or overwritten.** This file imports
`data_prep` and `model_classif` and calls them the way `room.py` / `condition.py` do; it writes
its own checkpoints under `runs/<timestamp>/` and deletes them afterwards, so `checkpoints/`,
`marking/marking.csv`, `predictions.csv` and `bad_images.csv` are never touched.

What it adds around the pipeline:

  grouped K folds      `split_data` is a single 3-way greedy split; a sweep needs every row
                       scored by a model that never saw it, so folds are built here - grouped by
                       `property_id`, stratified by label. The resulting frames go to the real
                       `build_loaders`, so transforms and class weights stay the pipeline's.
  one config per run   a dict of the arguments the pipeline functions already accept (epochs, lr,
                       weight_decay, label_smoothing, batch_size, weight_power) plus extras the
                       pipeline does not expose: augmentation strength, input size, stretch vs
                       centre-crop at eval, a head-only warm-up phase, an ordinal or a regression
                       loss. Runs needing no extras go through `model_classif.train_model`
                       untouched and are marked `path=pipeline`; the rest use `train_custom`
                       below, marked `path=custom`.
  probability vectors  `predict_room.predict_paths` keeps only the argmax, so full softmax
                       matrices are recomputed here: within-one accuracy, QWK, MAE of the expected
                       level, macro-F1, calibration data.

Outputs under `runs/<timestamp>/`:

  leaderboard.csv      one row per (config, task): mean and sd of each metric across folds and
                       repeats (`acc_sd` is the noise band - two configs inside it are a tie)
  folds.csv            the same per fold, plus train/val sizes, best epoch, seconds
  oof_predictions.csv  out-of-fold predictions with `prob_<class>` columns - reuse this to sweep
                       PROB_CUTOFF or fit a calibrator without training again
  run.json             configs, data file, row counts, content hash, wall time

`runs/latest` is rewritten to point at the newest run directory.

Nothing in the pipeline seeds torch, so repeating a config with a different fold seed moves
accuracy by several points on this data - that is what `--repeats` measures, and why single-fold
comparisons of two configs mean nothing here.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms as T

# this file lives in dev/ but the pipeline library is at the repository root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_prep import IMG_SIZE, MEAN, STD, ImageDataset, build_loaders
from model_classif import build_model, train_model

DEFAULT_CSV = "marking/marking.csv"
RUNS_DIR = "runs"
ROOM_TASK = "room"
CONDITION_ROOMS = ["kitchen", "bathroom", "living_room"]
CONDITION_CLASSES = ["1", "2", "3", "4", "5"]

# ---------------------------------------------------------------- configurations
BASE = {
    "name": "baseline", "task": ROOM_TASK,
    "epochs": 15, "lr": 1e-4, "weight_decay": 0.05, "label_smoothing": 0.1,
    "batch_size": 64, "weight_power": 1.0,
    # extras: these defaults reproduce the pipeline exactly, so changing them is what moves a
    # run onto the custom code path
    "img_size": IMG_SIZE, "eval_crop": False,
    "rrc_scale": 0.7, "rotation": 10, "jitter": True, "flip": True,
    "freeze_epochs": 0, "loss": "ce", "ordinal_lambda": 1.0,
}
PIPELINE_ONLY = ("img_size", "eval_crop", "rrc_scale", "rotation", "jitter", "flip",
                 "freeze_epochs", "loss", "ordinal_lambda")

DEFAULT_GRID = [
    {"name": "baseline"},
    {"name": "lr_3e-5", "lr": 3e-5},
    {"name": "lr_3e-4", "lr": 3e-4},
    {"name": "epochs_30", "epochs": 30},
    {"name": "epochs_60", "epochs": 60},
    {"name": "wd_0.01", "weight_decay": 0.01},
    {"name": "wd_0.2", "weight_decay": 0.2},
    {"name": "ls_0", "label_smoothing": 0.0},
    {"name": "ls_0.2", "label_smoothing": 0.2},
    {"name": "weights_none", "weight_power": 0.0},
    {"name": "weights_sqrt", "weight_power": 0.5},
    {"name": "batch_32", "batch_size": 32},
    {"name": "eval_crop", "eval_crop": True},
    {"name": "input_288_crop", "img_size": 288, "eval_crop": True},
    {"name": "aug_strong", "rrc_scale": 0.5, "rotation": 20},
    {"name": "aug_mild", "rrc_scale": 0.85, "rotation": 5, "jitter": False},
    {"name": "freeze5_then_ft", "freeze_epochs": 5, "epochs": 30},
    {"name": "freeze_backbone", "freeze_epochs": 10 ** 6, "epochs": 15},
    {"name": "ordinal", "loss": "ce_ordinal"},
    {"name": "regression", "loss": "mse_expectation"},
]


def make_config(overrides):
    cfg = dict(BASE)
    cfg.update(overrides)
    unknown = sorted(set(cfg) - set(BASE))
    if unknown:
        # a typo'd key would otherwise be carried along and never reach train_model / train_custom,
        # so the config would measure nothing while still printing metrics like any other
        raise SystemExit(f"config {cfg['name']!r}: unknown key(s) {unknown} - "
                         f"valid keys are {sorted(BASE)}")
    if cfg["ordinal_lambda"] != BASE["ordinal_lambda"] and cfg["loss"] != "ce_ordinal":
        # the ordinal term is only added by loss=ce_ordinal; anything else would be a config
        # that changes nothing and still reports a number, which is the worst kind of sweep result
        raise SystemExit(f"config {cfg['name']!r}: ordinal_lambda has an effect only with "
                         f"loss='ce_ordinal' (got loss={cfg['loss']!r}) - drop the key or set the loss")
    custom = any(cfg[k] != BASE[k] for k in PIPELINE_ONLY)
    cfg["path"] = "custom" if custom else "pipeline"
    return cfg


def load_grid(path):
    ns = {"__file__": path}
    exec(compile(open(path, encoding="utf-8").read(), path, "exec"), ns)
    return ns["GRID"]


# ---------------------------------------------------------------- data
def load_table(csv_path):
    """Read the training CSV like data_prep.load_data, without writing bad_images.csv."""
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    missing = {"image_path", "room", "property_id"} - set(df.columns)
    if missing:
        raise SystemExit(f"{csv_path} is missing required columns: {sorted(missing)}")
    if "condition" not in df.columns:
        df["condition"] = ""
    gone = [p for p in df["image_path"].unique() if not os.path.isfile(p)]
    if gone:
        print(f"!!! {len(gone)} image paths do not resolve, dropping them (first: {gone[0]})")
        df = df[~df.image_path.isin(gone)]
    return df.reset_index(drop=True)


def data_hash(df):
    raw = pd.util.hash_pandas_object(df, index=False).values.tobytes()
    return hashlib.sha256(raw).hexdigest()[:12]


def task_name(cfg):
    return ROOM_TASK if cfg["task"] == ROOM_TASK else "condition"


def task_rows(df, cfg):
    """Rows a task trains on, with a `label` column added. `label_col="label"` keeps the
    pipeline functions untouched while letting both tasks share one code path."""
    if cfg["task"] == ROOM_TASK:
        out = df.copy()
        out["label"] = out["room"]
        return out
    room = cfg["task"].split(":", 1)[1]
    sub = df[(df["room"] == room) & (df["condition"].isin(CONDITION_CLASSES))].copy()
    sub["label"] = sub["condition"]
    return sub


def classes_for(cfg, rows):
    """Fixed class list so every fold and every config shares one head layout."""
    if task_name(cfg) == "condition":
        return list(CONDITION_CLASSES)
    return sorted(rows["label"].unique())


def class_levels(classes):
    """Numeric level per class: 1-5 for condition classes, else the class index + 1."""
    try:
        return np.array([float(c) for c in classes])
    except (TypeError, ValueError):
        return np.arange(1, len(classes) + 1, dtype=float)


def make_folds(rows, k, seed):
    """Grouped, label-stratified folds -> list of (train_index, val_index)."""
    rng = np.random.default_rng(seed)
    dominant = rows.groupby("property_id")["label"].agg(lambda s: s.mode().iat[0])
    fold_of = {}
    for _, members in dominant.groupby(dominant.values):
        homes = list(members.index)
        rng.shuffle(homes)
        for i, h in enumerate(homes):
            fold_of[h] = i % k
    vec = rows["property_id"].map(fold_of).to_numpy()
    return [(np.flatnonzero(vec != f), np.flatnonzero(vec == f)) for f in range(k)]


# ---------------------------------------------------------------- loaders
def transforms_for(cfg):
    augs = [T.RandomResizedCrop(cfg["img_size"], scale=(cfg["rrc_scale"], 1.0))]
    if cfg["flip"]:
        augs.append(T.RandomHorizontalFlip())
    if cfg["jitter"]:
        augs.append(T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2))
    if cfg["rotation"]:
        augs.append(T.RandomRotation(cfg["rotation"]))
    augs += [T.ToTensor(), T.Normalize(MEAN, STD)]
    eval_steps = ([T.Resize(cfg["img_size"]), T.CenterCrop(cfg["img_size"])] if cfg["eval_crop"]
                  else [T.Resize((cfg["img_size"], cfg["img_size"]))])
    eval_steps += [T.ToTensor(), T.Normalize(MEAN, STD)]
    return T.Compose(augs), T.Compose(eval_steps)


def class_weights(labels, classes, power):
    lut = {c: i for i, c in enumerate(classes)}
    counts = np.bincount([lut[v] for v in labels], minlength=len(classes)).astype(float)
    w = (counts.sum() / (len(classes) * np.maximum(counts, 1))) ** power
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def build_loaders_cfg(cfg, train_df, val_df, classes, eval_tf=None):
    """The pipeline's build_loaders when settings match, a local equivalent when they do not."""
    if cfg["path"] == "pipeline":
        # build_loaders unpacks three frames and calls len() on each, so the unused test split is
        # an empty frame - exactly what room.py gets from split_data(..., test=0)
        empty = train_df.iloc[0:0]
        return build_loaders((train_df, val_df, empty), label_col="label", classes=classes,
                             batch_size=cfg["batch_size"], workers=0,
                             weight_power=cfg["weight_power"])
    train_tf, own_eval = transforms_for(cfg)
    eval_tf = eval_tf or own_eval
    lut = {c: i for i, c in enumerate(classes)}
    pin = torch.cuda.is_available()

    def part(df, tf, shuffle):
        if df is None or len(df) == 0:
            return None
        return DataLoader(ImageDataset(df, lut, tf, "label"), batch_size=cfg["batch_size"],
                          shuffle=shuffle, num_workers=0, pin_memory=pin)

    return {"train": part(train_df, train_tf, True), "val": part(val_df, eval_tf, False),
            "test": None,
            "class_weights": class_weights(train_df["label"], classes, cfg["weight_power"]),
            "classes": classes}


# ---------------------------------------------------------------- training
def expectation(logits, levels):
    return (torch.softmax(logits, dim=1) * levels).sum(dim=1)


def loss_for(cfg, model, x, y, ce, levels):
    if cfg["loss"] == "mse_expectation":
        return nn.functional.mse_loss(expectation(model(x), levels), levels[y])
    out = model(x)
    if cfg["loss"] == "ce_ordinal":
        ce_part = ce(out, y)
        ord_part = nn.functional.mse_loss(expectation(out, levels), levels[y])
        return ce_part + cfg["ordinal_lambda"] * ord_part
    return ce(out, y)


def val_loss(cfg, model, loader, ce, levels, device):
    if loader is None:
        return float("inf")
    model.eval()
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            batch = len(y)
            l = loss_for(cfg, model, x, y, ce, levels)
            tot += float(l) * batch
            cnt += batch
    return tot / max(cnt, 1)


def train_custom(cfg, data, device):
    """model_classif.train_model plus the extras it does not expose: head-only warm-up,
    ordinal / regression losses, configurable input size and augmentation."""
    classes = data["classes"]
    levels = torch.tensor(class_levels(classes), device=device)
    model = build_model(len(classes)).to(device)
    for p in model.features.parameters():
        p.requires_grad_(cfg["freeze_epochs"] == 0)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    ce = nn.CrossEntropyLoss(weight=data["class_weights"].to(device),
                             label_smoothing=cfg["label_smoothing"])
    best, best_epoch, state, curve = float("inf"), 0, None, []
    for epoch in range(1, cfg["epochs"] + 1):
        if cfg["freeze_epochs"] and epoch == cfg["freeze_epochs"] + 1:
            for p in model.features.parameters():
                p.requires_grad_(True)
            opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                    weight_decay=cfg["weight_decay"])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(cfg["epochs"] - epoch + 1, 1))
        model.train()
        for x, y in data["train"]:
            loss = loss_for(cfg, model, x.to(device), y.to(device), ce, levels)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        vl = val_loss(cfg, model, data["val"], ce, levels, device)
        curve.append((epoch, round(vl, 4)))
        if vl < best:
            best, best_epoch = vl, epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if state is not None:
        model.load_state_dict(state)
    model.eval()
    return model, {"best_val_loss": best, "best_epoch": best_epoch}


# ---------------------------------------------------------------- inference and metrics
def predict_matrix(model, paths, classes, eval_tf, device, batch=64):
    """Full softmax matrix; predict_room.predict_paths keeps only the maximum."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            xs = torch.stack([eval_tf(Image.open(p).convert("RGB"))
                              for p in paths[i:i + batch]]).to(device)
            out.append(torch.softmax(model(xs), dim=1).cpu().numpy())
    return np.vstack(out) if out else np.zeros((0, len(classes)))


def metrics_room(probs, classes, y_true):
    pred = np.array([classes[i] for i in probs.argmax(axis=1)])
    f1, rec = [], []
    for c in classes:
        tp = int(((pred == c) & (y_true == c)).sum())
        fp = int(((pred == c) & (y_true != c)).sum())
        fn = int(((pred != c) & (y_true == c)).sum())
        f1.append(0.0 if tp + fp == 0 else 2 * tp / (2 * tp + fp + fn))
        rec.append(np.nan if tp + fn == 0 else tp / (tp + fn))
    return {"acc": float((pred == y_true).mean()), "macro_f1": float(np.mean(f1)),
            "bal_acc": float(np.nanmean(rec)),
            # collapse guard: 1.0 means the model predicts a single class every time
            "mode_share": float(pd.Series(pred).value_counts(normalize=True).iloc[0])
                if len(pred) else float("nan"),
            "n_classes_pred": int(len(set(pred.tolist())))}


def metrics_condition(probs, y_true):
    levels = class_levels(list("12345"))
    y = np.array([float(v) for v in y_true])
    pred = probs.argmax(axis=1) + 1
    exp = (probs * levels[:probs.shape[1]]).sum(axis=1)
    d = np.abs(pred - y)
    return {"acc": float((pred == y).mean()), "within1": float((d <= 1).mean()),
            "mae_expected": float(np.abs(exp - y).mean()),
            "bias": float((pred - y).mean()), "spread": float(exp.std()),
            "qwk": qwk(pred, y), "spearman": spearman(exp, y)}


def qwk(pred, y):
    k = int(max(pred.max(), y.max()))
    w = np.subtract.outer(np.arange(1, k + 1), np.arange(1, k + 1)).astype(float) ** 2
    hist = np.zeros((k, k))
    for p, t in zip(pred.astype(int), y.astype(int)):
        hist[t - 1, p - 1] += 1
    denom = (w * np.outer(hist.sum(1), hist.sum(0)) / hist.sum()).sum()
    return float("nan") if denom == 0 else float(1 - (w * hist).sum() / denom)


def spearman(a, b):
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float("nan") if ra.std() == 0 or rb.std() == 0 else float(np.corrcoef(ra, rb)[0, 1])


# ---------------------------------------------------------------- one experiment
def run_fold(cfg, rows, folds, f, classes, device, workdir):
    tr_idx, va_idx = folds[f]
    train_df = rows.iloc[tr_idx].reset_index(drop=True)
    val_df = rows.iloc[va_idx].reset_index(drop=True)
    _, eval_tf = transforms_for(cfg)
    data = build_loaders_cfg(cfg, train_df, val_df, classes, eval_tf)

    if cfg["path"] == "pipeline":
        model = train_model(data, os.path.join(workdir, f"ckpt_f{f}.pt"), epochs=cfg["epochs"],
                            lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                            label_smoothing=cfg["label_smoothing"])
        model.eval()
        info = {"best_epoch": ""}
    else:
        model, info = train_custom(cfg, data, device)

    y = val_df["label"].to_numpy()
    probs = predict_matrix(model, val_df["image_path"].tolist(), classes, eval_tf, device)
    m = (metrics_condition(probs, y) if task_name(cfg) == "condition"
         else metrics_room(probs, classes, y))

    pred = pd.DataFrame({"exp": cfg["name"], "task": cfg["task"], "path": cfg["path"], "fold": f,
                         "image_path": val_df["image_path"], "property_id": val_df["property_id"],
                         "room": val_df["room"], "condition": val_df["condition"],
                         "label": y, "pred": [classes[i] for i in probs.argmax(axis=1)],
                         "conf": probs.max(axis=1).round(4),
                         "expected": (probs * class_levels(classes)).sum(axis=1).round(4)})
    for i, c in enumerate(classes):
        pred[f"prob_{c}"] = probs[:, i].round(4)

    del model, data
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return m, pred, {**info, "n_train": len(train_df), "n_val": len(val_df)}


def run_experiment(cfg, df, folds_cache, device, out_dir):
    rows = task_rows(df, cfg)
    if len(rows) < 10:
        print(f"  {cfg['name']:<18} {cfg['task']:<18} only {len(rows)} rows, skipped")
        return [], pd.DataFrame()
    folds = folds_cache.get(cfg["task"])
    if folds is None:
        raise RuntimeError(f"no folds prepared for {cfg['task']}")
    classes = classes_for(cfg, rows)
    exp_dir = os.path.join(out_dir, f"{cfg['name']}__{cfg['task'].replace(':', '_')}")
    os.makedirs(exp_dir, exist_ok=True)
    recs, preds = [], []
    try:
        for f in range(len(folds)):
            t0 = time.time()
            m, pred, info = run_fold(cfg, rows, folds, f, classes, device, exp_dir)
            rec = {"exp": cfg["name"], "task": cfg["task"], "path": cfg["path"], "fold": f,
                   "seconds": round(time.time() - t0, 1), **info}
            recs.append(dict(rec, **m))
            print("  {name:<18} {task:<18} fold {f}  {line}".format(
                name=cfg["name"], task=cfg["task"], f=f,
                line=" ".join(f"{k}={v:.3f}" for k, v in m.items())))
            preds.append(pred)
    finally:
        # an interrupted fold must not leave ~111 MB of sweep checkpoints behind
        shutil.rmtree(exp_dir, ignore_errors=True)
    return recs, pd.concat(preds, ignore_index=True)


def summarise(fold_rows):
    fr = pd.DataFrame(fold_rows)
    if fr.empty:
        return fr
    num = [c for c in fr.columns
           if pd.api.types.is_numeric_dtype(fr[c]) and c not in ("fold", "repeat", "n_train", "n_val")]
    g = fr.groupby(["exp", "task", "path"], sort=False)
    mean = g[num].mean().round(4)
    sd = g[num].std().round(4).add_suffix("_sd")
    out = mean.join(sd).join(g.size().rename("runs")).reset_index()
    score = "acc" if "acc" in out.columns else num[0]
    return out.sort_values(["task", score], ascending=[True, False]).reset_index(drop=True)


# ---------------------------------------------------------------- main
def build_folds(df, tasks, k, seed):
    """Fold assignment per task, or None for tasks too small to split."""
    folds = {}
    for t in tasks:
        rows = task_rows(df, make_config({"task": t}))
        if len(rows) < k:
            print(f"  !! {t}: {len(rows)} rows < {k} folds, task skipped")
            continue
        folds[t] = make_folds(rows, k, seed)
    return folds


def main():
    ap = argparse.ArgumentParser(
        description="sweep training parameters; the existing pipeline is imported, never modified")
    ap.add_argument("--csv", default=DEFAULT_CSV, help=f"training CSV (default {DEFAULT_CSV})")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=1,
                    help="run the whole grid N times with different fold seeds; the pipeline "
                         "seeds nothing inside the model, so this is the only honest noise estimate")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", action="append", default=[], metavar="TASK",
                    help="room / condition:kitchen / condition:bathroom / condition:living_room;"
                         " repeatable. Default: all four")
    ap.add_argument("--configs", default="", help="grid indexes or names, comma separated")
    ap.add_argument("--batch", default="", metavar="SIZES",
                    help="cross-product grid over batch sizes, e.g. '32,64,128' (replaces the grid)")
    ap.add_argument("--power", default="", metavar="VALUES",
                    help="with --batch: class-weight powers, e.g. '0,0.5,1' "
                         "(weight_power=0 means no class weighting at all)")
    ap.add_argument("--only-power", default="", metavar="VALUES",
                    help="sweep weight_power alone: '0,0.5,1'")
    ap.add_argument("--epochs", type=int, default=0, help="override epochs (quick smoke test)")
    ap.add_argument("--grid-file", default="", help="python file defining GRID = [...]")
    ap.add_argument("--out", default="", help="output directory (default runs/<timestamp>)")
    ap.add_argument("--list", action="store_true", help="print the grid and exit")
    ap.add_argument("--dry-run", action="store_true", help="print data sizes and the plan, train nothing")
    ap.add_argument("--parity", action="store_true", help="pipeline path vs custom path, same settings")
    a = ap.parse_args()

    grid = load_grid(a.grid_file) if a.grid_file else DEFAULT_GRID

    # --batch/--power build a cross-product grid on the fly, which is the common case
    if a.batch or a.power or a.only_power:
        if a.power and a.only_power:
            raise SystemExit("--power and --only-power are mutually exclusive: --power sweeps the "
                             "batch x power cross-product, --only-power sweeps weight_power alone")
        powers = [float(v) for v in (a.power or a.only_power or "1.0").split(",") if v.strip()]
        sizes = [int(v) for v in a.batch.split(",") if v.strip()] or [BASE["batch_size"]]
        grid = [{"name": f"b{b}_p{p:g}", "batch_size": b, "weight_power": p}
                for b in sizes for p in powers]
        if a.only_power:
            # sweep the power alone, but keep an explicit --batch if one was given
            grid = [dict({"name": f"p{p:g}", "weight_power": p},
                         **({"batch_size": sizes[0]} if a.batch else {})) for p in powers]
        print("generated grid: " + ", ".join(g["name"] for g in grid))

    if a.list:
        print("name                 changed from BASE")
        for i, g in enumerate(grid):
            cfg = make_config(g)
            diff = {k: cfg[k] for k in BASE if k != "name" and cfg[k] != BASE[k]}
            print(f"{i:3} {cfg['name']:<18} path={cfg['path']:<8} {diff}")
        return

    df = load_table(a.csv)
    tasks = a.only or [ROOM_TASK] + [f"condition:{r}" for r in CONDITION_ROOMS]
    unknown = [t for t in tasks if t != ROOM_TASK and not t.startswith("condition:")]
    if unknown:
        raise SystemExit(f"unknown task(s): {unknown}; use 'room' or 'condition:<room>'")

    sel = [s.strip() for s in a.configs.split(",") if s.strip()]
    if sel:
        by_name = {g.get("name", str(i)): i for i, g in enumerate(grid)}
        picked = []
        for s in sel:
            picked.append(grid[int(s)] if s.lstrip("-").isdigit() else grid[by_name[s]])
        grid = picked

    print(f"data {a.csv}: {len(df)} rows, {df.property_id.nunique()} homes, "
          f"hash {data_hash(df)}, device "
          f"{'cuda' if torch.cuda.is_available() else 'cpu'}")
    counts = {}
    for t in tasks:
        rows = task_rows(df, make_config({"task": t}))
        counts[t] = {"rows": int(len(rows)),
                     "labels": {k: int(v) for k, v in rows.label.value_counts().items()}}
        print(f"  {t:<18} {len(rows):4} rows  {counts[t]['labels']}")
    # only tasks that can actually be folded are planned, so the count matches what runs
    runnable = [t for t in tasks if len(task_rows(df, make_config({"task": t}))) >= a.folds]
    runs = len(grid) * len(runnable) * a.folds * max(1, a.repeats)
    if a.dry_run:
        skipped = [t for t in tasks if t not in runnable]
        print(f"plan: {len(grid)} configs x {len(runnable)} tasks x {a.folds} folds"
              f" x {max(1, a.repeats)} repeats = {runs} runs  "
              f"(~{runs * 20 / 60:.0f} min at ~20 s/run) -> {RUNS_DIR}/   checkpoints/ untouched")
        if skipped:
            print(f"  tasks skipped (fewer rows than --folds {a.folds}): {skipped}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = a.out or os.path.join(RUNS_DIR, time.strftime("%Y%m%d-%H%M%S"))
    if os.path.abspath(out_dir) == os.path.abspath(os.path.join(RUNS_DIR, "latest")):
        raise SystemExit("--out runs/latest would make the run copy a directory into itself; "
                         "runs/latest is rewritten automatically after every run")
    os.makedirs(out_dir, exist_ok=True)
    folds = build_folds(df, tasks, a.folds, a.seed)
    if not folds:
        raise SystemExit("nothing to run - every task is smaller than --folds")

    if a.parity:
        parity(df, folds, device, out_dir, a.epochs or 3)
        return

    cfgs = []
    for g in grid:
        for t in folds:
            cfg = make_config(dict(g, task=t))
            if a.epochs:
                cfg["epochs"] = a.epochs
            cfgs.append(cfg)

    t0 = time.time()
    all_recs, all_pred = [], []
    for rep in range(max(1, a.repeats)):
        if rep:
            folds = build_folds(df, tasks, a.folds, a.seed + 1000 * rep)
        for cfg in cfgs:
            recs, pred = run_experiment(cfg, df, folds, device, out_dir)
            for r in recs:
                r["repeat"] = rep
            if not pred.empty:
                pred.insert(0, "repeat", rep)
                all_pred.append(pred)
            all_recs += recs

    lead = summarise(all_recs)
    pd.DataFrame(all_recs).to_csv(os.path.join(out_dir, "folds.csv"), index=False)
    lead.to_csv(os.path.join(out_dir, "leaderboard.csv"), index=False)
    if all_pred:
        pd.concat(all_pred, ignore_index=True).to_csv(
            os.path.join(out_dir, "oof_predictions.csv"), index=False)
    json.dump({"csv": a.csv, "hash": data_hash(df), "rows": int(len(df)), "folds": a.folds,
               "repeats": a.repeats, "seed": a.seed, "tasks": list(folds), "sizes": counts,
               "configs": [{k: v for k, v in c.items() if k != "path"} for c in cfgs],
               "seconds": round(time.time() - t0, 1)},
              open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8"), indent=2)
    latest = os.path.join(RUNS_DIR, "latest")
    if os.path.isdir(latest):
        shutil.rmtree(latest)
    shutil.copytree(out_dir, latest)

    print(f"\n{len(cfgs)} configs, {len(all_recs)} fold-runs "
          f"({max(1, a.repeats)} repeat x {a.folds} folds), {time.time() - t0:.0f}s -> {out_dir}")
    show = [c for c in ("task", "exp", "path", "acc", "acc_sd", "runs", "macro_f1", "bal_acc",
                        "mode_share", "within1", "mae_expected", "qwk", "bias", "spread")
            if c in lead.columns]
    print(lead[show].to_string(index=False))


def parity(df, folds, device, out_dir, epochs):
    """Same settings through model_classif.train_model and through train_custom."""
    print("parity: pipeline path vs custom path, identical settings")
    for path_kind in ("pipeline", "custom"):
        cfg = make_config({"name": f"parity_{path_kind}", "task": ROOM_TASK, "epochs": epochs})
        if path_kind == "custom":
            cfg["flip"] = True               # keep transforms identical...
            cfg["jitter"] = True
            cfg["path"] = "custom"          # ...but force the local loop
        recs, _ = run_experiment(cfg, df, folds, device, out_dir)
        m = pd.DataFrame(recs).mean(numeric_only=True)
        print(f"  {path_kind:<9} " + "  ".join(f"{k}={m[k]:.3f}"
                                              for k in ("acc", "macro_f1", "bal_acc") if k in m))


if __name__ == "__main__":
    main()
