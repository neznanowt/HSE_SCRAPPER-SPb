# -*- coding: utf-8 -*-
"""
inference.py - shared inference library for the shipped pipeline.

Extracted from predict_room.py (load / predict) and marking/aggregate_condition.py
(the full-softmax helper). Used by predict.py. Read-only with respect to checkpoints:
models are loaded here, never written.

The evaluation transform (resize to 224x224 + ImageNet normalisation) must stay
identical to the one used during training - both live in data_prep.py / this file
with the same constants.
"""

import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T

from model_classif import build_model

IMG_SIZE = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
EVAL_TF = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PathDataset(Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return EVAL_TF(Image.open(self.paths[i]).convert("RGB"))


def load_trained(path):
    """(model in eval mode, class list) from a checkpoint; classes travel inside it."""
    ckpt = torch.load(path, map_location=DEVICE)
    model = build_model(len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(DEVICE).eval(), ckpt["classes"]


def predict_paths(model, classes, paths, batch_size=64, workers=0):
    """Argmax labels + their confidence per photo."""
    loader = DataLoader(PathDataset(paths), batch_size=batch_size, num_workers=workers)
    labels, confs = [], []
    with torch.no_grad():
        for x in loader:
            probs = torch.softmax(model(x.to(DEVICE)), dim=1)
            conf, idx = probs.max(dim=1)
            labels += [classes[i] for i in idx.tolist()]
            confs += conf.tolist()
    return labels, confs


def softmax_probs(model, classes, paths, batch_size=64, workers=0):
    """Full softmax matrix (n_photos x n_classes); predict_paths keeps only the max."""
    loader = DataLoader(PathDataset(paths), batch_size=batch_size, num_workers=workers)
    model.eval()
    out = []
    with torch.no_grad():
        for x in loader:
            out.append(torch.softmax(model(x.to(DEVICE)), dim=1).cpu().numpy())
    return np.vstack(out) if out else np.zeros((0, len(classes)))


def predict_csv(csv_path, out_path, room_ckpt="checkpoints/room.pt", condition_dir="checkpoints"):
    """Score a CSV whose only required column is `image_path`; extra columns pass through.

    Applies the room model, then the condition model for each predicted room (empty where
    no checkpoint exists). Kept for ad-hoc scoring of arbitrary path lists; the shipped
    batch workflow is predict.py, which adds the home-level aggregation on top.
    """
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    paths = df["image_path"]

    room_model, room_classes = load_trained(room_ckpt)
    df["pred_room"], df["room_conf"] = predict_paths(room_model, room_classes, paths)

    df["pred_condition"], df["condition_conf"] = None, None
    for room in sorted(df["pred_room"].unique()):
        ckpt = os.path.join(condition_dir, f"condition_{room}.pt")
        if not os.path.isfile(ckpt):
            continue
        model, classes = load_trained(ckpt)
        mask = df["pred_room"] == room
        labels, confs = predict_paths(model, classes, df.loc[mask, "image_path"])
        df.loc[mask, "pred_condition"] = [int(c) for c in labels]
        df.loc[mask, "condition_conf"] = confs

    df.to_csv(out_path, index=False)
    return df
