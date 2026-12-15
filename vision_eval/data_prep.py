import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from torchvision import transforms as T

IMG_SIZE = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

def check_image(path):
    if not os.path.isfile(path):
        return "missing"
    try:
        with Image.open(path) as im:
            im.verify()            # quick integrity check
        with Image.open(path) as im:
            im.load()              # fully decode the pixels
        return "ok"
    except Exception:
        return "corrupt"


def check_images(df, workers=8, report="bad_images.csv"):
    """
    checks if images exists and can be opened
    """
    with ThreadPoolExecutor(workers) as ex:
        status = pd.Series(list(ex.map(check_image, df["image_path"])), index=df.index)
    print(status.value_counts().to_string())

    bad = df[status != "ok"]
    if len(bad):
        bad.assign(status=status[status != "ok"]).to_csv(report, index=False)
        raise ValueError(f"{len(bad)} of {len(df)} images are missing or corrupt. "
                         f"Full list saved to {report}")
    return df

def load_data(csv_path) -> pd.DataFrame:
    """
    loads data from csv to DF does not load images just links
    image_root: folder that relative image paths in the CSV are relative to
    """
    df = pd.read_csv(
        csv_path,
        header=0,
        dtype=str,
        keep_default_na=False,
    )
    check_images(df)
    return df

def split_data(
        df,
        label_col="room",
        group_col="property_id",
        train=0.70,
        val=0.15,
        test=0.15,
        seed=42
):
    """
    splits data in train,validation and test sets. Divides by flats not by photos.
    """
    # Block 1: inputs
    ratios = pd.Series({"train": train, "val": val, "test": test}, dtype=float)
    assert (ratios >= 0).all() and ratios.sum() > 0 and ratios["train"] > 0
    ratios = ratios / ratios.sum()
    rng = np.random.default_rng(seed)
    df = df.reset_index(drop=True)

    # Block 2: counts table (rows = groups, columns = room names)
    group = df[group_col] if group_col else pd.Series(df.index, name="photo")
    counts = pd.crosstab(group, df[label_col])

    # Block 3: order and targets
    order = (counts.assign(size=counts.sum(axis=1), tie=rng.random(len(counts)))
                   .sort_values(["size", "tie"], ascending=[False, True]).index)
    target = pd.DataFrame(np.outer(ratios, counts.sum()), index=["train", "val", "test"], columns=counts.columns)
    got = target * 0
    part_of = {}

    # Block 4: assign each group to the part that needs it most
    for g in order:
        need = target - got
        score = (need * counts.loc[g]).sum(axis=1) / target.sum(axis=1).clip(lower=1e-12)
        score[ratios == 0] = -np.inf
        best = (score + 1e-9 * rng.random(3)).idxmax() #for breaking ties between equal numbers
        part_of[g] = best
        got.loc[best] += counts.loc[g]

    row_part = group.map(part_of)
    return tuple(df[row_part == p].reset_index(drop=True) for p in ["train", "val", "test"])

class ImageDataset(Dataset):
    def __init__(self, df, label_to_idx, tf, label_col):
        self.paths = df["image_path"].tolist()
        self.labels = [label_to_idx[v] for v in df[label_col]]
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), self.labels[i]


def build_loaders(
        splits,
        label_col,
        classes=None,
        batch_size=64,
        workers=4,
        weight_power=1.0
):
    #randomize photos for training data
    train_tf = T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        T.RandomRotation(10),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])
    eval_tf = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])
    if classes is None:
        classes = sorted(pd.concat(s[label_col] for s in splits).unique())
    label_to_idx = {c: i for i, c in enumerate(classes)}
    train_df, val_df, test_df = splits
    if len(train_df) == 0:
        raise ValueError("Training part is empty")

    def loader(d, tf, shuffle):
        if len(d) == 0:
            return None
        ds = ImageDataset(d, label_to_idx, tf, label_col)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          num_workers=workers, pin_memory=True)

    train_labels = [label_to_idx[v] for v in train_df[label_col]]
    counts = np.bincount(train_labels, minlength=len(classes)).astype(float)
    w = (counts.sum() / (len(classes) * np.maximum(counts, 1))) ** weight_power
    class_weights = torch.tensor(w / w.mean(), dtype=torch.float32)
    print(dict(zip(classes, class_weights.round(decimals=2).tolist())))

    return {
        "train": loader(train_df, train_tf, True),
        "val": loader(val_df, eval_tf, False),
        "test": loader(test_df, eval_tf, False),
        "class_weights": class_weights,
        "classes": list(classes),
    }