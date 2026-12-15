# Interior condition models

Scores listing photos into a condition level (1-5) per room per home, reproducing the
pipeline of Almaas, Oust & Pollestad, *Giving Eyes to Automated Valuation Models*
(JREFE 2026) on your own data.

**What these models are:** perceived appearance of a room, judged from the photos of a
listing. **What they are not:** a measure of build quality, construction standard, or
how well any renovation was executed. Keep that wording in anything derived from them.

---

## Install

```bat
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu134
```

Python 3.12, CUDA GPU recommended (CPU works, just slower). Run every command from the
repository root.

## Train

Input: a folder with `marking.csv` (columns `image_path`, `room`, `condition`,
`property_id` — see `TRAINING_DATA.md`) and the images it points at.

```bat
python train.py --data marked_images
```

Output: `checkpoints/room.pt`, `checkpoints/condition_<room>.pt` for every rated room
found in the CSV, and `checkpoints/training_stats.xlsx` — the statistics workbook
lives with the models it describes: one sheet per model with every epoch (train/val
loss + accuracy) and the epoch each checkpoint was taken from.

Retraining refuses to run when checkpoints already exist, unless `--force` — back the
old generation up first.

## Predict

Input: folders of listing photos, `new_photo/<listing_id>/<NN>_<hash>.jpg` (one
subfolder per home; `NN` = position in the gallery).

```bat
python predict.py --input new_photo
```

Output: `new_photo/condition_by_home.xlsx` — one row per home with the condition level
per room (`cond_<room>`, plus the unrounded `cond_raw_<room>`), presence indicators
(`has_<room>`), photo counts, and a `photos` sheet with the per-photo probabilities.
A home with no usable photo of a room keeps `has_<room> = 0` and an empty condition —
missing rooms are never imputed.

## Parameters

Everything tunable lives in **`config.py`** with comments: split ratios, epochs,
learning rate, batch size, class-weight power, the probability cutoff, room lists,
paths. The defaults are the shipped recipes. Override individual values per run:

```bat
python train.py --set CONDITION_EPOCHS=40
python predict.py --set PROB_CUTOFF=0.3
```

## Docs

| file | what |
|---|---|
| `USAGE.md` | full operator walkthrough: both entry points, reading the output, troubleshooting |
| `TRAINING_DATA.md` | the label file contract: columns, vocabulary, minimum sizes |
| `dev/` | developer tooling: the parameter sweep (`dev/tune.py`), labeling tools, internal reports and history |

## Caveats worth knowing before you ship anything

- **No held-out test set** by default (`config.SPLIT_TEST = 0`): reported numbers are
  validation/in-sample. Out-of-fold scoring is the next step before any valuation use.
- **`bedroom` has no training examples** in the default data, so no bedroom model is
  written until bedroom photos are labeled.
- **Rare condition levels (1, 2) are predicted poorly** unless oversampled in labeling.
- **Listing photos and label files are licensed data** and are not part of this
  repository; bring your own folder (see `.gitignore`).
