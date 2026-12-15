# Training data contract — the labelled folder

`train.py` reads one folder (default `marked_images/`, override with `--data`):

```
<your folder>\
    marking.csv        one row per photo - the file described below
    images\            any number of photos: 50 or 50 000, any filenames
        001.jpg
        8477299246_03.jpg
```

Everything else in the repository exists only to produce or evaluate a file of this
shape. You may write the CSV by hand, and you may make it as large as you like. Run
from the **repository root**: `image_path` values are resolved from there.

`train.py` validates the file before spending any GPU time (see the end of this file);
the rules below are what it enforces.

---

## Columns

| # | column | required by | contents |
|---|---|---|---|
| 1 | `image_path` | everything | path to the photo, relative to the repository root |
| 2 | `room` | room model, condition model | one of the five canonical room labels |
| 3 | `condition` | condition model | digit `1`-`5`, or empty (see the rule below) |
| 4 | `property_id` | room model | identifier of the home the photo belongs to |
| - | anything else | - | ignored by the trainers (`n_raters`, `position`, `source`, …) |

Order does not matter; the header names must be exactly these (lowercase, underscore,
singular).

### 1. `image_path`

- **Required.** Every value must point at a file that exists and decodes as an image -
  checked before training starts; the offenders are named.
- Slash direction is free: `marked_images/images/001.jpg` and
  `marked_images\images\001.jpg` both work on Windows.
- Filenames are arbitrary, but must be unique per photo, and one file must not appear
  under two different paths (it would be counted twice).
- Formats: anything PIL opens - `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`. Photos are
  resized to 224x224 with ImageNet normalisation, so resolution does not matter; a
  plain resize stretches mixed aspect ratios (see `dev/docs/` for the `eval_crop`
  experiments).

### 2. `room`

Exactly one of these five strings, lowercase, ASCII, underscore - no spaces, no
capitals, no Russian, no trailing space:

| value | Russian in the annotator files | gets a condition model |
|---|---|---|
| `kitchen` | кухня, к | yes |
| `bathroom` | санузел, су | yes |
| `living_room` | гостиная, гостинная, гостин, комната | yes |
| `bedroom` | спальня | yes - **once it has labels**; the default data has none |
| `other` | другое, планировка, студия, нельзя оценить, н | no - not rateable |

Why exactness matters:

- **Classes are learned from the file**, not from a fixed list: a row typed
  `living room` silently creates a fifth class, and the checkpoint's class list then
  disagrees with every other model. `train.py` refuses room values outside the five
  above, naming them.
- `predict.py` opens `checkpoints/condition_<room>.pt` using the **predicted room name
  as the filename**, so a stray spelling would look for `condition_living room.pt`,
  not find it, and quietly leave every living-room condition blank.
- The class list is stored inside each checkpoint and reused at prediction time. After
  any change to the vocabulary, **retrain both model families** - old checkpoints
  disagree with new data.

### 3. `condition`

- A single digit `1`…`5`, read as text. 1 = needs renovation, 5 = highly modern or
  luxurious.
- **Empty is allowed only on rows whose `room` has no condition model** (`other`, or
  `bedroom` while it stays unlabeled). A blank on a `kitchen`/`bathroom`/`living_room`
  row that `train.py` is about to train stops it with a named error listing the
  offending rows - fill or remove them.
- Write `3`, not `3.0`, not ` 3`, not `3 балла`. The CSV is read as strings, so Excel
  re-saving the file as a numeric column breaks training.
- Rows with `room = other` and a condition filled in are harmless but ignored.

### 4. `property_id`

- **Required for the room model** - the split groups by it, and the column is read by
  name; removing it fails the validation with a clear message.
- Any stable string: the listing id, or `listing03`, or a number. All rows sharing a
  value are kept entirely inside one split, so a home is never split between training
  and validation.
- It must be **the same value for every photo of one home**, and stable between runs -
  renumbering homes silently leaks.
- If a photo is the only one of its home, that is fine; the grouping just becomes
  trivial. (In the default 400-photo data every home has exactly one photo, so
  grouping is currently vacuous - it starts doing real work the moment multi-photo
  homes enter the file.)
- **Condition models split by photo, not by home** (`config.CONDITION_GROUP_BY_PROPERTY
  = False`, an owner decision recorded in `dev/docs/REVIEW_ISSUES.md` M2). Harmless
  while every home has one photo; revisit it when multi-photo homes enter the condition
  rows.

---

## Amount of data

Any size works, but these floors are real:

| dataset | what happens |
|---|---|
| 1 row | `ValueError: Training part is empty` - the greedy splitter handed the only row to validation |
| 2 rows, 2 different `property_id` | trains, validation set empty, so the checkpoint is picked on training loss only |
| all photos sharing one `property_id` | same error: one group cannot be split |
| **< 9 rated rows for a room** | `train.py` prints `condition:<room> N rated rows < 9, skipped` and writes no model for that room |
| ~50+ homes per class | room classifier starts to be believable |
| 100+ photos per room spread across all five levels | reasonable for a condition model |

Nothing else scales in code: class weights are computed from whatever counts exist
(inverse frequency raised to `*_WEIGHT_POWER`), so an imbalanced file is tolerated but
not cured. If `other` is 70% of rows, expect it to dominate.

---

## Format of the CSV

```csv
image_path,room,condition,property_id
marked_images/images/001.jpg,other,,8477299246
marked_images/images/002.jpg,kitchen,3,8472343299
marked_images/images/003.jpg,bathroom,2,8431936269
```

- Comma-separated, one header row, no index column, no thousands separators, UTF-8.
- Empty field means "no value" - never write `nan`, `NULL`, `None`, `-` or a space;
  they become labels. The file is read with `keep_default_na=False`, so the literal
  string `nan` would be treated as a room name.
- One row per photo. Duplicated `image_path` rows are trained twice and land in the
  same split.

---

## What `train.py` checks before it starts

1. `marking.csv` exists in `--data` (default `marked_images/`).
2. Every image path exists and fully decodes (the offenders are listed; nothing is
   trained on a broken file).
3. Required columns present; room values inside the five-label vocabulary; no empty
   `property_id`.
4. No blank/malformed `condition` on any room that will be trained (the rows are
   named).

If you want to re-check a file by hand, this one-liner prints the four numbers that
must be plausible:

```bat
python -c "import pandas as pd; d=pd.read_csv('marked_images/marking.csv',dtype=str,keep_default_na=False); print(len(d),'rows'); print(d.room.value_counts()); print('rooms outside the vocabulary:',sorted(set(d.room)-{'kitchen','bathroom','living_room','other','bedroom'})); print('blank condition on a rated room:',((d.condition=='')&d.room.isin(['kitchen','bathroom','living_room'])).sum()); print('bad condition values:',sorted(set(d.condition)-{'','1','2','3','4','5'})); print('homes:',d.property_id.nunique()); import os; print('missing files:',sum(not os.path.isfile(p) for p in d.image_path))"
```

---

## Growing the dataset

1. Put the new photos anywhere under your folder's `images\` (a subfolder is fine -
   `image_path` just has to match).
2. Append rows to `marking.csv`. Keep existing rows untouched, and give new homes ids
   that do not collide with old ones.
3. Back up the current `checkpoints\`, then retrain: `python train.py --force`. Class
   lists are re-derived from the file, so any new room type appears automatically -
   and old checkpoints stop matching, which is why both model families must be
   retrained together.
4. Re-score anything you already predicted: `python predict.py --input <folder>`.

Two habits that pay off as the file grows: keep a `source` column naming where each
label came from, and keep one annotator's work in one batch so a bad pass can be
removed wholesale.

---

## What this contract does not cover

- **The scoring side** takes listing folders, not CSVs (`predict.py --input`); the
  older CSV path lives in `inference.predict_csv` and `dev/docs/PREDICT_ROOM_USAGE.md`.
- **Aggregation** (many photos of one home into one level) is specified in
  `dev/docs/combining_rules.md` and implemented in `aggregation.py`; it needs
  `property_id` + the room label to group by - the same column names as here.
- **No accuracy is measurable from this file alone.** With the default
  `config.SPLIT_TEST = 0` there is no held-out set; a bigger file is not by itself
  evidence the model got better. Home-level out-of-fold scoring is the next step.
