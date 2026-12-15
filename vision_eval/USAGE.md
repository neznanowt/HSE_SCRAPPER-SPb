# How to run the pipeline — user instructions

Two commands cover the whole product:

```bat
python train.py --data marked_images     # labelled folder  ->  checkpoints\ (models + training_stats.xlsx)
python predict.py --input new_photo      # listing folders  ->  condition_by_home.xlsx
```

Everything else in this file is detail: what each command reads and writes, how to read
the output, and what to do when something breaks. Run from the repository root.

---

## 1. Before you start

```bat
.venv\Scripts\activate
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expect `True` and your GPU name. CPU works too, just slower. Close every generated
workbook (`checkpoints\training_stats.xlsx`, `condition_by_home.xlsx`) before
re-running — Excel holds a lock and the scripts fail with `PermissionError`.

Install on a fresh machine:

```bat
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu134
```

---

## 2. What you need

**To train:** a folder with a labelled CSV and the images it points at:

```
marked_images\
    marking.csv        columns: image_path, room, condition, property_id
    images\001.jpg     ...any filenames, any count
```

The full contract — vocabulary, allowed values, minimum sizes, formatting rules — is
`TRAINING_DATA.md`. `train.py` validates the file before spending any GPU time and
names the offending rows on failure.

**To predict:** folders of listing photos, one subfolder per home:

```
new_photo\
    8126578688\00_f78132d6.jpg      folder name = listing id = property_id
    8126578688\01_a5fdc4d1.jpg      NN = position in the gallery (digits required)
```

Only `.jpg` files are scanned. A name that does not start with `<digits>_` stops the
run before any GPU time, naming every offending file.

---

## 3. Train

```bat
python train.py --data marked_images
```

*Reads:* `marked_images\marking.csv` + the images it lists ·
*Writes:* `checkpoints\room.pt`, `checkpoints\condition_<room>.pt` (one per rated room
found in the CSV with at least `CONDITION_MIN_PHOTOS` rows), and
`checkpoints\training_stats.xlsx` — the statistics workbook is written into the
checkpoint folder, so it travels with the models it describes.

What happens, in order:

1. Every image path is checked (exists + decodes) — failures are named, training stops.
2. The CSV is validated: required columns, room vocabulary, no empty `property_id`,
   no blank condition on a room that will be trained.
3. The room classifier trains (80/20 split, grouped by `property_id` so one home never
   straddles train and validation).
4. One condition model per rated room trains on levels 1-5. Rooms with too few rated
   rows are skipped with a note, never guessed.
5. `checkpoints\training_stats.xlsx` is written: a `summary` sheet (rows, classes,
   recipe, chosen epoch), **one sheet per model with every epoch** (train/val loss +
   accuracy, the chosen row highlighted), and a `readme`. The checkpoint is the weights
   of the lowest-validation-loss epoch — that row is flagged `chosen`. The workbook
   describes only the models trained by the run that wrote it; a later `--only` run
   replaces it with its own models' stats.

**Retraining refuses to run when `checkpoints\` already holds models this run would
write**, because a retrain overwrites in place and the old generation is gone unless
backed up. Copy the old `.pt` files somewhere safe first, then pass `--force`.
With `--only`, the guard checks only the files that run would actually write.

Per-run parameter overrides (the defaults live in `config.py`):

```bat
python train.py --set CONDITION_EPOCHS=40 --set CONDITION_WEIGHT_POWER=0.25
python train.py --set SPLIT_TRAIN=0.7 --set SPLIT_VAL=0.3      # a real validation split
```

Train selected models only (`--only` is repeatable; everything else in the folder is
left untouched):

```bat
python train.py --only room                                    # just the room classifier
python train.py --only condition:kitchen                       # just one condition model
python train.py --only room --only condition:bathroom          # a pair of them
```

---

## 4. Predict

```bat
python predict.py --input new_photo
```

*Reads:* `new_photo\` listing folders + `checkpoints\` ·
*Writes:* `new_photo\condition_by_home.xlsx` (or `--out my_results.xlsx`).

What happens: every photo gets a room type; photos predicted as a rateable room get a
condition model's five level probabilities; per photo the probabilities below
`PROB_CUTOFF` are zeroed and the rest renormalised into an expected level; per
(home, room) the photo levels are averaged (`condition_raw`) and rounded half-up to
`condition`. The rules doc's worked example is re-checked on every run.

### Reading the output

Sheet `by_home` — one row per listing:

| column | meaning |
|---|---|
| `has_<room>` | 1 = the gallery has a usable photo of this room, 0 = it does not |
| `n_<room>` / `n_used_<room>` | photos classified into the room / photos that survived the cutoff |
| `cond_raw_<room>` | the unrounded mean level — **prefer this for modelling** |
| `cond_<room>` | `condition_raw` rounded half-up to 1-5 |
| `rooms_missing` | rooms with `has_<room> = 0`, semicolon-separated |

Three cases, all deliberate:

- **`has_<room> = 0`, empty condition** — no photo of that room in the gallery. Keep
  it missing as an indicator variable; never impute.
- **`has_<room> = 1`, `n_used_<room> = 0`, empty condition** — the room *was*
  photographed but every photo fell below the cutoff. Low evidence, not a hidden value.
- **`cond_raw_<room>` present** — the score. It rates *perceived appearance from
  photos*, not build quality or workmanship.

Sheet `photos` holds the per-photo probabilities behind every number; `by_home_room`
is the long form; `readme` repeats the rules inside the workbook.

Per-run overrides:

```bat
python predict.py --set PROB_CUTOFF=0.3 --set ROOM_CONF_MIN=0.5
```

---

## 5. Where the parameters live

`config.py` — every tunable, with comments; the defaults are the shipped recipes.
Groups: paths · splitting (`SPLIT_TRAIN/VAL/TEST`, `SPLIT_SEED`,
`CONDITION_GROUP_BY_PROPERTY`) · room training (`ROOM_EPOCHS`, `ROOM_LR`, `ROOM_BATCH`,
`ROOM_WEIGHT_POWER`) · condition training (`CONDITION_EPOCHS`, `CONDITION_LR`,
`CONDITION_BATCH`, `CONDITION_WEIGHT_POWER`, `CONDITION_MIN_PHOTOS`,
`CONDITION_ROOMS`) · shared (`WEIGHT_DECAY`, `LABEL_SMOOTHING`) · prediction
(`PROB_CUTOFF`, `ROOM_CONF_MIN`, `INFER_BATCH`).

Change them by editing the file, or per run with `--set KEY=VALUE` on either entry
point. The parameter sweep lives in `dev/tune.py` — see `dev/docs/TUNING_USAGE.md`.

---

## 6. When to re-run what

| You changed… | Re-run |
|---|---|
| the labelled CSV (new or corrected labels) | train → predict |
| training parameters | train (with `--force` after backing up) → predict |
| `PROB_CUTOFF` / `ROOM_CONF_MIN` | predict only |
| a new batch of photos, or the folder name | predict only (with `--input`) |
| the models only | predict only |

Retrain **both** model families together after any change to the room vocabulary —
the class list is baked into each checkpoint.

---

## 7. If something goes wrong

| message | cause | fix |
|---|---|---|
| `PermissionError` writing an `.xlsx` | the workbook is open in Excel | close it, re-run |
| `checkpoints\ already holds N of the model(s) this run would write` | retrain guard | back the old `.pt` files up, then `--force` |
| `unknown --only task '...'` | task not in `room` / `condition:<room>` | the error lists the valid tasks |
| `marking.csv not found` | `--data` points at the wrong folder | the folder needs `marking.csv` + the images it lists |
| `N of M images are missing or corrupt` | photos deleted, renamed or moved | restore them or drop those rows; the offenders are listed |
| `room values outside the vocabulary` | a new spelling in `room` | classes are learned from the file — fix the labels (`TRAINING_DATA.md`) |
| `N rows have an empty or invalid condition` | blank condition on a room that will be trained | fill or remove them; the rows are named |
| `ValueError: Training part is empty` | too few rows, or every row shares one `property_id` | add homes; see the minimums in `TRAINING_DATA.md` |
| `condition:<room> N rated rows < 9, skipped` | a room is under-labelled | label more of that room, or accept no model for it |
| `N photo name(s) do not match '<NN>_<hash>.jpg'` | a stray file in a listing folder | rename or move it; the files are named |
| `room.pt not found` | prediction ran before training | run `train.py` first, or pass `--checkpoints` |
| conditions all come out blank | a `condition_<room>.pt` is missing | check `checkpoints\` and the room labels |
| Cyrillic shows as `?????` | Windows console codepage | cosmetic; `PYTHONIOENCODING=utf-8` fixes it |
| `Fatal error in launcher` | `.venv` was copied or renamed | delete it and recreate: `py -m venv .venv` |

---

## 8. Rules worth knowing

- **Generated files are outputs.** Re-run rather than hand-editing
  `condition_by_home.xlsx`, `checkpoints\training_stats.xlsx` or `marking.csv`.
- **Prefer `cond_raw_<room>` to `cond_<room>`.** Rounding a low-confidence average
  onto five levels discards most of the variation.
- **A missing room is information.** Keep `has_<room> = 0` and `rooms_missing` as
  indicator variables in any downstream model; never impute.
- **No accuracy number is a generalisation estimate yet.** Training runs with
  `config.SPLIT_TEST = 0`; the stats workbook shows validation numbers on ~20% of the
  labelled set, and the honest next step is home-level out-of-fold scoring.
- **These models rate how a room looks in photos**, not construction quality or
  workmanship. Use "perceived condition" in anything derived from them.
- `TRAINING_DATA.md` governs the label file; `dev/docs/combining_rules.md` governs
  aggregation. If you change behaviour that contradicts them, update them together.
