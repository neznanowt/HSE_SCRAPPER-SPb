# Tuning the models — user instructions (`tune.py`)

`tune.py` runs the **same functions** `room.py` and `condition.py` use (`data_prep.build_loaders`,
`model_classif.build_model`, `model_classif.train_model`) over a grid of training settings, and
scores every config on data the model never saw.

**It cannot damage the pipeline.** It writes only under `runs/`: its checkpoints live in the run
folder and are deleted when the experiment finishes, so `checkpoints/`, `marking/marking.csv`,
`marked_images/marking.csv`, `predictions.csv` and `bad_images.csv` are never touched. It also
trains nothing on `new_photo/` — that batch has no labels, so it cannot be a validation set.

Run everything from the repository root, inside the project `.venv`.

---

## 1. The four commands you need

```bat
python tune.py --list                                 # what the grid contains, and what each entry changes
python tune.py --dry-run                              # data sizes per task + how long the run will take
python tune.py --only room --folds 2 --epochs 2       # 20-second smoke test, proves the setup works
python tune.py                                        # the real thing: DEFAULT_GRID x 4 tasks x 5 folds
```

Add `--repeats 3` when a difference matters (see section 7). Results land in
`runs\<timestamp>\`, and a copy of the newest run is always in `runs\latest\`.

---

## 2. Choosing what to train

| flag | meaning |
|---|---|
| `--only TASK` | `room`, `condition:kitchen`, `condition:bathroom`, `condition:living_room`. Repeatable; default is all four. |
| `--configs LIST` | pick grid entries by **name or index** (index may be negative): `--configs baseline,batch_32,-1` |
| `--batch SIZES` | build a cross-product grid instead of the default one: `--batch 32,16` |
| `--power VALUES` | with `--batch`, the class-weight powers: `--power 0.1,0.5` → configs `b32_p0.1`, `b32_p0.5`, `b16_p0.1`, … |
| `--only-power VALUES` | sweep `weight_power` alone, no batch dimension. **Mutually exclusive with `--power`** — giving both is refused at startup |
| `--epochs N` | force every config to N epochs (short runs only — see section 5) |
| `--csv PATH` | training CSV, default `marking/marking.csv` |
| `--out DIR` | run folder, default `runs\<timestamp>` |
| `--grid-file PATH` | your own grid, a Python file defining `GRID = [...]` |
| `--folds N` / `--repeats N` / `--seed N` | validation design, section 6 |
| `--parity` | train the same settings down the pipeline path and the custom path and print both, to prove they agree |

Example — the question "does batch size or class weighting move the needle, and by more than
noise?":

```bat
python tune.py --batch 32,16 --power 0.1,0.25,0.5,1 --epochs 30 --folds 5 --repeats 3 --dry-run
python tune.py --only condition:kitchen --batch 16,32 --power 0.1,0.5
```

---

## 3. What you are allowed to vary

`BASE` is the starting point of every config, and it is **the `room.py` recipe**:
`epochs 15, lr 1e-4, weight_decay 0.05, label_smoothing 0.1, batch_size 64, weight_power 1.0`.

Keys that `model_classif.train_model` already accepts — a config using only these is marked
`path=pipeline` and runs through the untouched production function:

`epochs` · `lr` · `weight_decay` · `label_smoothing` · `batch_size` · `weight_power`

Keys the pipeline does **not** expose — using any of them switches that config to the local
`path=custom` loop, which reproduces the pipeline's transforms and schedule:

| key | default | effect |
|---|---|---|
| `img_size` | 224 | input side (224 is what `room.py`/`condition.py` use) |
| `eval_crop` | `False` | `Resize(img_size)` **then** `CenterCrop(img_size)` at eval instead of a forced stretch. On a 384×288 photo with `img_size=224` that is 299×224 → 224×224: it keeps ~75% of the long side at native scale. There is no 256 stage — this is not the standard torchvision eval recipe |
| `rrc_scale` | 0.7 | lower bound of `RandomResizedCrop` — augmentation strength |
| `rotation` | 10 | `RandomRotation` degrees |
| `jitter` / `flip` | `True` | `ColorJitter` / horizontal flip |
| `freeze_epochs` | 0 | train the linear head only for N epochs first; `10**6` = head only, backbone frozen forever |
| `loss` | `ce` | `ce_ordinal` (CE + a monotone ordinal penalty) or `mse_expectation` (regression on the expected level) |
| `ordinal_lambda` | 1.0 | weight of the ordinal term, **only with `loss=ce_ordinal`**. A config that sets it with another loss is refused at startup, because it would change nothing and still print a number |

**The default grid** (`--list` prints it): `baseline`, `lr_3e-5`, `lr_3e-4`, `epochs_30`,
`epochs_60`, `wd_0.01`, `wd_0.2`, `ls_0`, `ls_0.2`, `weights_none`, `weights_sqrt`, `batch_32`,
`eval_crop`, `input_288_crop`, `aug_strong`, `aug_mild`, `freeze5_then_ft`, `freeze_backbone`,
`ordinal`, `regression`.

A custom grid file must define a module-level `GRID = [...]`. Keys outside the table above are
rejected at startup (`config 'x': unknown key(s) ['lr2'] - valid keys are ...`), so a typo cannot
quietly become a config that measures nothing. `--list` is the cheap way to check a new file.

### Set the production recipe before you conclude anything

`condition.py` currently trains `epochs=30, lr=1e-4, batch_size=32, weight_power=0.5`, which is not
`BASE`. A sweep that ignores this tunes a recipe nobody ships. Either pass the matching values, or
put them in the grid:

```bat
python tune.py --only condition:kitchen --epochs 30 --batch 32,16 --power 0.1,0.25,0.5,1
```

### Writing your own grid

```python
# grids/ordinal_check.py    (any path works; the file must define GRID) - shipped as a working example
PROD = {"batch_size": 32, "epochs": 30, "weight_power": 0.5}   # the production condition recipe

GRID = [
    {"name": "prod_ce", **PROD},
    {"name": "prod_ordinal", **PROD, "loss": "ce_ordinal", "ordinal_lambda": 0.5},
    {"name": "crop_288", **PROD, "img_size": 288, "eval_crop": True},
]
```

```bat
python tune.py --grid-file grids\ordinal_check.py --list      # shows names + path=pipeline/custom
python tune.py --grid-file grids\ordinal_check.py --only condition:bathroom
```

---

## 4. What it writes

| file | content |
|---|---|
| `leaderboard.csv` | one row per (config, task): mean of every metric, a `_sd` column for each, plus `runs` = how many fold-runs were averaged |
| `folds.csv` | the same per fold, plus `n_train`, `n_val`, `best_epoch`, `repeat`, `seconds` |
| `oof_predictions.csv` | **the valuable one**: every photo scored once per repeat by a model that never saw it — `image_path, property_id, room, condition, label, pred, conf, expected, prob_1…prob_5` (`prob_<class>` for the room task) |
| `run.json` | configs, `--csv`, its row counts and an MD5 hash of the table, fold count, repeats, wall time |

Console output is per fold as it finishes, e.g.

```
  b32_p0.5           room               fold 2  acc=0.856 macro_f1=0.835 bal_acc=0.863 mode_share=0.487
```

`best_epoch` stays empty on `path=pipeline` rows, because `train_model` does not report it.
Checkpoints are deleted per experiment, so a run directory is a few MB; delete old folders in
`runs/` when you no longer need them.

---

## 5. Cost, measured on this machine (RTX 4070 SUPER)

| what | per fold-run |
|---|---|
| condition room, 1 epoch, 2 folds | ~3 s total |
| condition room, 30 epochs (~47-86 rows) | ~20-40 s |
| room model, 3 epochs | ~11 s |
| room model, 15 epochs, 400 rows | ~46 s |
| room model, 30 epochs | ~90 s |

So `--dry-run` on the default grid says **20 configs × 4 tasks × 5 folds = 400 runs ≈ 2.2 h**;
a 6-config × 4-task × 5-fold sweep at 30 epochs is ≈ 1.5-2 h; a single task with 2 folds and
2 epochs is under a minute. VRAM peaks near 4 GB, so up to three sweeps can run at once in
separate windows (each gets ~1.3× slower — I measured that contention).

Interrupting is safe: the killed run leaves a partial folder with no `leaderboard.csv`, and
`checkpoints/` is untouched. Don't trust partial output — rerun the config.

---

## 6. How the validation works, and why repeats are not optional

- Folds are built **grouped by `property_id`** and stratified by each home's dominant label, so no
  home's photos straddle train and validation. `--folds` controls the count (default 5).
- Every row is predicted exactly once per repeat → the out-of-fold file is a real accuracy
  estimate, unlike anything `room.py` / `condition.py` produce (they pass `test=0`, so their
  only number is validation loss on ~12 photos).
- A task with fewer rows than `--folds` is skipped with a warning; a config whose task has fewer
  than 10 rows is skipped. Kitchen is 47 rows, so `--folds 5` is already 2-3 homes per fold.
- **Nothing in the pipeline seeds torch.** Model init and shuffling come from the global RNG, so
  retraining identical settings twice gives different models: measured on this repo, two
  `weight_power=0.5` runs of `condition.py` differ by bathroom 3.29 → 4.50 and kitchen 3.42 → 3.83
  in home-level means, and by in-sample bias −0.32 → +0.15. That is larger than most knobs move.

Consequences, in order:

1. `--repeats 3` (different fold seed each repeat) before believing any comparison.
2. Two configs whose metric gap is smaller than their `_sd` columns are **a tie**, not a winner.
3. Never compare a sweep number to a number from an actual `room.py` / `condition.py` run.

---

## 7. Reading the leaderboard

Room task:

| column | what it tells you |
|---|---|
| `acc` | plain accuracy — nearly meaningless here, `other` is 53% of rows |
| `macro_f1`, `bal_acc` | **read these** — per-class, so a collapse shows up |
| `mode_share` | share of the most-predicted class. **≥ 0.9 means the model is a constant**; ignore its accuracy |
| `n_classes_pred` | 4 on the room task, less means classes vanished |

Condition task (1-5 is an ordered scale, so exact hits are the wrong target):

| column | what it tells you |
|---|---|
| `within1` | **primary metric.** Within one level. Two human annotators agree exactly 57.0% and within one level 92.3% — so ~90% is the realistic ceiling, and exact accuracy above ~60% is already human-level |
| `qwk` | quadratic weighted kappa: ordinal agreement, punishes 1-vs-5 errors |
| `mae_expected` | MAE of `Σ p_k·k` against the human level — uses the whole probability vector |
| `bias` | model minus human. **Want ≈ 0.** +0.5 means every home is rated half a level too modern |
| `spread` | sd of the expected level. **Want ≈ 1.1, the sd of the 192 human labels** (per room: kitchen 1.14, bathroom 1.18, living_room 1.05). A flat score carries no information for a price model, however accurate it looks |
| `spearman` | rank correlation — what a hedonic regression actually consumes |
| `acc` | exact match; report it, don't optimise it |

Worked example of the read (1 epoch on kitchen, so everything is bad, but the shape is the point):

```
task              exp      path    acc  acc_sd  runs  within1  mae_expected   qwk   bias  spread
condition:kitchen baseline pipeline 0.151 0.044     2    0.342        1.232 -0.055 -1.307  0.167
```

`runs=2` because 2 folds × 1 repeat; bias −1.31 and spread 0.167 say "predicts 2 for everything",
which `acc=0.151` alone does not.

---

## 8. Recipes

**Pick `weight_power` honestly** (the knob that recently inflated kitchen predictions by a whole level):

```bat
python tune.py --only condition:kitchen --only condition:bathroom --only condition:living_room ^
               --batch 32 --only-power 0,0.1,0.25,0.5,1.0 --epochs 30 --folds 5 --repeats 3
```

(`--batch 32` pins the production batch size; `--only-power` sweeps the power alone but keeps it.)
Rank by `within1`, then require `|bias| < 0.25` and `spread` near 1.1.

**Batch size on the small rooms** — remember steps per epoch, because a batch larger than the
training rows means one update per epoch and you are measuring nothing:

| task | train rows @5 folds | batch 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|
| room | ~320 | 80 | 40 | 20 | 10 | 5 |
| kitchen | ~38 | 10 | 5 | 3 | 2 | **1** |
| bathroom | ~46 | 12 | 6 | 3 | 3 | 1 |
| living_room | ~69 | 18 | 9 | 5 | 5 | 2 |

**Aspect ratios.** The `new_photo/` batch is now mixed (384×256 and 384×216 exist, ~25% of
photos), while training previews were 384×288/288×384 — so test `eval_crop` and
`input_288_crop` rather than assuming the stretch is harmless.

**Ordinal or regression loss** for condition: `--grid-file` with `loss=ce_ordinal` /
`mse_expectation` (both `path=custom`). Expect `mae_expected`, `spread` and `spearman` to move
much more than `acc`.

**Sweep the aggregation cutoff without retraining** — `oof_predictions.csv` holds the full
vectors, so `PROB_CUTOFF` can be re-picked in seconds:

```python
import numpy as np, pandas as pd
d = pd.read_csv('runs/latest/oof_predictions.csv')
P = d[[f'prob_{k}' for k in range(1, 6)]].to_numpy(); L = np.arange(1.0, 6.0)
for cut in (0.0, 0.2, 0.25, 0.4):
    M = np.where(P >= cut, P, 0.0); s = M.sum(1, keepdims=True)
    v = np.where(s[:, 0] > 0, (M / np.where(s > 0, s, 1) * L).sum(1), np.nan)   # photo value
    raw = d.assign(v=v).dropna(subset=['v']).groupby('property_id').v.mean()     # per home
    print(cut, len(raw), round(raw.mean(), 2), round(raw.std(), 2))
```

On a 2-fold kitchen probe this printed the whole coverage-vs-spread trade-off —
`0.0 → 47 homes, sd 0.17` (everything pinned at 3), `0.25 → 34 homes, sd 1.46`,
`0.40 → 0 homes` — i.e. the paper's cutoff destroyed the sample. Run it per room, and on
`condition`-task rows only.

**Sanity-check the harness** after any change to it: `python tune.py --parity --only room --epochs 3`
— the pipeline and custom paths must land within fold noise of each other.

---

## 9. When a config wins

A sweep deploys nothing by itself:

1. Set the values in `condition.py` / `room.py` (`weight_power`, `batch_size`, `epochs`, or
   `weight_decay` / `label_smoothing` inside the `train_model` call), keeping the
   `path=pipeline` configs only unless you also port the custom code.
2. `python room.py` / `python condition.py` → new `checkpoints/`.
3. `python predict_room.py` if you want a fresh in-sample `predictions.csv` (that file is the
   pipeline's, currently two model generations old).
4. Re-score the new galleries: `python marking/predict_new_photos.py` then
   `python marking/aggregate_condition.py`.
5. Keep `runs\<timestamp>\run.json` as the audit trail, and record the choice in `AGENTS.md` /
   `REPORT.md` together with the `within1` / `bias` / `spread` numbers it was chosen on.

---

## 10. Troubleshooting

| symptom | cause and fix |
|---|---|
| `KeyError: 'somename'` from `--configs` | name not in the grid — `python tune.py --list` shows names and indexes |
| `--configs` seems to ignore your entries | it selects **from the current grid**; if you used `--batch`/`--power`/`--grid-file`, the grid is that one, not `DEFAULT_GRID` |
| `!! condition:kitchen: 47 rows < 5 folds, task skipped` | too few rows for that fold count — lower `--folds` |
| `only 8 rows, skipped` | the config's task is smaller than the 10-row floor |
| `ValueError: Training part is empty` | one home holds the whole task, so grouping left nothing to train on — lower `--folds` |
| `leaderboard.csv` has no rows | the run was interrupted before it finished; there is no partial leaderboard |
| everything looks random | you ran 1-2 epochs — that is a plumbing test, not a result |
| config beats another by 3% | inside the noise band; rerun with `--repeats 3` |
| `--power and --only-power are mutually exclusive` | you passed both sweep modes; pick one — `--power` is the batch × power cross-product, `--only-power` the power alone |
| `--out runs/latest would make the run copy a directory into itself` | `runs/latest` is rewritten automatically after every run; give a real directory or let the default timestamp name be used |
| a config is refused for `ordinal_lambda` / unknown key | the key has no effect with the other settings in that config, or is misspelled — `--list` shows the valid keys |
| a metric column is empty | `best_epoch` is only filled on `path=custom` runs |
| want the sweep on other labels | point `--csv` at any CSV obeying the `marking.csv` contract (`image_path`, `room`, `condition`, `property_id`); blank `condition` rows are dropped for condition tasks, so this harness cannot hit the `KeyError: ''` that `condition.py` can |
