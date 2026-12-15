# -*- coding: utf-8 -*-
"""
config.py - every tunable in the pipeline, in one place.

Both entry points (train.py, predict.py) read their defaults from here. You do not
need to edit anything to run the pipeline: the values below are the shipped recipes,
measured on the 400-photo labelled batch (see dev/docs/REPORT.md).

Change them permanently here, or per run with the CLI flags
(train.py --condition-epochs 30, predict.py --cutoff 0.3).
"""

# ------------------------------------------------------------- paths
DATA_DIR = "marked_images"             # training folder: marking.csv + images/ (any name, any size)
TRAINING_CSV = "marking.csv"           # label file inside DATA_DIR
CHECKPOINT_DIR = "checkpoints"         # train.py writes room.pt / condition_<room>.pt here
STATS_XLSX = "training_stats.xlsx"     # statistics workbook; written INSIDE the checkpoint folder
                                       # by default, so it travels with the models it describes

PREDICT_INPUT_DIR = "new_photo"        # listings to score: <input>/<listing_id>/<NN>_<hash>.jpg
PREDICT_OUTPUT_NAME = "condition_by_home.xlsx"   # written inside the input dir by default

# ------------------------------------------------------------- splitting
SPLIT_TRAIN = 0.80
SPLIT_VAL = 0.20
SPLIT_TEST = 0.0                       # no held-out test set: reported numbers are validation/in-sample
SPLIT_SEED = 42

# The room model keeps all photos of one home in one split (group-aware).
# Condition models split by photo, not by home - an owner decision (2026-12-13, see
# REVIEW_ISSUES.md M2): harmless while every home has exactly one photo; revisit it
# when multi-photo homes enter the training CSV (then set this to True).
CONDITION_GROUP_BY_PROPERTY = False

# ------------------------------------------------------------- training: room model
ROOM_EPOCHS = 15
ROOM_LR = 1e-4
ROOM_BATCH = 32
ROOM_WEIGHT_POWER = 0.5                # class weights = inverse frequency ** power
ROOM_WORKERS = 0

# ------------------------------------------------------------- training: condition models
CONDITION_EPOCHS = 30
CONDITION_LR = 1e-4
CONDITION_BATCH = 32
CONDITION_WEIGHT_POWER = 0.5
CONDITION_WORKERS = 0
CONDITION_MIN_PHOTOS = 9               # a room with fewer rated rows is skipped, never guessed

# shared by both model families
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1

# ------------------------------------------------------------- prediction / aggregation
PROB_CUTOFF = 0.25                     # per-photo probability floor; the paper uses 0.4 (see dev/docs)
ROOM_CONF_MIN = 0.0                    # ignore photos whose room classification is weak
INFER_BATCH = 64

# Rooms that get a condition model, in the order they are trained. A room is trained only
# if the training CSV holds at least CONDITION_MIN_PHOTOS rated rows for it; rooms absent
# from the data are skipped with a note. `other` (corridor, exterior, floor plan) is not
# rateable and is deliberately absent.
CONDITION_ROOMS = ["kitchen", "bathroom", "living_room", "bedroom"]
CONDITION_CLASSES = ["1", "2", "3", "4", "5"]   # 1 = needs renovation ... 5 = highly modern or luxurious


def apply_overrides(pairs):
    """--set KEY=VALUE: patch this module's constants before anything reads them.

    Used by train.py and predict.py so a single run can differ from the defaults
    without editing this file. Types follow the current value (int / float / bool /
    list of strings / plain string).
    """
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"--set expects KEY=VALUE, got {pair!r}")
        key, raw = (s.strip() for s in pair.split("=", 1))
        if key not in globals() or key.startswith("_"):
            raise SystemExit(f"unknown config key {key!r}; the tunables are the module "
                             f"constants of config.py")
        current = globals()[key]
        if isinstance(current, bool):
            value = raw.lower() in ("1", "true", "yes", "on")
        elif isinstance(current, int):
            value = int(raw)
        elif isinstance(current, float):
            value = float(raw)
        elif isinstance(current, list):
            value = [s.strip() for s in raw.split(",") if s.strip()]
        else:
            value = raw
        globals()[key] = value
        print(f"config override: {key} = {value!r}")
