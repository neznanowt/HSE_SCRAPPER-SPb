# -*- coding: utf-8 -*-
"""
Example custom grid for tune.py:  python tune.py --grid-file grids/ordinal_check.py --list

Three configurations that all start from the *production* condition recipe
(`condition.py`: batch 32, 30 epochs, weight_power 0.5) so the comparison is about the
one thing each entry changes, not about a recipe nobody runs.

Only `prod_ce` uses arguments model_classif.train_model accepts, so it is the only one that
goes through the untouched pipeline (`path=pipeline`); the other two take extra keys and run
on the custom path.
"""

PROD = {"batch_size": 32, "epochs": 30, "weight_power": 0.5}

GRID = [
    {"name": "prod_ce", **PROD},
    {"name": "prod_ordinal", **PROD, "loss": "ce_ordinal", "ordinal_lambda": 0.5},
    {"name": "crop_288", **PROD, "img_size": 288, "eval_crop": True},
]
