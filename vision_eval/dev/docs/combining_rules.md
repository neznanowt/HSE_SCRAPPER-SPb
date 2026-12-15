# Rules for combining photos into one condition number per room

Source: Almaas, Oust and Pollestad, "Giving Eyes to Automated Valuation Models: Computer Vision Assessment of Interior Home Condition" (Data and Methodology, Room Condition Classifiers).

## Goal

A home can have several photos of the same room. The goal is one condition level (1-5) per room type per home.

## Rules from the paper

1. Classify every photo on its own with the condition model for its room type (bathroom, bedroom, kitchen, living room).
2. Each model outputs a probability for each of the five condition levels.
3. Set to zero every class probability below 0.4, so low-confidence predictions have no influence.
4. Normalize the remaining probabilities so they sum to 1. These are the weights.
5. Compute the weighted average of the levels across all photos of the same room in the same home.
6. Round the result to the nearest integer. The final level is between 1 and 5.
7. If a home has no photo of a room type, mark that room as missing (use a missing indicator), do not fill it in.

## Leakage rule

When the models score homes, use cross-validation at the home level (the paper used 5 folds), so no model is applied to a home whose photos it was trained on.

## Choices not specified in the paper (our interpretation)

- Per-photo order: the threshold and normalization are applied to each photo first, giving an expected level per photo. The room value is the mean of these per-photo levels.
- A photo where every class probability is below 0.4 has nothing left to normalize. We drop that photo. If all photos of a room are dropped, the room's condition is missing.
- Keep the unrounded average and the photo counts next to the rounded level, for diagnostics.

## Worked example

Kitchen with three photos, probabilities for levels 1 to 5:

| Photo | Probabilities | After 0.4 cutoff | Photo level |
|---|---|---|---|
| 1 | 0.05, 0.05, 0.10, 0.70, 0.10 | 0, 0, 0, 0.70, 0 | 4.0 |
| 2 | 0.10, 0.20, 0.30, 0.30, 0.10 | all zero, dropped | - |
| 3 | 0.00, 0.10, 0.20, 0.50, 0.20 | 0, 0, 0, 0.50, 0 | 4.0 |

Room average = 4.0, rounded condition = 4.

## Required input columns

property_id, pred_room, prob_1, prob_2, prob_3, prob_4, prob_5 (one row per photo).

## Output columns

property_id, pred_room, n_photos, n_used, condition_raw, condition.
