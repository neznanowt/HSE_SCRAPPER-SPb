# %% [markdown]
# # Econometric analysis
#
# **Objective:** estimate the association between the visible condition of kitchens, bathrooms, and living rooms and the price per square meter. Examine whether this association varies across building types and also price segments.
#
# This notebook follows the project brief: hedonic regression of the log asking price per square meter, room-condition levels, controls for apartment and building characteristics, heterogeneity analysis, and robustness checks.
#

# %% [markdown]
# ## Inputs and files
#
# Place both Excel files from the previus step in the same folder as this notebook. If you are using GoogleColab, upload the files to the runtime and write their paths below

# %%
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from IPython.display import display

FLATS_FILE = "flats_1000_compact.xlsx"
ROOMS_FILE = "room_conditions_new.xlsx"

pd.set_option("display.max_columns", 100)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")

# %% [markdown]
# ## 1. Loading, validation and merging
#
# The main file contains property listings, the second file contains aggregated room-condition scores. We merge `listing_id` with `property_id`. We check key uniqueness and the share of matched properties. Duplicates must not be silently removed because the unit of observation is an apartment/listing

# %%
flats = pd.read_excel(FLATS_FILE)
room_scores=pd.read_excel(ROOMS_FILE)

print("Listings table shape:",flats.shape)
print("Room-condition scores table shape:",room_scores.shape)
print("Unique listing_id values:", flats["listing_id"].nunique())
print("Unique property_id values:", room_scores["property_id"].nunique())
print("Duplicate listing_id values:", flats["listing_id"].duplicated().sum())
print("Duplicate property_id values:", room_scores["property_id"].duplicated().sum())

df = flats.merge(room_scores,left_on="listing_id",right_on="property_id",how="left",validate="one_to_one",indicator=True)

print("\nMerge results:")
display(df["_merge"].value_counts().rename_axis("Match status").to_frame("Count"))
df = df.drop(columns="_merge")

# %% [markdown]
# ## 2. Variable preparation
#
# The dependent variable is the natural logarithm of the asking price per square meter. Room condition is treated as a categorical variable, with level 4 as the reference category, as specified in the project task. A missing room-condition score is treated as a separate category, not as zero
#
# Renovation and building-type categories are standardized to lowercase. Building age is calculated relative to 2026. The month is extracted from the listings first seen date and used as a time control. Unknown categories are retained as "not specified"

# %%
# standardize categorical fields
cat_cols = ["renovation", "house_type", "bathroom", "balcony", "seller_type"]
for col in cat_cols:
    df[col] = df[col].astype("string").str.strip().str.lower().fillna("not specified")

df["renovation"] = df["renovation"].replace({
    "евроремонт": "euro",
    "без ремонта": "requires renovation"
})

df["price_per_m2"] = pd.to_numeric(df["price_per_m2"], errors="coerce")
df = df[df["price_per_m2"].gt(0)].copy()
df["log_ppm"] = np.log(df["price_per_m2"])

df["first_seen_at"] = pd.to_datetime(df["first_seen_at"], errors="coerce")
df["month"] = df["first_seen_at"].dt.to_period("M").astype("string").fillna("unknown")

room_vars = {
    "kitchen": "cond_kitchen",
    "bathroom": "cond_bathroom",
    "living": "cond_living_room"
}
for short, source in room_vars.items():
    df[short + "_condition"] = (
        pd.to_numeric(df[source], errors="coerce")
        .round().astype("Int64").astype("string").fillna("not rated")
    )

df["build_year"] = pd.to_numeric(df["build_year"], errors="coerce")
df["building_age"] = 2026 - df["build_year"]

counts_house = df["house_type"].value_counts()
df["house_type_model"] = df["house_type"].where(
    df["house_type"].map(counts_house) >= 20, "other"
)

numeric_controls = [
    "area_total", "rooms", "area_living", "area_kitchen", "floor",
    "floors_total", "ceiling_height", "building_age", "photo_count",
    "lat", "lon"
]
for col in numeric_controls:
    df[col] = pd.to_numeric(df[col], errors="coerce")
    df[col + "_missing"] = df[col].isna().astype(int)
    if df[col].notna().any():
        df[col] = df[col].fillna(df[col].median())

print("Final dataset shape:", df.shape)
print("Missing values in the dependent variable:", df["log_ppm"].isna().sum())
print("\\nRoom-condition distributions:")
for v in ["kitchen_condition", "bathroom_condition", "living_condition"]:
    print("\\n", v)
    display(df[v].value_counts(dropna=False).sort_index().to_frame("Count"))

# %% [markdown]
# ## 3. Descriptive statistics
#
# Before estimating regressions, we inspect the distributions of price, area, room-condition scores, renovation types, and building types. It is important to identify rare condition categories: estimates based on small groups may be imprecise and have large standard errors

# %%
display(df[["price", "area_total", "price_per_m2", "rooms",
            "floor", "floors_total", "build_year", "photo_count"]].describe().T)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(df["price_per_m2"].dropna(), bins=35)
axes[0].set_title("Asking price per m²")
axes[0].set_xlabel("RUB per m²")
axes[1].hist(df["log_ppm"].dropna(), bins=35)
axes[1].set_title("Log asking price per m²")
plt.tight_layout()
plt.show()

print("Share of missing values:")
display((df.isna().mean().sort_values(ascending=False)
         .rename("Missing share").to_frame().head(15)))

print("Building types:")
display(df["house_type_model"].value_counts().to_frame("Count"))
print("Renovation types:")
display(df["renovation"].value_counts().to_frame("Count"))

# %% [markdown]
# ## 4. Hedonic regression
#
# The specification:
#
#
# ![image.png](hedonic_regression.png)
#
# The available data do not contain postal codes, and the `district` field is populated for only a subset of listings. Therefore, the main specification uses available coordinates as an approximate control for location, while district fixed effects are examined separately on the subsample with a known district. Monthly effects are extracted from `first_seen_at`.
#
# We estimate nested models:    
# (1) room-condition scores only   
# (2) plus apartment characteristics   
# (3) plus building characteristics, renovation type, and geographic/time controls. We use HC3 robust standard errors

# %%
condition_terms = (
    'C(kitchen_condition, Treatment(reference="4")) + '
    'C(bathroom_condition, Treatment(reference="4")) + '
    'C(living_condition, Treatment(reference="4"))'
)

missing_terms = " + ".join([c + "_missing" for c in [
    "area_total", "rooms", "area_living", "area_kitchen", "floor",
    "floors_total", "ceiling_height", "building_age", "photo_count",
    "lat", "lon"
]])

formula_1 = "log_ppm ~ " + condition_terms
formula_2 = (
    "log_ppm ~ " + condition_terms +
    " + area_total + rooms + area_living + area_kitchen"
    " + floor + floors_total + ceiling_height"
    " + " + missing_terms
)
formula_3 = (
    formula_2 +
    " + building_age + C(house_type_model) + C(renovation)"
    " + C(bathroom) + C(balcony) + photo_count"
    " + lat + lon + C(month)"
)

models = {
    "M1: Room Conditions": smf.ols(formula_1, data=df).fit(cov_type="HC3"),
    "M2: + Apartment Characteristics": smf.ols(formula_2, data=df).fit(cov_type="HC3"),
    "M3: Full Model": smf.ols(formula_3, data=df).fit(cov_type="HC3")
}
fit_table = pd.DataFrame([
    {"Model": name, "N": int(m.nobs), "R²": m.rsquared,
     "Adj. R²": m.rsquared_adj, "AIC": m.aic, "BIC": m.bic}
    for name, m in models.items()
]).set_index("Model")
display(fit_table)

# %%
main_model = models["M3: Full Model"]
ci = main_model.conf_int()
coef_table = pd.DataFrame({
    "Coefficient": main_model.params,
    "Robust SE (HC3)": main_model.bse,
    "p-value": main_model.pvalues,
    "CI 2.5%": ci[0],
    "CI 97.5%": ci[1]})
coef_table["Effect, %"]=(np.exp(coef_table["Coefficient"])-1) * 100
display(coef_table.loc[coef_table.index.str.contains("condition", regex=False)].round(4))

# %% [markdown]
# ## 6. Building types, conditional price segments
#
# The question is whether the renovation premium differs across building types and price segments. For building types, we estimate interactions between room condition and building type. For price segments, we use quantile regression, which shows how associations differ across the lower, median, and upper parts of the conditional price distribution
#
# The sample should not be mechanically split by the realized dependent variable and differences between those groups interpreted as independent effects, as this may introduce selection bias. Instead, we use quantile regression as a supplementary analysis at τ=0.25, 0.50, and 0.75

# %%
# interaction model with building type
formula_house_inter = (
    "log_ppm ~ (" + condition_terms + ")*C(house_type_model)"
    + " + area_total + rooms + area_living + area_kitchen"
    + " + floor + floors_total + ceiling_height + building_age"
    + " + " + missing_terms
    + " + C(renovation) + C(bathroom) + C(balcony) + photo_count"
    + " + lat + lon + C(month)"
)
model_house_inter = smf.ols(formula_house_inter, data=df).fit(cov_type="HC3")

heterogeneity_fit = pd.DataFrame([
    {"Model": "Interactions with Building Type", "N": int(model_house_inter.nobs),
     "R²": model_house_inter.rsquared, "Adj. R²": model_house_inter.rsquared_adj}
]).set_index("Model")
display(heterogeneity_fit)

# optional quantile regression (run if needed):
# it may take substantially longer than OLS, so it is not included in the automated run.
# q25 = smf.quantreg(formula_3, data=df).fit(q=0.25, max_iter=2000)
# q50 = smf.quantreg(formula_3, data=df).fit(q=0.50, max_iter=2000)
# q75 = smf.quantreg(formula_3, data=df).fit(q=0.75, max_iter=2000)

# %% [markdown]
# ## 7. Robustness checks
#
# We conduct the robustness checks specified in the project brief:
# 1. Apartments with scores available for all three room types only
# 2. Total asking price instead of price per square meter
# 3. Subsample with a known district and district fixed effects
#
# We compare the signs, magnitudes, and statistical significance of the condition coefficients. The reduced sample size in robustness checks should also be reported

# %%
# baseline full specification for comparability
formula_base = formula_3

# check 1, observations with scores for all three room types
complete_rooms = df[
    df["kitchen_condition"].ne("not rated") &
    df["bathroom_condition"].ne("not rated") &
    df["living_condition"].ne("not rated")
].copy()
model_complete = smf.ols(formula_base, data=complete_rooms).fit(cov_type="HC3")

# check 2, dependent variable is the log of total asking price
df["log_price"] = np.log(df["price"].where(df["price"] > 0))
formula_total_price = formula_base.replace("log_ppm ~", "log_price ~")
model_total_price = smf.ols(formula_total_price, data=df).fit(cov_type="HC3")

# check 3, district fixed effects where district information is available
district_sample = df[df["district"].notna()].copy()
district_sample["district"] = district_sample["district"].astype(str).str.strip()
formula_district = formula_base + " + C(district)"
model_district = smf.ols(formula_district, data=district_sample).fit(cov_type="HC3")

robustness = pd.DataFrame([
    {"Check": "Main model, price per m²", "N": int(main_model.nobs),
     "R²": main_model.rsquared},
    {"Check": "All three room scores available", "N": int(model_complete.nobs),
     "R²": model_complete.rsquared},
    {"Check": "Total asking price", "N": int(model_total_price.nobs),
     "R²": model_total_price.rsquared},
    {"Check": "Known district only + district FE", "N": int(model_district.nobs),
     "R²": model_district.rsquared}
]).set_index("Check")
display(robustness)

# %% [markdown]
# ## 8. Summary table of room-condition coefficients
#
# The summary table includes only room-condition variables. For each specification, it reports the coefficient, robust standard error, p-value, and exact percentage effect

# %%
def extract_condition_results(model, model_name):
    ci = model.conf_int()
    out = pd.DataFrame({
        "Model": model_name,
        "Variable": model.params.index,
        "Coefficient": model.params.values,
        "Robust SE": model.bse.values,
        "p-value": model.pvalues.values,
        "CI 2.5%": ci[0].values,
        "CI 97.5%": ci[1].values
    })
    out = out[out["Variable"].str.contains("condition", regex=False)].copy()
    out["Effect, %"] = (np.exp(out["Coefficient"]) - 1) * 100
    return out

all_condition_results = pd.concat([
    extract_condition_results(m, name) for name, m in models.items()
], ignore_index=True)
display(all_condition_results.round(4))

# %% [markdown]
# ## 9. Exporting results
#
# The key tables can be saved to Excel for further usage. The cleaned merged dataset is also included

# %%
OUTPUT_FILE = "econometrics_results_final.xlsx"
with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
    fit_table.to_excel(writer, sheet_name="Model_fit")
    coef_table.to_excel(writer, sheet_name="M3_coefficients")
    all_condition_results.to_excel(writer, sheet_name="Condition_effects", index=False)
    robustness.to_excel(writer, sheet_name="Robustness")
    heterogeneity_fit.to_excel(writer, sheet_name="Heterogeneity")
    df.to_excel(writer, sheet_name="Analysis_data", index=False)

print(f"Results file saved: {OUTPUT_FILE}")

# %% [markdown]
# ## 10. Guidelines for interpreting the results
#
# When interpreting the results:
# - room-condition coefficients are interpreted relative to level 4
# - statistical significance is assessed using p-values and confidence intervals
# - do not claim a "premium" when confidence intervals are wide and the number of observations is small
# - comparisons of R² across models describe model fit and do not establish a causal mechanism
# - if coefficients change sign or statistical significance across robustness checks, this should be explicitly reported.
#
# **Data limitations:** the sample contains approximately 1,000 listings. These are asking prices rather than transaction prices. District information is missing for most observations, postal codes and comprehensive building fixed effects are unavailable, and room-condition scores may be endogenous to sellers photo selection

# %% [markdown]
# ## Hedonic regression results
#
# We needed to answer questions:
#
# 1. How large is the price difference associated with a room's condition?
# 2. Is this difference statistically significant?
# 3. Does the effect remain significant after adding control variables?
#
# In the first model, which included only room-condition scores, living-room conditions 1, 2 and 3 were associated with significantly lower prices per square metre: **−26.0%, −24.9% and −18.4%**, respectively, compared with condition 4. Kitchen condition 3 showed a significant positive association of **+7.1%**
#
# After adding apartment characteristics, the living-room effects became smaller but remained statistically significant. The kitchen effect, however, was no longer significant
#
# In the full model, which also controlled for building characteristics, renovation type, location and time, almost all room-condition effects lost statistical significance. The only exception was bathroom condition 2, with an estimated **+38.6%** difference. However, this result should be treated with caution because it is based on only 14 observations
#
# **Overall, the results suggest that the relationship between room condition and  price weakens substantially once other property characteristics are taken into account. We therefore can not establish a clear independent price premium for better room condition. These are conditional associations, not evidence of a causal renovation effect.**
#
# ## Key limitations
#
# Three issues should be considered:
#
# 1. **Small categories:** Kitchen condition 2 has only one observation, while bathroom condition 2 has 14. Their estimates may be unstable
# 2. **Multiple testing:** We test many coefficients, so significant p-values should be checked using a multiple-testing correction
# 3. **Multicollinearity:** Room-condition scores may overlap with the renovation-type variable. We should check whether these variables capture similar information

# %% [markdown]
# ## 11. Prediction
#
# We test whether machine assessed room condition adds predictive information beyond standard listing fields and reported by seller renovation category. We compare four specifications (A-D) using the same training, validation, and test sets:
#
# - **A:** listing characteristics without the seller reported renovation field or machine assessed room scores
# - **B:** A + the seller reported renovation field
# - **C:** A + machine assessed kitchen, bathroom, and living-room condition
# - **D:** A + the seller reported renovation field + machine ssessed room condition
#
# For each specification, we estimate a linear hedonic regression(Ridge) and XGBoost. The target variable is the log asking price per square meter. MAPE and MdAPE are calculated after converting predictions back to RUB per square meter R squared is calculated on log price. Splitting is performed by building groups:listings from the same building must not appear in both the training and test sets. Hyperparameters are selected using the validation set

# %%
# prediction with one building-group split for all eight models
from sklearn.model_selection import GroupShuffleSplit, ParameterGrid
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

forecast_df = df.copy().reset_index(drop=True)
_parent = list(range(len(forecast_df)))
def _find(x):
    while _parent[x] != x:
        _parent[x] = _parent[_parent[x]]
        x = _parent[x]
    return x
def _union(a, b):
    ra, rb = _find(a), _find(b)
    if ra != rb:
        _parent[rb] = ra

forecast_df["_address_group_key"] = (
    forecast_df["address"].astype("string").str.strip().str.lower()
)
for key_col in ["house_id", "_address_group_key"]:
    valid = forecast_df[key_col].notna()
    for _, idxs in forecast_df.loc[valid].groupby(key_col, sort=False).groups.items():
        idxs = list(idxs)
        for j in idxs[1:]:
            _union(idxs[0], j)
forecast_df["_house_group"] = [_find(i) for i in range(len(forecast_df))]

forecast_df["forecast_month"] = pd.to_datetime(
    forecast_df["first_seen_at"], errors="coerce"
).dt.to_period("M").astype("string")

# do not include identifiers,raw addresses, update dates, or target variables as predictors
base_numeric = [
    "area_total", "rooms", "area_living", "area_kitchen", "floor",
    "floors_total", "ceiling_height", "build_year", "photo_count", "lat", "lon"
]
base_categorical = [
    "platform", "bathroom", "balcony", "house_type", "seller_type", "forecast_month"
]
repair_feature = ["renovation"]
condition_features = [
    "kitchen_condition", "bathroom_condition", "living_condition"
]
feature_sets = {
    "A": base_numeric + base_categorical,
    "B": base_numeric + base_categorical + repair_feature,
    "C": base_numeric + base_categorical + condition_features,
    "D": base_numeric + base_categorical + repair_feature + condition_features,
}
target = forecast_df["log_ppm"].astype(float)
groups = forecast_df["_house_group"]

#first hold out the testing set (15%) then create a valid set
gss_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
trainval_idx, test_idx = next(gss_test.split(forecast_df, target, groups))
gss_val = GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=43)
train_rel, val_rel = next(gss_val.split(
    forecast_df.iloc[trainval_idx],
    target.iloc[trainval_idx],
    groups.iloc[trainval_idx]
))
train_idx = trainval_idx[train_rel]
val_idx = trainval_idx[val_rel]

train_groups = set(groups.iloc[train_idx])
val_groups = set(groups.iloc[val_idx])
test_groups = set(groups.iloc[test_idx])
assert train_groups.isdisjoint(val_groups)
assert train_groups.isdisjoint(test_groups)
assert val_groups.isdisjoint(test_groups)

print(f"Sample sizes: train={len(train_idx)}, validation={len(val_idx)}, test={len(test_idx)}")
print(f"Test-set share: {len(test_idx)/len(forecast_df):.1%}")
print("There is no overlap in building groups across the splits.")

def make_preprocessor(features):
    numeric = [c for c in features if c in base_numeric]
    categorical = [c for c in features if c not in numeric]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="not specified")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical)
    ])

def prediction_metrics(y_log_true, y_log_pred):
    actual = np.exp(np.asarray(y_log_true))
    predicted = np.exp(np.asarray(y_log_pred))
    ape = np.abs((actual - predicted) / actual) * 100
    return {
        "MAPE, %": float(np.mean(ape)),
        "MdAPE, %": float(np.median(ape)),
        "MedAE, RUB/m²": float(np.median(np.abs(actual - predicted))),
        "R2 (log price/m2)": float(r2_score(y_log_true, y_log_pred))
    }

results, fitted_models, validation_results = [], {}, []
xgb_grid = list(ParameterGrid({
    "max_depth": [2, 3],
    "n_estimators": [250, 500],
    "learning_rate": [0.03, 0.07],
    "subsample": [0.8],
    "colsample_bytree": [0.8]
}))

for set_name, features in feature_sets.items():
    X = forecast_df[features]
    X_train, X_val, X_test = X.iloc[train_idx], X.iloc[val_idx], X.iloc[test_idx]
    y_train, y_val, y_test = target.iloc[train_idx], target.iloc[val_idx], target.iloc[test_idx]

    # linear hedonic model, where alpha is selected using the validation set only
    best_linear, best_alpha, best_linear_mape = None, None, np.inf
    for alpha in [0.1, 1.0, 10.0, 100.0]:
        candidate = Pipeline([
            ("prep", make_preprocessor(features)),
            ("model", Ridge(alpha=alpha))
        ])
        candidate.fit(X_train, y_train)
        candidate_mape = prediction_metrics(
            y_val, candidate.predict(X_val)
        )["MAPE, %"]
        if candidate_mape < best_linear_mape:
            best_linear, best_alpha, best_linear_mape = candidate, alpha, candidate_mape

    linear_pipe = best_linear
    val_m = prediction_metrics(y_val, linear_pipe.predict(X_val))
    test_m = prediction_metrics(y_test, linear_pipe.predict(X_test))
    results.append({
        "Feature Set": set_name, "Algorithm": "Hedonic Regression",
        **test_m, "Validation MAPE, %": val_m["MAPE, %"],
        "Parameters": f"Ridge alpha={best_alpha}"
    })
    validation_results.append({
        "Feature Set": set_name, "Algorithm": "Hedonic Regression",
        **val_m, "Parameters": f"Ridge alpha={best_alpha}"
    })
    fitted_models[(set_name, "Hedonic Regression")] = linear_pipe

    #fit the preprocessor on the training set and select parameters on validation (xgboost)
    prep = make_preprocessor(features)
    Xt, Xv, Xte = prep.fit_transform(X_train), prep.transform(X_val), prep.transform(X_test)
    best_model, best_val_mape, best_params = None, np.inf, None
    for params in xgb_grid:
        candidate = XGBRegressor(
            objective="reg:squarederror", random_state=42, n_jobs=4,
            reg_lambda=5, **params
        )
        candidate.fit(Xt, y_train)
        candidate_mape = prediction_metrics(y_val, candidate.predict(Xv))["MAPE, %"]
        if candidate_mape < best_val_mape:
            best_model, best_val_mape, best_params = candidate, candidate_mape, params

    pred_test = best_model.predict(Xte)
    test_m = prediction_metrics(y_test, pred_test)
    val_m = prediction_metrics(y_val, best_model.predict(Xv))
    results.append({
        "Feature Set": set_name, "Algorithm": "XGBoost",
        **test_m, "Validation MAPE, %": val_m["MAPE, %"],
        "Parameters": str(best_params)
    })
    validation_results.append({
        "Feature Set": set_name, "Algorithm": "XGBoost",
        **val_m, "Parameters": str(best_params)
    })
    fitted_models[(set_name, "XGBoost")] = {
        "preprocessor": prep, "model": best_model,
        "params": best_params, "X_test_transformed": Xte
    }
    print(f"Feature set {set_name}: XGBoost parameters selected on validation = {best_params}")

forecast_results = pd.DataFrame(results)
forecast_validation = pd.DataFrame(validation_results)
display(forecast_results.sort_values(["Algorithm", "Feature Set"]).round(3))

# %% [markdown]
# ## 12. Prediction results and interpretation
#
# Models are compared only on the test set, which was not used for training or hyperparameter selection.Lower MAPE, MdAPE, and MedAE indicates more accurate predictions, while higher R squared shows a better fit to variation in log price per square meter
#
# - **C vs A** shows whether machine assessments add information without the seller reported renovation field
# - **D vs B** shows whether machine assessments improve predictions beyond the seller reported renovation field
# - **B vs A** shows the contribution of the seller reported renovation field
# - **D vs A** shows the combined predictive value of the two information sources
#
# MAPE is sensitive to a small number of very large errors, so it should be interpreted together with MdAPE, MedAE in rub per square meter, and R squared. SHAP values below are calculated for xgboost using the full D feature set and describe feature contributions to predictions, not causal effects

# %%
#automated interpretation of test set results
def metric_row(set_name, algorithm):
    return forecast_results[
        (forecast_results["Feature Set"] == set_name) &
        (forecast_results["Algorithm"] == algorithm)
    ].iloc[0]

for algorithm in ["Hedonic Regression", "XGBoost"]:
    print("\n" + "="*85)
    print(algorithm)
    print("="*85)
    a, b, c, d = [metric_row(s, algorithm) for s in "ABCD"]
    print(f"A: MAPE={a['MAPE, %']:.2f}%, MdAPE={a['MdAPE, %']:.2f}%, "
          f"R²={a['R2 (log price/m2)']:.3f}.")
    print(f"B vs A — change in MAPE: {b['MAPE, %']-a['MAPE, %']:+.2f} pp")
    print(f"C vs A — change in MAPE: {c['MAPE, %']-a['MAPE, %']:+.2f} pp")
    print(f"D vs B — change in MAPE: {d['MAPE, %']-b['MAPE, %']:+.2f} pp")
    print(f"D vs A — change in MAPE: {d['MAPE, %']-a['MAPE, %']:+.2f} pp")
    print(f"Final model D: MAPE={d['MAPE, %']:.2f}%, "
          f"MdAPE={d['MdAPE, %']:.2f}%, R²={d['R2 (log price/m2)']:.3f}.")

comparison_rows = []
for algorithm in ["Hedonic Regression", "XGBoost"]:
    base = metric_row("A", algorithm)
    for set_name in "BCD":
        row = metric_row(set_name, algorithm)
        comparison_rows.append({
            "Algorithm": algorithm, "Comparison": f"{set_name} vs. A",
            "Δ MAPE, pp": row["MAPE, %"] - base["MAPE, %"],
            "Δ MdAPE, pp": row["MdAPE, %"] - base["MdAPE, %"],
            "Δ MedAE, RUB/m²": row["MedAE, RUB/m²"] - base["MedAE, RUB/m²"],
            "Δ R²": row["R2 (log price/m2)"] - base["R2 (log price/m2)"]
        })
forecast_comparison = pd.DataFrame(comparison_rows)
display(forecast_comparison.round(3))

# SHAP values for the full D using xgboost
import shap
xgb_d = fitted_models[("D", "XGBoost")]
feature_names = xgb_d["preprocessor"].get_feature_names_out()
X_shap = xgb_d["X_test_transformed"]
if X_shap.shape[0] > 200:
    rng = np.random.default_rng(42)
    shap_rows = np.sort(rng.choice(X_shap.shape[0], size=200, replace=False))
    X_shap = X_shap[shap_rows]

explainer = shap.TreeExplainer(xgb_d["model"])
shap_values = explainer.shap_values(X_shap)
shap_importance = pd.DataFrame({
    "Feature": feature_names,
    "Mean Absolute SHAP": np.abs(shap_values).mean(axis=0)
}).sort_values("Mean Absolute SHAP", ascending=False)
display(shap_importance.head(25).round(4))
shap.summary_plot(shap_values, X_shap, feature_names=feature_names, max_display=20)

# here export metrics and SHAP values in separate file
forecast_output = "forecast_results_spb.xlsx"
with pd.ExcelWriter(forecast_output, engine="openpyxl") as writer:
    forecast_results.to_excel(writer, sheet_name="Test_metrics", index=False)
    forecast_validation.to_excel(writer, sheet_name="Validation_metrics", index=False)
    forecast_comparison.to_excel(writer, sheet_name="Comparison_vs_A", index=False)
    shap_importance.to_excel(writer, sheet_name="SHAP_importance", index=False)
print(f"Forecast results saved to: {forecast_output}")


# %% [markdown]
# # Comparison of predictions
#
# We compare hedonic regression and xgboost using:
#
# - **A:** Standard listing characteristics
# - **B:** A + seller reported renovation
# - **C:** A + machine assessed room condition
# - **D:** A + both renovation information and machine assessed room condition
#
# All models are evaluated on the same test sample
#
# ### 1) Hedonic regression
#
# The baseline model(A) achieves a MAPE 31.82% and R squared 0.248
#
# Adding seller-reported renovation information(B) makes the results worse: MAPE increases by 12.96 percentage points, and R squared falls by 0.11
#
# Adding machine assessed room condition alone(C) slightly improves MAPE by 0.80 and increases R squared by 0.027.However,MdAPE becomes slightly worse
#
# The combined model(D) performs best in terms of MAPE, gets 28.89%, compared with 31.82% for the baseline. R squared also increases to 0.334, although MdAPE rises slightly to 15.92%
#
# D performs much better than B, with MAPE lower by 15.89 percentage points. This suggests that machine assessed room condition may help offset the poor performance of seller reported renovation information in the linear model
#
# ### 2) XGBoost
#
# XGBoost outperforms hedonic regression across all four specifications
#
# The baseline model(A) achieves MAPE 19.30% and R squared 0.601
#
# Adding seller reported renovation information(B) improves all key metrics. MAPE falls by 0.92, MdAPE by 0.44 points, and R squared increases by 0.024
#
# In contrast, adding machine assessed room condition alone(C) does not improve percentage error metrics. MAPE and MdAPE increase slightly, while R squared improves only marginally
#
# The combined model(D) reaches MAPE 18.57% and R squared 0.641. Compared with the baseline, MAPE improves by 0.74 points and R squared increases by 0.040. However, MdAPE becomes slightly worse
#
# What is important, D does not outperform B: adding machine assessed room condition to seller reported renovation information increases MAPE by 0.18
#
# **Overall, the results show that XGBoost predicts prices more accurately than hedonic regression. Seller reported renovation information improves performance of XGBoost, while machine assessed room condition alone provides no clear improvement. Combining both types of renovation information also does not outperform seller reported information alone**

# %% [markdown]
# # SHAP Analysis
#
# To better understand the predictions generated by XGBoost, we use SHAP values to measure the average absolute contribution of each feature to the models predictions
#
# Most important features are
# 1. **Total apartment area**, the strongest predictor, with a mean absolute SHAP value of 0.095
# 2. **Latitude**, 0.075, indicates importance of geographic location
# 3. **Designer renovation**, 0.051, suggests that this renovation category contributes meaningfully to price predictions
# 4. **Listing platform **(Avito), 0.049
# 5. **Number of rooms** , 0.047
# 6. **Longitude** , 0.043
# 7. **Kitchen area** , 0.036
# 8. **Separate bathroom** , 0.032
#
# Building age, publication month, number of photographs, and living area also contribute to the models predictions
#
# The SHAP results indicate that structural and locational characteristics play a major role in explaining the models predictions. Renovation information also contributes, the designer renovation category particularly
#
# **Overall, the findings suggest that machine assessed interior condition has limited incremental predictive value in the current dataset, while XGBoost provides a substantially more accurate forecasting framework than linear hedonic regression**
