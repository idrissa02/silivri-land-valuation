# Phase 3 — Machine Learning Model Training and Evaluation

Generated 2026-12-15T08:41:19.317915+00:00. All six supplied inputs were read-only and their SHA-256 hashes checked before and after. Exactly 296 observations were retained. No Phase 4/Web GIS work was started.

## 1. Introduction

Three regression algorithms were compared for land asking price per square metre: Random Forest, XGBoost, and Gradient Boosting. Each was evaluated with the original TL/m² target and its natural logarithm. Model selection uses nested spatial validation, not training fit alone. This analysis estimates listing asking prices, not verified transaction values.

## 2. Dataset and Target Variable

The authoritative input was `data/processed/silivri_land_listings_public.gpkg`, layer `value_points_accessibility_final`, CRS EPSG:32635. It contains 296 unique listings; CSV attributes matched the GeoPackage for all predictor and target values. The target is positive and complete for all 296 listings. Price range: 764.53–38,333.33 TL/m²; median: 9,571.61 TL/m².

The primary response is `price_per_m2_tl`. For the second response, the model fits ln(TL/m²), then predictions are exponentiated before computing all R², RMSE, and MAE metrics in TL/m². The log target reduces the leverage of the right tail and emphasizes relative differences, but the simple exponential back-transform can estimate a conditional median/geometric mean rather than an unbiased arithmetic mean. No smearing correction was applied. Model predictions do not use `price_tl`, either price-per-m² target, target-derived features, anonymous record keys, URLs, filenames, direct coordinates, LISA labels, or review metadata.

## 3. Predictor Selection

The 21 candidate predictors were selected by the supplied domain list and Phase 1 data-quality review: parcel area; zoning and title attributes; seller category; neighbourhood; nine accessibility distances; and five environmental variables. Categorical: `imar_durumu, tapu_durumu, kimden, gabari, neighborhood`. Numeric: `area_m2, kaks_emsal, distance_to_center_km, distance_to_highway_km, distance_to_main_road_km, distance_to_bus_stop_km, distance_to_school_km, distance_to_hospital_km, distance_to_park_km, distance_to_coast_km, distance_to_settlement_km, NDVI_1, NDBI_1, MNDWI_1, Slope_1, Elevation_1`. Coordinates were used only to create spatial groups. Target-related price fields and technical/review metadata were excluded. The Phase 2 LISA fields were read for coverage validation only and were not predictors.

## 4. Missing-Value Treatment

Missingness counts below come from the selected modelling predictors. Numeric predictors use training-fold median imputation; categorical predictors use training-fold most-frequent imputation. Missingness indicators are included for each predictor with any missing values. All imputers and encoders are inside the pipeline and refit only on each inner/outer training partition. Validation rows are transformed with the fitted training-fold pipeline. Targets are never imputed.

| Predictor | Missing values | Treatment |
|---|---:|---|
| `area_m2` | 0 | median imputation + missingness indicator |
| `kaks_emsal` | 92 | median imputation + missingness indicator |
| `distance_to_center_km` | 0 | median imputation + missingness indicator |
| `distance_to_highway_km` | 0 | median imputation + missingness indicator |
| `distance_to_main_road_km` | 0 | median imputation + missingness indicator |
| `distance_to_bus_stop_km` | 0 | median imputation + missingness indicator |
| `distance_to_school_km` | 0 | median imputation + missingness indicator |
| `distance_to_hospital_km` | 0 | median imputation + missingness indicator |
| `distance_to_park_km` | 0 | median imputation + missingness indicator |
| `distance_to_coast_km` | 0 | median imputation + missingness indicator |
| `distance_to_settlement_km` | 0 | median imputation + missingness indicator |
| `NDVI_1` | 45 | median imputation + missingness indicator |
| `NDBI_1` | 45 | median imputation + missingness indicator |
| `MNDWI_1` | 45 | median imputation + missingness indicator |
| `Slope_1` | 45 | median imputation + missingness indicator |
| `Elevation_1` | 45 | median imputation + missingness indicator |
| `imar_durumu` | 0 | most-frequent imputation + missingness indicator |
| `tapu_durumu` | 0 | most-frequent imputation + missingness indicator |
| `kimden` | 0 | most-frequent imputation + missingness indicator |
| `gabari` | 97 | most-frequent imputation + missingness indicator |
| `neighborhood` | 0 | most-frequent imputation + missingness indicator |

An environmental sensitivity analysis reran the selected algorithm/target with the five environmental variables and their indicators, then without them, using the same outer spatial folds and tuning procedure. Mean outer-fold RMSE was 4,880 TL/m² with environmental features and 4,893 TL/m² without them. This difference is descriptive at this sample size; it does not prove that missingness caused the change.

## 5. Spatial Cross-Validation Methodology

Projected coordinates from EPSG:32635 were divided into five KMeans geographic groups (seed 20261215); `GroupKFold` held each complete group out once. The same outer groups were used for all model/target combinations. Hyperparameters were tuned using inner spatial `GroupKFold` splits made only within each outer training set. Feature preprocessing was fitted only on the inner training partition. All fold sizes are:

| Outer fold | Training listings | Held-out listings | Held-out spatial group |
|---:|---:|---:|---|
| 1 | 181 | 115 | 1 |
| 2 | 224 | 72 | 2 |
| 3 | 252 | 44 | 0 |
| 4 | 261 | 35 | 3 |
| 5 | 266 | 30 | 4 |

No spatial group appears in both train and validation within a fold. This gives geographically grouped validation, though there is no buffer around cluster boundaries and adjacent groups can be near each other. Fold assignments are in `spatial_fold_assignments.csv`; counts are in `spatial_fold_summary.csv`.

## 6. Model Configurations

A small four-setting grid was evaluated per algorithm, separately inside nested spatial folds. Random Forest varied `max_features` and `min_samples_leaf` (300 trees); XGBoost varied tree depth (2/3) and 160/280 boosting rounds (learning rate 0.04, subsampling and regularization); Gradient Boosting varied depth (1/2) and 120/240 estimators (learning rate 0.04, Huber loss). Seeds are fixed. Selected outer-fold hyperparameters are recorded in `fold_metrics.csv`; the final all-record refit configuration is in `model_metadata.json`.

## 7. Model Performance Comparison

All metrics below are calculated on held-out spatial folds and expressed in original TL/m² after reversing log predictions. Values are fold mean ± sample standard deviation. Full fold-level results are in `fold_metrics.csv`.

| Model | Target | R² mean ± SD | RMSE TL/m² mean ± SD | MAE TL/m² mean ± SD |
|---|---|---:|---:|---:|
| Gradient Boosting | `log_price_per_m2_tl` | 0.256 ± 0.233 | 4,880 ± 2,604 | 3,747 ± 2,153 |
| XGBoost | `log_price_per_m2_tl` | 0.249 ± 0.270 | 4,901 ± 2,605 | 3,782 ± 2,198 |
| XGBoost | `price_per_m2_tl` | 0.091 ± 0.140 | 5,202 ± 2,021 | 4,075 ± 1,712 |
| Random Forest | `log_price_per_m2_tl` | 0.049 ± 0.473 | 5,538 ± 3,191 | 4,305 ± 2,812 |
| Gradient Boosting | `price_per_m2_tl` | -0.016 ± 0.255 | 5,592 ± 2,534 | 4,444 ± 2,177 |
| Random Forest | `price_per_m2_tl` | -0.042 ± 0.255 | 5,607 ± 2,335 | 4,443 ± 1,955 |

The selected configuration is **Gradient Boosting** with target **`log_price_per_m2_tl`**, chosen by lowest mean outer-fold RMSE (MAE used as tie-breaker). Its spatial-fold mean R² is 0.256 ± 0.233, RMSE 4,880 ± 2,604 TL/m², and MAE 3,747 ± 2,153 TL/m². Pooled OOF metrics across all 296 predictions: R²=0.488, RMSE=5,650, MAE=4,024 TL/m².

Its mean in-sample training RMSE was 2,807 TL/m²; mean validation RMSE was 4,880 TL/m² (validation/train ratio 1.74). This gap is an overfit diagnostic, not a separate test estimate. Fold variation is reported above.

## 8. Baseline Comparison

The baseline predicts each training fold’s median price per m² for that fold’s validation listings. Baseline spatial-fold mean RMSE was 8,981 ± 3,819 TL/m², mean MAE 7,841 TL/m² and mean fold R² -2.065. The selected model’s RMSE was lower than the fold baseline in **5/5 folds**. See `baseline_comparison.csv` for every model/target/fold and summary rows. This comparison indicates whether improvement is consistent across the chosen geographic holdouts; it does not establish performance outside the sampled geography or time period.

## 9. Feature Importance and SHAP

Explainability result: **success**. SHAP values explain the final refitted Gradient Boosting predictions in log-price model-output units. The SHAP calculation explains the fitted model; it is not an independent validation result and does not establish causation.

Top grouped predictors by SHAP mean absolute value:

| Source variable | Importance | Native tree importance |
|---|---:|---:|
| `imar_durumu` | 0.303235 | 0.379691 |
| `distance_to_coast_km` | 0.222246 | 0.289831 |
| `kaks_emsal` | 0.122657 | 0.0536556 |
| `distance_to_hospital_km` | 0.107132 | 0.0759686 |
| `area_m2` | 0.106987 | 0.0382285 |
| `distance_to_main_road_km` | 0.0772787 | 0.0405547 |
| `distance_to_highway_km` | 0.0549342 | 0.0338179 |
| `gabari` | 0.0421463 | 0.0184609 |
| `distance_to_center_km` | 0.0415441 | 0.0138204 |
| `tapu_durumu` | 0.040517 | 0.0245661 |

Encoded feature values and importance scores are in `feature_importance.csv`. SHAP summary/bar plots and low/median/high individual explanations (where supported) are in `figures/`. Individual examples explain the final fit, not the outer-fold predictions. Importance describes model behavior, not causal effects.

## 10. Residual Analysis

Residuals are **out-of-fold** errors for the selected configuration: observed minus prediction in TL/m². Every listing has exactly one held-out prediction. Figures show actual versus OOF predicted values, residual distribution, residuals versus predictions, and the mapped residuals. The table `residual_analysis.csv` includes anonymous record key, observed and predicted values, residual, spatial validation fold, and group.

Using the Phase 2 k=8 symmetrized-neighbour KNN graph with row-standardized weights, Global Moran’s I for the OOF residuals was **0.5435** (expected -0.00339; permutation pseudo-p=0.0001; z=20.876; 9,999 permutations). A significant positive value would indicate residuals remain spatially clustered; a nonsignificant result would mean this test did not detect such clustering at the chosen threshold. This diagnostic uses only OOF predictions, never in-sample residuals. Results are in `residual_morans_i.csv`.

![Actual versus OOF predicted](figures/actual_vs_oof_predicted.png)

![OOF residual distribution](figures/oof_residual_distribution.png)

![OOF residuals versus prediction](figures/oof_residuals_vs_predicted.png)

![Mapped OOF residuals](figures/oof_residuals_map.png)

![Spatial validation groups](figures/spatial_validation_folds.png)

## 11. Limitations

- The dataset is small (296 listings), and spatially held-out fold scores vary; the selected model should be considered a candidate decision-support model, not a reliable appraisal without external validation.
- KMeans geographic groups are one defensible blocking choice; no buffer was used, and adjacent validation/training regions may border.
- The search is intentionally small and nested spatial CV is computationally feasible but does not cover every possible model configuration.
- Environmental fields each have 45 missing values; zoning predictors KAKS and Gabari are also incomplete. Imputation indicators mitigate information loss but do not resolve the underlying missingness mechanism.
- Asking prices may differ from transaction prices. Approximate listing locations are not verified parcel centroids.
- Log predictions were simply exponentiated; no retransformation bias correction was applied.
- SHAP values and tree importance are model explanations, not causes of land value.
- No external dataset or future sale records were available for temporal or external validation.

## 12. Selected Model and Conclusion

The provisional selection is **Gradient Boosting (log_price_per_m2_tl)**, because it had the lowest mean nested spatial-fold RMSE among the six algorithm/target combinations. It achieved RMSE 4,880 ± 2,604 TL/m², MAE 3,747 ± 2,153 TL/m², and R² 0.256 ± 0.233. It beat the training-median baseline on 5 of 5 spatial folds. Whether it is suitable for decision support should be judged against the limitations and residual Moran result above, not R² alone.

After this comparison, the selected pipeline was tuned with spatial folds using all 296 rows and refitted on all 296. The serialized artifact is for later use; its full-data fit is **not** a validation score. Model metadata records target, features, hyperparameters, timestamp, CV metrics, missingness treatment, software versions, and input hashes.

## Reproducibility

Run `python reports/phase3_machine_learning/phase3_model_training.py` from the project root in the isolated environment. Package versions are recorded in `model_metadata.json`; predictor processing and model search are deterministic under the fixed seed. No Phase 4/Web GIS application was created.
