# Phase 2 — Spatial Autocorrelation Analysis

Generated using the isolated analysis environment; source files were opened read-only. No machine-learning model was trained.

## 1. Introduction

This phase tests whether asking prices per square metre are spatially patterned among the 296 Silivri land listings. Global Moran’s I tests overall spatial association; Local Moran’s I (LISA) identifies local association patterns. These are spatial association measures, not causal tests.

## 2. Dataset and Spatial Variables

The authoritative layer is `data/processed/silivri_land_listings_public.gpkg`, layer `value_points_accessibility_final`; the corresponding CSV was checked against it by anonymous record key and `price_per_m2_tl`. Exactly 296 observations were analyzed, with 296 unique non-null anonymous record keys. All price-per-m² values were finite and positive. The GeoPackage CRS is EPSG:32635 and all 296 geometries are valid, non-empty points. Price per m² ranges from 764.53 to 38,333.33 TL/m² (median 9,571.61). Phase 1 found a right-skewed price-per-m² distribution; its calculated skewness in this run is 0.931. The natural logarithm reduces the influence of high-end values and can make a strongly right-skewed distribution more symmetric, although it does not guarantee normality.

## 3. Spatial Weights Methodology

Euclidean distance in the projected EPSG:32635 coordinates was used to form K-nearest-neighbours weights at k=6, 8, and 10. The directed neighbor lists were symmetrized by taking the union of links, then row-standardized. The primary specification is k=8. All weights constructions cover all observations; see `spatial_weights_summary.md` for neighbor counts, graph components, islands, row sums, and the important distinction between symmetric adjacency and potentially asymmetric row-standardized numeric weights. KNN is suitable here because listing density is uneven: each point receives a fixed minimum number of nearby links without imposing one distance threshold that could leave sparse-area points isolated.

Permutation inference used **9,999 permutations** with fixed seeds for reproducibility. The global pseudo p-values are permutation based. Local pseudo p-values were adjusted across all 296 locations separately for each outcome using Benjamini–Hochberg false discovery rate (FDR), with q≤0.05 as the significance threshold.

## 4. Global Moran’s I Results

| Variable | k | Moran’s I | Expected I | Permutation pseudo p | Permutations | Permutation z |
|---|---:|---:|---:|---:|---:|---:|
| `price_per_m2_tl` | 6 | 0.66618 | -0.00339 | 0.0001 | 9,999 | 22.195 |
| `log_price_per_m2_tl` | 6 | 0.63592 | -0.00339 | 0.0001 | 9,999 | 21.215 |
| `price_per_m2_tl` | 8 | 0.62692 | -0.00339 | 0.0001 | 9,999 | 24.023 |
| `log_price_per_m2_tl` | 8 | 0.60047 | -0.00339 | 0.0001 | 9,999 | 23.480 |
| `price_per_m2_tl` | 10 | 0.60397 | -0.00339 | 0.0001 | 9,999 | 26.203 |
| `log_price_per_m2_tl` | 10 | 0.58405 | -0.00339 | 0.0001 | 9,999 | 25.496 |

Expected I under spatial randomness is −1/(n−1), approximately **-0.00339**. A positive I indicates similar values tend to be neighbors; negative I indicates dissimilar neighbors. Results by outcome and k are interpreted as follows:

- `price_per_m2_tl`, k=6: I=0.6662, p=0.0001; positive spatial autocorrelation.
- `log_price_per_m2_tl`, k=6: I=0.6359, p=0.0001; positive spatial autocorrelation.
- `price_per_m2_tl`, k=8: I=0.6269, p=0.0001; positive spatial autocorrelation.
- `log_price_per_m2_tl`, k=8: I=0.6005, p=0.0001; positive spatial autocorrelation.
- `price_per_m2_tl`, k=10: I=0.6040, p=0.0001; positive spatial autocorrelation.
- `log_price_per_m2_tl`, k=10: I=0.5840, p=0.0001; positive spatial autocorrelation.

## 5. Sensitivity Analysis

The k=6, 8, and 10 results are reported side by side above. Across specifications, raw-price I ranges from 0.6040 to 0.6662; log-price I ranges from 0.5840 to 0.6359. Permutation p-values may vary with the weights specification; significance is claimed only where the reported pseudo p-value is ≤0.05. No outlier deletion sensitivity was performed: all 296 listings, including all 195 Phase 1 IQR flags, remain in the analysis.

## 6. Local Moran’s I (LISA) Results

Local Moran’s I was calculated with the primary symmetric-adjacency, row-standardized k=8 weights. The local permutation p-values use conditional randomization and 9,999 permutations. Benjamini–Hochberg FDR correction is applied separately to the 296 tests for each outcome.

### `price_per_m2_tl`

FDR-significant locations: **161 / 296**. Cluster counts: High-High: 54, High-Low: 6, Low-High: 5, Low-Low: 96, Not significant: 135.
### `log_price_per_m2_tl`

FDR-significant locations: **176 / 296**. Cluster counts: High-High: 95, High-Low: 10, Low-Low: 71, Not significant: 120.

A significant High-High (HH) observation has an above-average standardized value and above-average neighbors; Low-Low (LL) has below-average values and neighbors. High-Low (HL) and Low-High (LH) are local spatial outlier patterns. “Not significant” means the location did not pass the adjusted threshold, not that its local association is proven absent. Exact location-level statistics and classifications are in `lisa_results_public.csv`.

## 7. Spatial Cluster Maps

All maps use the projected GeoPackage points and include the source note that listing coordinates may be approximate, not verified parcel centroids. The price map shows observed asking price per m²; LISA maps show FDR-adjusted categories and significance status.

![All listings](figures/all_296_listing_points.png)

![Price per m²](figures/price_per_m2_spatial_distribution.png)

![Raw-price LISA clusters](figures/lisa_clusters_raw.png)

![Raw-price LISA significance](figures/lisa_significance_raw.png)

![Log-price LISA clusters](figures/lisa_clusters_log.png)

![Log-price LISA significance](figures/lisa_significance_log.png)

Moran scatterplots are available for both original and log price in `figures/`.

## 8. Interpretation and Discussion

Global statistics summarize the overall tendency for neighboring listings to have similar or dissimilar asking prices under the selected weights. Local categories identify specific high/low spatial patterns only where FDR-adjusted permutation evidence meets the chosen threshold. Differences between raw and logged results can indicate sensitivity to price skewness and large values. KNN sensitivity checks show whether the broad conclusion depends on the number of neighbors. These findings describe spatial association and do not show that proximity or any other factor caused asking prices.

## 9. Limitations

- Listing coordinates can be approximate and are not independently verified parcel centroids; point-based neighborhood relationships may therefore differ from parcel-level relationships.
- Symmetrizing KNN guarantees mutual adjacency, but row-standardized weights are not generally numerically symmetric when node degrees differ. The actual transformation is documented in the weights summary.
- KNN conclusions depend on k; k=6/8/10 are sensitivity specifications, not a search for the most significant result.
- Local p-values require multiple-testing correction; FDR controls the expected false discovery proportion under its assumptions, not the probability that every flagged location is correct.
- Spatial autocorrelation does not establish causation and is not a predictive model.
- All listings are used; no IQR flags are removed. No environmental-variable imputation is relevant or performed.
- No Moran’s I for model residuals, Moran’s I/LISA on environmental variables, or Phase 3 modelling was performed.

## 10. Conclusion

The estimated global and local spatial association results for both raw and log price are reported with permutation inference and k=6/8/10 sensitivity checks. See the result tables and maps above for which outcomes and specifications meet the α=0.05 threshold. Findings should be interpreted as spatial patterns among approximate listing locations, not parcel-precise or causal effects.

## Reproducibility and validation

Run `python reports/phase2_spatial_analysis/phase2_spatial_autocorrelation.py` from the project root in an environment containing GeoPandas, libpysal, esda, pandas, NumPy, Matplotlib, and SciPy. Number of permutations: 9,999; fixed seed base: 20261215. The script verifies 296 rows, unique IDs, complete positive price-per-m² values, CRS, valid geometry, and all weights coverage before analysis. Input SHA-256 hashes are checked before and after. No model was trained.
