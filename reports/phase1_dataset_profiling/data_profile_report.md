# Phase 1 — Dataset Profiling and Quality Assessment

Generated: 2026-12-15 07:45 UTC
Inputs were opened read-only. No listings were deleted, imputed, or modified; no model was trained.

## 1. Executive Summary

The final dataset contains **296 observations** and **35 modelling attributes**, with **296 unique, non-null anonymous record keys** and no duplicate IDs. The analysis preserves all 296 listings. Environmental variables have 45 records with at least one missing environmental value (15.2%); the five environmental fields each have 45 missing values. Distances and core price/area fields are complete. This is exploratory profiling only; it does not establish causal relationships or train a model.

## 2. Dataset Description

- Authoritative spatial input: `data/processed/silivri_land_listings_public.gpkg`, layer `value_points_accessibility_final`.
- Attribute table: `data/processed/silivri_land_listings_public.csv`; matched by anonymous record key to the GeoPackage.
- Study area: Silivri, Istanbul, Türkiye. The final dataset is documented as listings within the Silivri study boundary; no separate boundary intersection was recomputed in this phase.
- Observations: 296; attributes: 35; unique IDs: 296; missing IDs: 0; duplicate-ID groups: 0.
- CRS: EPSG:32635; geometry type: POINT.
- Projected coordinate extent (metres): easting 582,133.5 to 616,698.8, northing 4,543,585.0 to 4,573,735.1.
- Approximate coordinate-attribute extent: longitude 27.97777 to 28.38939; latitude 41.03910 to 41.30842. Source precision may be approximate.
- Numerical variables (identifier excluded): `area_m2`, `price_tl`, `price_per_m2_tl`, `kaks_emsal`, `latitude`, `longitude`, `NDVI_1`, `NDBI_1`, `MNDWI_1`, `Slope_1`, `Elevation_1`, `distance_to_highway_km`, `distance_to_main_road_km`, `distance_to_bus_stop_km`, `distance_to_school_km`, `distance_to_hospital_km`, `distance_to_park_km`, `distance_to_coast_km`, `distance_to_settlement_km`, `distance_to_center_km`.
- Categorical study variables: `imar_durumu`, `tapu_durumu`, `kimden`, `neighborhood`. Text metadata fields (URL, file names, review notes) are retained but are not treated as analytical categories.

## 3. Data Quality Assessment

The CSV and GeoPackage have matching listing-ID sets and 296 rows; all 35 CSV attributes match their GeoPackage rows by anonymous record key. GeoPackage metadata reports EPSG:32635. All 296 point geometries parsed as finite, non-empty point geometries with CRS ID 32635. Null geometries: 0; invalid/unreadable geometries: 0; repeated exact point coordinates beyond the first copy: 0. No rows were removed. Prices, land areas, and coordinates were not modified. The five environmental fields share the same missingness count; missing values remain missing.

## 4. Missing-Value Analysis

Missing counts and percentages use all 296 rows. Blank strings are counted as missing; no imputation was performed.

| Attribute | Missing | Missing % | Non-missing |
|---|---:|---:|---:|
| `private source filename (not released)` | 0 | 0.0% | 296 |
| `record_key` | 0 | 0.0% | 296 |
| `listing_date` | 0 | 0.0% | 296 |
| `private source URL (not released)` | 0 | 0.0% | 296 |
| `district` | 0 | 0.0% | 296 |
| `neighborhood` | 0 | 0.0% | 296 |
| `imar_durumu` | 0 | 0.0% | 296 |
| `area_m2` | 0 | 0.0% | 296 |
| `area_warning` | 288 | 97.3% | 8 |
| `price_tl` | 0 | 0.0% | 296 |
| `price_per_m2_tl` | 0 | 0.0% | 296 |
| `kaks_emsal` | 92 | 31.1% | 204 |
| `gabari` | 97 | 32.8% | 199 |
| `tapu_durumu` | 0 | 0.0% | 296 |
| `kimden` | 0 | 0.0% | 296 |
| `latitude` | 0 | 0.0% | 296 |
| `longitude` | 0 | 0.0% | 296 |
| `location_precision` | 0 | 0.0% | 296 |
| `duplicate_record_key` | 294 | 99.3% | 2 |
| `area_review_status` | 288 | 97.3% | 8 |
| `duplicate_review_status` | 294 | 99.3% | 2 |
| `NDVI_1` | 45 | 15.2% | 251 |
| `NDBI_1` | 45 | 15.2% | 251 |
| `MNDWI_1` | 45 | 15.2% | 251 |
| `Slope_1` | 45 | 15.2% | 251 |
| `Elevation_1` | 45 | 15.2% | 251 |
| `distance_to_highway_km` | 0 | 0.0% | 296 |
| `distance_to_main_road_km` | 0 | 0.0% | 296 |
| `distance_to_bus_stop_km` | 0 | 0.0% | 296 |
| `distance_to_school_km` | 0 | 0.0% | 296 |
| `distance_to_hospital_km` | 0 | 0.0% | 296 |
| `distance_to_park_km` | 0 | 0.0% | 296 |
| `distance_to_coast_km` | 0 | 0.0% | 296 |
| `distance_to_settlement_km` | 0 | 0.0% | 296 |
| `distance_to_center_km` | 0 | 0.0% | 296 |

NDVI, NDBI, MNDWI, slope, and elevation each have 45 missing values. KAKS/Emsal has 92 missing; Gabari has 97 missing. Across neighbourhoods, the highest observed rates of at least one missing environmental field were: Cumhuriyet Mah. (11/11, 100.0%), Semizkumlar Mah. (3/3, 100.0%), Alibey Mah. (1/1, 100.0%), Değirmenköy Fevzipaşa Mh. (8/9, 88.9%), Gümüşyaka Mh. (10/31, 32.3%). This is a descriptive neighbourhood comparison, not evidence of a mechanism. A coarse 5×5 projected grid summary is available in `environmental_missing_by_grid.csv`; its highest missing rates are cell (3,0) 12/14 (85.7%), cell (2,0) 4/9 (44.4%), cell (0,0) 16/37 (43.2%). The point map distinguishes records with any environmental missingness. These are descriptive summaries only; no imputation or interpolation was applied.

## 5. Descriptive Statistics

Statistics are computed from non-missing values. Standard deviation is sample standard deviation; quartiles use linear interpolation. Price values are in Turkish lira (TL), area in square metres, distances in kilometres, and environmental/index units follow the source. Coordinate statistics are omitted from the short table below but included in `descriptive_statistics.csv`.

| Variable | n | Mean | Median | SD | Min | Q1 | Q3 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Area (m²) | 296 | 2,780.70 | 694.50 | 7,733.32 | 133.00 | 349.75 | 2,014.00 | 80,000.00 |
| Price (TL) | 296 | 19,301,616 | 6,750,000 | 54,174,592 | 250,000 | 3,325,000 | 14,525,000 | 700,000,000 |
| Price per m² (TL/m²) | 296 | 10,504.38 | 9,571.61 | 7,912.23 | 764.53 | 3,566.78 | 13,796.11 | 38,333.33 |

## 6. Land Price Analysis

Total asking price has mean **19,301,616 TL**, median **6,750,000 TL**, and range **250,000–700,000,000 TL**. Price per square metre has mean **10,504.38 TL/m²**, median **9,571.61 TL/m²**, and range **764.53–38,333.33 TL/m²**. Price-per-m² skewness is 0.931 and total-price skewness is 8.914; positive values indicate right-skew in these observed distributions.

The neighborhood summary is provided in `price_by_neighborhood.csv`. Highest median price-per-m² neighborhoods (where available): Alibey Mah. (32,291.67 TL/m²; n=1), Semizkumlar Mah. (26,481.48 TL/m²; n=3), Mimar Sinan Mh. (25,162.58 TL/m²; n=8), Cumhuriyet Mah. (22,489.96 TL/m²; n=11), Yeni Mah. (19,847.10 TL/m²; n=4). Area versus total price has Pearson r=0.747 and Spearman ρ=0.743 (n=296); area versus price per m² is summarized in the correlation section. Scatterplots are descriptive and do not control for zoning, location, or other attributes.

![Total land price histogram](figures/total_price_histogram.svg)

![Price per square metre histogram](figures/price_per_m2_histogram.svg)

![Area versus total price](figures/area_vs_total_price.svg)

![Area versus price per square metre](figures/area_vs_price_per_m2.svg)

## 7. Outlier Investigation

Potential outliers were flagged using the conventional 1.5×IQR rule for area, price, price per m², environmental variables, and accessibility distances. Flags are candidates for review, not errors. **No outliers were removed or changed.** The anonymous record key, variable, observed value, and rule bounds are in `outlier_flags.csv`; 195 potential flags were identified. Long-tailed price variables are also displayed on raw scales, so extreme values can compress the central distribution in the plots.

![Total price boxplot](figures/total_price_boxplot.svg)

![Price per m² boxplot](figures/price_per_m2_boxplot.svg)

![Price per m² by neighbourhood](figures/price_per_m2_by_neighborhood_boxplot.svg)

![Accessibility distance boxplots](figures/accessibility_distance_boxplots.svg)

## 8. Categorical Variable Analysis

Category counts are calculated without merging or recoding categories. `(Missing)` is shown as a category only for descriptive counts. Counts below five are identified as low-frequency categories.

### `imar_durumu`

| Category | Listings |
|---|---:|
| Villa | 125 |
| Tarla | 72 |
| Konut | 64 |
| Sanayi | 10 |
| Bağ & Bahçe | 6 |
| Ticari | 5 |
| Arazi | 5 |
| Tarla + Bağ | 4 |
| Ticari + Konut | 2 |
| Depo & Antrepo | 1 |
| Özel Kullanım | 1 |
| Toplu Konut | 1 |

Categories with fewer than 5 listings: Depo & Antrepo, Ticari + Konut, Özel Kullanım, Tarla + Bağ, Toplu Konut.
### `tapu_durumu`

| Category | Listings |
|---|---:|
| Müstakil Tapulu | 217 |
| Hisseli Tapu | 77 |
| Kooperatif Hisseli Tapu | 1 |
| Tapu Kaydı Yok | 1 |

Categories with fewer than 5 listings: Kooperatif Hisseli Tapu, Tapu Kaydı Yok.
### `kimden`

| Category | Listings |
|---|---:|
| Emlak Ofisinden | 256 |
| Sahibinden | 40 |

Categories with fewer than 5 listings: none.
### `neighborhood`

| Category | Listings |
|---|---:|
| Çanta Balaban Mh. | 54 |
| Selimpaşa Mh. | 36 |
| Gümüşyaka Mh. | 31 |
| Değirmenköy İsmetpaşa Mh. | 18 |
| Çanta Sancaktepe Mh. | 16 |
| Ortaköy Mh. | 15 |
| Kavaklı İstiklal Mh. | 11 |
| Cumhuriyet Mah. | 11 |
| Büyük Çavuşlu Mh. | 10 |
| Akören Mh. | 10 |
| Büyük Kılıçlı Mh. | 9 |
| Fener Mh. | 9 |
| Değirmenköy Fevzipaşa Mh. | 9 |
| Kadıköy Mh. | 8 |
| Mimar Sinan Mh. | 8 |
| Beyciler Mh. | 6 |
| Büyük Sinekli Mh. | 4 |
| Yeni Mah. | 4 |
| Seymen Mahallesi | 3 |
| Gazitepe Mah. | 3 |
| Alipaşa Mh. | 3 |
| Çeltik Mh. | 3 |
| Semizkumlar Mah. | 3 |
| Çayırdere Mh. | 3 |
| Küçük Sinekli Mh. | 2 |
| Kurfallı Mh. | 2 |
| Kavaklı Hürriyet Mh. | 2 |
| Küçük Kılıçlı Mh. | 1 |
| Danamandıra Mh. | 1 |
| Alibey Mah. | 1 |

Categories with fewer than 5 listings: Seymen Mahallesi, Gazitepe Mah., Büyük Sinekli Mh., Alipaşa Mh., Çeltik Mh., Küçük Sinekli Mh., Kurfallı Mh., Yeni Mah., Semizkumlar Mah., Küçük Kılıçlı Mh., Çayırdere Mh., Kavaklı Hürriyet Mh., Danamandıra Mh., Alibey Mah..

![Listings by neighbourhood](figures/listings_by_neighborhood.svg)

## 9. Correlation Analysis

Matrices use pairwise complete observations. Spearman uses average ranks for tied values; Pearson measures linear association. Correlation does **not** establish causation. Pairwise correlations with price per m²:

| Variable | Pairwise n | Pearson r | Spearman ρ |
|---|---:|---:|---:|
| `area_m2` | 296 | -0.162 | -0.225 |
| `NDVI_1` | 251 | -0.113 | -0.080 |
| `NDBI_1` | 251 | -0.083 | -0.074 |
| `MNDWI_1` | 251 | 0.241 | 0.190 |
| `Slope_1` | 251 | -0.208 | -0.236 |
| `Elevation_1` | 251 | -0.488 | -0.541 |
| `distance_to_highway_km` | 296 | -0.494 | -0.638 |
| `distance_to_main_road_km` | 296 | -0.399 | -0.456 |
| `distance_to_bus_stop_km` | 296 | -0.483 | -0.559 |
| `distance_to_school_km` | 296 | -0.345 | -0.302 |
| `distance_to_hospital_km` | 296 | -0.297 | -0.208 |
| `distance_to_park_km` | 296 | 0.047 | -0.004 |
| `distance_to_coast_km` | 296 | -0.570 | -0.725 |
| `distance_to_settlement_km` | 296 | -0.381 | -0.298 |
| `distance_to_center_km` | 296 | -0.482 | -0.437 |

Full matrices are in `correlation_matrix_pearson.csv` and `correlation_matrix_spearman.csv`.

![Pearson correlation heatmap](figures/correlation_heatmap_pearson.svg)

![Spearman correlation heatmap](figures/correlation_heatmap_spearman.svg)

## 10. Spatial Data Inspection

All 296 geometries are non-null, parse as finite points, and carry EPSG:32635 geometry metadata. Exact duplicate point coordinate count beyond first occurrences is 0. Projected extent is reported above. Neighborhood listing counts appear in `price_by_neighborhood.csv` and the neighborhood chart. The unbasemapped listing map shows the full study point pattern; the environmental map colors points with at least one missing environmental value red and points with all five values present blue. Coordinates and geometries are not asserted to be exact parcel centroids.

![All 296 listing points](figures/all_296_listings_map.svg)

![Environmental missingness by location](figures/environmental_missingness_map.svg)

Missing environmental values by neighbourhood and 5×5 projected grid are available in `environmental_missing_by_neighborhood.csv` and `environmental_missing_by_grid.csv`. Moran's I and LISA were not calculated; those are reserved for Phase 2.

## 11. Limitations

- This phase is descriptive. It does not train a model, infer causality, calculate spatial autocorrelation, or impute values.
- Data may include approximate listing locations; displayed points are not independently confirmed parcel centroids.
- Missing environmental and zoning variables may affect later comparisons and modelling; no missingness mechanism is established here.
- IQR flags are exploratory. They do not establish that a record is invalid.
- Price and price-per-m² are related outcomes; using one as a predictor for the other would introduce target leakage.
- Slope/elevation units and upstream raster extraction details were not independently verified in this profiling run.
- The final source reports no duplicate IDs; two inherited duplicate-review annotations are retained in attributes for traceability. Their HTML listings were previously inspected and are different listings.
- Optional scientific/GIS packages were unavailable in the active Python environments. This script uses the Python standard library; plots are SVGs, correlations/ranks and statistics are computed directly, and geometry checks parse GeoPackage point WKB. No dependencies were installed.

## 12. Recommendations for Phase 2

1. Review missingness patterns in environmental and zoning attributes before selecting an imputation or exclusion strategy; document any later choice without silently changing this baseline.
2. Review the flagged IQR observations against their source records and GIS context; retain them unless a documented error is established.
3. Choose one valuation target (`price_tl` or `price_per_m2_tl`) and prevent target leakage from the other price field.
4. Use spatially aware validation and assess residual spatial autocorrelation in Phase 2; do not treat ordinary random train/test splits as automatically adequate.
5. Confirm location precision and terrain units with source metadata before drawing parcel-level conclusions.

## Reproducibility

Run from the project folder with `python3 phase1_dataset_profiling.py`. It reads the four listed input files read-only and writes generated outputs only under `reports/phase1_dataset_profiling/`. Standard-library-only implementation; no external packages or network access required.
