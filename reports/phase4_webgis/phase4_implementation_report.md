# Phase 4 — Web GIS Implementation and Verification

**Project:** A GIS and ML-Based Land Parcel Valuation System for Decision Support
**Study area:** Silivri, Istanbul, Türkiye
**Status:** Local application implemented and checked; not published or deployed.

## 1. Implementation summary

The Streamlit application uses the Phase 3 saved Gradient Boosting pipeline. It does not retrain or copy the model. The app checks that the pipeline's `feature_names_in_` exactly matches the predictor list in `model_metadata.json` before making predictions. The saved target is `log_price_per_m2_tl`; application predictions are exponentiated to return TL/m², and total asking value is calculated as predicted TL/m² multiplied by entered area.

The app reads the ML-ready GeoPackage layer, regression CSV, Phase 2 LISA output, model artifact, metadata, Phase 3 report, and global feature-importance data. It does not write to these input files. Cached loaders keep the dataset and model in memory across Streamlit reruns.

## 2. Application pages

The sidebar language selector provides English, French, and Turkish. It translates navigation, headings, field labels, instructions, status messages, and map popup/legend labels. Neighbourhood names remain in their official/source spelling. Property category values are translated for display where available while the original values continue to go to the trained model.

Language switching was added after the original implementation checks and screenshot capture. The screenshots below show the English interface; the language change has not been separately tested or recaptured yet.

- **Dashboard:** study area, sample size, selected model, nested spatial-validation metrics, asking-price distribution, and the key residual-autocorrelation limitation.
- **Interactive Map:** all 296 approximate listing points, marker clustering, graduated observed asking-price colours and legend, listing popups, map filters, and optional significant Phase 2 LISA overlays. LISA rows are filtered to `analysis_variable == "price_per_m2_tl"` and matched using `record_key`.
- **Land Price Estimator:** neighbourhood, land characteristics, nine accessibility distances, and five environmental inputs. Categorical options come from the observed dataset. Area must be positive; distances and slope cannot be negative. Blank optional values are passed as missing to the original pipeline and are reported to the user after inference.
- **Neighbourhood Analysis:** listing count and median, mean, minimum, and maximum observed asking price per m², with charts and a small-sample warning below five listings.
- **Model Factors:** Phase 3 global SHAP summaries and scientific limitations. After an estimate, local SHAP contributions are shown in log-price model-output units when calculation succeeds.

Map popups and exports omit listing URLs, personal seller names, phone numbers, and technical join fields. The `Kimden` category is retained as requested. Map points are labeled approximate and are not presented as verified parcel centroids. Asking prices are not described as transaction prices.

## 3. Validation results shown in the application

The dashboard and limitations page use the Phase 3 report values:

- 296 collected listings.
- Selected model: Gradient Boosting with `ln(price_per_m2_tl)` target.
- Mean spatial CV R²: 0.256 ± 0.233.
- Mean spatial CV RMSE: 4,880 ± 2,604 TL/m².
- Out-of-fold residual Moran's I: 0.5435, permutation p = 0.0001.

The interface states that this is an experimental academic decision-support prototype, with no independent external validation. It does not offer confidence intervals or guarantees.

## 4. Files created

- `app/app.py` — Streamlit pages and user interactions.
- `app/config.py` — project paths, required fields, and public export columns.
- `app/i18n.py` — English, French, and Turkish interface text and translated category labels.
- `app/services/data_service.py` — read-only data/model loading, LISA join, and safe export preparation.
- `app/services/model_service.py` — numeric input parsing, exact-schema prediction, target inversion, and local SHAP contributions.
- `app/services/map_service.py` — clustered Folium map, graduated price markers, popups, legend, and LISA overlays.
- `requirements.txt` — pinned app and browser-verification dependencies.
- `README.md` — setup, local startup, data-use notes, and scientific limitations.
- `reports/phase4_webgis/screenshots/` — browser screenshots of the dashboard, map, estimator, neighbourhood page, and model-factors page.

The existing project Python environment was not changed. The app dependencies were installed in an isolated Python environment; the Phase 3 model artifact and input datasets were not modified.

## 5. Tests performed

| Check | Result |
|---|---|
| Python syntax compilation for app modules | Passed |
| Load GeoPackage and verify CRS, rows and unique IDs | Passed: 296 rows, 296 unique IDs, EPSG:32635 |
| Join selected Phase 2 LISA analysis by anonymous record key | Passed: 296 of 296 listings matched |
| Load model and compare metadata to exact saved pipeline input columns | Passed: all 21 expected predictor names match |
| Direct prediction versus application service for a known listing | Passed: identical to floating-point tolerance |
| Optional blank fields and log-target inversion | Passed: blank values reached the saved imputers; estimate returned in TL/m² |
| Total asking value calculation | Passed: equals model estimate × entered area |
| Invalid/non-positive area validation | Passed: rejected with a field-specific message |
| Turkish number format | Passed: `2.400` parsed as 2,400; `2.400,5` as 2,400.5; `1,25` as 1.25 |
| Public CSV and GeoJSON preparation | Passed: excludes URL, contact, and technical fields; GeoJSON contains all 296 features |
| Folium map rendering and popup generation | Passed: map HTML includes observed-price points, all records, popup fields, and marker-cluster layer |
| Streamlit page execution | Passed: Dashboard, Map, Estimator, Neighbourhood Analysis, and Model Factors rendered without app exceptions |
| Browser startup and JavaScript errors | Passed: local HTTP 200; no browser page errors |
| Browser screenshots | Passed: five PNG screenshots captured |

The prediction comparison exercised an actual row from the saved dataset and confirmed the app applies the same exponential inverse transform as Phase 3. A separate estimator check used a 2,400 m² input with optional fields blank; the application returned the same prediction as a direct call to the saved pipeline and calculated the total consistently.

## 6. Screenshots

![Application dashboard](screenshots/dashboard.png)

![Interactive map](screenshots/interactive_map.png)

![Land price estimator](screenshots/land_price_estimator.png)

![Neighbourhood analysis](screenshots/neighbourhood_analysis.png)

![Model factors](screenshots/model_factors.png)

## 7. Start the local application

From the project root, run:

```bash
streamlit run app/app.py
```

Open <http://localhost:8501>. To recreate the environment elsewhere, use Python 3.11, install `requirements.txt`, and run `streamlit run app/app.py`; the existing project environment does not need to be altered.

## 8. Remaining limitations

- OpenStreetMap basemap tiles need an internet connection; the listing data and model inference are local.
- The dataset is small, and Phase 3 residuals were spatially autocorrelated. Predictions should be treated cautiously and need independent validation before operational valuation use.
- The model estimates asking prices, not sale prices, and the listing locations may be approximate.
- The local model's SHAP values explain fitted model behavior; they are not causal effects.
- No deployment or publication has been performed.
