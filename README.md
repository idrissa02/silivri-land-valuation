# A GIS and ML-Based Land Parcel Valuation System for Decision Support

**Course:** CME434 — Geographic Information Systems
**University:** Karabük University
**Students:** IDRISSA DIAKARIDIA DIALLO (2210213514); ADJA DJANGO KEITA (2210213513)
**Supervisor:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab

## Project objective

This academic project combines geographic information systems and machine learning to explore land-listing prices in Silivri, Istanbul, Türkiye. It provides a local decision-support prototype for mapping approximate listing locations, examining neighbourhood patterns, and estimating an advertised asking price per square metre from parcel and accessibility characteristics.

## Study area and dataset

The study area is Silivri, Istanbul, Türkiye. The prepared public dataset contains 296 land-listing records with 296 unique, randomly generated `record_key` values. It is stored in `data/processed/silivri_land_listings_public.gpkg` and `data/processed/silivri_land_listings_public.csv`. It includes listing dates and attributes, area and asking-price variables, zoning and title characteristics, environmental indices (NDVI, NDBI, MNDWI, slope and elevation), nine accessibility distances in kilometres, and approximate latitude/longitude. The GeoPackage uses EPSG:32635. Source listing IDs, URLs, seller names, and contact details are excluded from the public data and application exports.

## Model

The application loads the saved Phase 3 Gradient Boosting pipeline from `reports/phase3_machine_learning/models/best_price_per_m2_pipeline.joblib`. It uses the established 21-predictor schema and estimates log-transformed asking price per m², which the application converts back to TL/m². The model is loaded as-is; the app does not retrain it. The project reports five-fold geographically grouped outer validation with mean R² 0.256 ± 0.233 and mean RMSE 4,880 ± 2,604 TL/m². See the Phase 3 report for the full method and metrics.

## Methodology summary

The workflow profiles and validates the listing dataset, examines global and local spatial autocorrelation with K-nearest-neighbour spatial weights, then compares machine-learning models with geographically grouped nested cross-validation. The selected Gradient Boosting pipeline is evaluated with out-of-fold residual analysis and SHAP summaries. The interactive app presents the resulting approximate map, neighbourhood summaries, and model estimates.

## Main technologies

- Python 3.11
- Streamlit for the interactive application
- GeoPandas and pandas for spatial and tabular data
- Folium and streamlit-folium for interactive mapping
- scikit-learn and joblib for the saved model pipeline
- Plotly for charts; SHAP for model explanation
- GeoPackage, CSV, and GeoJSON data formats

## Project structure

```text
silivri-land-valuation/
├── app/                         # Streamlit app, services, translations, configuration
├── data/processed/              # Prepared GeoPackage and regression CSV
├── reports/
│   ├── phase1_dataset_profiling/
│   ├── phase2_spatial_analysis/
│   ├── phase3_machine_learning/ # Includes saved model and evaluation artifacts
│   ├── phase4_webgis/            # Implementation report and screenshots
│   └── final_report/             # Comprehensive report PDF, references, and figures
├── phase1_dataset_profiling.py
├── requirements.txt
└── README.md
```

The public repository contains sanitized prepared data with random anonymous join keys. It does not include the original private listing HTML or all upstream GIS preprocessing sources, such as raw OSM extracts and raster inputs. Source listing IDs, listing URLs, seller contact details, and private row-level research appendices are excluded. The sanitized prepared data and saved model are sufficient to run the application.

## Installation

Use Python 3.11 and create an isolated environment from the project directory:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead of the `source` command.

## Start the application

From the project directory, with the environment activated:

```bash
streamlit run app/app.py
```

Open the local URL printed by Streamlit (normally <http://localhost:8501>). The interface offers English, French, and Turkish. Its five pages are Dashboard, Interactive Map, Land Price Estimator, Neighbourhood Analysis, and Model Factors.

## Scientific limitations

- The 296 observations are advertised asking prices, not verified sale transactions or official appraisals.
- Listing coordinates are approximate and are not independently confirmed parcel centroids.
- No independent external validation dataset is available. Reported cross-validation metrics describe this study sample and do not guarantee individual estimates.
- Out-of-fold residuals retain positive spatial autocorrelation (Moran’s I = 0.5435; permutation p = 0.0001), indicating spatial structure remains in model errors.
- Some neighbourhoods have few records, and the sample may not represent all land parcels or market conditions.
- Model explanations describe fitted model behaviour; they do not establish causal effects.

Use outputs for academic exploration and decision support only, not as a substitute for professional valuation.

## Academic report preparation

The four phase reports provide the technical foundation and should be synthesized into one final report without replacing those originals:

- **Phase 1 — Dataset Profiling and Quality Assessment:** data description, quality and missingness, descriptive statistics, outliers, relationships, and coordinate limitations.
- **Phase 2 — Spatial Autocorrelation Analysis:** spatial weights, global Moran’s I, sensitivity analysis, local Moran’s I/LISA, maps, and interpretation.
- **Phase 3 — Machine Learning Model Training and Evaluation:** predictors, missing-value handling, spatial validation, model comparison and baselines, SHAP, residual analysis, and limitations.
- **Phase 4 — Web GIS Implementation and Verification:** application pages, exports, implementation checks, screenshots, and remaining limitations.

The comprehensive CME434 academic report is included in `reports/final_report/` as a submission-ready PDF, with its figure assets and APA references. It synthesizes the four technical phase reports, model metadata, evaluation results, figures, and limitations. The public package excludes raw listing HTML, source listing IDs and URLs, seller contact details, and upstream private GIS inputs.

## Publication and access

- **Hosted Web GIS application:** [Open the Streamlit application](https://silivri-land-valuation-2tnyhyxy4g3icj9l4t6dyh.streamlit.app/)
- **GitHub repository:** [idrissa02/silivri-land-valuation](https://github.com/idrissa02/silivri-land-valuation)
- **GitHub release:** [v1.0.0](https://github.com/idrissa02/silivri-land-valuation/releases/tag/v1.0.0)
- **Zenodo version DOI:** [10.5281/zenodo.25399000](https://doi.org/10.5281/zenodo.25399000)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25399000.svg)](https://doi.org/10.5281/zenodo.25399000)

The Zenodo DOI refers to the archived v1.0.0 release. The public repository contains sanitized prepared data and does not include the original private listing HTML or every upstream GIS preprocessing source.

**Application check:** the project team has confirmed that the hosted application loads and displays the required student and supervisor information.
