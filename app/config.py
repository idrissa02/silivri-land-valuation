"""Shared project paths and field definitions for the local Streamlit app."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
PHASE2_DIR = REPORTS_DIR / "phase2_spatial_analysis"
PHASE3_DIR = REPORTS_DIR / "phase3_machine_learning"
APP_REPORT_DIR = REPORTS_DIR / "phase4_webgis"
GPKG_PATH = DATA_DIR / "silivri_land_listings_public.gpkg"
GPKG_LAYER = "value_points_accessibility_final"
CSV_PATH = DATA_DIR / "silivri_land_listings_public.csv"
DICTIONARY_PATH = DATA_DIR / "public_data_dictionary.md"
LISA_PATH = PHASE2_DIR / "lisa_results_public.csv"
MODEL_PATH = PHASE3_DIR / "models" / "best_price_per_m2_pipeline.joblib"
METADATA_PATH = PHASE3_DIR / "model_metadata.json"
MODEL_REPORT_PATH = PHASE3_DIR / "machine_learning_report.md"
IMPORTANCE_PATH = PHASE3_DIR / "feature_importance.csv"
EXPECTED_RECORDS = 296
LISA_ANALYSIS = "price_per_m2_tl"
PUBLIC_COLUMNS = [
    "record_key", "district", "neighborhood", "area_m2", "price_tl",
    "price_per_m2_tl", "imar_durumu", "tapu_durumu", "kimden",
    "location_precision", "geometry",
]
CATEGORICAL_FIELDS = ["neighborhood", "imar_durumu", "tapu_durumu", "kimden", "gabari"]
NUMERIC_FIELDS = [
    "area_m2", "kaks_emsal", "distance_to_center_km", "distance_to_highway_km",
    "distance_to_main_road_km", "distance_to_bus_stop_km", "distance_to_school_km",
    "distance_to_hospital_km", "distance_to_park_km", "distance_to_coast_km",
    "distance_to_settlement_km", "NDVI_1", "NDBI_1", "MNDWI_1", "Slope_1", "Elevation_1",
]
DISTANCE_FIELDS = [
    "distance_to_center_km", "distance_to_highway_km", "distance_to_main_road_km",
    "distance_to_bus_stop_km", "distance_to_school_km", "distance_to_hospital_km",
    "distance_to_park_km", "distance_to_coast_km", "distance_to_settlement_km",
]
