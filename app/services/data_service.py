"""Read-only loading and public-safe data preparation."""
import json
import joblib
import geopandas as gpd
import pandas as pd
from config import (CSV_PATH, DICTIONARY_PATH, EXPECTED_RECORDS, GPKG_LAYER, GPKG_PATH,
    IMPORTANCE_PATH, LISA_ANALYSIS, LISA_PATH, METADATA_PATH, MODEL_PATH, MODEL_REPORT_PATH)

def require_inputs():
    required=[GPKG_PATH,CSV_PATH,DICTIONARY_PATH,LISA_PATH,MODEL_PATH,METADATA_PATH,MODEL_REPORT_PATH,IMPORTANCE_PATH]
    missing=[str(path) for path in required if not path.is_file()]
    if missing: raise FileNotFoundError("Required application input(s) are missing: "+", ".join(missing))

def load_listing_data():
    """Load approximate public points and attach LISA labels using random record keys."""
    require_inputs()
    listings=gpd.read_file(GPKG_PATH,layer=GPKG_LAYER)
    csv=pd.read_csv(CSV_PATH,dtype={"record_key":"string"})
    listings["record_key"]=listings["record_key"].astype("string")
    if len(listings)!=EXPECTED_RECORDS or listings["record_key"].nunique()!=EXPECTED_RECORDS:
        raise ValueError("The public GeoPackage must contain 296 unique anonymous record keys.")
    if listings.crs is None or listings.crs.to_epsg()!=32635:
        raise ValueError(f"Expected EPSG:32635 source points; found {listings.crs}.")
    if listings["record_key"].isna().any() or listings["record_key"].duplicated().any():
        raise ValueError("Anonymous record keys must be present and unique.")
    if set(listings.record_key)!=set(csv.record_key):
        raise ValueError("The GeoPackage and regression CSV record keys do not match.")
    for name in ("area_m2","price_tl","price_per_m2_tl"):
        if name not in listings or name not in csv: raise ValueError(f"Required public field is missing: {name}")
    lisa=pd.read_csv(LISA_PATH,dtype={"record_key":"string"})
    lisa=lisa[["record_key","cluster_category","significance_status","adjusted_p_value"]]
    if lisa.record_key.duplicated().any(): raise ValueError("Selected LISA output has duplicate record keys.")
    result=listings.merge(lisa,on="record_key",how="left",validate="one_to_one")
    result["lisa_category"]=result.cluster_category.fillna("Unavailable")
    return result

def load_model_assets():
    require_inputs()
    model=joblib.load(MODEL_PATH)
    metadata=json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    if list(model.feature_names_in_)!=list(metadata["predictors"]): raise ValueError("Saved pipeline columns do not match model metadata.")
    if metadata.get("selected_model")!="Gradient Boosting": raise ValueError("Saved model does not match the Phase 3 brief.")
    return model,metadata

def public_listing_frame(listings):
    """Return only anonymous public attributes, never source IDs or URLs."""
    columns=["record_key","district","neighborhood","area_m2","price_tl","price_per_m2_tl","imar_durumu","tapu_durumu","location_precision"]
    return listings.loc[:,[c for c in columns if c in listings.columns]].copy()

def public_geojson(listings):
    """Return approximate WGS84 GeoJSON without source identifiers or URLs."""
    columns=["record_key","district","neighborhood","area_m2","price_tl","price_per_m2_tl","imar_durumu","tapu_durumu","location_precision","geometry"]
    geo=listings.loc[:,[c for c in columns if c in listings.columns]].to_crs(4326).copy()
    geo["location_precision"]="approximate"
    return geo.to_json(drop_id=True)

def load_shap_importance():
    importance=pd.read_csv(IMPORTANCE_PATH)
    return importance.groupby("source_variable",as_index=False)["mean_abs_shap"].sum().sort_values("mean_abs_shap",ascending=False)
