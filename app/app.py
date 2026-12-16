"""Silivri Land Valuation — GIS & Machine Learning Decision Support."""
from __future__ import annotations
import json
import html
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from streamlit_folium import st_folium

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from config import CATEGORICAL_FIELDS, DISTANCE_FIELDS, NUMERIC_FIELDS
from i18n import LANGUAGES, category_label, t
from services.data_service import (
    load_listing_data, load_model_assets, load_shap_importance,
    public_geojson, public_listing_frame,
)
from services.map_service import build_map
from services.model_service import parse_optional_number, predict_price_per_m2, shap_contributions

st.set_page_config(page_title="Silivri Land Valuation", page_icon="🗺️", layout="wide")

st.markdown("""
<style>
:root { --ink: #162b3c; --blue: #176b87; --teal: #1f8a80; }
.block-container { padding-top: 1.5rem; max-width: 1440px; }
.hero { padding: 1.35rem 1.6rem; border-radius: 16px; color: white;
        background: linear-gradient(115deg,#12314a 0%,#176b87 58%,#1f8a80 100%); margin-bottom: 1rem; }
.hero h1 { color:white; margin:0; font-size:2rem; }
.hero p { color:#e9f5f6; margin:.45rem 0 0 0; }
.hero .academic-meta { display:flex; flex-wrap:wrap; gap:.25rem 1.25rem; margin-top:.7rem;
                       color:#e9f5f6; font-size:.9rem; line-height:1.45; }
.hero .academic-meta span { white-space:normal; }
.disclaimer { padding: .8rem 1rem; background:#fff6e6; border-left:5px solid #e4a638;
              border-radius:5px; color:#4b3820; margin:.8rem 0 1rem; }
.small-note { color:#596b79; font-size:.9rem; }
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner="Loading the 296 listing records…")
def cached_listings():
    return load_listing_data()

@st.cache_resource(show_spinner="Loading the saved Phase 3 model…")
def cached_model():
    return load_model_assets()

@st.cache_data(show_spinner=False)
def cached_importance():
    return load_shap_importance()


def money(value, decimals=0, language="en"):
    rendered=f"{value:,.{decimals}f}"
    if language=="fr":
        return rendered.replace(",","\0").replace(".",",").replace("\0","\u202f")
    if language=="tr":
        return rendered.replace(",","\0").replace(".",",").replace("\0",".")
    return rendered


def hero(language):
    title = "A GIS and ML-Based Land Parcel Valuation System for Decision Support"
    student = "IDRISSA DIAKARIDIA DIALLO (2210213514)"
    supervisor = "Dr. Öğr. Üyesi Sohaib K. M. Abujayyab"
    st.markdown(
        f"<div class='hero'><h1>{html.escape(title)}</h1>"
        f"<p>{t('subtitle', language)}</p>"
        f"<div class='academic-meta'><span>{html.escape(t('student_label', language))}: {html.escape(student)}</span>"
        f"<span>{html.escape(t('supervisor_label', language))}: {html.escape(supervisor)}</span></div></div>",
        unsafe_allow_html=True,
    )


def disclaimer(language):
    st.markdown(f"<div class='disclaimer'><b>{t('disclaimer', language)}</b></div>", unsafe_allow_html=True)


def dashboard(listings, metadata, language):
    hero(language); disclaimer(language)
    st.subheader(t("snapshot", language))
    a,b,c,d = st.columns(4)
    a.metric(t("listings", language), f"{len(listings):,}")
    b.metric(t("model", language), metadata["selected_model"])
    c.metric(t("cv_r2", language), f"{metadata['outer_spatial_cv_metrics']['r2_mean']:.3f}")
    d.metric(t("cv_rmse", language), f"{money(metadata['outer_spatial_cv_metrics']['rmse_tl_m2_mean'],language=language)} TL/m²")
    st.caption(t("validation_caption", language, r2=money(metadata['outer_spatial_cv_metrics']['r2_mean'],3,language), rmse=money(metadata['outer_spatial_cv_metrics']['rmse_tl_m2_mean'],language=language)))
    left,right=st.columns([1.3,1])
    with left:
        st.subheader(t("price_distribution", language))
        fig=px.histogram(listings,x="price_per_m2_tl",nbins=28,marginal="box",labels={"price_per_m2_tl":t("price_range", language)},color_discrete_sequence=["#176b87"])
        fig.update_layout(height=360,showlegend=False)
        st.plotly_chart(fig,width="stretch")
    with right:
        st.subheader(t("validation", language))
        st.markdown(t("target_line", language))
        st.markdown(t("cv_method", language, method=metadata['spatial_validation']['method']))
        moran=metadata["out_of_fold_residual_morans_i"]
        st.warning(t("moran", language, i=moran['moran_i'], p=moran['permutation_p_value']))
        st.write(t("academic_note", language))
    st.subheader(t("included", language))
    st.write(t("included_text", language))


def map_page(listings, language):
    hero(language); st.subheader(t("map_title", language))
    st.info(t("map_notice", language))
    neighborhoods=sorted(listings.neighborhood.dropna().astype(str).unique())
    chosen=st.multiselect(t("filter_neighborhood", language),neighborhoods,default=neighborhoods,key="map_neighborhoods")
    minp=float(listings.price_per_m2_tl.min()); maxp=float(listings.price_per_m2_tl.max())
    if minp < maxp:
        price_range=st.slider(t("price_range", language),min_value=minp,max_value=maxp,value=(minp,maxp),format="%.0f",key="map_price_range")
    else: price_range=(minp,maxp)
    filtered=listings.loc[listings.neighborhood.astype(str).isin(chosen)&listings.price_per_m2_tl.between(*price_range)].copy()
    c1,c2=st.columns([1,1])
    with c1: show_prices=st.checkbox(t("observed_points", language),True,key="map_prices")
    with c2: show_lisa=st.checkbox(t("lisa_toggle", language),True,key="map_lisa")
    st.caption(t("map_count", language, shown=len(filtered), total=len(listings)))
    if filtered.empty:
        st.warning(t("no_matches", language))
        return
    fmap=build_map(filtered,show_observed=show_prices,show_lisa=show_lisa,language=language)
    st_folium(fmap,width=1400,height=650,key="silivri_listing_map",returned_objects=[])
    csv=public_listing_frame(filtered).to_csv(index=False).encode("utf-8-sig")
    geojson=public_geojson(filtered).encode("utf-8")
    x,y=st.columns(2)
    x.download_button(t("download_csv", language),csv,"silivri_filtered_listings.csv","text/csv",width="stretch")
    y.download_button(t("download_geojson", language),geojson,"silivri_filtered_listings.geojson","application/geo+json",width="stretch")
    st.caption(t("export_privacy", language))


def estimator_page(listings, pipeline, metadata, language):
    hero(language); st.subheader(t("estimator", language))
    st.write(t("estimator_intro", language))
    st.caption(t("number_help", language))
    categories={c:sorted(listings[c].dropna().astype(str).unique().tolist()) for c in CATEGORICAL_FIELDS}
    friendly={
        "area_m2":t("area",language),"kaks_emsal":t("kaks",language),
        "distance_to_center_km":t("center_distance",language),"distance_to_highway_km":t("highway_distance",language),
        "distance_to_main_road_km":t("road_distance",language),"distance_to_bus_stop_km":t("bus_distance",language),
        "distance_to_school_km":t("school_distance",language),"distance_to_hospital_km":t("hospital_distance",language),
        "distance_to_park_km":t("park_distance",language),"distance_to_coast_km":t("coast_distance",language),
        "distance_to_settlement_km":t("settlement_distance",language),"NDVI_1":t("ndvi",language),"NDBI_1":t("ndbi",language),
        "MNDWI_1":t("mndwi",language),"Slope_1":t("slope",language),"Elevation_1":t("elevation",language),
        "imar_durumu":t("zoning",language),"tapu_durumu":t("deed",language),"kimden":t("source",language),"gabari":t("height",language),
        "neighborhood":t("neighborhood_label",language),
    }
    with st.form("valuation_form"):
        st.markdown(f"#### {t('location_section',language)}")
        c1,c2,c3=st.columns(3)
        neighborhood=c1.selectbox(friendly["neighborhood"],categories["neighborhood"],index=None,placeholder=t("choose_neighborhood",language),key="input_neighborhood")
        area_raw=c2.text_input(friendly["area_m2"],placeholder=t("required_area",language))
        zoning=c3.selectbox(friendly["imar_durumu"],[None]+categories["imar_durumu"],index=0,format_func=lambda value: category_label(value,language))
        c4,c5,c6=st.columns(3)
        title_status=c4.selectbox(friendly["tapu_durumu"],[None]+categories["tapu_durumu"],index=0,format_func=lambda value: category_label(value,language))
        seller_cat=c5.selectbox(friendly["kimden"],[None]+categories["kimden"],index=0,format_func=lambda value: category_label(value,language))
        gabari=c6.selectbox(friendly["gabari"],[None]+categories["gabari"],index=0,format_func=lambda value: category_label(value,language))
        kaks_raw=st.text_input(friendly["kaks_emsal"],placeholder=t("optional",language))
        st.markdown(f"#### {t('access_section',language)}")
        distance_raw={}
        for start in range(0,len(DISTANCE_FIELDS),3):
            cols=st.columns(3)
            for col,name in zip(cols,DISTANCE_FIELDS[start:start+3]):
                distance_raw[name]=col.text_input(friendly[name],placeholder=t("optional_km",language))
        st.markdown(f"#### {t('environment_section',language)}")
        env_names=["NDVI_1","NDBI_1","MNDWI_1","Slope_1","Elevation_1"]
        env_raw={}
        for start in range(0,len(env_names),3):
            cols=st.columns(3)
            for col,name in zip(cols,env_names[start:start+3]): env_raw[name]=col.text_input(friendly[name],placeholder=t("optional",language))
        comparison_raw=st.text_input(t("compare_price",language),placeholder=t("skip_compare",language))
        submitted=st.form_submit_button(t("estimate_button",language),type="primary",width="stretch")
    threshold=st.slider(t("comparison_band",language),5,30,15,1,format="±%d%%")
    if submitted:
        errors=[]; values={}
        if neighborhood is None: errors.append(t("choose_neighborhood_error",language))
        try: values["area_m2"]=parse_optional_number(area_raw,friendly["area_m2"],strictly_positive=True,language=language)
        except ValueError as exc: errors.append(str(exc))
        if "area_m2" not in values: values["area_m2"]=np.nan
        try: values["kaks_emsal"]=parse_optional_number(kaks_raw,friendly["kaks_emsal"],minimum=0,language=language)
        except ValueError as exc: errors.append(str(exc)); values["kaks_emsal"]=np.nan
        for name,raw in {**distance_raw,**env_raw}.items():
            minimum=0 if name in DISTANCE_FIELDS or name=="Slope_1" else None
            try: values[name]=parse_optional_number(raw,friendly[name],minimum=minimum,language=language)
            except ValueError as exc: errors.append(str(exc)); values[name]=np.nan
        values.update({"neighborhood":neighborhood if neighborhood else np.nan,
                       "imar_durumu":np.nan if zoning is None else zoning,
                       "tapu_durumu":np.nan if title_status is None else title_status,
                       "kimden":np.nan if seller_cat is None else seller_cat,
                       "gabari":np.nan if gabari is None else gabari})
        try: comparison=parse_optional_number(comparison_raw,t("compare_price",language),strictly_positive=True,language=language)
        except ValueError as exc: errors.append(str(exc)); comparison=np.nan
        expected=list(pipeline.feature_names_in_)
        values={name:values.get(name,np.nan) for name in expected}
        if errors:
            for message in errors: st.error(message)
        else:
            try:
                estimate,frame=predict_price_per_m2(pipeline,metadata,values)
                total=estimate*float(values["area_m2"])
                imputed=[name for name,value in values.items() if pd.isna(value)]
                st.session_state["last_prediction"]={"estimate":estimate,"total":total,"area":values["area_m2"],"neighborhood":neighborhood,"comparison":comparison,"inputs":values,"imputed":imputed}
                st.session_state["last_prediction_frame"]=frame
                st.session_state["last_prediction_error"]=""
            except Exception as exc:
                st.session_state["last_prediction_error"]=t("pred_error",language,error=exc)
    prediction=st.session_state.get("last_prediction")
    if st.session_state.get("last_prediction_error"): st.error(st.session_state["last_prediction_error"])
    if prediction:
        disclaimer(language)
        a,b,c=st.columns(3)
        a.metric(t("predicted_per_m2",language),f"{money(prediction['estimate'],2,language)} TL/m²")
        b.metric(t("total_value",language),f"{money(prediction['total'],2,language)} TL")
        c.metric(t("land_area",language),f"{money(prediction['area'],2,language)} m²")
        st.caption(t("prediction_caption",language,neighborhood=prediction['neighborhood'],model=metadata['selected_model']))
        if prediction["imputed"]:
            readable=[friendly.get(x,x) for x in prediction["imputed"]]
            st.warning(t("imputed_warning",language,fields=", ".join(readable)))
        else: st.success(t("no_imputation",language))
        comparison=prediction["comparison"]
        if np.isfinite(comparison):
            delta=100*(comparison-prediction["estimate"])/prediction["estimate"]
            if delta < -threshold: label=t("below",language)
            elif delta > threshold: label=t("above",language)
            else: label=t("within",language)
            st.info(t("compare_message",language,price=money(comparison,2,language),delta=delta,label=label,band=threshold))
        summary=pd.DataFrame([{"model":metadata["selected_model"],"neighborhood":prediction["neighborhood"],"area_m2":prediction["area"],"predicted_price_per_m2_tl":prediction["estimate"],"estimated_total_tl":prediction["total"],"comparison_asking_price_per_m2_tl":comparison if np.isfinite(comparison) else np.nan,"comparison_band_pct":threshold,"imputed_fields":"; ".join(prediction["imputed"])}])
        st.download_button(t("prediction_download",language),summary.to_csv(index=False).encode("utf-8-sig"),"silivri_prediction_summary.csv","text/csv")
        st.markdown(f"#### {t('local_factors',language)}")
        st.caption(t("local_shap_note",language))
        try:
            contributions=shap_contributions(pipeline,st.session_state["last_prediction_frame"])
            contributions["direction"]=np.where(contributions.shap_value_log_price>=0,t("shap_higher",language),t("shap_lower",language))
            st.dataframe(contributions.rename(columns={"feature":t("shap_feature",language),"shap_value_log_price":t("shap_value",language),"direction":t("direction",language)}),hide_index=True,width="stretch")
        except Exception as exc:
            st.warning(t("shap_unavailable",language,error=type(exc).__name__))


def neighborhood_page(listings, language):
    hero(language); st.subheader(t("neighborhood_title",language))
    stats=(listings.groupby("neighborhood",dropna=False).price_per_m2_tl
           .agg(listings="count",median="median",mean="mean",minimum="min",maximum="max")
           .reset_index().sort_values("median",ascending=False))
    all_label=t("all_neighborhoods",language)
    selected=st.selectbox(t("neighborhood_label",language),[all_label]+stats.neighborhood.astype(str).tolist())
    view=stats if selected==all_label else stats.loc[stats.neighborhood.astype(str)==selected]
    st.caption(t("stats_note",language))
    if selected!=all_label and int(view.iloc[0].listings)<5:
        st.warning(t("few_listings",language,count=int(view.iloc[0].listings)))
    st.dataframe(view.rename(columns={"neighborhood":t("column_neighborhood",language),"listings":t("column_count",language),"median":t("column_median",language),"mean":t("column_mean",language),"minimum":t("column_min",language),"maximum":t("column_max",language)}),hide_index=True,width="stretch")
    if selected==all_label:
        fig=px.bar(stats.sort_values("median"),x="median",y="neighborhood",orientation="h",color="listings",color_continuous_scale="Tealgrn",text="listings",labels={"median":t("median_price",language)+" (TL/m²)","neighborhood":t("column_neighborhood",language),"listings":t("column_count",language)},title=t("median_chart",language))
        fig.update_layout(height=max(540,20*len(stats)),yaxis={"categoryorder":"total ascending"})
        st.plotly_chart(fig,width="stretch")
        fig2=px.scatter(stats,x="listings",y="median",size="listings",hover_name="neighborhood",labels={"listings":t("collected_count",language),"median":t("median_price",language)+" (TL/m²)"},title=t("sample_chart",language))
        st.plotly_chart(fig2,width="stretch")
    else:
        row=view.iloc[0]
        st.metric(t("collected_count",language),int(row.listings))
        st.metric(t("median_price",language),f"{money(row['median'],2,language)} TL/m²")


def factors_page(metadata, language):
    hero(language); st.subheader(t("factors_title",language))
    st.write(t("global_shap_note",language))
    importance=cached_importance().head(12).sort_values("mean_abs_shap")
    fig=px.bar(importance,x="mean_abs_shap",y="source_variable",orientation="h",color="mean_abs_shap",color_continuous_scale="Teal",labels={"mean_abs_shap":"Mean |SHAP| (log model output)","source_variable":"Model feature"},title="Global Phase 3 model explanations")
    st.plotly_chart(fig,width="stretch")
    st.markdown(t("top_features",language))
    st.markdown(f"#### {t('limitations',language)}")
    st.markdown(t("limitations_text",language))
    st.caption(t("report_note",language))


def main():
    language_name=st.session_state.get("language_name","English")
    language=LANGUAGES.get(language_name,"en")
    try:
        listings=cached_listings()
        pipeline,metadata=cached_model()
    except Exception as exc:
        st.title(t("load_title",language))
        st.error(t("load_error",language,error=exc))
        st.info(t("load_help",language))
        st.stop()
    with st.sidebar:
        st.markdown(f"## 🗺️ {t('brand',language)}")
        language_name=st.selectbox(t("language",language),list(LANGUAGES),index=list(LANGUAGES).index(language_name),key="language_name")
        language=LANGUAGES[language_name]
        page_keys=["dashboard","map","estimator","neighborhoods","factors"]
        labels=[t(key,language) for key in page_keys]
        old_key=st.session_state.get("page_key","dashboard")
        current_label=t(old_key,language)
        if st.session_state.get("nav_label") not in labels:
            st.session_state["nav_label"]=current_label if current_label in labels else labels[0]
        page_label=st.radio(t("dashboard",language),labels,label_visibility="collapsed",key="nav_label")
        page=page_keys[labels.index(page_label)]
        st.session_state["page_key"]=page
        st.divider()
        st.caption(t("academic_proto",language))
        st.caption(t("approx_values",language))
    if page=="dashboard": dashboard(listings,metadata,language)
    elif page=="map": map_page(listings,language)
    elif page=="estimator": estimator_page(listings,pipeline,metadata,language)
    elif page=="neighborhoods": neighborhood_page(listings,language)
    else: factors_page(metadata,language)

if __name__ == "__main__":
    main()
