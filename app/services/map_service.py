"""Folium map construction for approximate listing locations."""
from html import escape
import numpy as np
import pandas as pd
import folium
from folium.plugins import MarkerCluster
from i18n import t

COLORS = ["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"]
LISA_COLORS = {"High-High": "#b2182b", "Low-Low": "#2166ac", "High-Low": "#ef8a62", "Low-High": "#67a9cf"}


def _fmt(value, decimals=0, language="en"):
    if pd.isna(value):
        return t("not_recorded",language)
    rendered=f"{float(value):,.{decimals}f}"
    if language=="fr":
        return rendered.replace(",","\0").replace(".",",").replace("\0","\u202f")
    if language=="tr":
        return rendered.replace(",","\0").replace(".",",").replace("\0",".")
    return rendered


def build_map(listings, *, show_observed=True, show_lisa=True, language="en"):
    if listings.empty:
        raise ValueError("There are no listings matching the selected map filters.")
    points = listings.to_crs(4326)
    center = [float(points.geometry.y.mean()), float(points.geometry.x.mean())]
    fmap = folium.Map(location=center, zoom_start=10, tiles="OpenStreetMap", control_scale=True)
    values = pd.to_numeric(points.price_per_m2_tl, errors="coerce")
    bins = np.unique(np.quantile(values.dropna(), np.linspace(0, 1, 6)))
    def color_for(value):
        if len(bins) <= 2:
            return COLORS[2]
        return COLORS[min(4, max(0, int(np.searchsorted(bins[1:-1], value, side="right"))))]

    if show_observed:
        fg = folium.FeatureGroup(name=t("layer_observed",language), show=True)
        cluster = MarkerCluster(name=t("layer_observed",language)).add_to(fg)
        for row in points.itertuples():
            lat, lon = row.geometry.y, row.geometry.x
            ident = escape(str(row.record_key))
            neighborhood = escape(str(row.neighborhood)) if pd.notna(row.neighborhood) else "Not recorded"
            zoning = escape(str(row.imar_durumu)) if pd.notna(row.imar_durumu) else "Not recorded"
            title_status = escape(str(row.tapu_durumu)) if pd.notna(row.tapu_durumu) else "Not recorded"
            popup_html = (
                f"<b>{t('popup_id',language)}:</b> {ident}<br><b>{t('popup_neighborhood',language)}:</b> {neighborhood}<br>"
                f"<b>{t('popup_area',language)}:</b> {_fmt(row.area_m2,language=language)} m²<br><b>{t('popup_asking',language)}:</b> {_fmt(row.price_tl,language=language)} TL<br>"
                f"<b>{t('popup_per_m2',language)}:</b> {_fmt(row.price_per_m2_tl, 2,language)} TL/m²<br>"
                f"<b>{t('popup_zoning',language)}:</b> {zoning}<br><b>{t('popup_deed',language)}:</b> {title_status}<br>"
                f"<i>{t('popup_approx',language)}</i>"
            )
            dot = folium.DivIcon(
                html=f"<div style='width:12px;height:12px;border:1px solid white;border-radius:50%;background:{color_for(float(row.price_per_m2_tl))};box-shadow:0 1px 3px #333'></div>",
                icon_size=(12, 12), icon_anchor=(6, 6), class_name="listing-price-dot",
            )
            folium.Marker(
                location=[lat, lon], icon=dot,
                tooltip=f"{ident} · {_fmt(row.price_per_m2_tl, 0,language)} TL/m²",
                popup=folium.Popup(popup_html, max_width=320),
            ).add_to(cluster)
        fg.add_to(fmap)
        labels = []
        for i in range(len(bins)-1):
            labels.append(f"{_fmt(bins[i],language=language)}–{_fmt(bins[i+1],language=language)} TL/m²")
        legend = "<div style='position:fixed;bottom:28px;left:28px;z-index:9999;background:white;padding:10px 12px;border:1px solid #bbb;border-radius:6px;font-size:12px'><b>" + escape(t("map_legend",language)) + "</b><br>" + "<br>".join(
            f"<span style='color:{COLORS[i]}'>●</span> {escape(label)}" for i, label in enumerate(labels)
        ) + "</div>"
        fmap.get_root().html.add_child(folium.Element(legend))

    if show_lisa and "lisa_category" in points:
        for category, color in LISA_COLORS.items():
            subset = points.loc[points.lisa_category == category]
            category_label=t(f"lisa_{category}",language)
            fg = folium.FeatureGroup(name=t("lisa_layer",language,category=category_label), show=False)
            for row in subset.itertuples():
                note = t("popup_lisa",language)
                folium.CircleMarker(
                    location=[row.geometry.y, row.geometry.x], radius=7,
                    color=color, fill=True, fill_color=color, fill_opacity=.72,
                    tooltip=f"{escape(str(row.record_key))} · {category_label}",
                    popup=folium.Popup(f"<b>{t('popup_id',language)}:</b> {escape(str(row.record_key))}<br><b>LISA:</b> {category_label}<br><i>{note}</i>", max_width=300),
                ).add_to(fg)
            fg.add_to(fmap)
        folium.LayerControl(collapsed=False).add_to(fmap)
    fmap.fit_bounds([[float(points.geometry.y.min()), float(points.geometry.x.min())],
                     [float(points.geometry.y.max()), float(points.geometry.x.max())]])
    return fmap
