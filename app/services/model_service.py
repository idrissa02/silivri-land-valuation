"""Input validation and inference through the exact saved Phase 3 pipeline."""
import numpy as np
import pandas as pd
import shap
from i18n import t


def parse_optional_number(raw, label, *, minimum=None, strictly_positive=False, language="en"):
    text = str(raw).strip()
    if not text:
        return np.nan
    # Accept either decimal dot or Turkish decimal comma; also accept Turkish
    # thousands dots when a decimal comma is present (e.g. 1.250,5).
    normalized = text.replace(" ", "")
    if "," in normalized:
        normalized = normalized.replace(".", "").replace(",", ".")
    elif normalized.count(".") == 1:
        whole, fraction = normalized.split(".")
        # Turkish thousands dots are common (2.400 = 2400). A leading zero
        # stays decimal (0.500 = 0.5); use a comma for Turkish decimal input.
        if len(fraction) == 3 and 0 < len(whole) <= 3 and whole != "0":
            normalized = whole + fraction
    try:
        value = float(normalized)
    except ValueError as exc:
        raise ValueError(t("number_invalid", language, label=label)) from exc
    if not np.isfinite(value):
        raise ValueError(t("number_finite", language, label=label))
    if strictly_positive and value <= 0:
        raise ValueError(t("number_positive", language, label=label))
    if minimum is not None and value < minimum:
        raise ValueError(t("number_minimum", language, label=label, minimum=minimum))
    return value


def predict_price_per_m2(pipeline, metadata, values):
    expected = list(pipeline.feature_names_in_)
    if set(values) != set(expected):
        raise ValueError("Estimator inputs do not exactly match the saved model schema.")
    frame = pd.DataFrame([{name: values[name] for name in expected}], columns=expected)
    log_prediction = float(np.asarray(pipeline.predict(frame)).reshape(-1)[0])
    if metadata.get("selected_target") != "log_price_per_m2_tl":
        raise ValueError("Unexpected target transform in the saved model metadata.")
    estimate = float(np.exp(log_prediction))
    if not np.isfinite(estimate) or estimate <= 0:
        raise ValueError("The model returned an invalid estimate.")
    return estimate, frame


def shap_contributions(pipeline, frame):
    """Return grouped local SHAP values in model output (log-TL/m²) units."""
    prep = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    transformed = np.asarray(prep.transform(frame))
    names = list(prep.get_feature_names_out())
    values = np.asarray(shap.TreeExplainer(model).shap_values(transformed)).reshape(-1)
    if len(values) != len(names):
        raise ValueError("SHAP values did not match transformed model features.")
    rows = []
    for encoded, contribution in zip(names, values):
        source = encoded.split("__", 1)[-1]
        for feature in sorted(frame.columns, key=len, reverse=True):
            if source == feature or source.startswith(feature + "_"):
                source = feature
                break
        rows.append((source, float(contribution)))
    return (pd.DataFrame(rows, columns=["feature", "shap_value_log_price"])
            .groupby("feature", as_index=False).shap_value_log_price.sum()
            .sort_values("shap_value_log_price", key=lambda s: s.abs(), ascending=False))
