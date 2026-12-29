import csv
from io import StringIO

import numpy as np
import pandas as pd
import streamlit as st
from ui.shared import call, heading, input_fields, select_model


def batch_rows(payload, schema):
    source = StringIO(payload.decode("utf-8-sig"), newline="")
    reader = csv.reader(source, strict=True)
    fields = next(reader, [])
    expected = schema["feature_names"]
    if len(fields) != len(expected) or set(fields) != set(expected):
        raise ValueError("CSV headers must match the feature template exactly. Column order may differ.")
    count = 0
    for row in reader:
        if not row:
            continue
        if len(row) != len(fields):
            raise ValueError(f"CSV line {reader.line_num} has {len(row)} fields. Expected {len(fields)}.")
        count += 1
        if count > 100:
            break
    if not 1 <= count <= 100:
        raise ValueError("Batch must contain between 1 and 100 rows.")
    source.seek(0)
    types = {"categorical": "string", "boolean": "boolean", "numeric": "float64"}
    frame = pd.read_csv(source, dtype={name: types[kind] for name, kind in schema["feature_kinds"]},
                        keep_default_na=False, na_values=[""], nrows=101)
    if not 1 <= len(frame) <= 100:
        raise ValueError("Batch must contain between 1 and 100 rows.")
    if np.isinf(frame.select_dtypes(include="number")).any().any():
        raise ValueError("Numeric features must contain finite values or be left blank.")
    return frame.astype(object).where(pd.notna(frame), None).to_dict(orient="records")


def csv_template(feature_names):
    if any(name.startswith(("\t", "\r", "\n")) or name.lstrip().startswith(("=", "+", "-", "@"))
           for name in feature_names):
        return None
    return pd.DataFrame(columns=feature_names).to_csv(index=False, lineterminator="\n")


def render(client):
    heading("Use / predictions", "Make a prediction", "Send raw features to the verified inference engine. Inputs are not stored in prediction events.")
    model = select_model(client, "prediction-model")
    if not model:
        return
    schema = call(lambda: client.get(f"/v1/models/{model}/schema"))
    if not schema:
        return
    single, batch = st.tabs(["Single row", "Batch CSV"])
    with single:
        st.caption("Leave an input blank or mark it as missing to send a missing value.")
        with st.form("prediction-row"):
            row = input_fields(schema, f"predict-{model}")
            submitted = st.form_submit_button("Predict", type="primary")
        if submitted:
            result = call(lambda: client.post("/v1/predict", {"model_id": model, "rows": [row]}))
            if result:
                prediction = result["predictions"][0]
                if isinstance(prediction, dict):
                    probability = prediction["positive_probability"]
                    predicted_probability = probability if prediction["label"] == result["positive_class"] else 1 - probability
                    a, b, c = st.columns(3)
                    a.metric("Predicted class", str(prediction["label"]))
                    b.metric("Predicted class probability", f"{predicted_probability:.1%}")
                    c.metric(f"P({result['positive_class']})", f"{probability:.1%}")
                    st.caption("Model probabilities may not be calibrated; they are not guarantees.")
                else:
                    st.metric("Predicted value", f"{prediction:,.4f}")
                st.caption(f"Inference duration: {result['duration_ms']:.2f} ms")
                with st.expander("Prediction response details"):
                    st.json(result)
    with batch:
        st.caption("Upload 1–100 rows with the model’s feature headers. Leave cells blank for missing values.")
        template = csv_template(schema["feature_names"])
        if template is None:
            st.caption("The template is unavailable because a feature header could be interpreted as a spreadsheet formula.")
        else:
            st.download_button("Download feature-only CSV template", data=template,
                               file_name="modelforge-features.csv", mime="text/csv", on_click="ignore")
        file = st.file_uploader("Batch CSV", type=["csv"], key=f"batch-upload-{model}")
        if file:
            try:
                if file.size > 20 * 1024 * 1024:
                    raise ValueError("CSV exceeds the 20 MB upload limit.")
                rows = batch_rows(file.getvalue(), schema)
                st.caption(f"{len(rows)} rows ready for prediction.")
                if st.button("Predict batch", type="primary"):
                    result = call(lambda: client.post("/v1/predict", {"model_id": model, "rows": rows}))
                    if result:
                        predictions = result["predictions"]
                        output = pd.DataFrame(predictions) if isinstance(predictions[0], dict) else pd.DataFrame({"prediction": predictions})
                        output = output.rename(columns={"label": "Predicted class", "positive_probability": "Positive-class probability", "prediction": "Predicted value"})
                        output.insert(0, "Input row", range(1, len(output) + 1))
                        st.success(f"Returned {len(output)} predictions for {len(rows)} input rows.")
                        if "positive_class" in result:
                            st.caption(f"Positive class: {result['positive_class']}")
                        st.dataframe(output, hide_index=True, width="stretch", column_config={
                            "Positive-class probability": st.column_config.NumberColumn(format="percent"),
                        })
                        st.caption(f"Prediction duration: {result['duration_ms']:.2f} ms")
            except (ValueError, TypeError, csv.Error) as error:
                st.error(str(error))
