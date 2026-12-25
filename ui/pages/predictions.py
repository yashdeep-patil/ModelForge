import pandas as pd
import streamlit as st
from ui.shared import call, heading, input_fields, select_model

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
        with st.form("prediction-row"):
            row = input_fields(schema, "predict")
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
        st.caption("Upload up to 100 rows with exactly the raw feature columns in the model schema.")
        file = st.file_uploader("Batch CSV", type=["csv"], key="batch-upload")
        if file and st.button("Predict batch"):
            try:
                if file.size > 20 * 1024 * 1024:
                    raise ValueError("CSV exceeds the 20 MB upload limit.")
                frame = pd.read_csv(file)
                if len(frame) > 100 or len(frame) == 0:
                    raise ValueError("Batch must contain between 1 and 100 rows.")
                rows = frame.astype(object).where(pd.notna(frame), None).to_dict(orient="records")
                result = call(lambda: client.post("/v1/predict", {"model_id": model, "rows": rows}))
                if result:
                    st.dataframe(pd.DataFrame(result["predictions"]) if isinstance(result["predictions"][0], dict) else pd.DataFrame({"prediction": result["predictions"]}), use_container_width=True)
                    st.caption(f"Prediction duration: {result['duration_ms']:.2f} ms")
            except (ValueError, pd.errors.ParserError) as error:
                st.error(str(error))
